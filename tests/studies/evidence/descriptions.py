"""Plain-English names for everything a study's committed results refer to.

The result files identify a test by key: a scenario, an estimand, a property family, a cell.  Those
keys are precise and unreadable.  ``tests/studies/evidence/document.py`` renders one documentation
row per committed test, and this module supplies the column that says what the test actually
checked.

The descriptions are written by hand.  Everything beside them in a rendered row is read from the
artefacts, so a description is the one part of a published table a person chooses.
``tests/unit/test_method_evidence.py::TestThePublishedTestTables`` requires every key present in a
committed result file to resolve here.  A study cannot publish a row whose meaning is undeclared.

Deliberately not listed in any :class:`~tests.studies.evidence.registry.StudyRecord` ``modules``
tuple.  That tuple is hashed into each ``manifest.json``, and nothing here can change a measured
result -- only how it reads.
"""

from __future__ import annotations

import re
from collections.abc import Collection

from tests.studies.evidence.property_verdicts import (
    UNION_MODEL_FAMILIES,
    UNION_MODEL_SE_BAND,
)

#: ``estimand`` values carry a regimen in brackets for the longitudinal studies.
_PARAMETERISED = re.compile(r"^(?P<name>[a-z_]+)\[(?P<argument>.+)\]$")

#: A stratum-conditional parameter, ``stratum_alias``'s ``<alias>[V=<label>]``.
_STRATUM = re.compile(r"^(?P<base>.+)\[(?P<stratum>[A-Za-z_]\w*=[^\[\]]+)\]$")

#: What a horizoned estimand key puts between the plan and the time, and what a competing-risk
#: key puts between the plan and the cause.  Mirrored from
#: :data:`cleverly.longitudinal.estimator.HORIZON_INFIX` and :data:`~.CAUSE_INFIX` rather than
#: imported, for the reason the datasets mirror them: a description of a committed result must
#: not depend on the estimator that produced it.
_HORIZON = " @ t="
_CAUSE = ", "

#: Which plan, cause and horizon a longitudinal property cell belongs to.  Cells prefix their
#: arm, so :func:`cell` strips it and reports it beside the family's shared description.
ARMS: dict[str, str] = {
    "binary_active": "two-arm law with an arm-specific outcome index and an instrument",
    "three_arm_active": "three-arm law with an arm-specific outcome index and an instrument",
    "binary_weighted": "the two-arm law under the declared known weight 0.5 + 1{W1 > 0}",
    "binary_repeats": "the two-arm law, the median estimate over three cross-fitting splits",
    "ate_s0": "average treatment effect in baseline stratum S = 0",
    "ate_s1": "average treatment effect in baseline stratum S = 1",
    "ate_s2": "average treatment effect in baseline stratum S = 2",
    "ey_obs_s0": "observed outcome mean in baseline stratum S = 0",
    "ey_obs_s1": "observed outcome mean in baseline stratum S = 1",
    "ey_obs_s2": "observed outcome mean in baseline stratum S = 2",
    "par_s0": "population attributable risk in baseline stratum S = 0",
    "par_s1": "population attributable risk in baseline stratum S = 1",
    "par_s2": "population attributable risk in baseline stratum S = 2",
    "paf_s0": "population attributable fraction in baseline stratum S = 0",
    "paf_s1": "population attributable fraction in baseline stratum S = 1",
    "paf_s2": "population attributable fraction in baseline stratum S = 2",
    "rr": "marginal risk ratio",
    "or": "marginal odds ratio",
    "att": "average effect on the treated",
    "atc": "average effect on the untreated",
    # ``categorical-incremental`` (X43): the labels of its calibration and property cells.
    "point_contrast_t_a": "three-level law P, T_a against the natural course",
    "point_contrast_t_b": "three-level law P, T_b against the natural course",
    "point_known_t_a": "law P with the treatment mechanism declared, T_a against the natural course",
    "point_stratified_t_a_v1": "law P in baseline stratum V = 1, T_a against the natural course",
    "longitudinal_dropout_contrast_t_a": (
        "two-node law L with dropout and three-level treatment, T_a against the natural course"
    ),
    "longitudinal_contrast_t_a": (
        "two-node law L0 without dropout and three-level treatment, T_a against the natural course"
    ),
    "longitudinal_mean_t_a": "two-node law L with dropout, mean under T_a",
    "ey_ipsi": "incremental mean at odds multiplier 2",
    "ey0": "arm-0 mean",
    "ey1": "arm-1 mean",
    "ey2": "arm-2 mean",
    "ate_1_vs_0": "difference of arm 1 and arm 0",
    "ate_2_vs_0": "difference of arm 2 and arm 0",
    "ate_regimen": "contrast of always against never",
    # The repeated-outcome study's parameters, one label per plan and horizon.
    **{
        f"{plan}_t{horizon}": f"{words} at horizon t = {horizon}, repeated binary outcome"
        for plan, words in (
            ("never", "mean under never"),
            ("always", "mean under always"),
            ("rule", "mean under the rule that treats after an outcome"),
            ("always_vs_never", "contrast of always against never"),
            ("rule_vs_never", "contrast of the rule against never"),
        )
        for horizon in (1, 2, 3)
    },
    # The repeated-outcome IPSI study's parameters, one label per tilt and horizon.
    **{
        f"ipsi_{delta}_t{horizon}": f"{words} at horizon t = {horizon}, repeated binary outcome"
        for delta, words in (
            (0.5, "mean under the odds tilt 0.5"),
            (1.0, "mean under the natural course"),
            (2.0, "mean under the odds tilt 2"),
        )
        for horizon in (1, 2, 3)
    },
    **{
        f"ipsi_{delta}_vs_1.0_t{horizon}": (
            f"contrast of the odds tilt {delta} against the natural course at horizon "
            f"t = {horizon}, repeated binary outcome"
        )
        for delta in (0.5, 2.0)
        for horizon in (1, 2, 3)
    },
    "survival_t5": "difference of arm 1 and arm 0 at visit 5, five-visit held law",
    "survival_t5_per_horizon": (
        "difference of arm 1 and arm 0 at visit 5, five-visit held law, targeted one horizon "
        "at a time"
    ),
    "rmst_5": "RMST difference up to visit 5, five-visit held law",
    "competing_t4": "difference in the death incidence at visit 4, two causes",
    "three_arm_t3": "difference of arm 2 and arm 0 at visit 3, three arms with L_t",
    "continuous_t4": "difference at grid time 3, exponential event time, visit dropout",
    "end_of_study": "held end-of-study difference after two censoring nodes",
    "weighted_t5": "difference at visit 5 under the weight 1 + W1 / 2",
    "policy_t3": (
        "difference of a known baseline policy and arm 0 at visit 3, three arms without L_t"
    ),
    "isotonic_t2": (
        "risk at visit 2 under treatment at both nodes, two-node law, fitted with the isotonic "
        "projection"
    ),
    "clustered_t5": "arm-0 risk at visit 5, 25 clusters of 80 that share W",
    "clustered_t5_per_horizon": (
        "arm-0 risk at visit 5, 25 clusters of 80 that share W, targeted one horizon at a time"
    ),
    "weighted_t5_per_horizon": (
        "difference at visit 5 under the weight 1 + W1 / 2, targeted one horizon at a time"
    ),
    "policy_t5": "baseline policy against the natural course at visit 5",
    "mtp_t5": "baseline minus one against the natural course at visit 5",
    "ate": "average treatment effect",
    "static": "static plan",
    "dynamic": "dynamic plan",
    "ey_obs": "observed outcome mean under the natural course",
    "par": "population attributable risk",
    "paf": "population attributable fraction",
    "attributable_binary": (
        "L1: ey_obs, ey0, par and paf with MAR outcomes, in sample with the law's nuisances"
    ),
    "attributable_three_arm": (
        "L3: ey_obs, the three arm means, par[low] and paf[low] with MAR outcomes, in sample"
    ),
    "attributable_binary_cvtmle": (
        "L1: ey_obs, ey0, par and paf with MAR outcomes, stacked CV-TMLE with depth-five trees"
    ),
    "attributable_weighted": (
        "L1 with fixed weights 0.6, 1.0 and 1.8 by W: ey_obs, ey0, par and paf, in sample"
    ),
    "attributable_clustered": (
        "L1 rows in 100 clusters of 20 that share W: ey_obs, ey0, par and paf, in sample with id="
    ),
    "third_arm": "third-arm static plan",
    "static_t1": "static plan at horizon one",
    "static_t2": "static plan at horizon two",
    "dynamic_t2": "dynamic plan at horizon two",
    "five_reduction_cycle": "five-reduction correction cycle",
    # The one law of the learned-rule property cells.
    "non_exceptional": "the learned-rule law with a blip that is zero with probability zero",
    "always_t2": "always-treat risk at horizon two",
    "relapse_dynamic_t2": "dynamic relapse contrast at horizon two",
    "death_static_t2": "static death contrast at horizon two",
    "relapse_always_t2": "always-treat relapse incidence at horizon two",
    "death_always_t2": "always-treat death incidence at horizon two",
    "contrast": "odds-x2 contrast",
    "mechanism": "treatment-mechanism targeting",
    "natural": "natural course",
    "never": "never-treated plan",
    "odds_x2": "odds-x2 incremental mean",
    "outcome": "outcome-regression targeting",
    "rule": "covariate-dependent rule",
    "shift": "capped modified treatment policy",
    "tilt": "known stochastic tilt",
    "z0": "controlled direct effect at intermediate level zero",
    "z1": "controlled direct effect at intermediate level one",
    # The six ends of the omitted-variable bounds, each a calibration label of its own.
    "att_lower": "lower omitted-variable bound on the ATT",
    "att_upper": "upper omitted-variable bound on the ATT",
    "atc_lower": "lower omitted-variable bound on the ATC",
    "atc_upper": "upper omitted-variable bound on the ATC",
    "ate_lower": "lower omitted-variable bound on the ATE",
    "ate_upper": "upper omitted-variable bound on the ATE",
    # The seven treatment laws of the calibration-slope study, each with its treatment learner.
    "calibrated_weak": "the known propensity at a weak signal",
    "calibrated_strong": "the known propensity at a strong signal",
    "correct_weak": "a correct logistic model on one weak covariate",
    "correct_nested_weak": "a correct logistic model on four covariates, with a weak signal in one",
    "randomized": "a logistic model on four covariates, for a randomized treatment",
    "overconfident_moderate": "a logistic model with its logit doubled, at a moderate signal",
    "underconfident_strong": "a logistic model with its logit halved, at a strong signal",
    # The four laws of the stacked arm-indexed missing-outcome study, and each estimand's
    # calibration label.  L1 and L2 have two arms; L3 and L4 have three, with ``high`` as
    # the reference arm.  L1 and L3 have a binary outcome; L2 and L4 a bounded continuous one.
    # The joint-coverage labels of the default simultaneous bands.  Each band covers every
    # parameter its fit reports; ``all_reported`` and ``curve_always`` are shared by the
    # survival and the competing-risk studies, so their text names no outcome.
    "arms": "the multi-arm fit's three arm means, two differences, two risk ratios and two odds ratios",
    "regimens": "the three regimen means and their two contrasts",
    "all_reported": "every parameter the calibration fit reports",
    "curve_always": "the always plan alone, at every declared horizon",
    "curve_arm1": "the arm-1 risk curve alone, at the five visits",
    "curve_arm0": "the arm-0 risk curve alone, at the five visits",
    "strata": "the six marginal and eighteen stratum parameters of the in-sample fit",
    "crossfit_strata": "the three marginal and nine stratum parameters of the cross-fitted fit",
    "default_fit": "the shipped TMLE() defaults on the binary law",
    "ordinary_binary": "ordinary in-sample TMLE over ten binary-outcome estimands",
    # The larger and smaller sizes of three band-t-reference shapes.
    "categorical_ltmle_n8000": "five categorical regimen means and four contrasts, at n = 8,000",
    "cde_z0_n8000": "the controlled direct-effect fit at intermediate level zero, at n = 8,000",
    # band-t-reference-stochastic: static and known stochastic plans in one fit.
    "static_and_stochastic_ltmle": (
        "the means of five static and two known stochastic categorical plans and their six contrasts"
    ),
    "strata_n8000": "the six marginal and eighteen stratum parameters of the in-sample fit, at n = 8,000",
    "strata_n1000": "the six marginal and eighteen stratum parameters of the in-sample fit, at n = 1,000",
    "fold_evaluated": "fold-evaluated CV-TMLE over five estimands",
    "weighted": "weighted point-treatment TMLE over five estimands",
    "learned_weighted": "weighted point-treatment TMLE with learned nuisances",
    "missing_outcome": "missing-outcome TMLE over the arm means and the ATE",
    "missing_outcome_drtmle": "missing-outcome DR-TMLE over the arm means and the ATE",
    "drtmle": "cross-fitted DR-TMLE over the arm means and the ATE",
    "multi_arm_drtmle": "multi-arm DR-TMLE over nine parameters",
    "cde_z0": "the controlled direct-effect fit at intermediate level zero",
    "cde_z1": "the controlled direct-effect fit at intermediate level one",
    "point_msm": "the three terms of the point-treatment MSM projection",
    "clustered": "grouped cross-fitted TMLE with cluster multipliers",
    "clustered_regimens": (
        "the three regimen means and two contrasts of the cross-fitted clustered LTMLE, with "
        "cluster multipliers"
    ),
    "shift_grid": "three shift policies and their two contrasts",
    "incremental_grid": "three incremental odds multipliers and their two contrasts",
    "stochastic_regimes": "a static and a known stochastic regime and their contrast",
    "deterministic_regimes": "a static regime and a dynamic rule and their contrast",
    "ltmle_crossfit": "cross-fitted end-of-study regimen means and contrasts",
    "survival_crossfit": "the cross-fitted survival curve of three plans at two horizons",
    "competing_crossfit": "cross-fitted cumulative incidence of two causes, three plans, two horizons",
    "weighted_ltmle": "weighted end-of-study regimen means and contrasts",
    "weighted_ltmle_crossfit": "cross-fitted weighted end-of-study regimen means and contrasts",
    "categorical_ltmle": "five categorical regimen means and four contrasts",
    "categorical_ltmle_crossfit": "five cross-fitted categorical regimen means and four contrasts",
    "longitudinal_msm": "the two terms of the longitudinal MSM projection",
    "cross_fitted_msm": "the two terms of the cross-fitted longitudinal MSM projection",
    "duration_logit": "the treatment-duration coefficient of a logit working model",
    "mix": (
        "the known policy mix, as its contrast against low, and as its mean in "
        "randomizer_projection"
    ),
    "up": "the contrast of the shift up at both nodes against the natural course",
    "classifier_route": (
        "the primary policy contrast, its ratio estimated by a classifier on the true log ratio"
    ),
    "x1_25": "the contrast of the dose times 1.25, capped at 5.5, against the natural course",
    "piecewise": "the contrast of the dose lowered by 0.5 above 3 against the natural course",
    "halve": "the contrast of the declared policy halve below 3 against the natural course",
    "categorical_mtp": "the minus-one policy contrast on the six-level law",
    "vector_node": "the vector-node policy contrast on two binary components",
    "randomized_mtp": "the contrast of a randomized node-2 shift against the natural course",
    "survival_mtp_h2": "the cumulative risk at t = 2 of a policy plan on the survival law",
    "msm_mtp": "the dose coefficient of a working model over three continuous plans",
    "history": "the contrast of the history-reading plan against the natural course",
    "point_vector_density": (
        "the flag-and-dose point contrast, its ratio the oracle joint induced density"
    ),
    "point_vector_classifier": (
        "the flag-and-dose point contrast, its ratio a classifier on the true log ratio"
    ),
    "point_vector_ordered_density": (
        "the ordered two-dose contrast read as a point treatment, its ratio the oracle joint "
        "induced density"
    ),
    "longitudinal_vector_density": (
        "the two-node flag-and-dose contrast, its ratios the oracle joint induced density"
    ),
    "longitudinal_vector_classifier": (
        "the two-node flag-and-dose contrast, its ratios a classifier on the true log ratio"
    ),
    "longitudinal_vector_ordered_density": (
        "the ordered two-dose node contrast, its ratio the oracle joint induced density"
    ),
    "longitudinal_vector_ordered_classifier": (
        "the ordered two-dose node contrast, its ratio a classifier on the true log ratio"
    ),
    "flag_scaled": "the two-node contrast of the flag-scaled plan against the natural course",
    "p1": "the two-node contrast of the nonbinding 0.9 scale against the natural course",
    "p2": (
        "the two-node contrast of the shift held at the history-dependent support boundary "
        "against the natural course"
    ),
    "p3": "the two-node contrast of the warped map against the natural course",
    "p4": "the two-node contrast of the two-branch map against the natural course",
    "p5": (
        "the two-node contrast of the map that sends an interval to the declared atom against "
        "the natural course"
    ),
    "p4_sdr": "the two-branch contrast read by the sequentially doubly robust estimator",
    "p5_sdr": "the declared-atom contrast read by the sequentially doubly robust estimator",
    **{
        f"up_oracle_tau{t}": f"the mean purchase under the 12% price rise at {t} nodes, exact ratio"
        for t in (2, 3, 5)
    },
    **{
        f"up_learned_density_tau{t}": (
            f"the mean purchase under the 12% price rise at {t} nodes, learned density"
        )
        for t in (2, 3, 5)
    },
    **{
        f"up_learned_classifier_tau{t}": (
            f"the mean purchase under the 12% price rise at {t} nodes, learned classifier"
        )
        for t in (2, 3, 5)
    },
    "revenue_learned_classifier_tau3": (
        "the mean revenue under the 12% price rise at 3 nodes, learned classifier"
    ),
    "crossfit_ltmle_learned_classifier_tau3": (
        "the mean purchase under the 12% price rise at 3 nodes, LTMLE cross-fitted over five folds"
    ),
    "crossfit_sdr_learned_classifier_tau3": (
        "the mean purchase under the 12% price rise at 3 nodes, SDR cross-fitted over five folds"
    ),
    "up_tau3": "the mean purchase under the 12% price rise at 3 nodes",
    **{
        f"censored_crossfit_{estimator}_tau3": (
            "the mean purchase under the 12% price rise at 3 nodes with dropout after each "
            f"price, {estimator.upper()} cross-fitted over five folds with a learned classifier "
            "and a learned censoring model"
        )
        for estimator in ("ltmle", "sdr")
    },
    **{
        f"up_{estimator}_tau3": (
            "the mean purchase under the 12% price rise at 3 nodes with dropout after each "
            f"price, {estimator.upper()} cross-fitted over five folds"
        )
        for estimator in ("ltmle", "sdr")
    },
    "up_tau5": "the mean purchase under the 12% price rise at 5 nodes",
    "population_dose_quantile_tau2": "the population target of the dose-quantile cap, one fold",
    "population_quantile_regression_tau2": (
        "the population target of the quantile-regression cap, one fold"
    ),
    "population_dose_quantile_crossfit_tau2": (
        "the population target of the dose-quantile cap, five folds, density route"
    ),
    "population_dose_quantile_crossfit_classifier_tau2": (
        "the population target of the dose-quantile cap, five folds, classifier route"
    ),
    "fold_average_dose_quantile_tau2": "the fold-average target of the dose-quantile cap",
    "fold_average_quantile_regression_tau2": (
        "the fold-average target of the quantile-regression cap"
    ),
    "ordered_full": "the ordered-law node contrast of the full plan against the natural course",
    "ordered_crossed": (
        "the ordered-law node contrast of the crossed plan against the natural course"
    ),
    "policy_risk_h2": "the cumulative risk at t = 2 of a known policy on the survival law",
    "msm_policy": "the dose coefficient of a working model over low, mix and taper",
    "primary": "every primary estimand of the study",
    # The stratum labels of the baseline-strata study: ``v<s>_<parameter>``.
    **{
        f"v{stratum}_{key}": f"{words} in stratum V = {stratum}"
        for stratum in (0, 1, 2)
        for key, words in (
            ("ey1", "mean under treatment"),
            ("ey0", "mean under no treatment"),
            ("ate", "average treatment effect"),
            ("att", "average effect on the treated"),
            ("atc", "average effect on the untreated"),
            ("par", "population attributable risk"),
        )
    },
    **{
        f"v{stratum}_ate_crossfit": (
            f"average treatment effect in stratum V = {stratum}, from the cross-fitted fit"
        )
        for stratum in (0, 1, 2)
    },
    # The stratified incremental and MSM study: incremental labels ``v<s>_<parameter>``,
    # linked-MSM labels ``logit_<scope>_<term>``, dose labels ``continuous_<link>_<scope>_<term>``.
    **{
        f"v{stratum}_{key}": f"{words} in stratum V = {stratum}"
        for stratum in (0, 1, 2)
        for key, words in (
            ("ey_natural", "incremental mean at odds multiplier 1"),
            ("ey_x2", "incremental mean at odds multiplier 2"),
            ("ey_x05", "incremental mean at odds multiplier 0.5"),
            ("ate_x2", "incremental contrast of multiplier 2 against 1"),
            ("ate_x05", "incremental contrast of multiplier 0.5 against 1"),
            ("a", "treatment coefficient of the logit MSM (1, a, W)"),
            ("a_arm", "treatment coefficient of the logit MSM (1, a)"),
        )
    },
    **{
        f"natural_{scope}": f"cross-fitted natural-course mean with a missing outcome, {where}"
        for scope, where in (
            ("marginal", "marginal"),
            *((f"v{stratum}", f"in stratum V = {stratum}") for stratum in (0, 1, 2)),
        )
    },
    "marginal_ate": "average treatment effect over every stratum, from the stratified fit",
    **{
        f"logit_{scope}_{key}": f"{words} of the logit MSM (1, a, W), {where}"
        for scope, where in (
            ("marginal", "marginal"),
            *((f"v{stratum}", f"in stratum V = {stratum}") for stratum in (0, 1, 2)),
        )
        for key, words in (
            ("intercept", "intercept coefficient"),
            ("a", "treatment coefficient"),
            ("w", "baseline-covariate coefficient"),
        )
    },
    **{
        f"continuous_{link}_{scope}_{key}": (
            f"{words} of the {link}-link dose MSM (1, a) over the grid, {where}"
        )
        for link in ("identity", "logit")
        for scope, where in (
            ("marginal", "marginal"),
            *((f"v{stratum}", f"in stratum V = {stratum}") for stratum in (0, 1, 2)),
        )
        for key, words in (("intercept", "intercept coefficient"), ("a", "dose coefficient"))
    },
    # X158-F2: the calibration labels ``dose_<link>_n<n>_<scope>_<term>`` and the
    # wrong-outcome labels ``dose_<link>_<scope>_<term>``.
    **{
        f"dose_{link}{size}_{scope}_{key}": (
            f"{words} of the {link}-link dose MSM (1, a), {where}{at}"
        )
        for link in ("identity", "logit")
        for size, at in (("_n8000", ", at n = 8,000"), ("_n2000", ", at n = 2,000"), ("", ""))
        for scope, where in (
            ("marginal", "marginal"),
            *((f"v{stratum}", f"in stratum V = {stratum}") for stratum in (0, 1, 2)),
        )
        for key, words in (("intercept", "intercept coefficient"), ("a", "dose coefficient"))
    },
    **{
        f"identity_{scope}_{key}": f"{words} of the identity MSM (1, a, W), {where}"
        for scope, where in (
            ("marginal", "marginal"),
            *((f"v{stratum}", f"in stratum V = {stratum}") for stratum in (0, 1, 2)),
        )
        for key, words in (
            ("intercept", "intercept coefficient"),
            ("a", "treatment coefficient"),
            ("w", "baseline-covariate coefficient"),
        )
    },
    "ipsi_strata": "the five marginal and fifteen stratum incremental parameters of one fit",
    # The composite-indicator missing-data study: the corrected-inference contrasts,
    # the joint-coverage labels and the correction cycle.
    "composite_observational_ate": "the ATE of the two-arm law with an observational MAR outcome",
    "composite_binary_ate": "the ATE of the two-arm law with a MAR outcome and treatment",
    "composite_three_arm_ate_low": (
        "the difference low versus high of the three-arm law with a MAR outcome and treatment"
    ),
    "composite_three_arm_ate_mid": (
        "the difference mid versus high of the three-arm law with a MAR outcome and treatment"
    ),
    "composite_observational": (
        "the two arm means, the difference, the risk ratio and the odds ratio of the two-arm "
        "law with an observational MAR outcome"
    ),
    "composite_binary": (
        "the two arm means, the difference, the risk ratio and the odds ratio of the two-arm "
        "law with a MAR outcome and treatment"
    ),
    "composite_three_arm": (
        "the three arm means, two differences, two risk ratios and two odds ratios of the "
        "three-arm law with a MAR outcome and treatment"
    ),
    "composite_cycle": "composite-indicator correction cycle",
    "l1": "L1, two arms and a binary outcome",
    "l2": "L2, two arms and a bounded continuous outcome",
    "l3": "L3, three arms and a binary outcome",
    "l4": "L4, three arms and a bounded continuous outcome",
    "l1_ey0": "L1 mean under arm 0",
    "l1_ey1": "L1 mean under arm 1",
    "l1_ate": "L1 average treatment effect",
    "l1_rr": "L1 log risk ratio",
    "l1_or": "L1 log odds ratio",
    "l2_ey0": "L2 mean under arm 0",
    "l2_ey1": "L2 mean under arm 1",
    "l2_ate": "L2 average treatment effect",
    "l3_ey_high": "L3 mean under arm high",
    "l3_ey_low": "L3 mean under arm low",
    "l3_ey_mid": "L3 mean under arm mid",
    "l3_ate_low": "L3 difference, low versus high",
    "l3_ate_mid": "L3 difference, mid versus high",
    "l3_rr_low": "L3 log risk ratio, low versus high",
    "l3_rr_mid": "L3 log risk ratio, mid versus high",
    "l3_or_low": "L3 log odds ratio, low versus high",
    "l3_or_mid": "L3 log odds ratio, mid versus high",
    "l4_ey_high": "L4 mean under arm high",
    "l4_ey_low": "L4 mean under arm low",
    "l4_ey_mid": "L4 mean under arm mid",
    "l4_ate_low": "L4 difference, low versus high",
    "l4_ate_mid": "L4 difference, mid versus high",
    # The full-refit bootstrap and derived-contrast study.  Each label names the quantity,
    # the law and the fit; a ``boot_`` label reads the percentile interval of the bootstrap.
    "rr_end_of_study": "log risk ratio of always versus never, end-of-study law",
    "or_end_of_study": "log odds ratio of always versus never, end-of-study law",
    "rr_survival": "log risk ratio of always versus never at t = 4, four-node survival law",
    "survival_rr_survival": (
        "log ratio of the survival probabilities of always versus never at t = 4, four-node law"
    ),
    "rmst_survival": "RMST of always up to t = 5, four-node survival law",
    "rmst_contrast_survival": "RMST contrast of always versus never up to t = 5, four-node law",
    "rmst_crossfit": "RMST of always up to t = 5, four-node law, five folds",
    "rmst_contrast_crossfit": "RMST contrast up to t = 5, four-node law, five folds",
    "boot_ey_end_of_study": "bootstrap percentile interval of the always mean, end-of-study law",
    "boot_ate_end_of_study": "bootstrap percentile interval of the always-never contrast",
    "boot_ey_crossfit": "bootstrap percentile interval of the always mean, five folds",
    "boot_ate_crossfit": "bootstrap percentile interval of the contrast, five folds",
    "boot_risk2_survival": "bootstrap percentile interval of the always risk at t = 2",
    "boot_risk4_survival": "bootstrap percentile interval of the always risk at t = 4",
    "boot_rmst_survival": "bootstrap percentile interval of the always RMST up to t = 5",
    "boot_ey_clustered": "cluster-bootstrap percentile interval of the always mean, 60 clusters",
    "boot_ate_clustered": "cluster-bootstrap percentile interval of the contrast, 60 clusters",
    "boot_ate_point_tmle": "bootstrap percentile interval of the point-treatment ATE",
    "survival_h2": "difference of always and never in the risk at t = 2, survival law",
    "competing_h2": "difference of always and never in the death incidence at t = 2",
    "policy_mix": "contrast of the known policy mix against low, three-level law",
    "mtp_up": "the shift up at both nodes against the natural course, continuous dose",
    "msm_identity": "the duration coefficient of the identity-link working model",
    "msm_logit": "the duration coefficient of the logit-link working model",
    "selection_weighted": "contrast of always against never on the selected law, with weights",
    "selection_weighted_n2400": (
        "contrast of always against never on the selected law, with weights, at n = 2,400"
    ),
    "clusters_200": "contrast of always against never, 200 clusters of 10 rows",
    "clusters_20": "contrast of always against never, 20 clusters of 100 rows",
    "six_regimens": "the six regimen means and five contrasts of the two-node law",
    # ``longitudinal-incremental`` and ``longitudinal-incremental-dropout`` (X19).
    "mean_x2": "odds-x2 mean at every node, three-node law",
    "contrast_x2": "odds-x2 against the natural course, three-node law",
    "contrast_x2_in_sample": "odds-x2 against the natural course, one fold",
    "dropout_contrast_x2_in_sample": "odds-x2 contrast at the end of study, with dropout, one fold",
    "survival_contrast_x2_h3_in_sample": "odds-x2 contrast in the risk by t = 3, with dropout, one fold",
    "known_x2": "odds-x2 mean with the true treatment probabilities declared",
    "no_positivity": "odds-x2 contrast on a law with propensities of exactly 0 and 1",
    "per_node": "odds multipliers 2, 0.5 and 1.5 at the three nodes",
    "tilt_then_static": "odds-x2 at nodes 1 and 2, then arm 1 at node 3",
    "contrast_x1_5": "odds-x1.5 against the natural course, small arm effects",
    "nine_tilts": "nine odds multipliers from 0.25 to 4, their means and eight contrasts",
    "dropout_contrast_x2": "odds-x2 contrast at the end of study, with dropout",
    "survival_contrast_x2_h3": "odds-x2 contrast in the risk by t = 3, with dropout",
    "competing_contrast_x2_h3": "odds-x2 contrast in the cause-1 incidence by t = 3",
    "msm_log_delta": "slope of the identity-link working model in log odds multiplier",
    "weighted_contrast_x0_5": "odds-x0.5 contrast on the law weighted by 1 + A1 + W/2",
    "survival_grid": "three plans by three horizons, the risks and six contrasts",
    # ``survival-node-bounds`` (X33): the labels of its calibration, witness and necessity cells.
    **{
        f"{model}_{key}": f"{fit}, {words}"
        for model, fit in (
            ("mean_model", "iterated-mean fit with valid node bounds"),
            ("hazard_model", "hazard fit with valid node bounds"),
        )
        for key, words in (
            ("f5_arm1", "risk by visit 5 under arm 1"),
            ("rd5", "risk difference by visit 5"),
            ("f3_arm1", "risk by visit 3 under arm 1"),
            ("f3_arm0", "risk by visit 3 under arm 0"),
            ("f5_arm0", "risk by visit 5 under arm 0"),
        )
    },
    "mean_model": "iterated-mean fit with valid node bounds, five visits",
    "hazard_model": "hazard fit with valid node bounds, five visits",
    "f5_arm1": (
        "risk by visit 5 under arm 1 of the iterated-mean fit at n = 16,000, with a saturated "
        "outcome regression and an intercept-only treatment mechanism"
    ),
    # ``adaptive-iptw`` (X21): the keys its cells read.  ``ey0``, ``ey1``, ``ate``, ``rr``,
    # ``or``, ``ey_obs``, ``par`` and ``paf`` keep the readings above.
    "ey_never": "mean outcome if no one is treated",
    "ey_d": "mean outcome under the deterministic rule that treats where the rule says so",
    "ey_s": "mean outcome under the stochastic rule that treats with the declared probability",
    "ate_d": "mean under the deterministic rule minus the mean if no one is treated",
    "ate_s": "mean under the stochastic rule minus the mean if no one is treated",
    "ate_s_vs_d": "mean under the stochastic rule minus the mean under the deterministic rule",
    "ey_high": "mean outcome under the high arm",
    "ey_medium": "mean outcome under the medium arm",
    "ey_low": "mean outcome under the low arm",
    "ey_mid": "mean outcome under the middle arm",
    "ate_low": "mean under the low arm minus the mean under the high arm",
    "ate_medium": "mean under the medium arm minus the mean under the high arm",
    "ate_mid": "mean under the middle arm minus the mean under the high arm",
    "ate_v0": "average treatment effect in stratum V = 0",
    "ate_v1": "average treatment effect in stratum V = 1",
    "ate_v2": "average treatment effect in stratum V = 2",
    "p_ey1": "arm-1 mean",
    "p_ate": "average treatment effect",
    "pd_d": "mean under the deterministic rule",
    "pd_s": "mean under the stochastic rule",
    "cn_ey_obs": "observed outcome mean under the natural course",
    "rm_d": "mean under the deterministic rule, with a missing outcome",
    # ``adaptive-iptw-regime-missing-crossfit`` (X81 (b)).
    "rm_cf_d": "mean under the deterministic rule, with a missing outcome, cross-fitted",
}

#: The labels of ``sequential-baselines``: an estimator, a law and a target.  Mirrored from
#: ``tests.studies.canonical_sequential_baselines.CALIBRATION_LABELS``, which this module cannot
#: import; ``tests/unit/test_sequential_baselines_design.py`` pins that every cell resolves.
_BASELINE_ESTIMATORS = {
    "ice": "sequential g-computation (ICE)",
    "hajek": "sequential IPW, Hajek",
    "ht": "sequential IPW, Horvitz-Thompson",
}
_BASELINE_TARGETS = {
    "d2_static_12": "law D2, mean under arm 1 then arm 2",
    "d2_static_00": "law D2, mean under arm 0 at both times",
    "d2_rule": "law D2, mean under the rule A1 = L1, A2 = 2 L2",
    "d2_policy": "law D2, mean under arm 1 then the known three-arm policy",
    "d2_contrast": "law D2, arm 1 then arm 2 against arm 0 at both times",
    "d2w_static_12": "law D2 weighted by 1 + 0.5 W, mean under arm 1 then arm 2",
    "d2s_risk_h1": "law D2S, risk by t = 1 under arm 1",
    "d2s_risk_h2": "law D2S, risk by t = 2 under arm 1 then arm 2",
    "d2s_contrast_h2": "law D2S, risk difference by t = 2 against arm 0 at both times",
    "d2c_relapse_h2": "law D2C, relapse incidence by t = 2 under arm 1 then arm 2",
    "g_treat_all": "law G, mean under treatment at all three times",
    "g_treat_none": "law G, mean under no treatment",
    "g_rule": "law G, mean under the rule A_t = V",
    "g_contrast": "law G, treatment at all three times against none",
    "gm_down": "law GM, mean under the dose lowered by 0.5 where it stays in support",
    "gm_contrast": "law GM, the lowered dose against the natural course",
    "x_contrast": "law X, treatment at all three times against none",
}
ARMS.update(
    {
        f"{estimator}_{target}": f"{words}: {target_words}"
        for estimator, words in _BASELINE_ESTIMATORS.items()
        for target, target_words in _BASELINE_TARGETS.items()
    }
)

#: The calibration labels of the plug-in omitted-variable bound study (X26): one per scenario,
#: parameter and row.  Mirrored from ``tests.studies.omitted_variable_bound_plugin``, which this
#: module cannot import; ``tests/unit/test_omitted_variable_plugin_design.py`` pins that every
#: cell resolves.
_PLUGIN_SCENARIOS = {
    "binary_logistic": "in-sample logistic mechanism",
    "binary_logistic_crossfit": "five-fold cross-fitted logistic mechanism",
    "binary_logistic_ridge": "logistic mechanism with a fixed L2 penalty, C = 1",
    "binary_logistic_ridge_crossfit": (
        "five-fold cross-fitted logistic mechanism with a fixed L2 penalty, C = 1"
    ),
    "multinomial_logistic": "three-arm multinomial logistic mechanism",
    "multinomial_logistic_crossfit": (
        "five-fold cross-fitted three-arm multinomial logistic mechanism"
    ),
    "binary_known": "declared known mechanism",
    "binary_unbalanced": "in-sample logistic mechanism, treated share about 0.19",
}
_PLUGIN_PARAMETERS = {
    "binary_logistic": ("ate", "att", "atc"),
    "binary_logistic_crossfit": ("ate", "att", "atc"),
    "binary_logistic_ridge": ("ate", "att", "atc"),
    "binary_logistic_ridge_crossfit": ("ate", "att", "atc"),
    "multinomial_logistic": ("ate_2v0", "att_2v0", "atc_1v0"),
    "multinomial_logistic_crossfit": ("ate_2v0", "att_2v0", "atc_1v0"),
    "binary_known": ("ate", "att", "atc"),
    "binary_unbalanced": ("ate", "att", "atc"),
}
_PLUGIN_TOKENS = {
    "ate": "the ATE",
    "att": "the ATT",
    "atc": "the ATC",
    "ate_2v0": "the ATE of arm 2 versus arm 0",
    "att_2v0": "the ATT of arm 2 versus arm 0",
    "atc_1v0": "the ATC of arm 1 versus arm 0",
}
_PLUGIN_ROWS = {
    "lower": "lower plug-in omitted-variable bound on",
    "upper": "upper plug-in omitted-variable bound on",
}
ARMS.update(
    {
        f"{scenario}_{token}_{row}": f"{row_words} {_PLUGIN_TOKENS[token]}, {words}"
        for scenario, words in _PLUGIN_SCENARIOS.items()
        for token in _PLUGIN_PARAMETERS[scenario]
        for row, row_words in _PLUGIN_ROWS.items()
    }
)

#: The laws of the primary scenarios of the plug-in study (X26): one per scenario and parameter,
#: because a refusal of one parameter must lose that parameter's rows only.  Mirrored from
#: ``tests.studies.omitted_variable_bound_plugin.PRIMARY``.
_PLUGIN_LAWS = {
    "binary_logistic": (
        "`make_linear_ate`, in-sample TMLE with an unpenalized logistic treatment model"
    ),
    "binary_logistic_crossfit": (
        "`make_linear_ate`, five-fold cross-fitted TMLE with an unpenalized logistic treatment "
        "model"
    ),
    "binary_logistic_ridge": (
        "`make_linear_ate`, in-sample TMLE with a logistic treatment model under a fixed L2 "
        "penalty, C = 1"
    ),
    "binary_logistic_ridge_crossfit": (
        "`make_linear_ate`, five-fold cross-fitted TMLE with a logistic treatment model under a "
        "fixed L2 penalty, C = 1"
    ),
    "multinomial_logistic": (
        "three-arm law with a multinomial logistic mechanism, in-sample TMLE with an "
        "unpenalized multinomial logistic treatment model"
    ),
    "multinomial_logistic_crossfit": (
        "three-arm law with a multinomial logistic mechanism, five-fold cross-fitted TMLE with "
        "an unpenalized multinomial logistic treatment model"
    ),
    "binary_known": "`make_linear_ate`, in-sample TMLE with its own mechanism declared known",
    "binary_unbalanced": (
        "`make_linear_ate` with the treatment intercept moved to -1.5 (about 19 percent "
        "treated), in-sample TMLE with an unpenalized logistic treatment model"
    ),
}

#: The labels of ``structural-nested-mean``: a setup and one estimand of it.  Mirrored from
#: ``tests.studies.canonical_structural_nested_mean.CALIBRATION_LABELS``, which this module
#: cannot import; ``tests/unit/test_structural_nested_mean_design.py`` pins that every cell
#: resolves.
_STRUCTURAL_SETUPS = {
    "s2": "law S2, two binary nodes",
    "s3": "law S3, three binary nodes with a path from each treatment to the later ones",
    "k": "law K, two nodes of three levels",
    "c": "law C, two doses with linear conditional means",
    "h": "law H, blip features of the baseline and the past treatment",
    "p": "law P, the second blip reads the first treatment",
    "m": "law M, the second treatment and the outcome read the first covariate",
    "l": "law L, the second blip reads the second covariate, which the feature declares",
    "n": "law N, nonlinear nuisances fitted by a shallow booster",
    "s2w": "law S2 with the known weight 0.5 + 1.5 W",
    "s2c": "law S2 in clusters of ten that share the baseline and an outcome intercept",
    "sp": "law SP, treatment logits multiplied by three, weak positivity",
    "lu": "law L fitted without its second-covariate feature",
    "vb": "law P fitted with a baseline-only second feature",
}
_STRUCTURAL_KEYS = {
    "s2": ("blip_a1_l1", "blip_a2_l1", "ey0", "ey_r11", "ate_r11", "ey_r10"),
    "s3": ("blip_a1_l1", "blip_a2_l1", "blip_a3_l1", "ey0", "ate_r111", "ate_r101"),
    "k": (
        "blip_a1_l1",
        "blip_a1_l2",
        "blip_a2_l1",
        "blip_a2_l2",
        "ey0",
        "ey_r12",
        "ate_r12",
        "ate_r21",
    ),
    "c": ("blip_a1", "blip_a2", "ey0", "ey_dose_mid", "ate_dose_mid", "ate_dose_high"),
    "h": (
        "blip_a1_l1",
        "blip_a1_l1_w",
        "blip_a2_l1",
        "blip_a2_l1_w",
        "blip_a2_l1_a1",
        "ey0",
        "ey_r11",
        "ate_r11",
        "ate_r10",
    ),
    "p": ("blip_a1_l1", "blip_a2_l1", "blip_a2_l1_a1", "ey0", "ate_r11", "ey_r01"),
    "m": ("blip_a1_l1", "blip_a2_l1", "ey0", "ate_r11"),
    "l": ("blip_a1_l1", "blip_a2_l1", "blip_a2_l1_s2", "ey0"),
    "n": ("blip_a1_l1", "blip_a2_l1", "ey0", "ate_r11"),
    "s2w": ("blip_a1_l1", "ey0", "ey_r11", "ate_r11"),
    "s2c": ("blip_a1_l1", "ey0", "ey_r11", "ate_r11"),
    "sp": (
        "blip_a1_l1",
        "blip_a1_l1_w",
        "blip_a2_l1",
        "blip_a2_l1_w",
        "blip_a2_l1_a1",
        "ey0",
        "ey_r11",
        "ate_r11",
        "ate_r10",
        "ate_r01",
    ),
    "lu": ("ey_r11", "ate_r10", "ate_r01"),
    "vb": ("ey_r11", "ate_r11", "ate_r10", "ate_r01"),
}
_STRUCTURAL_ORDINALS = {"1": "first", "2": "second", "3": "third"}
_STRUCTURAL_FEATURES = {"w": "baseline W", "a1": "first treatment", "s2": "second covariate"}
_STRUCTURAL_BLIP = re.compile(r"^blip_a(?P<node>\d)(?:_l(?P<level>\d))?(?:_(?P<feature>w|a1|s2))?$")


def _structural_target(key: str) -> str:
    """The estimand a short label key names, in words."""
    if key == "ey0":
        return "mean outcome with every treatment at its reference"
    blip = _STRUCTURAL_BLIP.match(key)
    if blip is not None:
        words = f"blip of the {_STRUCTURAL_ORDINALS[blip.group('node')]} treatment"
        if blip.group("level"):
            words += f" at level {blip.group('level')}"
        if blip.group("feature"):
            words += f", slope on the {_STRUCTURAL_FEATURES[blip.group('feature')]}"
        return words
    kind, _, plan = key.partition("_")
    if kind == "ey":
        return f"mean outcome under regimen {plan}"
    return f"contrast of regimen {plan} against the reference regimen"


ARMS.update(
    {
        f"{setup}_{key}": f"{_STRUCTURAL_SETUPS[setup]}: {_structural_target(key)}"
        for setup, keys in _STRUCTURAL_KEYS.items()
        for key in keys
    }
)

#: The single five-fold split of ``structural-nested-mean-repeated`` (the ``_k5`` labels), on the
#: same draws as its two-fold, eleven-split cells.  Mirrored from
#: ``tests.studies.structural_nested_mean_repeated.FIVE_FOLD_LABELS``.
_STRUCTURAL_REPEATED_SETUPS = ("s2", "h", "p", "m", "l")
ARMS.update(
    {
        f"{setup}_{key}_k5": (
            f"{_STRUCTURAL_SETUPS[setup]}, one five-fold split: {_structural_target(key)}"
        )
        for setup in _STRUCTURAL_REPEATED_SETUPS
        for key in _STRUCTURAL_KEYS[setup]
    }
)

#: The model-check cells of ``structural-nested-mean``, by their cell prefix.
ARMS.update(
    {
        "s2_f2": "law S2, structural model correct, two outer folds, n = 1,000",
        "s2_f10": "law S2, structural model correct, ten outer folds, n = 1,000",
        "h_f2": "law H, structural model correct, two outer folds, n = 1,000",
        "h_f10": "law H, structural model correct, ten outer folds, n = 1,000",
        "s2_n2000_f2": "law S2, structural model correct, two outer folds, n = 2,000",
        "s2_n2000_f10": "law S2, structural model correct, ten outer folds, n = 2,000",
        "h_n2000_f2": "law H, structural model correct, two outer folds, n = 2,000",
        "h_n2000_f10": "law H, structural model correct, ten outer folds, n = 2,000",
        "sp_f2": "law SP, treatment logits multiplied by three, two outer folds, n = 2,000",
        "sp_f10": "law SP, treatment logits multiplied by three, ten outer folds, n = 2,000",
        "lu_f2": "law L fitted without its second-covariate feature, two outer folds, n = 2,000",
        "lu_f10": "law L fitted without its second-covariate feature, ten outer folds, n = 2,000",
    }
)

#: The labels of ``parametric-gformula``: a method, a law and a target.  Mirrored from
#: ``tests.studies.parametric_gformula_properties``, which this module cannot import;
#: ``tests/unit/test_parametric_gformula_design.py`` pins that every cell resolves.
_PGF_TARGETS = {
    "g1_treat_all": "law G1, mean under treatment at all three times",
    "g1_treat_none": "law G1, mean under no treatment",
    "g1_rule": "law G1, mean under the rule A_t = L_t",
    "g1_odds_x2": "law G1, mean under the odds tilt of two",
    "g1_contrast": "law G1, treatment at all three times against none",
    "g2_treat_all": "law G2, mean under treatment at all three times",
    "g2_treat_none": "law G2, mean under no treatment",
    "g2_policy_b": "law G2, mean under the known policy that treats with probability 0.3 + 0.4 B_t",
    "g2_contrast": "law G2, treatment at all three times against none",
    "g2_rule": "law G2, mean under the rule A_t = 1{Z_t > 0} on the Gaussian covariate",
    "g3_relapse_h2": "law G3, relapse incidence by t = 2 under treatment at all four times",
    "g3_relapse_h4": "law G3, relapse incidence by t = 4 under treatment at all four times",
    "g3_death_h4": "law G3, death incidence by t = 4 under treatment at all four times",
    "g3_contrast_h4": "law G3, relapse incidence by t = 4, treatment at all four times against none",
    "g4_shift": "law G4, mean under a dose raised by 0.5 at each of the three times",
    "g4_dose": "law G4, mean under the fixed dose 0.5 at each of the three times",
    "g4_rule_dose": "law G4, mean under the dose 0.5 + 0.5 L_t set by a rule at each time",
    "g4_contrast": "law G4, the raised dose against the natural course",
    "g5_treat_all": "law G5, mean under treatment at all three times",
    "g5_treat_none": "law G5, mean under no treatment",
    "g5_odds_x2": "law G5, mean under the odds tilt of two",
    "g5_contrast": "law G5, treatment at all three times against none",
    "g5_rule": "law G5, mean under the rule A_1 = L_1, then A_t = 1{S_t = 1} at nodes 2 and 3",
}
_PGF_PAIRS = {
    "g1_treat_all": _PGF_TARGETS["g1_treat_all"],
    "g1_treat_none": _PGF_TARGETS["g1_treat_none"],
    "g1_contrast": _PGF_TARGETS["g1_contrast"],
    "g2_treat_all": _PGF_TARGETS["g2_treat_all"],
    "g2_treat_none": _PGF_TARGETS["g2_treat_none"],
    "g2_contrast": _PGF_TARGETS["g2_contrast"],
}
_PGF_SHARED = {
    "g1_treat_all": _PGF_TARGETS["g1_treat_all"],
    "g1_contrast": _PGF_TARGETS["g1_contrast"],
    "g1_rule": _PGF_TARGETS["g1_rule"],
    "g1_odds_x2": _PGF_TARGETS["g1_odds_x2"],
    "g2_treat_all": _PGF_TARGETS["g2_treat_all"],
    "g2_contrast": _PGF_TARGETS["g2_contrast"],
}
ARMS.update(
    {
        **{f"nice_{key}": f"parametric g-formula: {words}" for key, words in _PGF_TARGETS.items()},
        **{
            f"pair_{key}": f"parametric g-formula against main-terms ICE: {words}"
            for key, words in _PGF_PAIRS.items()
        },
        **{
            f"target_{key}": f"parametric g-formula beside the targeted estimator: {words}"
            for key, words in _PGF_SHARED.items()
        },
        "g4q_dose": (
            "parametric g-formula with main-terms models: law G4Q, mean under the fixed dose 0.5, "
            "where the outcome carries a quadratic dose term"
        ),
    }
)

#: The rows of the X82 SG limit coverage studies, as arm labels; see the section at the end.
_SG_OVB = "ovb-limit-coverage"
_SG_EVALUE = "evalue-limit-coverage"
_SG_STRENGTH = "at cf_y 0.3, cf_d 0.2, rho 1"
_SG_PARAMETERS = {
    "O1": {
        "ate": "the ATE, outcome missing at random",
        "ey1": "the arm-1 mean, outcome missing at random",
    },
    "O2": {
        "cde_z0": "the controlled direct effect at Z = 0",
        "cde_z1": "the controlled direct effect at Z = 1",
    },
    "O3": {
        "coin": "the mean under the stochastic regime coin",
        "coin_vs_always": "the contrast of the regime coin with always treat",
    },
    "O4": {
        "w2": "the W2 coefficient of the linear MSM with modifier W2",
        "a_w2": "the treatment-by-W2 coefficient of the linear MSM with modifier W2",
    },
    "O5": {
        "plus1": "the mean under the shift +1 on the dose atoms",
        "plus1_vs_natural": "the contrast of the shift +1 with the natural course",
    },
}
_SG_OVB_ROWS = {
    f"{label}_{end}": (cell, f"{end} omitted-variable bound on {words}, {_SG_STRENGTH}")
    for cell, parameters in _SG_PARAMETERS.items()
    for label, words in parameters.items()
    for end in ("lower", "upper")
}
_SG_EVALUE_ROWS = {
    **{
        f"E3_rr[V={stratum}]": f"risk ratio in stratum V={stratum}, on the log scale"
        for stratum in (0, 1, 2)
    },
    "E4_rr_t5": "ratio of the arm-1 and arm-0 risks at t = 5, on the log scale",
}

ARMS.update({f"{cell}_{row}": words for row, (cell, words) in _SG_OVB_ROWS.items()})
ARMS.update(_SG_EVALUE_ROWS)

#: The rows of the X82 SH limit coverage study, as arm labels; see the section at the end.
_SH_ROWS = {
    f"{cell}_ate_{end}": f"{end} end of the ATE bound under the marginal sensitivity model at "
    "Gamma 1.5"
    for cell in ("SH1", "SH2")
    for end in ("lower", "upper")
}
ARMS.update(_SH_ROWS)

#: The one property label of ``missingness-tilt-inference`` (A2), the tilted ATE at gamma 2. It
#: sits here because the cell-name pattern below is built from :data:`ARMS` at import.
ARMS["ate_gamma2"] = "the tilted ATE at gamma 2, in-sample fit at n = 1,000"

#: The settings of ``learned-rule-compositions`` (X11 PR A) that no other study names. Its
#: ``weighted`` and ``clustered`` labels are shared, so :data:`STUDY_ARMS` scopes their words.
ARMS.update(
    {
        "fold_targeted": (
            "the learned-rule law with the blip 0.1 + W1, fitted with fold targeting"
        ),
        "clustered_few": (
            "the learned-rule law with the blip 0.1 + W1 and a cluster effect, in 30 clusters "
            "of 34 rows (n = 1,020), with the t reference at 20 degrees of freedom"
        ),
    }
)

#: The second law of ``learned-rule-split-mean`` (X11 PR B). Its ``non_exceptional`` label is the
#: shared one, and :data:`STUDY_ARMS` scopes that label's words to the study.
ARMS["misspecified_limit"] = (
    "the learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, whose logistic outcome learner "
    "has no W1^2 term"
)

#: The two arms of ``learned-rule-learners`` (X11 PR C), which :data:`STUDY_ARMS` scopes to the
#: study. They sit here because the cell-name pattern below is built from :data:`ARMS` at import.
ARMS["blip"] = "the learned-rule law with a blip rule learner"
ARMS["weighted_classification"] = "the learned-rule law with a weighted-classification rule learner"

#: The two labels of ``learned-rule-ep`` (P1 part (c)) that no other study uses, which
#: :data:`STUDY_ARMS` scopes to the study. They sit here because the cell-name pattern below is
#: built from :data:`ARMS` at import.
ARMS["optimal_known_g"] = "the value of the optimal rule at the learned-rule law, with g0 known"
ARMS["exceptional"] = "the learned-rule law with no treatment effect for any unit"

#: The parameter labels of ``fold-evaluated-strata`` (X11 PR E1, X28), one arm per setting,
#: target and stratum, ``<setting>_<target>_<stratum>``. They sit here because the cell-name
#: pattern below is built from :data:`ARMS` at import. Mirrored from
#: ``tests.studies._fold_evaluated_strata_law``, which this module cannot import.
_STRATA_SETTINGS = {
    "unweighted": "the bounded (beta) outcome law with baseline strata, rows only",
    "weighted": "the bounded (beta) outcome law with baseline strata and the weight 1 + 1.5 W2",
    "binary_unweighted": "the binary outcome law with baseline strata, rows only",
    "binary_weighted": "the binary outcome law with baseline strata and the weight 1 + 1.5 W2",
    "binary_sparse": (
        "the binary outcome law with baseline strata and the steeper blip 0.1 + 3.0 W1, rows only"
    ),
}
_STRATA_TARGETS = {"ate": "the ATE", "ey0": "the arm-0 mean", "ey1": "the arm-1 mean"}
_STRATA_PARTS = {
    "s0": "in stratum S = 0",
    "s1": "in stratum S = 1",
    "s2": "in stratum S = 2",
    "all": "marginally",
}
ARMS.update(
    {
        f"{setting}_{target}_{part}": f"{law}, {words} {where}"
        for setting, law in _STRATA_SETTINGS.items()
        for target, words in _STRATA_TARGETS.items()
        for part, where in _STRATA_PARTS.items()
    }
)

#: The parameter labels of ``learned-rule-strata`` (X11 PR E2, X11 (m)), one arm per setting
#: and stratum, ``<setting>_<stratum>``. Mirrored from ``tests.studies._learned_rule_strata_law``,
#: which this module cannot import.
_LEARNED_STRATA_SETTINGS = {
    "unweighted": "the bounded (beta) learned-rule law with baseline strata, rows only",
    "weighted": (
        "the bounded (beta) learned-rule law with baseline strata and the weight 1 + 1.5 W2"
    ),
    "binary_steep": "the binary learned-rule law with baseline strata, rows only",
    "binary_steep_weighted": (
        "the binary learned-rule law with baseline strata and the weight 1 + 1.5 W2"
    ),
    "binary_weak": (
        "the binary learned-rule law with baseline strata and the weak blip 0.1 - 0.3 W1, rows only"
    ),
    "binary_moderate": (
        "the binary learned-rule law with baseline strata and the blip -0.6 + 1.5 W1, rows only"
    ),
}
ARMS.update(
    {
        f"{setting}_{part}": f"{law}, the learned-rule value {where}"
        for setting, law in _LEARNED_STRATA_SETTINGS.items()
        for part, where in _STRATA_PARTS.items()
    }
)

#: The equal-fold setting of ``learned-rule-stacked`` (X11 PR F1, X11 (e)). Its ``weighted``
#: and ``clustered`` labels are shared, so :data:`STUDY_ARMS` scopes their words to the study.
ARMS["rows"] = "the learned-rule law with the blip 0.1 + W1 on rows, in ten equal folds"

#: The parameter labels of ``learned-rule-contrast`` (X11 PR G, X11 (c)), one arm per law,
#: report and parameter, ``<law>_<report>_<tag>``, and the necessity label. Mirrored from
#: ``tests.studies._learned_rule_contrast_law.TAGS`` and ``REPORTS``, which this module cannot
#: import.
_CONTRAST_LAWS = {
    "non_exceptional": (
        "the learned-rule law with the blip 0.1 + W1, whose interaction logistic outcome "
        "learner is correct"
    ),
    "misspecified_limit": (
        "the learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, whose interaction logistic "
        "outcome learner has no W1^2 term"
    ),
}
_CONTRAST_REPORTS = {
    "fold_evaluated": "the fold-evaluated report",
    "stacked": "the stacked report",
}
_CONTRAST_TAGS = {
    "value": "the learned-rule value",
    "known_1": "the value of Static(1)",
    "known_0": "the value of Static(0)",
    "contrast_1": "the learned-rule value minus the value of Static(1)",
    "contrast_0": "the learned-rule value minus the value of Static(0)",
}
ARMS.update(
    {
        f"{law}_{report}_{tag}": f"{law_words}, {tag_words} under {report_words}"
        for law, law_words in _CONTRAST_LAWS.items()
        for report, report_words in _CONTRAST_REPORTS.items()
        for tag, tag_words in _CONTRAST_TAGS.items()
    }
)
ARMS["drop_w1_contrast_0"] = (
    "the learned-rule law with the blip 0.1 + W1 and RM30's drop_w1 outcome learner, the "
    "learned-rule value minus the value of Static(0) under the fold-evaluated report"
)

#: The parameter labels of ``learned-rule-contrast-comparators`` (X123 (d)), one arm per law,
#: report and tag, ``<law>_<report>_<tag>``, and the necessity label. Mirrored from
#: ``tests.studies._learned_rule_contrast_comparators_law.TAGS``, which this module cannot import.
#: ``coin`` treats with probability 0.5; ``offer`` treats with probability 0.5 where W1 > 0.
_COMPARATOR_TAGS = {
    "coin": "the value of the coin regime",
    "offer": "the value of the offer regime",
    "natural": "the natural-course mean E Y",
    "contrast_0": "the learned-rule value minus the value of Static(0)",
    "contrast_coin": "the learned-rule value minus the value of the coin regime",
    "contrast_offer": "the learned-rule value minus the value of the offer regime",
    "contrast_natural": "the learned-rule value minus the natural-course mean",
    "alone_contrast_natural": (
        "the learned-rule value minus the natural-course mean, from the fit beside the natural "
        "course alone"
    ),
}
ARMS.update(
    {
        f"{law}_{report}_{tag}": f"{law_words}, {tag_words} under {report_words}"
        for law, law_words in _CONTRAST_LAWS.items()
        for report, report_words in _CONTRAST_REPORTS.items()
        for tag, tag_words in _COMPARATOR_TAGS.items()
    }
)
ARMS["drop_w1_contrast_offer"] = (
    "the learned-rule law with the blip 0.1 + W1 and RM30's drop_w1 outcome learner, the "
    "learned-rule value minus the value of the offer regime under the fold-evaluated report"
)

#: The labels of ``learned-rule-arms`` (X11 PR H, X11 (d)): the three-arm law with each of its
#: outcome learners. Mirrored from ``tests.studies._learned_rule_arms_law.TERMS``, which this
#: module cannot import.
ARMS.update(
    {
        "three_arms": (
            "the three-arm law with the arm-interacted logistic outcome learner, a correct model"
        ),
        "missing_quadratic": (
            "the three-arm law with the arm-interacted logistic outcome learner without arm 2's "
            "quadratic term, so arm 2's regression is misspecified and arms 0 and 1 are exact"
        ),
        "drop_w1": (
            "the three-arm law with an outcome learner that has no W1 term, the cell means of "
            "(A, W2)"
        ),
    }
)

#: The labels of ``learned-rule-optimal-value`` (X11 PR I, X11 (f)): each law cell with the
#: known or the estimated treatment mechanism. Mirrored from
#: ``tests.studies.learned_rule_optimal_value``, which this module cannot import.
ARMS.update(
    {
        "non_exceptional_known_g": (
            "the learned-rule law with the blip 0.1 + W1, a correct interaction logistic "
            "outcome learner and the known treatment mechanism, n = 2,000"
        ),
        "non_exceptional_estimated_g": (
            "the learned-rule law with the blip 0.1 + W1, a correct interaction logistic "
            "outcome learner and a fitted logistic treatment model, n = 2,000"
        ),
        "wrong_limit_known_g": (
            "the law with the even blip 3 (W1^2 - 0.5), whose interaction logistic outcome "
            "learner's limit rule treats nobody while the optimal rule treats 29.3%, with the "
            "known treatment mechanism, n = 2,500"
        ),
        "partially_exceptional_known_g": (
            "the law with the blip (W1 - 0.2)_+, zero on 60% of the population, a correct "
            "outcome learner with the hinge term and the known treatment mechanism, n = 2,000"
        ),
    }
)

#: The labels of ``learned-rule-optimal-compositions`` (X11 (f3)): one per reported parameter of
#: each setting. Mirrored from ``tests.studies.learned_rule_optimal_compositions``, which this
#: module cannot import. A label another study already names keeps its shared words here, and
#: the study's own words come from :data:`STUDY_ARMS`.
_OPTIMAL_COMPOSITION_LABELS = {
    "weighted": (
        "the optimal value of the population the weight 1 + A Y describes, 0.690108, at the "
        "learned-rule law with the blip 0.1 + W1, with the weighted population's own treatment "
        "mechanism, n = 2,000"
    ),
    "strata_all": (
        "the marginal optimal value of the fit with strata of W2, 0.577115, at the learned-rule "
        "law with the blip 0.1 + W1 and the known treatment mechanism, n = 2,000"
    ),
    "strata_s0": (
        "the optimal value within W2 = 0, 0.610609, at the learned-rule law with the blip "
        "0.1 + W1 and the known treatment mechanism, n = 2,000"
    ),
    "strata_s1": (
        "the optimal value within W2 = 1, 0.543621, at the learned-rule law with the blip "
        "0.1 + W1 and the known treatment mechanism, n = 2,000"
    ),
    "contrast_1": (
        "the optimal value minus the value of Static(1), 0.045499, at the learned-rule law with "
        "the blip 0.1 + W1 and the known treatment mechanism, n = 2,000"
    ),
    "contrast_0": (
        "the optimal value minus the value of Static(0), 0.064936, at the learned-rule law with "
        "the blip 0.1 + W1 and the known treatment mechanism, n = 2,000"
    ),
    "in_sample": (
        "the optimal value from the in-sample fit, 0.577115, at the learned-rule law with the "
        "blip 0.1 + W1, a parametric outcome learner and the known treatment mechanism, "
        "n = 2,000"
    ),
    "intermediate_z0": (
        "the optimal value with the intermediate held at 0, 0.577115, at the learned-rule "
        "intermediate law with the known treatment mechanism, n = 2,000"
    ),
    "intermediate_z1": (
        "the optimal value with the intermediate held at 1, 0.597071, at the learned-rule "
        "intermediate law with the known treatment mechanism, n = 2,000"
    ),
}
ARMS.update(
    {label: words for label, words in _OPTIMAL_COMPOSITION_LABELS.items() if label not in ARMS}
)

#: The labels of ``learned-rule-intermediate`` (X11 PR J, X11 (j)): the learned rule and the
#: known rule ``1{W1 > 0}`` at each level of the binary intermediate, and the necessity learner
#: at each level. Mirrored from ``tests.studies.learned_rule_intermediate``, which this module
#: cannot import.
ARMS.update(
    {
        **{
            f"learned_z{z}": (
                "the intermediate law with a correct interaction logistic outcome learner on "
                f"(A, W1, W2, Z), the learned rule at Z = {z}, n = 2,000"
            )
            for z in (0, 1)
        },
        **{
            f"known_z{z}": (
                "the intermediate law with a correct interaction logistic outcome learner on "
                f"(A, W1, W2, Z), the known rule 1{{W1 > 0}} at Z = {z}, n = 2,000"
            )
            for z in (0, 1)
        },
        **{
            f"drop_w1_z{z}": (
                "the intermediate law with an outcome learner that has no W1 term, the learned "
                f"rule at Z = {z}, n = 2,000"
            )
            for z in (0, 1)
        },
    }
)

#: The labels of ``learned-regimen-ltmle`` (X11 PR K, X11 (b)): the declared learners and the
#: misspecified node-1 learner of the learned two-node regimen. Mirrored from
#: ``tests.studies.learned_regimen_ltmle``, which this module cannot import.
ARMS.update(
    {
        "two_node": (
            "the censored two-node learned-regimen law with the declared learners: a logistic "
            "node-2 regression on (W1, W2, L2) and a cubic node-1 regression on (W1, W2), "
            "correct logistic treatment and censoring models, n = 2,000"
        ),
        "squared_w1": (
            "the censored two-node learned-regimen law with a misspecified node-1 regression on "
            "(W1^2, W2), correct logistic treatment and censoring models, n = 2,000"
        ),
    }
)

#: The labels of ``learned-regimen-ltmle-three-node`` (X11 (b2)(1)): the declared learners and the
#: misspecified pseudo-outcome learner of the learned three-node regimen. Mirrored from
#: ``tests.studies.learned_regimen_ltmle_three_node``, which this module cannot import.
ARMS.update(
    {
        "three_node": (
            "the censored three-node learned-regimen law with the declared learners: a logistic "
            "node-3 regression on (W1, W2, L2, L3) and cubic regressions at nodes 2 and 1, "
            "correct logistic treatment and censoring models, n = 3,200"
        ),
        "squared_w1_three_node": (
            "the censored three-node learned-regimen law with misspecified node-1 and node-2 "
            "regressions that read W1 only through W1^2, correct logistic treatment and "
            "censoring models, n = 3,200"
        ),
        # ``learned-regimen-ltmle-three-node-adaptive``: the same law with every nuisance a sieve.
        "adaptive_three_node": (
            "the censored three-node learned-regimen law with every nuisance a sieve whose basis "
            "grows with the fitting rows: an additive spline-and-binary logistic sieve for the "
            "node-3 regression and the treatment and censoring models, a tensor spline-by-binary "
            "ridge sieve at nodes 1 and 2, n = 3,200"
        ),
    }
)

#: The arms of ``conditional-projection`` (P1 part (a)): each calibration group and coefficient
#: of the projection of a conditional contrast on ``Linear(W1, W3)``, and the heterogeneity
#: test.  Mirrored from ``tests.studies.conditional_projection``, which this module cannot
#: import; ``tests/unit/test_conditional_projection_design.py`` pins the two equal.
_PROJECTION_LAWS = {
    "trial_2k": "the randomized trial law with P(A = 1) = 0.5 known, n = 2,000",
    "obs_1k": "the observational law, n = 1,000",
    "obs_4k": "the observational law, n = 4,000",
    "crr_1k": "the observational law on the log-ratio scale, n = 1,000",
    "crr_4k": "the observational law on the log-ratio scale, n = 4,000",
    "multi_4k": "the three-arm law, contrast of arm 2 with arm 0, n = 4,000",
    "weighted_sl_2k": (
        "the observational law with sampling weights 0.25 + 1.75 expit(6 W3) and the ensemble "
        "learner (spline GLM, gradient boosting and lasso), five outer folds, n = 2,000"
    ),
    "clustered_4k": (
        "the clustered law, 800 clusters of 5 rows with W1 and the treatment at cluster level "
        "and a N(0, 1) cluster effect on the outcome logit, n = 4,000"
    ),
    "obs_missing_4k": "the observational law with outcomes missing at random, n = 4,000",
    "obs_missing_crr_4k": (
        "the observational law with outcomes missing at random, on the log-ratio scale, n = 4,000"
    ),
}
_PROJECTION_TERMS = {
    "intercept": "intercept",
    "W1": "W1 slope",
    "W3": "W3 slope",
}
_PROJECTION_ASSESS = {
    "risk_difference": "the external score's MSE for the CATE minus the constant's",
    "calibration_intercept": "the intercept of the calibration line from the score to the CATE",
    "calibration_S": "the slope of the calibration line from the score to the CATE",
}
ARMS.update(
    {
        **{
            f"{group}_{term}": f"{law}: the {words} of the projection on (1, W1, W3)"
            for group, law in _PROJECTION_LAWS.items()
            for term, words in _PROJECTION_TERMS.items()
        },
        **{
            f"assess_score_2k_{name}": (
                f"the observational law with the declared score s = 0.2 + 0.3 W1, n = 2,000: {words}"
            )
            for name, words in _PROJECTION_ASSESS.items()
        },
        "heterogeneity": (
            "the df-2 heterogeneity test of the W1 and W3 slopes of Linear(W1, W3) on a "
            "randomized law with the risk-scale CATE 0.2 + s W1"
        ),
    }
)

#: ``projection-compositions`` (P1 PR 1): the projection TMLE of ``conditional-projection``
#: with a missing treatment in sample, ``strata=``, ``repeats=3`` and the full-refit bootstrap.
#: The groups and cell names are those of ``tests/studies/projection_compositions.py``, which
#: this module cannot import; ``tests/unit/test_projection_pc_design.py`` pins the
#: two equal.
_PC_SLUG = "projection-compositions"
_PC_GROUPS = {
    "insample_2k": "the observational law, in-sample fit, n = 2,000",
    "insample_crr_2k": "the observational law on the log-ratio scale, in-sample fit, n = 2,000",
    "boot_stacked_2k": (
        "the observational law, stacked cross-fitting with the full-refit bootstrap, n = 2,000"
    ),
    "mtreat_4k": (
        "the missing-treatment law, treatment recorded with P = expit(1 + 2 W3 - 0.5 A), "
        "in-sample composite fit, n = 4,000"
    ),
    "mtreat_both_4k": (
        "the missing-treatment law with outcomes also missing at random, in-sample composite "
        "fit, n = 4,000"
    ),
    "mtreat_crr_4k": (
        "the missing-treatment law on the log-ratio scale, in-sample composite fit, n = 4,000"
    ),
    "strata_4k": (
        "the two-stratum law, S ~ Bernoulli(0.4) with a stratum-specific CATE, strata=('S',), "
        "stacked cross-fitting, n = 4,000"
    ),
    "strata_crr_4k": (
        "the two-stratum law on the log-ratio scale, strata=('S',), stacked cross-fitting, "
        "n = 4,000"
    ),
    "rep3_obs_4k": "the observational law, stacked cross-fitting with repeats=3, n = 4,000",
    "rep3_crr_4k": (
        "the observational law on the log-ratio scale, stacked cross-fitting with repeats=3, "
        "n = 4,000"
    ),
}
#: The basis terms of each group's projection: ``(1, W1)`` on the missing-treatment law.
_PC_TERMS = {
    group: (("intercept", "W1") if group.startswith("mtreat") else tuple(_PROJECTION_TERMS))
    for group in _PC_GROUPS
}
_PC_STRATA = {"": "", "_S0": " in stratum S = 0", "_S1": " in stratum S = 1"}


def _pc_basis(group: str) -> str:
    return "(1, W1)" if group.startswith("mtreat") else "(1, W1, W3)"


def _pc_arms(group: str) -> dict[str, str]:
    """The ``label`` of each calibration row of ``group``: ``<group>_<term>[_S<s>]``."""
    strata = _PC_STRATA if group.startswith("strata") else {"": ""}
    return {
        f"{group}_{term}{suffix}": (
            f"{_PC_GROUPS[group]}: the {_PROJECTION_TERMS[term]} of the projection "
            f"on {_pc_basis(group)}{where}"
        )
        for term in _PC_TERMS[group]
        for suffix, where in strata.items()
    }


ARMS.update({label: words for group in _PC_GROUPS for label, words in _pc_arms(group).items()})

#: The laws and groups of the EP studies (P1 part (b)): ``ep-cate``, ``ep-crr`` and
#: ``ep-assessment``.  Mirrored from ``tests.studies.ep_cate``, ``ep_crr`` and
#: ``ep_assessment``, which this module cannot import.  A group is ``<law>_<size>`` and a growth
#: row is read on the law alone.  ``ep-cate`` and ``ep-crr`` share law labels, so the words of
#: both sit in :data:`STUDY_ARMS`; ``ARMS`` holds the labels for the cell-name match.
_EP_CATE_LAWS = {
    "d3_simple_moderate": (
        "hte3's d = 3 law with the CATE 1 + W1 and moderate overlap, logit pi = (W1 + W2 + W3) / 3"
    ),
    "d3_simple_limited": (
        "hte3's d = 3 law with the CATE 1 + W1 + W2 + W3 and limited overlap, "
        "logit pi = W1 + W2 + W3"
    ),
    "d3_complex_moderate": (
        "hte3's d = 3 law with the CATE 1 + sum W + sum sin(5 W) and moderate overlap"
    ),
    "d3_complex_limited": (
        "hte3's d = 3 law with the CATE 1 + sum W + sum sin(5 W) and limited overlap"
    ),
    "d3_complex_moderate_noise2": (
        "the complex d = 3 law at moderate overlap with EPL App B.2's noise, SD 2 truncated at +-8"
    ),
    "d3_complex_limited_noise2": (
        "the complex d = 3 law at limited overlap with EPL App B.2's noise, SD 2 truncated at +-8"
    ),
    "d20_simple": (
        "hte3's sim.CATEHighDim(positivity=FALSE), d = 20, with the CATE "
        "1 + (W1 + W5 + W9 + W10 + W15) / 5"
    ),
    "d20_complex": (
        "hte3's sim.CATEHighDim(positivity=FALSE), d = 20, with the CATE "
        "1 + {sin(4 W1) + sin(4 W5) + cos(4 W9) + 1.5 (W15^2 - W10^2)} / 5"
    ),
}
#: The sizes of each ``ep-cate`` law, in thousands.
_EP_CATE_SIZES = {
    **dict.fromkeys(
        ("d3_simple_moderate", "d3_simple_limited", "d3_complex_moderate", "d3_complex_limited"),
        (1, 2, 4),
    ),
    **dict.fromkeys(
        ("d3_complex_moderate_noise2", "d3_complex_limited_noise2", "d20_simple", "d20_complex"),
        (1, 4),
    ),
}
_EP_CRR_LAWS = {
    "d3_simple_moderate": (
        "hte3's log-CRR law with the log CRR 0.1 (-1 + sum W) and moderate overlap, "
        "logit pi = sum W / 3"
    ),
    "d3_simple_limited": (
        "hte3's log-CRR law with the log CRR 0.1 (-1 + sum W) and limited overlap, logit pi = sum W"
    ),
    "d3_complex_moderate": (
        "hte3's log-CRR law with the log CRR 0.1 (-1 + sum W + sum sin(4 W)) and moderate overlap"
    ),
    "d3_complex_limited": (
        "hte3's log-CRR law with the log CRR 0.1 (-1 + sum W + sum sin(4 W)) and limited overlap"
    ),
}
_EP_FIXED_TERMS = {"intercept": "intercept", "W1": "W1 slope", "W3": "W3 slope"}
_EP_ASSESSMENT_LAWS = {
    "strong_2k": "ep-cate's complex d = 3 law at moderate overlap, n = 2,000",
    "weak_2k": "the same law with the constant CATE 0.1, n = 2,000",
}
ARMS.update(
    {
        **_EP_CATE_LAWS,
        **{
            f"{law}_{size}k": f"{words}, n = {size},000"
            for law, words in _EP_CATE_LAWS.items()
            for size in _EP_CATE_SIZES[law]
        },
        "d3_complex_moderate_2k_cv": (
            f"{_EP_CATE_LAWS['d3_complex_moderate']}, n = 2,000, sieve size chosen by "
            "cross-validation"
        ),
        "d3_complex_moderate_1k_cv": (
            f"{_EP_CRR_LAWS['d3_complex_moderate']}, n = 1,000, sieve size chosen by "
            "cross-validation"
        ),
        **{
            f"ep_fixed_obs_4k_{term}": (
                f"conditional-projection's observational law, n = 4,000: the {words} of "
                "the EP fit with model=Linear(['W1', 'W3'])"
            )
            for term, words in _EP_FIXED_TERMS.items()
        },
        **_EP_ASSESSMENT_LAWS,
    }
)

#: ``ep-outcome-types`` (X159): the EP curve of the CATE on a binary outcome (group (A)) and the
#: EP coefficients of a declared model on a continuous outcome (group (B)).  Mirrored from
#: ``tests.studies.ep_outcome_types``, which this module cannot import.  Its law labels carry
#: the outcome type, so they do not collide with ``ep-cate``'s or ``ep-crr``'s.
_EP_OT_D3 = "W ~ U(-1, 1)^3, a binary outcome with logit mu(a, w) = -0.3 + 0.3 (sum w + sum sin 4w)"
_EP_OT_LAWS = {
    "binary_d3_simple_moderate": (
        f"{_EP_OT_D3} + a tau(w), tau = 1.2 (0.5 + 0.8 sum w), moderate overlap, "
        "logit pi = sum W / 3"
    ),
    "binary_d3_simple_limited": (
        f"{_EP_OT_D3} + a tau(w), tau = 1.2 (0.5 + 0.8 sum w), limited overlap, logit pi = sum W"
    ),
    "binary_d3_complex_moderate": (
        f"{_EP_OT_D3} + a tau(w), tau = 1.2 (0.5 + 0.8 (sum w + sum sin 4w)), moderate overlap"
    ),
    "binary_d3_complex_limited": (
        f"{_EP_OT_D3} + a tau(w), tau = 1.2 (0.5 + 0.8 (sum w + sum sin 4w)), limited overlap"
    ),
    "binary_d20_simple": (
        "ep-cate's d20_simple covariates and propensity with a binary outcome, "
        "logit mu(a, w) = -0.3 + 0.3 sum w / sqrt(20) + 4 a (tau(w) - 1), tau that law's CATE"
    ),
    "binary_d20_complex": (
        "ep-cate's d20_complex covariates and propensity with a binary outcome, "
        "logit mu(a, w) = -0.3 + 0.3 sum w / sqrt(20) + 4 a (tau(w) - 1), tau that law's CATE"
    ),
}
_EP_OT_SIZES = {law: (1, 2, 4) if "_d3_" in law else (1, 4) for law in _EP_OT_LAWS}
_EP_OT_TERMS = {
    "ep": "EP at the declared schedule k(n) = 3, 4, 5 at n = 1,000, 2,000, 4,000, ensemble learners",
    "t_learner": "the T-learner (no debiasing) on the same sieve and ensemble learners",
    "dr_learner": "the DR-learner on the same sieve and ensemble learners",
    "ep_offset": (
        "EP with the true outcome regression whose treated-arm logit is off by "
        "2 {(sum W)^2 - 1}, outside the additive sieve"
    ),
    "t_offset": "the T-learner on that offset outcome learner",
}
_EP_OT_FIXED = (
    "conditional-projection's observational law with a continuous outcome (its conditional means "
    "plus standard normal noise truncated at +-4) at n = 4,000, identity-link spline learners"
)
_EP_OT_FIXED_ARMS = {
    f"continuous_fixed_4k_{term}": f"{_EP_OT_FIXED}: the {words} of the EP fit with "
    "model=Linear(['W1', 'W3'])"
    for term, words in _EP_FIXED_TERMS.items()
}
ARMS.update(
    {
        **_EP_OT_LAWS,
        **{
            f"{law}_{size}k": f"{words}, n = {size},000"
            for law, words in _EP_OT_LAWS.items()
            for size in _EP_OT_SIZES[law]
        },
        **_EP_OT_FIXED_ARMS,
    }
)

#: The labels of ``eliminated-competing-events`` (X91 part A).  Mirrored from
#: ``tests.studies.eliminated_competing_events_properties``, which this module cannot import.
ARMS.update(
    {
        "tv_rule_t2": (
            "the time-varying eliminated-competing-events law, the risk by t = 2 under the plan "
            "treat first, then continue if L2 equals one, n = 16,000"
        ),
        "tv_never_t2": (
            "the time-varying eliminated-competing-events law, the risk by t = 2 under the plan "
            "treat at neither time, n = 16,000"
        ),
        "hb_a1_t2": (
            "the held-baseline eliminated-competing-events law, the risk by t = 2 under arm 1, "
            "n = 16,000"
        ),
        "hb_a2_t1": (
            "the held-baseline eliminated-competing-events law, the risk by t = 1 under arm 2, "
            "n = 16,000"
        ),
        "ltmle_always_t2": (
            "the time-varying eliminated-competing-events law, the risk difference by t = 2 "
            "between treating at both times and at neither, one-fold iterated LTMLE, n = 16,000"
        ),
        "hazard_a1_t3": (
            "the held-baseline eliminated-competing-events law, the risk difference by t = 3 "
            "between arms 1 and 0, hazard LTMLE, n = 16,000"
        ),
    }
)

#: The arms of ``targeting-curves`` (X92 part 5): each group's law and each quantity of its
#: targeting curve, ``<group>_<quantity>``, and each group's band, ``<group>_band``.  They sit
#: here because the cell-name pattern below is built from :data:`ARMS` at import.  Mirrored from
#: ``tests.studies.targeting_curves``, which this module cannot import;
#: ``tests/unit/test_targeting_curves_design.py`` pins the two equal.
_TARGETING_GROUPS = {
    "H": (
        "law H (a continuous outcome with effect 1 + W1 and the external score S = W1 + 0.5 W3), "
        "n = 2,000"
    ),
    "B": (
        "law B (a binary outcome with a logistic effect in W1 and the external score "
        "S = W1 + 0.5 W3), n = 2,000"
    ),
    "K": (
        "law K (a continuous outcome with effect 1 + W1 + W1 W3, a main-terms outcome regression "
        "that is wrong for it, and the treatment mechanism known), n = 2,000"
    ),
    "U": (
        "law U (a binary outcome whose effect does not vary with the external score S = W3, so "
        "every TOC is 0), n = 2,000"
    ),
    "N": "law N (a continuous outcome with a constant effect, so every TOC is 0), n = 2,000",
    "D": (
        "law D (a binary outcome and the atomic score round(2 W1) / 2, five tied blocks), n = 2,000"
    ),
    "S": (
        "law H with the score refit on 2,000 training rows as a B-spline effect curve in "
        "(W1, W2, W3) and evaluated on 2,000 other rows (route 2)"
    ),
    "P": "law P (a continuous outcome with effect 1 + 0.46 W1 and noise SD 1), n = 1,000",
}
_TARGETING_QUANTITIES = {
    "toc_0.1": "the TOC at q = 0.1",
    "toc_0.2": "the TOC at q = 0.2",
    "toc_0.5": "the TOC at q = 0.5",
    "toc_0.9": "the TOC at q = 0.9",
    "autoc": "the AUTOC",
    "qini": "the Qini coefficient",
    "group_effect_0.2": "the mean effect of the top fifth of the score",
    "group_effect_1": "the mean effect of the bottom fifth of the score",
    **{
        f"S_minus_S_B_{name}": f"{words} of S minus that of S_B = W1 + 1.5 W3, on the same draws"
        for name, words in (
            ("toc_0.1", "the TOC at q = 0.1"),
            ("toc_0.5", "the TOC at q = 0.5"),
            ("autoc", "the AUTOC"),
            ("qini", "the Qini coefficient"),
        )
    },
}
#: Each group's calibration rows, its SE controls and its band, as ``group_cells`` names them.
_TARGETING_CORE = ("toc_0.1", "toc_0.5", "toc_0.9", "autoc", "qini")
_TARGETING_ROWS = {
    "H": (
        *_TARGETING_CORE,
        "group_effect_0.2",
        "group_effect_1",
        "S_minus_S_B_toc_0.1",
        "S_minus_S_B_toc_0.5",
        "S_minus_S_B_autoc",
        "S_minus_S_B_qini",
    ),
    "B": _TARGETING_CORE,
    "K": ("toc_0.5", "autoc", "qini"),
    "U": ("toc_0.1", "toc_0.5", "autoc", "qini"),
    "N": ("autoc", "qini"),
    "D": ("toc_0.2", "toc_0.5", "autoc", "qini"),
    "S": _TARGETING_CORE,
}
_TARGETING_SE_CONTROLS = {
    ("H", "fixed_cut"): ("toc_0.5", "toc_0.9"),
    ("H", "fixed_ranks"): ("autoc",),
    ("H", "unpaired"): ("S_minus_S_B_toc_0.1", "S_minus_S_B_autoc"),
    ("K", "untargeted"): ("autoc",),
}
_TARGETING_BIAS_CONTROLS = {
    ("D", "whole_block"): ("toc_0.2",),
    ("S", "in_sample"): ("toc_0.1", "autoc"),
}
ARMS.update(
    {
        **{
            f"{group}_{name}": f"{_TARGETING_GROUPS[group]}: {_TARGETING_QUANTITIES[name]}"
            for group, names in _TARGETING_ROWS.items()
            for name in names
        },
        **{
            f"{group}_{control}_{name}": (
                f"{_TARGETING_GROUPS[group]}: {_TARGETING_QUANTITIES[name]}"
            )
            for (group, control), names in _TARGETING_SE_CONTROLS.items()
            for name in names
        },
        **{
            f"{group}_band": (
                f"{_TARGETING_GROUPS[group]}: the sup-t band of the TOC over the nine grid points "
                "0.1 to 0.9"
            )
            for group in ("H", "U", "N", "P")
        },
    }
)

#: The arms of ``score-assessment`` (X97): each fit group's law, scores and size, and each
#: parameter the group reports, ``<group>_<label>``, and the paired Wald test, ``paired_wald``.
#: They sit here because the cell-name pattern below is built from :data:`ARMS` at import.
#: Mirrored from ``tests.studies.score_assessment``, which this module cannot import;
#: ``tests/unit/test_score_assessment_design.py`` pins the two equal.
_SCORE_GROUPS = {
    "paired_2k": (
        "the observational binary law, difference scale, S = 0.2 + 0.3 W1 against "
        "SB = S + 0.15 sin(pi W3), n = 2,000",
        True,
    ),
    "paired_trial_2k": (
        "the randomized binary law with P(A = 1) = 0.5 declared known, difference scale, the "
        "scores of paired_2k, n = 2,000",
        True,
    ),
    "paired_cont_2k": (
        "law H (continuous outcome, effect 1 + W1), S = 1 + 0.8 W1 against SB = S + 0.3 W3, "
        "n = 2,000",
        True,
    ),
    "equal_cont_2k": (
        "law H, S = 1 + 1.5 W1 against SB = 1 + W1 + 0.5 W3, whose risks are equal, n = 2,000",
        True,
    ),
    "single_crr_4k": (
        "the observational binary law, log-ratio scale, S = 0.15 + 0.25 W1 alone, n = 4,000",
        False,
    ),
    "paired_crr_4k": (
        "the observational binary law, log-ratio scale, S = 0.15 + 0.25 W1 against "
        "SB = S + 0.2 sin(pi W3), n = 4,000",
        True,
    ),
    "paired_dr_4k": (
        "the wide-overlap binary law with a declared wrong outcome regression, difference "
        "scale, S = 0.2 + 0.3 W1 against SB = 0.1 + 0.1 W1 + 0.4 W1^2, n = 4,000",
        True,
    ),
    "paired_crr_dr_4k": (
        "the wide-overlap binary law with a declared wrong outcome regression, log-ratio "
        "scale, S = 0.15 + 0.25 W1 against SB = 0.05 + 0.1 W1 + 0.4 W1^2, n = 4,000",
        True,
    ),
}
_SCORE_LABELS = {
    "S_risk_difference": "S's risk minus the risk of the best constant",
    "S_calibration_intercept": "the intercept of S's calibration line",
    "S_calibration_slope": "the slope of S's calibration line",
    "SB_risk_difference": "SB's risk minus the risk of the best constant",
    "SB_calibration_intercept": "the intercept of SB's calibration line",
    "SB_calibration_slope": "the slope of SB's calibration line",
    "paired": "S's risk minus SB's risk",
}
ARMS.update(
    {
        **{
            f"{group}_{label}": f"{law}: {words}"
            for group, (law, paired) in _SCORE_GROUPS.items()
            for label, words in _SCORE_LABELS.items()
            if paired or not label.startswith(("SB_", "paired"))
        },
        "paired_wald": "law H: the two-sided 95% Wald test that S's risk minus SB's is 0, n = 2,000",
    }
)

#: The labels of ``dose-response`` (X93 S1).  Mirrored from
#: ``tests.studies.dose_response_properties``, which this module cannot import.
ARMS.update(
    {
        "binary_curve": (
            "the binary dose-response law, the smoothed curve at doses 0.25, 1.5, 2.5, 3.5 and "
            "4.75 and bandwidths 0.5, 1.0 and 1.5 (15 pairs), n = 4,000"
        ),
        "interior_h1_a2_5": (
            "the binary dose-response law, the smoothed curve at dose 2.5 and bandwidth 1.0, an "
            "interior pair, n = 4,000"
        ),
        "h1_a3_5": (
            "the binary dose-response law, the smoothed curve at dose 3.5 and bandwidth 1.0, "
            "n = 4,000"
        ),
    }
)

#: The labels of ``separable-effects`` (X91 part D).  Mirrored from
#: ``tests.studies.separable_effects_properties``, which this module cannot import.
ARMS.update(
    {
        "sep10_relapse_t3": (
            "the separable-effects law, the risk of relapse by t = 3 with the part of the "
            "treatment acting on relapse at 1 and the part acting on death at 0, n = 16,000"
        ),
        "in_sample_sde_relapse_t3": (
            "the separable-effects law, the separable direct effect on relapse by t = 3 (relapse "
            "component 1 and death component 0 against no treatment), one fold, n = 16,000"
        ),
        "cross_fitted_sep01_death_t3": (
            "the separable-effects law, the risk of death by t = 3 with the relapse component at "
            "0 and the death component at 1, two outer folds, n = 16,000"
        ),
    }
)

#: The labels of ``survival-dr-tmle`` (X91 part F).  Mirrored from
#: ``tests.studies.survival_dr_tmle_properties``, which this module cannot import.
ARMS.update(
    {
        "a1_t5": (
            "law L-S (two normal covariates, five time points, censoring), the risk of the event "
            "by t = 5 under treatment, ten outer folds, n = 16,000"
        ),
        "both_rd": (
            "law L-S, the difference in the risk of the event by t = 5 between treatment and no "
            "treatment, ten outer folds, n = 16,000"
        ),
    }
)

#: The labels of ``hazard-msm``: one coefficient of the working model over the hazard curve, per
#: fit.  Mirrored from ``tests.studies.hazard_msm_properties``, which this module cannot import.
_HAZARD_MSM_TERMS = {
    "intercept": "the intercept",
    "a": "the treatment coefficient",
    "t": "the visit coefficient",
    "a_W1": "the treatment-by-W1 coefficient",
}
_HAZARD_MSM_CAUSES = {"relapse": "relapse", "death": "death"}
ARMS.update(
    {
        **{
            f"survival_logit_{term}": (
                f"the survival law with an a x W1 hazard term, {words} of the logit working model "
                "over the risk curve"
            )
            for term, words in _HAZARD_MSM_TERMS.items()
        },
        "survival_identity_a_W1": (
            "the survival law with an a x W1 hazard term, the treatment-by-W1 coefficient of the "
            "identity-link working model over the risk curve"
        ),
        **{
            f"competing_logit_{term}_{cause}": (
                f"the competing law with an a x W1 hazard term, {words} of the logit working "
                f"model over the cumulative incidence of {cause_words}"
            )
            for term, words in _HAZARD_MSM_TERMS.items()
            for cause, cause_words in _HAZARD_MSM_CAUSES.items()
        },
        "survival_logit_coefficients": (
            "the survival law with an a x W1 hazard term, the four coefficients of the logit "
            "working model read as one joint set"
        ),
        **{
            f"overlap_logit_{term}": (
                f"the survival hazard under limited treatment overlap, {words} of the logit "
                "working model over the risk curve"
            )
            for term, words in _HAZARD_MSM_TERMS.items()
        },
        "overlap_logit": (
            "the survival hazard under limited treatment overlap, the iterated-mean fit of the "
            "risk curve without a working model, n = 2,000"
        ),
    }
)


#: The robustness label of ``continuous-time-survival`` (X91 part G).  Mirrored from
#: ``tests.studies.continuous_survival_properties``, which this module cannot import; its
#: calibration label ``both_rd`` takes this study's words from :data:`STUDY_ARMS`.
ARMS.update(
    {
        "treated_c1": (
            "the continuous-time competing-risks law with covariate-dependent censoring, the "
            "treated arm's risk of cause 1 by t = 1.12, ten outer folds, n = 1,000"
        ),
    }
)

#: The property labels of ``continuous-survival-causes`` (X6 part (b)), mirrored from
#: ``tests.studies.continuous_survival_causes_properties``; :data:`STUDY_ARMS` gives the study's
#: own words.
ARMS.update(
    {
        "l1_rd": "the one-cause law's risk difference at its median event time",
        "l3_rd": "the three-cause law's cause-3 risk difference at its median event time",
        "l1_c1": "the one-cause law's treated risk at its median event time",
        "l3_c1": "the three-cause law's treated risk of cause 1 at its median event time",
        "l3_c3": "the three-cause law's treated risk of cause 3 at its median event time",
    }
)


#: The calibration labels of the X76 option studies (``option-treatment-adjustment``,
#: ``option-outcome-by-arm``, ``option-markov-order``).  Mirrored from their properties modules,
#: which this module cannot import; :data:`STUDY_ARMS` gives each study's own words.
ARMS.update(
    {
        "in_sample": "the in-sample fit",
        "stacked": "the stacked cross-fitted fit",
        "in_sample_binary": "the in-sample fit on a binary outcome",
        "in_sample_continuous": "the in-sample fit on a continuous outcome",
        "stacked_binary": "the stacked cross-fitted fit on a binary outcome",
        "stacked_bounded": "the stacked cross-fitted fit on a bounded outcome",
        "order1_ey": "the order-1 window, the mean under always",
        "order1_ate": "the order-1 window, always against never",
        "order2_ate": "the order-2 window, always against never",
    }
)
#: The calibration label of ``isotonic-binding`` (X76 part (g)), mirrored from its properties
#: module; :data:`STUDY_ARMS` gives the study's own words.
ARMS["projected_t1"] = "the never regimen's horizon-1 interval at the projected level"
ARMS["rmst_rd"] = (
    "the difference in the restricted mean survival time between treatment and no treatment"
)

#: The fit labels of the stopping-rule studies (``option-stopping-point``,
#: ``option-stopping-ltmle``): law, rule and walk.  :data:`STUDY_ARMS` gives each study's words.
ARMS.update(
    {
        f"{law}_{rule}_{walk}": f"law {law}, stopping rule {rule}, {walk} walk"
        for law in ("binary", "continuous", "l3", "l4")
        for rule in ("sv", "ss", "rel")
        for walk in ("newton", "one_step")
    }
)
ARMS.update(
    {
        "binary_ss_newton_step_bound": "the binary law, sample_size, Newton walk, step bound",
        "ln_ey1": "law LN, the mean under treatment",
        "ln_ey1_k1": "law LN, the mean under treatment, threshold times 1",
        "ln_ey1_rel": "law LN, the mean under treatment, the relative rule",
        **{
            f"l2_{rule}_one_step_{target}": f"law L2, stopping rule {rule}, one-step, {target}"
            for rule in ("sv", "ss")
            for target in ("ate", "ey1")
        },
        "l4_mc_risk": "law L4, mechanism-correct learners, the arm-1 risk",
        "l4_mc_k1_risk": "law L4, mechanism-correct learners, the arm-1 risk, threshold times 1",
        "l4_mc_contrast": "law L4, mechanism-correct learners, the risk difference",
        "l4_sv_one_step_risk": "law L4, scaled_var, one-step, the arm-1 risk",
        "l4_ss_one_step_risk": "law L4, sample_size, one-step, the arm-1 risk",
    }
)

#: The cell labels of ``known-score-att`` (X35), mirrored from its properties module, which this
#: module cannot import; :data:`STUDY_ARMS` gives the study's own words.
ARMS.update(
    {
        "att_known_score_in_sample": "the known-score ATT, in sample",
        "atc_known_score_in_sample": "the known-score ATC, in sample",
        "att_known_score_stacked": "the known-score ATT, stacked over five folds",
        "atc_known_score_stacked": "the known-score ATC, stacked over five folds",
        "att_arm_mean_in_sample": "the arm-mean ATT, in sample",
        "atc_arm_mean_in_sample": "the arm-mean ATC, in sample",
        "att_zero_gain": "the ATT on the zero-gain law",
        "atc_zero_gain": "the ATC on the zero-gain law",
        "s_att": "the ATT on law S",
        "s_atc": "the ATC on law S",
        "b2_att": "the ATT on two-arm law B",
        "b2_atc": "the ATC on two-arm law B",
        "b3_att_1": "the ATT of arm 1 against arm 0 on three-arm law B",
        "b3_att_2": "the ATT of arm 2 against arm 0 on three-arm law B",
        "b3_atc_1": "the ATC of arm 1 against arm 0 on three-arm law B",
        "b3_atc_2": "the ATC of arm 2 against arm 0 on three-arm law B",
    }
)

#: The labels of ``hazard-mtp``: the contrast or the policy's risk at the last visit of one fit
#: label, a fit label's band over every estimate, and a fit label's own draws.  Mirrored from
#: ``tests.studies.hazard_mtp_properties``, which this module cannot import.
_HAZARD_MTP_FITS = {
    "levels": "the six-level dose law under one level up",
    "gaussian_density": (
        "the Gaussian dose law truncated to [0, 5.5] under a shift of one capped at 5.5, binned "
        "density ratio"
    ),
    "gaussian_classifier": "the Gaussian dose law under a shift of one, classifier ratio",
    "gaussian_crossfit": (
        "the Gaussian dose law under a shift of one, classifier ratio, five outer folds"
    ),
    "vector": (
        "the one-visit arm-and-dose law under a joint shift of the dose by one, classifier ratio"
    ),
    "untruncated_density": "the untruncated Gaussian dose law under a shift of one, binned density ratio",
}
ARMS.update(
    {
        **{
            f"{fit}_contrast": (
                f"{words}, the risk difference against the natural course at the last visit"
            )
            for fit, words in _HAZARD_MTP_FITS.items()
        },
        **{
            f"{fit}_risk": f"{words}, the policy's risk by the last visit"
            for fit, words in _HAZARD_MTP_FITS.items()
        },
        **{
            f"{fit}_curve": (
                f"{words}, every risk and risk difference of both curves read as one joint set"
            )
            for fit in ("levels", "gaussian_density")
            for words in (_HAZARD_MTP_FITS[fit],)
        },
        **{
            fit: f"{_HAZARD_MTP_FITS[fit]}, the iterated-mean fit of the same plans, n = 2,000"
            for fit in ("levels", "gaussian_density")
        },
    }
)

#: The labels of ``known-mechanism-sample-weights`` (Fix-16): one draw stream per law and size.
#: Mirrored from ``tests.studies.canonical_known_sample_weights``, which this module cannot
#: import.
_KSW_LABELS = {
    **{f"sw_n{n}": f"law SW at n = {n:,}, the ATE" for n in (1_000, 4_000, 16_000)},
    "lw_n4000": "law LW at n = 4,000, the always-versus-never contrast",
}
ARMS.update({label: f"{words}, mechanism_law='sample'" for label, words in _KSW_LABELS.items()})
#: The labels of ``hazard-time-varying``: the contrast or the risk at the last visit of one fit
#: label, a fit label's band over every estimate, and a fit label's own draws.  Mirrored from
#: ``tests.studies.hazard_time_varying_properties``, which this module cannot import.
_HAZARD_TIME_VARYING_FITS = {
    "one_cause": "the one-cause law under always against never treating, n = 2,000",
    "competing": "the two-cause law under always against never treating, n = 2,000",
    "three_arm": (
        "the three-level treatment law under one level up, capped at the top level, against the "
        "natural course, n = 2,000"
    ),
    "crossfit": (
        "the one-cause law under always against never treating, five outer folds, n = 2,000"
    ),
}
_HAZARD_TIME_VARYING_CONTRASTS = {
    "one_cause": "the risk difference at the last visit",
    "competing": "the relapse incidence difference at the last visit",
    "three_arm": "the risk difference against the natural course at the last visit",
    "crossfit": "the risk difference at the last visit",
}
_HAZARD_TIME_VARYING_RISKS = {
    "one_cause": "the risk under always treating by the last visit",
    "competing": "the relapse incidence under always treating by the last visit",
    "three_arm": "the policy's risk by the last visit",
    "crossfit": "the risk under always treating by the last visit",
}
ARMS.update(
    {
        **{
            f"{fit}_contrast": f"{words}, {_HAZARD_TIME_VARYING_CONTRASTS[fit]}"
            for fit, words in _HAZARD_TIME_VARYING_FITS.items()
        },
        **{
            f"{fit}_risk": f"{words}, {_HAZARD_TIME_VARYING_RISKS[fit]}"
            for fit, words in _HAZARD_TIME_VARYING_FITS.items()
        },
        **{
            f"{fit}_curve": (
                f"{_HAZARD_TIME_VARYING_FITS[fit]}, every risk and difference of both plans "
                "read as one joint set"
            )
            for fit in ("one_cause", "competing")
        },
        **{
            fit: (
                f"{_HAZARD_TIME_VARYING_FITS[fit]}, beside the iterated-mean fit of the same "
                "plans on the same draw"
            )
            for fit in ("one_cause", "competing")
        },
    }
)

#: The labels of ``hazard-multinode``: one estimate of one fit label, a fit label's band over
#: every estimate, and a fit label's own draws.  Mirrored from
#: ``tests.studies.canonical_hazard_multinode``, which this module cannot import.
_HAZARD_MULTINODE_FITS = {
    "base": "the three-node law, n = 2,000",
    "four": "the four-node law, n = 2,000",
    "msm": "the logit working model over the eight static paths of the three-node law, n = 2,000",
    "onestep": "the three-node law fitted with the one-step walk, n = 2,000",
}
_HAZARD_MULTINODE_ARMS = {
    "contrast": "the risk difference of treating at every node against never by the last node",
    "rule": "the risk under the known rule by the last node",
    "policy": "the risk under the known policy by the last node",
    "stay": "the risk under a draw at node 1 then kept, by the last node",
    "dose": "the cumulative-dose coefficient",
    "dose_W1": "the cumulative-dose by W1 coefficient",
}
ARMS.update(
    {
        **{
            f"{fit}_{arm}": f"{_HAZARD_MULTINODE_FITS[fit]}, {_HAZARD_MULTINODE_ARMS[arm]}"
            for fit, fit_arms in (
                ("base", ("contrast", "rule", "policy", "stay")),
                ("four", ("contrast", "policy")),
                ("msm", ("dose", "dose_W1")),
                ("onestep", ("contrast", "policy")),
            )
            for arm in fit_arms
        },
        **{
            f"{fit}_curve": (
                f"{_HAZARD_MULTINODE_FITS[fit]}, every risk and risk difference of every regimen "
                "read as one joint set"
            )
            for fit in ("base", "four")
        },
        **{
            fit: (
                f"{_HAZARD_MULTINODE_FITS[fit]}, beside the iterated-mean fit of the same "
                "regimens on the same draw"
            )
            for fit in ("base", "four")
        },
    }
)

#: The labels of ``hazard-time-varying-multinode``: one estimate of one fit label, the band over
#: every estimate, and the ``multinode`` fit label's own draws.  Mirrored from
#: ``tests.studies.hazard_time_varying_multinode_properties``, which this module cannot import.
_HAZARD_TV_MULTINODE_FITS = {
    "multinode": (
        "the three-node law with a binary covariate before the treatment at nodes 2 and 3, "
        "n = 2,000"
    ),
    "crossfit": (
        "the three-node law with a binary covariate before the treatment at nodes 2 and 3, five "
        "outer folds, n = 2,000"
    ),
}
_HAZARD_TV_MULTINODE_ARMS = {
    "contrast": "the risk difference of treating at every node against never by node 3",
    "rule": "the risk difference of the known rule against never by node 3",
    "policy": "the risk difference of the known policy against never by node 3",
    "risk": "the risk under treatment at every node by node 3",
}
#: ``crossfit_contrast`` is also a label of ``hazard-time-varying``, so :data:`STUDY_ARMS` scopes
#: the cross-fitted labels' words to this study, beside its scenario below.
_HAZARD_TV_MULTINODE_CROSSFIT = {
    f"crossfit_{arm}": f"{_HAZARD_TV_MULTINODE_FITS['crossfit']}, {_HAZARD_TV_MULTINODE_ARMS[arm]}"
    for arm in ("contrast", "policy")
}
ARMS.update(
    {
        **{
            f"multinode_{arm}": (
                f"{_HAZARD_TV_MULTINODE_FITS['multinode']}, {_HAZARD_TV_MULTINODE_ARMS[arm]}"
            )
            for arm in ("contrast", "rule", "policy", "risk")
        },
        "crossfit_policy": _HAZARD_TV_MULTINODE_CROSSFIT["crossfit_policy"],
        "multinode_curve": (
            f"{_HAZARD_TV_MULTINODE_FITS['multinode']}, every risk and risk difference of every "
            "regimen read as one joint set"
        ),
        "multinode": (
            f"{_HAZARD_TV_MULTINODE_FITS['multinode']}, beside the iterated-mean fit of the same "
            "regimens on the same draw"
        ),
    }
)

#: Built from :data:`ARMS` rather than restated.  ``cell`` subscripts ``ARMS`` with whatever
#: this matches, so a hand-maintained second list is a ``KeyError`` waiting for the study that
#: extends one of them and not the other -- and that is the one lookup here which would not
#: raise :class:`Undescribed`.  Longest alternative first, so a longer arm is never shadowed
#: by a shorter one it starts with.
_ARM = re.compile(
    r"^(?P<arm>"
    + "|".join(re.escape(arm) for arm in sorted(ARMS, key=len, reverse=True))
    + r")__(?P<cell>.+)$"
)

#: A contraction ladder's rung, ``"<configuration>_n<size>"``.  Matched only for the family
#: that builds ladders this way, so a cell whose name happens to end in ``_n1500`` elsewhere
#: is still looked up whole.
_SIZE = re.compile(r"^(?P<cell>.+)_n(?P<size>\d+)$")
#: The families whose cells are ladder rungs named this way.
_LADDER_FAMILIES = frozenset({"double_robust_contraction", "stratified_contraction"})

TERMS: dict[str, str] = {
    "(intercept)": "intercept coefficient",
    "a": "treatment coefficient",
    "W": "baseline-covariate coefficient",
    "duration": "treatment-duration coefficient",
}
#: An MSM coefficient's cell name, ``"<term>__<configuration>"``.  Longest alternative first,
#: for the reason :data:`_ARM` is: a term that another term starts with would otherwise be
#: shadowed, and the shorter match would subscript :data:`TERMS` with the wrong key.
_TERM = re.compile(
    r"^(?P<term>"
    + "|".join(re.escape(term) for term in sorted(TERMS, key=len, reverse=True))
    + r")__(?P<cell>.+)$"
)


IMPLEMENTATIONS: dict[str, str] = {
    "cleverly-ctmle-oat-per-arm": "`cleverly` per-arm outcome-adaptive C-TMLE",
    "cleverly-ctmle-oat-per-arm-parametric": (
        "`cleverly` per-arm outcome-adaptive C-TMLE with a parametric outcome and mechanism"
    ),
    "cleverly-ctmle-oat-per-arm-parametric-crossfit": (
        "`cleverly` cross-fitted per-arm outcome-adaptive C-TMLE with a parametric outcome and "
        "mechanism"
    ),
    "cleverly-ctmle-oat-per-arm-parametric-extensions": (
        "`cleverly` per-arm outcome-adaptive C-TMLE with a parametric outcome and mechanism, "
        "at three arms, with known weights and for the population targets"
    ),
    "drtmle-r-oat-per-arm": "R `drtmle` with `adapt_g`, by a binary recode per arm",
    "drtmle-r-oat-per-arm-strata-missing": (
        "R `drtmle` with `adapt_g`, by a binary recode per arm, with `DeltaY`, `DeltaA` and"
        " one fit per stratum"
    ),
    "cleverly-known-mechanism": "`cleverly` TMLE on a declared known mechanism",
    "tmle-r-known-g": "R `tmle` with the known mechanism as `g1W`",
    "cleverly-known-mechanism-drtmle": "`cleverly` DR-TMLE on a declared known mechanism",
    "cleverly-drtmle-one-wrong": (
        "`cleverly` DR-TMLE with guards Q and g and the univariate reduction"
    ),
    "cleverly-drtmle-foldwise": (
        "`cleverly` cross-fitted DR-TMLE with fold-wise reduced regressions"
    ),
    "drtmle-r-known-g": "R `drtmle` with the known mechanism as `gn`",
    "cleverly-known-node-mechanisms": "`cleverly` LTMLE on declared known node mechanisms",
    "ltmle-known-gform": "R `ltmle` with the known factors as a numeric `gform`",
    "cleverly": "`cleverly`",
    "cleverly-cross-fitted-point-survival": "`cleverly` cross-fitted point-treatment survival",
    "cleverly-cross-fitted-hazard-survival": (
        "`cleverly` cross-fitted point-treatment survival with hazard targeting"
    ),
    "cleverly-held-policy-ltmle": "`cleverly` LTMLE with a policy at a held baseline treatment",
    # The method differs by study and model (mean or hazard), so each page names it.
    "survtmle": "R `survtmle`",
    "cleverly-categorical-ltmle": "`cleverly` ordinary categorical LTMLE",
    "cleverly-cde-tmle": "`cleverly` controlled direct-effect TMLE",
    "cleverly-ltmle-derived": "`cleverly` LTMLE ratio contrast",
    "cleverly-clustered-cvtmle": "`cleverly` clustered point-treatment CV-TMLE",
    "cleverly-clustered-cross-fitted-ltmle": "`cleverly` clustered cross-fitted LTMLE",
    "cleverly-few-cluster-cross-fitted-ltmle": (
        "`cleverly` clustered cross-fitted LTMLE on a t reference at few clusters"
    ),
    "cleverly-clustered-unequal-cvtmle": (
        "`cleverly` clustered point-treatment CV-TMLE at unequal cluster sizes"
    ),
    "cleverly-clustered-in-sample-tmle": (
        "`cleverly` clustered in-sample TMLE on the normal reference"
    ),
    "cleverly-clustered-site-composition": (
        "`cleverly` clustered TMLE when some clusters respond to treatment"
    ),
    "cleverly-cross-fitted-categorical-ltmle": "`cleverly` cross-fitted categorical LTMLE",
    "cleverly-cross-fitted-ltmle-msm": "`cleverly` cross-fitted longitudinal MSM projection",
    "cleverly-mtp-ltmle": "`cleverly` LTMLE under modified treatment policies",
    "cleverly-policy-tmle": "`cleverly` point-treatment TMLE under modified treatment policies",
    "cleverly-vector-mtp": (
        "`cleverly` point TMLE and LTMLE under modified treatment policies on a vector treatment"
    ),
    "cleverly-mtp-boundaries": (
        "`cleverly` LTMLE and SDR under modified treatment policies with declared supports and "
        "atoms"
    ),
    "cleverly-mtp-pricing": (
        "`cleverly` LTMLE and SDR under price policies that bind at a declared support"
    ),
    "cleverly-mtp-tuning": "`cleverly` LTMLE and SDR under a shift with a tuned cap",
    "cleverly-mtp-pricing-censored": (
        "`cleverly` LTMLE and SDR under a continuous-treatment modified policy with censoring"
    ),
    "cleverly-stochastic-categorical-ltmle": (
        "`cleverly` ordinary LTMLE under known stochastic categorical policies"
    ),
    "cleverly-cross-fitted-ltmle": "`cleverly` cross-fitted LTMLE",
    "cleverly-cross-fitted-ltmle-survival": "`cleverly` cross-fitted survival LTMLE",
    "cleverly-cross-fitted-competing-ltmle": "`cleverly` cross-fitted competing-risk LTMLE",
    "cleverly-competing-ltmle": "`cleverly` competing-risk LTMLE",
    "cleverly-ctmle-derivative": "`cleverly` C-TMLE0 derivative covariate",
    "cleverly-ctmle-oat": "`cleverly` outcome-adaptive C-TMLE",
    "cleverly-ctmle-selector": "`cleverly` selector-based C-TMLE",
    "cleverly-ctmle-sequences": "`cleverly` C-TMLE lasso and declared-learner sequences",
    "cleverly-fold-evaluated-cvtmle": "`cleverly` fold-evaluated CV-TMLE",
    "cleverly-fold-targeted-cvtmle": "`cleverly` fold-targeted CV-TMLE",
    "cleverly-repeated-cvtmle": "`cleverly` repeated stacked CV-TMLE",
    "cleverly-omitted-variable-bound": "`cleverly` omitted-variable bound",
    "cleverly-omitted-variable-bound-plugin": (
        "`cleverly` omitted-variable bound with the plug-in nu^2"
    ),
    "cleverly-calibration-slope-rule": "`cleverly` calibration-slope rule",
    "cleverly-default-bands": "`cleverly` shipped TMLE() default fit",
    "cleverly-band-t-reference": "`cleverly` shipped TMLE() default fit with band_reference='t'",
    "cleverly-band-t-reference-held-out": (
        "`cleverly` shipped TMLE() default fit with band_reference='t'"
    ),
    "cleverly-band-t-reference-stochastic": "`cleverly` in-sample LTMLE",
    "cleverly-stratified-incremental": "`cleverly` incremental TMLE with baseline strata",
    "npcausal-stratified": "R `npcausal` `ipsi`, once per stratum subset and on every row",
    "cleverly-stratified-msm": "`cleverly` identity-link MSM TMLE with baseline strata",
    "tmle3-msm-stratified": "R `tmle3` `Param_MSM`, once per stratum subset",
    "cleverly-stratified-drtmle": "`cleverly` DR-TMLE with baseline strata",
    "drtmle-r-stratified": "R `drtmle`, once per stratum subset",
    "cleverly-stratified-tmle": "`cleverly` ordinary TMLE with baseline strata",
    "cleverly-mar-drtmle": "`cleverly` randomized missing-outcome DR-TMLE",
    "cleverly-composite-drtmle": "`cleverly` composite-indicator missing-data DR-TMLE",
    "cleverly-mar-natural-course-tmle": "`cleverly` missing-outcome natural-course TMLE",
    "cleverly-mar-attributable-tmle": "`cleverly` missing-outcome attributable-effect TMLE",
    "cleverly-stacked-mar-natural-course-cvtmle": (
        "`cleverly` stacked missing-outcome natural-course CV-TMLE"
    ),
    "cleverly-mar-tmle": "`cleverly` missing-outcome TMLE",
    "cleverly-multi-arm-ctmle-oat": "`cleverly` multi-arm outcome-adaptive C-TMLE",
    "cleverly-multi-arm-ctmle-selector": "`cleverly` multi-arm selector C-TMLE",
    "cleverly-multi-arm-drtmle": "`cleverly` multi-arm DR-TMLE",
    "cleverly-multi-arm-mar-drtmle": "`cleverly` randomized multi-arm missing-outcome DR-TMLE",
    "cleverly-multi-arm-tmle": "`cleverly` ordinary multi-arm TMLE",
    "cleverly-stacked-cvtmle": "`cleverly` stacked CV-TMLE",
    "cleverly-stacked-mar-arm-indexed-cvtmle": (
        "`cleverly` stacked arm-indexed missing-outcome CV-TMLE"
    ),
    "cleverly-weighted-tmle": "`cleverly` weighted point-treatment TMLE",
    "cleverly-weighted-ltmle": "`cleverly` ordinary weighted LTMLE",
    "cleverly-cross-fitted-weighted-ltmle": "`cleverly` cross-fitted weighted LTMLE",
    "cleverly-learned-weighted-tmle": (
        "`cleverly` weighted point-treatment TMLE with learned nuisances"
    ),
    "cleverly-learned-rule-cvtmle": "`cleverly` fold-evaluated CV-TMLE of the learned-rule value",
    "drtmle-r": "R `drtmle`",
    "drtmle-r-mar": "R `drtmle` with a joint treatment-response mechanism",
    "drtmle-r-composite": "R `drtmle` with an NA treatment and a missing outcome",
    "drtmle-r-multi-arm": "R `drtmle` multi-arm extension",
    "drtmle-r-multi-arm-mar": (
        "R `drtmle` at three arms with a joint treatment-response mechanism"
    ),
    "ltmle": "R `ltmle`",
    "ltmle-weighted": "R `ltmle` with observation weights",
    "ltmle projected regimen fits": "projected R `ltmle` regimen fits",
    "lmtp projected regimen fits": "projected R `lmtp` cross-fitted regimen fits",
    "lmtp": "R `lmtp`",
    "lmtp-weighted": "R `lmtp` with observation weights",
    "npcausal": "R `npcausal`",
    "medoutcon": "R `medoutcon` with learners matched to the truth cell",
    "cleverly-ipsi": "`cleverly` `IPSI`, one-step over time",
    "cleverly-ipsi-dropout": "`cleverly` `IPSI` with a censoring mechanism",
    "cleverly-categorical-incremental": ("`cleverly` TMLE and `IPSI` with a categorical odds tilt"),
    "r-ctmle": "R `ctmle`",
    "tlverse-ctmle3-oat": "R `ctmle3`",
    "ctmle3-multi-arm-oat": "R `ctmle3` multi-arm outcome-adaptive TMLE",
    "tmle3": "R `tmle3`",
    "tmle3-cvtmle": "R `tmle3` CV-TMLE",
    "tmle3-multi-arm": "R `tmle3` multi-arm TMLE",
    "tmle3-stratified": "R `tmle3` stratified TMLE, `tmle_stratified`",
    "tmle-r": "R `tmle`",
    "tmle-r-population-mean": "R `tmle` population-mean path",
    "tmle-r-composed-attributable": (
        "R `tmle` population-mean fits for the natural course and each arm, composed by the "
        "delta method from R's own influence curves"
    ),
    "tmle-r-stitched-arm-indexed": (
        "R `tmle` two-arm path, or its population-mean path once per arm"
    ),
    "tmle-r-cde": "R `tmle` controlled direct-effect path",
    "tmle-r-weighted": "R `tmle` with observation weights",
    "tmle-r-learned-weighted": "R `tmle` with learned weighted nuisances",
    "cleverly-sdr": "`cleverly` sequentially doubly robust (SDR) longitudinal estimator",
    "zepid-single-crossfit-tmle": "Python `zEpid` single-crossfit TMLE",
}


SCENARIOS: dict[str, str] = {
    "strata": (
        "two arms, three baseline strata, an instrument, complete data, correct outcome regression"
    ),
    "missing_outcome": (
        "two arms, outcomes missing at random given W1, W3 and the arm, correct outcome regression"
    ),
    "three_arm_missing": (
        "three arms, outcomes missing at random given W1, W3 and the arm, correct outcome regression"
    ),
    "missing_treatment": (
        "two arms, treatment unrecorded at random given W3 and the arm, outcomes missing at random"
    ),
    "point_in_sample": "three-level treatment, four baseline values, nuisances fitted in sample",
    "point_crossfit": "three-level treatment, four baseline values, five folds",
    "longitudinal_dropout_folds_5": (
        "two treatment nodes with three levels each, dropout after each node, five folds"
    ),
    "longitudinal_folds_5": ("two treatment nodes with three levels each, no dropout, five folds"),
    "ipsi_folds_2": "three-node law with a continuous outcome, two folds",
    "ipsi_folds_5": "three-node law with a continuous outcome, five folds",
    "repeated_folds_5": (
        "three-time-point law with a repeated binary outcome and monotone censoring, five folds"
    ),
    "repeated_folds_1": (
        "three-time-point law with a repeated binary outcome and monotone censoring, in sample"
    ),
    "dropout_folds_1": "three-node law with dropout after each arm, one fold",
    "dropout_folds_5": "three-node law with dropout after each arm, five folds",
    "survival_folds_1": "three-node survival law with dropout, horizons 1 to 3, one fold",
    "survival_folds_5": "three-node survival law with dropout, horizons 1 to 3, five folds",
    "binary_active": (
        "two arms, an arm-specific outcome index, an instrument, correct outcome regression"
    ),
    "three_arm_active": (
        "three arms, an arm-specific outcome index, an instrument, correct outcome regression"
    ),
    "binary_q_correct": ("randomized by W2 with a known mechanism, correct outcome regression"),
    "binary_q_wrong": ("randomized by W2 with a known mechanism, outcome regression without W2"),
    "guard_none": "known mechanism, outcome regression without W2, no DR-TMLE guard",
    "guard_q": "known mechanism, outcome regression without W2, guard Q",
    "guard_g": "known mechanism, outcome regression without W2, guard g",
    "guard_qg": "known mechanism, outcome regression without W2, guards Q and g",
    "q_wrong_g_known": (
        "law L, declared mechanism, outcome regression on A and W1 (wrong), n = 4,000"
    ),
    "three_arm_guard_none": (
        "three-arm law with a known mechanism, outcome regression without W2, no DR-TMLE guard"
    ),
    "smart_q_correct": "two-node SMART with known factors, correct outcome regressions",
    "smart_q_wrong": "two-node SMART with known factors, outcome regressions without L1",
    "binary": "binary-outcome law",
    "binary_lasso": "binary-outcome law, lasso candidate sequence",
    "binary_learners": "binary-outcome law, four declared lasso learners",
    "binary_declared_pair": "binary-outcome law, both sides at one declared pair of penalties",
    "binary_pipeline": "binary-outcome law, each side's own penalty cross-validation",
    "binary_constant_q": (
        "binary-outcome law, one declared pair of penalties, a constant outcome regression"
    ),
    "survival": "five visits, a binary baseline treatment held over every node, visit dropout",
    "competing": "four visits, two competing causes, a held binary treatment, visit dropout",
    "three_arm": "three visits, three arms held over every node, a binary L_t at each later visit",
    "policy": "five visits, a held binary treatment, a known stochastic policy at baseline",
    "mtp": "five visits, a held dose on 0 to 5, lmtp's minus-one policy at baseline",
    "clustered_end_of_study": (
        "100 clusters of 40 rows, a mean-zero cluster component on the final outcome, censored "
        "two-node panel"
    ),
    "few_equal_j20": (
        "20 clusters of 40 rows, a scaled mean-zero cluster component on the final outcome"
    ),
    "unequal_noninformative": (
        "200 clusters of size uniform on 2 to 18, the size absent from the outcome"
    ),
    "unequal_informative": (
        "200 clusters of size uniform on 2 to 18, the size in the outcome; truth the "
        "row-weighted mean"
    ),
    "unequal_informative_cluster_average": (
        "the informative samples weighted by one over the cluster size; truth the "
        "cluster-average mean"
    ),
    "few_unequal_informative_j20": (
        "20 clusters of size uniform on 2 to 18, the size in the outcome, one treatment node"
    ),
    "stratified_msm_identity": (
        "baseline-strata law with a bounded outcome Y ~ Beta(24 Q, 24 (1 - Q))"
    ),
    "stratified_both_correct": (
        "Benkeser et al. (2017) binary law with three baseline strata, correct GLM nuisances"
    ),
    "stratified_incremental": (
        "binary law with three unequal baseline strata, three incremental odds multipliers"
    ),
    "end_of_study_ratio": "two-node end-of-study law, saturated cell-mean learners",
    "linear": "linear Gaussian-outcome law with a constant effect, `make_linear_ate`",
    **{
        f"{scenario}_{token}": law
        for scenario, law in _PLUGIN_LAWS.items()
        for token in _PLUGIN_PARAMETERS[scenario]
    },
    "calibrated_weak": "known propensity, logit g0 = 0.15 W1",
    # The four learned-rule laws of RM30, by their blip b(W) on the logit scale.
    "non_exceptional": "learned-rule law with the blip 0.1 + W1, correctly specified learners",
    "misspecified_limit": (
        "learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, a misspecified outcome learner"
    ),
    "exceptional": "learned-rule law with the blip 0, no treatment effect for any unit",
    "weak_blip": "learned-rule law with the weak blip 0.15 W1",
    "calibrated_strong": "known propensity, logit g0 = W1 - 0.5 W2",
    "binary_discrete": "binary-outcome law, discrete selector",
    "binary_greedy": "binary-outcome law, greedy selector",
    "binary_ordered": "binary-outcome law, ordered selector",
    "censored_end_of_study": "two-time-point law with monotone censoring",
    "selected_censored_end_of_study": (
        "selected two-time-point law with monotone censoring and fixed observation weights"
    ),
    "categorical_end_of_study": "two-time-point law with three treatment levels at both nodes",
    "mtp_continuous": "two-node law with a truncated-normal dose at both nodes",
    "policy_point": "one truncated-normal dose on [0, 6] with an outcome quadratic in the dose",
    "point_vector_mixed": "a point treatment of one binary flag and one truncated-normal dose",
    "point_vector_categorical": "a point treatment of two binary components",
    "longitudinal_vector_mixed": "two nodes, each a binary flag and a truncated-normal dose",
    "longitudinal_vector_ordered_classifier": (
        "one node of a binary flag and two ordered doses, its ratio a fitted stacked classifier"
    ),
    "mtp_continuous_crossfit": ("the two-node continuous-dose law, cross-fitted over five folds"),
    "boundaries_ltmle": (
        "two-node law with a truncated-normal dose on a history-dependent support, LTMLE"
    ),
    "boundaries_sdr": (
        "two-node law with a truncated-normal dose on a history-dependent support, SDR"
    ),
    "atom_ltmle": "the same law with a declared atom at the second dose, LTMLE",
    "atom_sdr": "the same law with a declared atom at the second dose, SDR",
    **{
        f"pricing_{estimator}_tau{t}": (
            f"{t}-node pricing law with engagement feedback on the declared price support, "
            f"{estimator.upper()}"
        )
        for t in (2, 3, 5)
        for estimator in ("ltmle", "sdr")
    },
    **{
        f"censored_{estimator}_tau3": (
            "3-node pricing law with engagement feedback and informative dropout after each "
            f"price, {estimator.upper()}"
        )
        for estimator in ("ltmle", "sdr")
    },
    "population_quantile_ltmle": "two-node law Q with a dose-quantile cap, LTMLE",
    "population_quantile_sdr": "two-node law Q with a dose-quantile cap, SDR",
    "mtp_categorical": "two-node law with six integer treatment levels at both nodes",
    "rr_tilt": "two-node law with a binary treatment at both nodes",
    "categorical_policy_end_of_study": (
        "the three-level law with known stochastic policies at both nodes"
    ),
    "censored_survival_curve": "two-time-point absorbing-event law with monotone censoring",
    "censored_repeated_outcome": (
        "three-time-point law with a three-valued baseline covariate, a repeated binary outcome "
        "that reads the two previous nodes, and monotone censoring"
    ),
    "censored_competing_risk_curve": (
        "two-time-point, two-cause competing-risk law with monotone censoring"
    ),
    "cross_fitted_regimen_projection": (
        "two-time-point law with monotone censoring and four projected treatment plans, "
        "fitted with five outer folds"
    ),
    "censored_regimen_projection": (
        "two-time-point law with monotone censoring and four projected treatment plans"
    ),
    "continuous": "bounded continuous-outcome law with effect modification",
    "clustered_binary": (
        "binary-outcome law with ten rows per cluster and shared effect modification"
    ),
    "bounded_continuous_projection": (
        "bounded continuous-outcome law with an unsaturated working model"
    ),
    "both_correct": "paper binary law, both nuisances correct",
    "outcome_correct": "paper binary law, outcome regression correct",
    "treatment_correct": "paper binary law, treatment mechanism correct",
    "binary_biased_sample": "binary-outcome law sampled with unequal selection probabilities",
    "binary_cde_z0_mar": "binary-outcome MAR observed law, intervention sets the intermediate to zero",
    "binary_cde_z1_mar": "binary-outcome MAR observed law, intervention sets the intermediate to one",
    "binary_dynamic_rule": "binary-outcome law with a covariate-dependent deterministic rule",
    "binary_incremental_odds": "binary-outcome law with three incremental odds multipliers",
    "binary_known_stochastic": "binary-outcome law with a known stochastic treatment density",
    "binary_mar_observational": "binary-outcome observational law with MAR outcomes",
    "binary_mar_natural_course": "binary-outcome observational natural-course law with MAR outcomes",
    "binary_mar_natural_course_flexible": (
        "binary-outcome observational natural-course law with learned MAR nuisances"
    ),
    "binary_mar_randomized": "binary-outcome randomized law with MAR outcomes",
    "binary_observational_mar": ("L1: two-arm binary-outcome observational law with MAR outcomes"),
    "binary_mar_outcome_and_treatment": (
        "L1: two-arm binary-outcome observational law with a MAR outcome and a MAR treatment "
        "whose recording depends on the treatment"
    ),
    "three_arm_mar_outcome_and_treatment": (
        "L3: three-arm binary-outcome observational law with a MAR outcome and a MAR "
        "treatment whose recording depends on the treatment"
    ),
    "three_arm_mar_randomized": (
        "L3: three-arm binary-outcome law with MAR outcomes and known W-stratified assignment"
    ),
    "binary_mar_two_arm_stacked": "L1: two-arm binary-outcome law with MAR outcomes",
    "binary_mar_three_arm_stacked": "L3: three-arm binary-outcome law with MAR outcomes",
    "continuous_mar_two_arm_stacked": (
        "L2: two-arm bounded continuous-outcome law with MAR outcomes"
    ),
    "continuous_mar_three_arm_stacked": (
        "L4: three-arm bounded continuous-outcome law with MAR outcomes"
    ),
    "continuous_mar_natural_course": (
        "bounded continuous-outcome observational natural-course law with MAR outcomes"
    ),
    "binary_mar_attributable": "L1: two-arm binary-outcome law with MAR outcomes, in sample",
    "continuous_mar_attributable": (
        "L1 tables with a bounded continuous Beta outcome and MAR outcomes, in sample"
    ),
    "three_arm_mar_attributable": (
        "L3: three-arm binary-outcome law with MAR outcomes, in sample, reference arm low"
    ),
    "binary_mar_attributable_cvtmle": (
        "L1: two-arm binary-outcome law with MAR outcomes, stacked CV-TMLE with depth-five trees"
    ),
    "three_arm_mar_attributable_cvtmle": (
        "L3: three-arm binary-outcome law with MAR outcomes, stacked CV-TMLE with depth-five "
        "trees, reference arm low"
    ),
    "binary_mar_attributable_weighted": (
        "L1 with fixed analysis weights 0.6, 1.0 and 1.8 by level of W, in sample"
    ),
    "binary_mar_attributable_clustered": (
        "L1 rows in 100 clusters of 20 that share W, in sample with id="
    ),
    "continuous_modified_policy": "continuous-dose law with uncapped and capped shifts",
    "continuous_selected_weighted_nuisances": (
        "continuous-outcome law selected by a covariate-dependent density"
    ),
    "multi_arm_binary": "three-arm binary-outcome law",
    "stratified_binary": "binary-outcome law with three unequal baseline strata",
    "default_fit": "binary-outcome law, fitted with the shipped TMLE() defaults",
    "static_and_stochastic_plans": (
        "two-visit law with three treatment levels, five static and two known stochastic plans in "
        "one fit"
    ),
    "t_reference_fit": (
        "binary-outcome law, fitted with the shipped TMLE() defaults and band_reference='t'"
    ),
    "multi_arm_binary_drtmle": "three-arm binary-outcome law with shared cross-fitted nuisances",
    "multi_arm_binary_oat": "three-arm binary-outcome law, outcome-adaptive selector",
    "multi_arm_selector_discrete": "three-arm binary-outcome law, discrete selector",
    "multi_arm_selector_greedy": "three-arm binary-outcome law, greedy selector",
    "multi_arm_selector_ordered": "three-arm binary-outcome law, ordered selector",
    "sdr_end_of_study": "two-node law with monotone censoring, three plans, one fold",
    "sdr_end_of_study_crossfit": "the same law and plans, five folds",
    "sdr_survival": "censored survival law, risks at horizons 1 and 2, one fold",
    "sdr_mtp": "two-node law with a truncated-normal dose at both nodes and four plans",
    "sdr_policy": "the three-level law with the plans low, mix and taper",
}


ESTIMANDS: dict[str, str] = {
    "propensity_calibration_slope": (
        "calibration slope of the propensity report, one intercept per fold; truth 1"
    ),
    "atc": "average effect on the untreated",
    "atc_lower": "lower omitted-variable bound on the ATC, at cf_y 0.5, cf_d 0.3, rho 1",
    "atc_upper": "upper omitted-variable bound on the ATC, at cf_y 0.5, cf_d 0.3, rho 1",
    "ate": "average treatment effect",
    "ate_lower": "lower omitted-variable bound on the ATE, at cf_y 0.5, cf_d 0.3, rho 1",
    "ate_upper": "upper omitted-variable bound on the ATE, at cf_y 0.5, cf_d 0.3, rho 1",
    "att": "average effect on the treated",
    "att_lower": "lower omitted-variable bound on the ATT, at cf_y 0.5, cf_d 0.3, rho 1",
    "att_upper": "upper omitted-variable bound on the ATT, at cf_y 0.5, cf_d 0.3, rho 1",
    **{
        f"plugin_{token}_{row}": f"{row_words} {_PLUGIN_TOKENS[token]}, at cf_y 0.5, cf_d 0.5, rho 1"
        for token in _PLUGIN_TOKENS
        for row, row_words in _PLUGIN_ROWS.items()
    },
    "ey0": "counterfactual mean under no treatment",
    "tmle_ate": "average treatment effect of the composite TMLE, paired with R `drtmle`'s out$tmle",
    "tmle_ate_mid": (
        "difference in counterfactual means, mid versus high, of the composite TMLE, paired "
        "with R `drtmle`'s out$tmle"
    ),
    "ey1": "counterfactual mean under treatment",
    "ey_obs": "observed outcome mean under the natural course",
    "or": "marginal odds ratio, reported on the log scale",
    "paf": "population attributable fraction",
    "par": "population attributable risk",
    "rr": "marginal risk ratio, reported on the log scale",
}

#: The plans of the repeated-outcome study, which has three treatment times rather than two.
REPEATED_REGIMENS: dict[str, str] = {
    "never": "treat at no time",
    "always": "treat at every time",
    "treat then treat after an outcome": (
        "treat at the first time, then treat at each later time after an outcome of one"
    ),
    "odds x0.5": "multiply the treatment odds by 0.5",
    "odds x2": "multiply the treatment odds by two",
    "natural course": "leave the observed treatment mechanism unchanged",
}

#: The bracketed half of a longitudinal estimand key.
REGIMENS: dict[str, str] = {
    # ``in-sample-design-width-longitudinal`` (X237).
    "treated": "treat at every visit",
    "untreated": "treat at no visit",
    "arm0": "assign arm 0 at baseline and hold it",
    "arm1": "assign arm 1 at baseline and hold it",
    "arm2": "assign arm 2 at baseline and hold it",
    "baseline policy": "draw the baseline arm from a known policy, then hold it",
    "baseline minus one": (
        "lower the baseline dose by one wherever it stays at least one, then hold it"
    ),
    "always": "treat at both times",
    "mix": "draw each arm from a known policy at both times",
    "natural": "leave the observed dose unchanged at both times",
    "up": "add 0.5 to the dose at both times, capped at 5.5",
    "scale at 2": "multiply the second dose by 1.25, capped at 5.5",
    "up then history": (
        "add 0.5 to the first dose, then add 0.5 to the second where the first exceeds 3"
    ),
    "minus one": "lower the level by one at both times wherever it stays at least one",
    "gated": "lower the second level by one where L2 equals one",
    "rr 0.25": "keep each treated unit treated with probability 0.25 at both times",
    "random at 2": "add 0.5 to the second dose with probability 0.5",
    "vector": "set the second component to zero where both components are one",
    "mtp": "risk-ratio tilt 0.5 first, then treat where L2 equals one",
    "taper": "assign the high arm first, then draw from a known policy",
    "continue_if_l2": "treat first, then continue if L2 equals one",
    "high": "assign the high arm at both times",
    "low": "assign the low arm at both times",
    "never": "treat at neither time",
    "respond": "assign standard first, then high if L2 equals one and low otherwise",
    "standard": "assign the standard arm at both times",
    "step_down": "assign high first, then standard",
    "treat then continue if l2 positive": "treat, then continue only if L2 is positive",
    "treat then treat after an outcome": (
        "treat first, then treat at each later time only if the previous outcome was one"
    ),
    "+0.25": "shift dose by 0.25",
    "+0.5 capped": "shift dose by 0.5 subject to the declared cap",
    "natural course": "leave the observed treatment mechanism unchanged",
    "x1.25": "multiply the dose by 1.25, holding doses whose product exceeds 5.5",
    "piecewise": "lower the dose by 0.5 above 3, and leave it unchanged at or below 3",
    "halve below 3": "move a dose at or below 3 halfway toward 3",
    "odds x0.5": "multiply the treatment odds by 0.5",
    "odds x2": "multiply the treatment odds by two",
    "T_a": "multiply the odds of the second level by 2 and of the third by 0.5, against the first",
    "T_b": "multiply the odds of the second level by 0.5 and of the third by 2, against the first",
    "rule": "follow the covariate-dependent rule",
    "learned rule": "learned on each fold's training rows from its outcome regression",
    "tilt": "draw from the known stochastic tilt",
    "dose up": "add 0.5 to each dose, capped at 5.5",
    "flag scaled": (
        "set each flag to one, and multiply the dose by 1.25 where the natural flag is one"
    ),
    "ordered": (
        "multiply the first dose by 1.25, then add 0.5 to the second where the first is at most 3"
    ),
    "full": (
        "set the flag to one where the first dose is at least 3, scale the first dose where the "
        "flag is one, and move the second dose as in ordered"
    ),
    "crossed": (
        "set the flag to one where the first dose is at least 3, and multiply the first dose by "
        "1.25, capped at 5.5, where the flag is zero"
    ),
    "a2 off": "set the second component to zero where the first is one",
    "a1 on": "set the first component to one",
    "p1": "multiply the dose by 0.9 at both times",
    "p2": "add 1 to the dose at both times, holding doses within 1 of the support's upper end",
    "p3": (
        "map the dose a to u - D(u - a) at both times, D a smooth warp whose slope runs from "
        "0.4 to 1.6, u the support's upper end"
    ),
    "p4": "add 1 to a dose below 3 and subtract 1.5 from a dose at or above 3, at both times",
    "p5": "set the second dose to the larger of 3 and 0.65 times the dose",
    "natural_prices": "leave every observed price unchanged",
    "price_up": (
        "multiply each price by 1.12, holding a price within 12% of the support's upper end"
    ),
    "price_down": (
        "multiply each price by 0.85, holding a price within 15% of the support's lower end"
    ),
    "tuned_cap": "add 1 to the dose at both times where the result stays below the tuned cap",
    "tuned_cap, fold average": (
        "add 1 to the dose at both times below each fold's tuned cap, averaged over the folds"
    ),
}

#: How a point-treatment study reads a plan label whose ordinary reading counts treatment
#: times.  ``never`` is the only label that differs, and the difference is not cosmetic: a
#: point-treatment study assigns one treatment, so "treat at neither time" describes a design
#: that study does not have.  The bracket alone cannot tell the two apart, because both
#: constructions write ``[never]``; the parameter name is what separates ``ey_regime`` from
#: ``ey_regimen`` and it is passed in rather than guessed.
POINT_REGIMENS: dict[str, str] = {
    "never": "assign no treatment",
}

#: What the parameterised estimand names mean once the regimen is resolved.
PARAMETERISED: dict[str, str] = {
    "cif_regimen": "cumulative incidence under the plan",
    "ey_regimen": "mean outcome under the plan",
    "ate_regimen": "difference in mean outcome between the plans",
    "risk_regimen": "cumulative risk under the plan",
    "rr_regimen": "risk ratio, with inference on the log scale, between the plans",
    "or_regimen": "odds ratio, with inference on the log scale, between the plans",
    "ate_ipsi": "difference in means under the incremental interventions",
    "ate_regime": "difference in means under the regimes",
    "ate_policy": "difference in means under the modified treatment policies",
    "ey_ipsi": "mean under the incremental intervention",
    "ey_learned_rule": "fold average of the value of the rule",
    "ey_regime": "mean under the regime",
    "ey_policy": "mean under the modified treatment policy",
}


PROPERTIES: dict[str, str] = {
    "one_wrong_inference": (
        "with one nuisance inconsistent, the DR-TMLE interval is valid for a declared "
        "mechanism and conservative for a correct parametric mechanism, and a constructed "
        "level-set-breaking error produces a bias that grows with n"
    ),
    "one_wrong_reported": (
        "the arms of the first-order controls and the law-M contrast, reported with no verdict"
    ),
    "known_mechanism_accuracy": (
        "a fit that divides by the declared mechanism is accurate and its interval covers, "
        "whatever the outcome regression"
    ),
    "bootstrap_coverage": (
        "the percentile interval of the full-refit bootstrap covers, each replicate reading "
        "the declared values of its own rows"
    ),
    "variance_direction": (
        "the spread of the ATE when the mechanism is estimated by a correct parametric model, "
        "against its spread when it is declared"
    ),
    "cap_necessity": "the declared cap changes which continuous doses the policy shifts",
    "categorical_probability_necessity": (
        "the assigned categorical arm selects its own mechanism probability"
    ),
    "cde_robustness": (
        "controlled direct-effect TMLE stays consistent when the outcome regression is correct "
        "or when all three mechanisms are correct"
    ),
    "clustered_inference": (
        "cluster-level influence-curve aggregation calibrates inference under within-cluster dependence"
    ),
    "in_sample_agreement": (
        "how far the cross-fitted coefficient sits from the in-sample coefficient on the same "
        "draw, in cross-fitted standard errors, reported rather than gated"
    ),
    "crossfit_overfitting": (
        "cross-fitting removes the optimism a flexible learner puts into an in-sample fit"
    ),
    "cluster_aggregation_rule": (
        "the same curve aggregated by cluster sums and by cluster means, reported rather than "
        "gated, because only the cluster sum is the variance of the row-weighted mean at "
        "unequal sizes"
    ),
    "estimand_weighting": (
        "the unweighted fit targets the row-weighted mean, and weights of one over the cluster "
        "size target the cluster-average mean"
    ),
    "few_cluster_reference": (
        "measures the coverage of the t reference that clustered fits take below 40 clusters, "
        "with parametric nuisance learners, reported rather than gated"
    ),
    "corrected_mar_inference": (
        "randomized missing-outcome DR-TMLE keeps bias and coverage within the margins when "
        "one nuisance is wrong and the other is the exact law table"
    ),
    "correction_necessity": (
        "the correction cycle materially reduces the empirical correction scores"
    ),
    "ordinary_targeting": (
        "the composite TMLE, with no extra equation, is unbiased and its interval calibrated "
        "when every nuisance is correct"
    ),
    "treatment_complete_case": (
        "dropping the rows with an unrecorded treatment targets another parameter when the "
        "recording depends on the treatment"
    ),
    "double_robust_contraction": (
        "a bias the equivalence margin rejects at one size contracts as the sample grows, "
        "which is what separates a second-order remainder from an inconsistent estimator; "
        "each rung's coverage claim is read at the rung's declared replication budget, and "
        "any draws beyond that budget serve the fitted slope alone"
    ),
    "double_robustness": (
        "the estimator stays consistent when either the outcome regression or the treatment "
        "mechanism is correct"
    ),
    "stratified_contraction": (
        "the one-correct bias of the stratified fit contracts faster than n^-1/2, consistent "
        "with second order, as the sample grows: the slope of log absolute bias on log n is read for the marginal ATE and for "
        "stratum 1, each rung is judged on its SE ratio, and its coverage is published beside "
        "the coverage its bias and SE ratio imply"
    ),
    "fold_locality": (
        "each fold's learned functions are fitted without that fold's rows, directly or through "
        "another fitted model, so no row that evaluates a learned function helped to fit it"
    ),
    "fold_policy": (
        "each split the fit draws is drawn under a named policy, on one law and one set of "
        "draws, and the coverage of each policy is reported rather than gated, because a split "
        "that reads the treatment or the outcome is refused and no cell here establishes that "
        "one is valid"
    ),
    "generated_design": (
        "the outcome-adaptive interval calibrates to its own sampling spread when its regression "
        "is estimated and when the design is known"
    ),
    "density_necessity": "the declared stochastic intervention density determines the target",
    "policy_necessity": "the declared longitudinal policy densities determine the target",
    "inverse_necessity": (
        "the declared inverse of a policy piece enters the density ratio of Equation (3)"
    ),
    "preimage_necessity": (
        "every categorical preimage of a vector value enters the joint induced density"
    ),
    "branch_necessity": (
        "every inverse branch of a policy enters the density ratio of Equation (3)"
    ),
    "classifier_split": (
        "the outer folds of the stacked classifier hold out units, not stacked rows"
    ),
    "atom_necessity": (
        "the mass of every interval a policy sends to a declared atom enters the ratio at the atom"
    ),
    "jacobian_necessity": (
        "the inverse derivative of every non-unit dose map, the D1 scale, enters the joint "
        "induced density"
    ),
    "image_necessity": (
        "a categorical map in the joint induced density reads the natural doses of each preimage"
    ),
    "randomizer_projection": (
        "the integrated policy estimator is the projection of the estimator that records the "
        "randomizer, so its spread is no larger"
    ),
    "interval_calibration": (
        "the reported standard error and the exact coverage both sit inside their declared "
        "two-sided calibration bands"
    ),
    "learner_weight_necessity": (
        "both nuisance learners use the fixed weights that define the target population"
    ),
    "mechanism_requirement": (
        "the treatment mechanism must be correct because it defines the incremental parameter"
    ),
    "mar_robustness": (
        "missing-outcome TMLE stays consistent when the outcome regression is correct or "
        "when both treatment and observation mechanisms are correct"
    ),
    "missingness_necessity": (
        "declaring the observation indicator prevents complete-case selection from changing "
        "the target"
    ),
    "natural_course_identity": "the natural-course intervention reduces exactly to the sample mean",
    "multi_arm": (
        "the candidate sequence targets a contrast of a three-arm treatment without bias"
    ),
    "power": "the test detects a real effect, so a passing null result cannot come from an inert test",
    "projection_necessity": (
        "the declared projection measure determines the coefficient rather than an implicit "
        "uniform measure"
    ),
    "repeat_stability": (
        "three fold draws reduce the ATE's sensitivity to the realized fold assignment"
    ),
    "ratio_necessity": "the modified-policy density ratio is evaluated in the declared direction",
    "censoring_necessity": (
        "the censoring factor reaches the weights: without it a wrong outcome model is biased"
    ),
    "robustness_contract": (
        "the estimator stays consistent under the one nuisance the method's source paper claims"
    ),
    "root_n_and_efficiency": (
        "bias, coverage and standard-error calibration hold across sample sizes"
    ),
    "root_n_rate": "the sampling spread contracts at the root-n rate the theory predicts",
    "rule_necessity": "the covariate-dependent rule, rather than a static substitute, determines the target",
    "isotonic_projection": (
        "the isotonic projection leaves a regular curve unchanged, and the study records how "
        "often it moves a level"
    ),
    "simultaneous_coverage": (
        "the multiplier band over a law's reported estimands covers the whole truth vector at "
        "the nominal joint rate"
    ),
    "selector_necessity": "the collaborative selector is what produces the result, not the fit around it",
    "stratum_targeting_necessity": (
        "one score block per stratum, rather than one marginal fluctuation, removes the bias "
        "inside each stratum"
    ),
    "competing_risk_recursion_necessity": (
        "the cumulative-incidence recursion uses all-cause survival rather than survival from "
        "the target cause alone"
    ),
    "small_sample_calibration": (
        "the SE ratio and coverage of the in-sample fits at n = 2,000, where few units follow "
        "the rule to the last node, reported rather than gated"
    ),
    "weak_margin_diagnostic": (
        "the coverage and SE ratio of the stratified learned-rule fit and of the unstratified "
        "learned-rule fit on the same draws, on binary laws with a weak margin at the rule "
        "boundary, reported rather than gated"
    ),
    "fold_evaluated_reporting": (
        "the bias of the fold-evaluated report of the learned-rule value beside the stacked "
        "report on the same draws and folds, at 200 clusters whose size rises with the "
        "outcome, reported rather than gated"
    ),
    "target_distinction": (
        "the in-sample learned-rule fit read against the fold average of the rules that ten "
        "training folds of the same draw learn, the target of the cross-fitted fit, with the "
        "mean gap between the two targets, reported rather than gated"
    ),
    "weak_limit_necessity": (
        "the targeted and untargeted in-sample learned-rule fits of an outcome learner whose "
        "limit benefit is near zero, so that its rule flips between samples, with the flip "
        "share and the bias on settled and on flipped draws, reported rather than gated"
    ),
    "conservative_coverage": (
        "the interval of each parameter covers at least as often as the calibration band's "
        "lower end when the outcome model cannot represent the treated arm: the bias inside "
        "its margin and the exact coverage interval at or above 0.92, with no SE-ratio gate "
        "and no claim that the interval is conservative"
    ),
    "contrast_covariance": (
        "the contrast's standard error keeps the covariance of the learned and the known "
        "value: the same contrast with the SE it would have if the two had correlation one "
        "must under-cover"
    ),
    "independent_se_diagnostic": (
        "the SE ratio and coverage of each contrast with the SE it would have if the learned "
        "and the known value were independent, reported rather than gated"
    ),
    "optimal_target_control": (
        "whether the interval misses the value of the optimal rule when the outcome learner's "
        "limit rule is not the optimal rule, at n = 2,500"
    ),
    "weighted_target_control": (
        "whether the weighted interval misses the unweighted optimal value and the weighted value "
        "of the unweighted optimal rule, the targets of a fit that dropped the weights or learned "
        "its rule without them"
    ),
    "estimated_g_report": (
        "the bias, SE ratio and coverage of the value of the optimal rule with the treatment "
        "model fitted rather than known, reported rather than gated"
    ),
    "exceptional_law_report": (
        "the bias, SE ratio and coverage of the value of the optimal rule on a law whose blip is "
        "zero on 60% of the population, reported rather than gated"
    ),
    "rule_margin_diagnostic": (
        "how far the fitted rules over three arms sit from the outcome learner's limit rule: "
        "the share of rows whose rule differs from it, the share whose top two arms lie within "
        "0.01, the smallest arm share and the share of draws that leave an arm with no rows, "
        "reported rather than gated"
    ),
    "sparse_event_diagnostic": (
        "the coverage and SE ratio of the fold-evaluated and the stacked stratified fits on a "
        "binary law with few outcome events in one stratum-arm, reported rather than gated"
    ),
    "small_sample_diagnostic": (
        "the SE ratio, coverage and bias of the declared rule-learner fit at n = 1,000, below "
        "the calibration size, reported rather than gated"
    ),
    "repeated_outcome_necessity": (
        "reading the repeated outcome as an absorbing event targets the cumulative maximum "
        "rather than the mean at the horizon, both arms at n = 8,000"
    ),
    "outcome_history_necessity": (
        "leaving the earlier outcomes out of every history targets a different g-formula, "
        "because the earlier outcomes confound the later nodes"
    ),
    "booster_calibration": (
        "the SE ratio and coverage of the cross-fitted fits with a shallow regularized booster "
        "for both outcome learners, reported rather than gated"
    ),
    "full_history_necessity": (
        "an outcome regression that reads the full history, rather than the previous node "
        "alone, determines the target when the outcome depends on two nodes back"
    ),
    "survival_recursion_necessity": (
        "the absorbing-event recursion is what produces cumulative risk, not an analysis "
        "restricted to survivors"
    ),
    "static_reduction": "a static regime reduces exactly to the corresponding treatment-arm target",
    "targeting_necessity": "the targeting step is what produces the result, not the plug-in beneath it",
    "treatment_score_necessity": (
        "incremental inference includes the influence-curve derivative through the treatment mechanism"
    ),
    "type_i_error": "under a confounded sharp null the test rejects no more often than its nominal size",
    "warning_rate": (
        "a warning fires on a law where it is false no more often than the type-I ceiling, and "
        "a control rule on the same fits fires more often than that"
    ),
    "weight_necessity": (
        "fixed inverse-selection weights recover the population target from the selected law"
    ),
    "mechanism_term_necessity": (
        "the influence curve includes the term from the estimated treatment mechanism"
    ),
    "single_robustness": (
        "the estimate stays consistent when the treatment mechanism is correct and the "
        "outcome regressions are misspecified linear fits"
    ),
    "censoring_complete_case": (
        "how far a fit to the rows that never drop out sits from the target, reported rather "
        "than gated"
    ),
    "in_sample_fit": (
        "how far a fit with one fold sits from the target on the same histories, reported "
        "rather than gated"
    ),
    "mechanism_targeting": (
        "the softmax update of the treatment mechanism removes the first-order error of a "
        "tilted mechanism, and outcome targeting alone does not"
    ),
    "sequential_double_robustness": (
        "the estimate stays consistent when at each node either the outcome regression or "
        "the treatment and censoring mechanisms are correct"
    ),
    "weighted_calibration": (
        "the interval of a fit with fixed observation weights is calibrated, with no "
        "efficiency claim"
    ),
    "clustered_calibration": (
        "grouped cross-fitting with cluster-level influence curves calibrates inference under "
        "within-cluster dependence"
    ),
    "construction_diagnostic": (
        "how two other cross-fit constructions behave on the overfitting draws, reported "
        "rather than gated"
    ),
    "sdr_tmle_agreement": (
        "how far the SDR estimate sits from the LTMLE estimate on the same draw, in SDR "
        "standard errors, reported rather than gated"
    ),
}


#: ``(family, cell)`` after any arm prefix is stripped, to ``(what was tested, what must hold)``.
CELLS: dict[tuple[str, str], tuple[str, str]] = {
    ("known_mechanism_accuracy", "known_g__q_correct"): (
        "declared mechanism, correct outcome regression",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "known_g__q_wrong"): (
        "declared mechanism, outcome regression without W2",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "estimated_g_wrong__q_wrong"): (
        "intercept-only estimated mechanism, outcome regression without W2",
        "bias interval lies outside the margin",
    ),
    ("known_mechanism_accuracy", "known_g__q_wrong__cv"): (
        "declared mechanism, outcome regression without W2, stacked CV-TMLE over five folds",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "known_g__incremental"): (
        "declared mechanism, outcome regression without W2, the known stochastic regime of the tilt",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "known_g__multi_arm__q_wrong"): (
        "declared three-arm mechanism, outcome regression without W2",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "drtmle_known__none"): (
        "DR-TMLE with no guard on the declared mechanism, outcome regression without W2",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "drtmle_known__Q"): (
        "DR-TMLE with guard Q on the declared mechanism, outcome regression without W2",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "drtmle_known__g"): (
        "DR-TMLE with guard g on the declared mechanism, outcome regression without W2",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "drtmle_known__Qg"): (
        "DR-TMLE with guards Q and g on the declared mechanism, outcome regression without W2",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "ltmle_known__q_wrong"): (
        "LTMLE on a two-node SMART with every factor declared, outcome regressions without L1",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("known_mechanism_accuracy", "ltmle_known_treatment__censoring_estimated"): (
        "LTMLE on a two-node SMART with the treatment declared and the censoring "
        "estimated, outcome regressions without L1",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("bootstrap_coverage", "known_g__q_wrong__percentile"): (
        "declared mechanism, outcome regression without W2, 200-replicate percentile interval",
        "coverage interval clears the floor",
    ),
    ("interval_calibration", "known_g_q_wrong"): (
        "declared mechanism, outcome regression without W2",
        "SE-ratio and coverage intervals inside the calibration bands",
    ),
    ("variance_direction", "known_mechanism"): (
        "declared mechanism, outcome regression without W2",
        "reported, no verdict",
    ),
    ("variance_direction", "parametric_mechanism"): (
        "mechanism estimated by a logistic regression on W2, outcome regression without W2",
        "reported, no verdict",
    ),
    ("cde_robustness", "all_correct"): (
        "the outcome regression and all three mechanisms are correct",
        "bias interval inside the equivalence margin",
    ),
    ("cde_robustness", "outcome_correct"): (
        "the outcome regression is correct and all three mechanisms are wrong",
        "bias interval inside the equivalence margin",
    ),
    ("cde_robustness", "mechanisms_correct"): (
        "all three mechanisms are correct and the outcome regression is wrong",
        "bias interval inside the equivalence margin",
    ),
    ("cde_robustness", "treatment_wrong"): (
        "only the treatment mechanism is wrong beside a wrong outcome regression",
        "bias interval must fall entirely outside the margin",
    ),
    ("cde_robustness", "intermediate_wrong"): (
        "only the intermediate mechanism is wrong beside a wrong outcome regression",
        "bias interval must fall entirely outside the margin",
    ),
    ("cde_robustness", "observation_wrong"): (
        "only the observation mechanism is wrong beside a wrong outcome regression",
        "bias interval must fall entirely outside the margin",
    ),
    ("clustered_inference", "cluster_robust"): (
        "five-fold point-treatment TMLE with cluster-robust ATE inference",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    ),
    ("clustered_inference", "iid_control"): (
        "the identical rows, point estimates, and influence curves treated as independent",
        "the SE-ratio upper endpoint must not exceed the declared IID-control ceiling",
    ),
    ("clustered_inference", "cluster_robust_drtmle"): (
        "cross-fitted DR-TMLE at unequal cluster sizes with cluster-robust inference",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    ),
    ("clustered_inference", "iid_control_drtmle"): (
        "the DR-TMLE curve treated as independent rows",
        "the SE-ratio upper endpoint must not exceed the declared IID-control ceiling",
    ),
    ("clustered_inference", "cluster_robust_static"): (
        "cross-fitted clustered LTMLE, ate_regimen[always vs never], 100 clusters of 40 rows",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    ),
    ("clustered_inference", "iid_control_static"): (
        "the static LTMLE contrast's curve treated as independent rows",
        "the SE-ratio upper endpoint must not exceed the declared IID-control ceiling",
    ),
    ("clustered_inference", "cluster_robust_dynamic"): (
        "cross-fitted clustered LTMLE, the dynamic rule against never, on the primary fits",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    ),
    ("clustered_inference", "iid_control_dynamic"): (
        "the dynamic contrast's curve treated as independent rows",
        "the SE-ratio upper endpoint must not exceed the declared IID-control ceiling",
    ),
    ("clustered_inference", "cluster_robust_unequal"): (
        "cross-fitted clustered LTMLE at cluster sizes uniform on 10 to 70",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    ),
    ("clustered_inference", "iid_control_unequal"): (
        "the unequal-size contrast's curve treated as independent rows",
        "the SE-ratio upper endpoint must not exceed the declared IID-control ceiling",
    ),
    ("clustered_inference", "cluster_robust_survival"): (
        "cross-fitted clustered survival LTMLE, the risk contrast at t=2",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    ),
    ("clustered_inference", "iid_control_survival"): (
        "the survival contrast's curve treated as independent rows",
        "the SE-ratio upper endpoint must not exceed the declared IID-control ceiling",
    ),
    ("clustered_inference", "cluster_robust_fold_evaluated_cluster_covariate"): (
        "fold-evaluated CV-TMLE of the treated mean, 40 clusters in 10 folds, a covariate "
        "shared within a cluster, on t with J - V = 30 degrees of freedom",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    ),
    ("clustered_inference", "iid_control_fold_evaluated_cluster_covariate"): (
        "the same fold-evaluated curve treated as independent rows, with the normal quantile",
        "the SE-ratio upper endpoint must not exceed the declared IID-control ceiling",
    ),
    ("clustered_inference", "normal_reference_fold_evaluated_cluster_covariate"): (
        "the same fold-evaluated point and cluster-robust standard error with the normal "
        "quantile, the reference before Fix-4",
        "reported only",
    ),
    ("estimand_weighting", "individual_average"): (
        "the unweighted interval against the row-weighted mean",
        "exact coverage lower bound clears the floor",
    ),
    ("estimand_weighting", "cluster_average_truth"): (
        "the unweighted interval against the cluster-average mean",
        "exact coverage upper bound falls below 0.50",
    ),
    ("estimand_weighting", "cluster_average_weights"): (
        "the interval with weights of one over the cluster size against the cluster-average mean",
        "exact coverage lower bound clears the floor",
    ),
    ("estimand_weighting", "individual_average_truth"): (
        "the weighted interval against the row-weighted mean",
        "exact coverage upper bound falls below 0.50",
    ),
    ("cluster_aggregation_rule", "cluster_sum"): (
        "the cluster sum of the curve, as this package and R ltmle aggregate it",
        "reported only",
    ),
    ("cluster_aggregation_rule", "cluster_mean"): (
        "the cluster mean of the curve, as R tmle 2.1.1 and tmle3 aggregate it",
        "reported only",
    ),
    ("weight_necessity", "weighted"): (
        "the selected sample analyzed with its fixed inverse-selection weights",
        "population-target bias interval inside the equivalence margin",
    ),
    ("weight_necessity", "omitted_control"): (
        "the identical selected rows analyzed without their inverse-selection weights",
        "population-target bias outside its margin and selected-target bias inside its margin",
    ),
    ("weight_necessity", "omitted_weight_control"): (
        "the identical selected rows analyzed without any observation weights",
        "population-target bias outside its margin, selected-target bias inside its margin, "
        "and paired displacement above its threshold",
    ),
    ("learner_weight_necessity", "weighted_targeted"): (
        "the weighted nuisance fits followed by weighted targeting and averaging",
        "target-population bias interval inside the equivalence margin",
    ),
    ("learner_weight_necessity", "unweighted_targeted"): (
        "nuisance fits omit weights, while targeting and averaging retain them",
        "target-population bias interval inside the equivalence margin",
    ),
    ("learner_weight_necessity", "weighted_plugin"): (
        "the untargeted plug-in from both weighted nuisance fits",
        "target-population bias interval inside the equivalence margin",
    ),
    ("learner_weight_necessity", "unweighted_plugin_control"): (
        "the untargeted plug-in from nuisance fits that omit weights",
        "target bias outside its margin, selected-population bias inside its margin, and paired displacement above its threshold",
    ),
    ("learner_weight_necessity", "weighted_learners"): (
        "sampling weights enter nuisance learning, targeting, averaging, and covariance",
        "population-target bias interval inside the equivalence margin",
    ),
    ("learner_weight_necessity", "discarded_learner_weight_control"): (
        "nuisance learners discard sampling weights while later estimator stages retain them",
        "population-target bias outside its margin, learner-selected-target bias inside its "
        "margin, and paired displacement above its threshold",
    ),
    ("corrected_mar_inference", "both_correct"): (
        "the outcome regression and observation mechanism are correctly specified",
        "bias interval inside the margin, coverage clears the floor, SE ratio inside the band",
    ),
    ("corrected_mar_inference", "outcome_drift"): (
        "the outcome regression is misspecified and the observation mechanism is correct",
        "bias interval inside the margin, coverage clears the floor, SE ratio inside the band",
    ),
    ("corrected_mar_inference", "observation_drift"): (
        "the outcome regression is correct and the observation mechanism is misspecified",
        "bias interval inside the margin, coverage clears the floor, SE ratio inside the band",
    ),
    ("corrected_mar_inference", "both_wrong"): (
        "the outcome regression and observation mechanism are both misspecified",
        "bias interval must fall entirely outside the margin",
    ),
    ("corrected_mar_inference", "mechanism_drift"): (
        "the outcome regression is correct and the composite mechanism is misspecified",
        "bias interval inside the margin, coverage clears the floor, SE ratio inside the band",
    ),
    ("ordinary_targeting", "binary"): (
        "the composite TMLE on the two-arm law with a MAR outcome and treatment",
        "bias interval inside the margin, coverage lower bound at least 0.90, SE ratio inside "
        "(0.80, 1.20)",
    ),
    ("ordinary_targeting", "three_arm"): (
        "the composite TMLE on the three-arm law, mid versus high",
        "bias interval inside the margin, coverage lower bound at least 0.90, SE ratio inside "
        "(0.80, 1.20)",
    ),
    ("ordinary_targeting", "binary_regime"): (
        "the composite TMLE of a known W-dependent regime mean on the two-arm law with a MAR "
        "outcome and treatment",
        "bias interval inside the margin, coverage lower bound at least 0.90, SE ratio inside "
        "(0.80, 1.20)",
    ),
    ("ordinary_targeting", "binary_msm"): (
        "the composite TMLE of the linear arm MSM slope on the two-arm law with a MAR outcome "
        "and treatment",
        "bias interval inside the margin, coverage lower bound at least 0.90, SE ratio inside "
        "(0.80, 1.20)",
    ),
    ("treatment_complete_case", "drop_unrecorded__control"): (
        "the rows with an unrecorded treatment dropped, and the rest fitted with delta= alone",
        "bias interval must fall entirely outside the margin",
    ),
    ("correction_necessity", "closed_score"): (
        "the correction scores after the complete five-reduction cycle",
        "the upper confidence endpoint is below the declared fraction of the initial-score lower endpoint",
    ),
    ("correction_necessity", "initial_score_control"): (
        "the same correction scores before the cycle is run",
        "the lower confidence endpoint clears the declared unresolved-score floor",
    ),
    ("crossfit_overfitting", "cross_fitted_oat"): (
        "outcome-adaptive C-TMLE with cross-fitted nuisances and a flexible learner",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    # The fold policies. Each "what must hold" cell says the same thing on purpose:
    # nothing has to hold. A reported row that borrowed a gated row's language would read
    # as a claim, which is the one reading these cells must not carry.
    #
    # The map is keyed globally by (property, cell), so one entry describes the arm in
    # every study that runs it. The wording therefore names the split rather than a layer
    # count: CV-TMLE draws one split, DR-TMLE draws one, and selector-based C-TMLE draws
    # three that all read the same policy.
    ("fold_policy", "unstratified"): (
        "each split is drawn without reading the treatment or the outcome",
        "reported, not gated: the coverage interval is published and no margin is applied",
    ),
    ("fold_policy", "treatment_stratified"): (
        "each split is balanced on the treatment, which the package refuses",
        "reported, not gated: the coverage interval and its paired difference from the "
        "unstratified arm are published and no margin is applied",
    ),
    ("fold_policy", "treatment_outcome_stratified"): (
        "each split is balanced on the treatment crossed with the outcome, which the "
        "package refuses",
        "reported, not gated: the coverage interval and its paired difference from the "
        "unstratified arm are published and no margin is applied",
    ),
    ("crossfit_overfitting", "fold_evaluated_cvtmle"): (
        "fold-evaluated CV-TMLE with a flexible learner",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "fold_targeted_cvtmle"): (
        "fold-targeted CV-TMLE with a flexible learner",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "stacked_cvtmle"): (
        "stacked CV-TMLE with a flexible learner",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "stacked_mar_natural_course_cvtmle"): (
        "stacked MAR natural-course CV-TMLE with a fully grown outcome tree",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "stacked_arm_indexed_cvtmle"): (
        "stacked arm-indexed MAR CV-TMLE with a fully grown outcome tree",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "in_sample_control"): (
        "the same flexible learner fitted in sample, with no cross-fitting",
        "SE ratio must fall below the overfitting ceiling",
    ),
    ("crossfit_overfitting", "cross_fitted_msm"): (
        "five-fold longitudinal MSM projection with fully grown outcome trees",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("in_sample_agreement", "in_sample_agreement"): (
        "the absolute difference from the in-sample coefficient on the same draw, over the "
        "cross-fitted standard error; the summary publishes its mean",
        "none; the row reports the statistic",
    ),
    ("crossfit_overfitting", "cross_fitted_ltmle"): (
        "five-fold end-of-study LTMLE with a fully grown outcome tree",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "cross_fitted_categorical_ltmle"): (
        "five-fold categorical LTMLE with a fully grown outcome tree",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "cross_fitted_survival_ltmle"): (
        "five-fold horizon-two survival LTMLE with a fully grown outcome tree",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("crossfit_overfitting", "cross_fitted_competing_ltmle"): (
        "five-fold horizon-two competing-risk LTMLE with a fully grown outcome tree",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("double_robust_contraction", "outcome_correct"): (
        "only the outcome regression is correctly specified",
        "the exact coverage interval clears the declared floor, over the replications this "
        "rung declares its own verdict at",
    ),
    ("double_robust_contraction", "treatment_correct"): (
        "only the treatment mechanism is correctly specified",
        "the exact coverage interval clears the declared floor, over the replications this "
        "rung declares its own verdict at",
    ),
    ("double_robust_contraction", "both_wrong"): (
        "both nuisances are misspecified",
        "the exact coverage interval must fall below the floor, over the replications this "
        "rung declares its own verdict at",
    ),
    ("double_robust_contraction", "rate_outcome_correct"): (
        "log absolute bias regressed on log n across three sizes, outcome regression correct, "
        "over every replication each rung ran",
        "slope interval entirely below zero, so the bias contracts",
    ),
    ("double_robust_contraction", "rate_treatment_correct"): (
        "the same regression with only the treatment mechanism correct",
        "slope interval entirely below zero, so the bias contracts",
    ),
    ("double_robust_contraction", "rate_both_wrong"): (
        "the same regression with both nuisances misspecified",
        "slope interval must not establish contraction",
    ),
    ("double_robustness", "both_correct"): (
        "both the outcome regression and the treatment mechanism are correctly specified",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "outcome_correct"): (
        "only the outcome regression is correctly specified",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "treatment_correct"): (
        "only the treatment mechanism is correctly specified",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "response_correct"): (
        "only the outcome-observation mechanism is correctly specified",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "density_correct"): (
        "only the continuous-dose density ratio is correctly specified",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "mechanism_correct"): (
        "only the treatment and censoring mechanisms are correctly specified",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "both_wrong"): (
        "both nuisances are misspecified",
        "bias interval must fall entirely outside the margin, with the reported standard "
        "error still on the scale of the empirical spread",
    ),
    ("double_robustness", "outcome_wrong"): (
        "the outcome regression is misspecified and the joint density is the oracle, read from "
        "320 oracle bins per dose",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("preimage_necessity", "declared_preimage"): (
        "the joint density sums over every categorical preimage, with the outcome misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("preimage_necessity", "preimage_cut_control"): (
        "the same fit keeps only the preimages in the value's own categorical cell",
        "bias interval must fall entirely outside the margin",
    ),
    ("jacobian_necessity", "declared_jacobian"): (
        "the joint density multiplies each preimage by the inverse derivative of the D1 scale, "
        "the only non-unit Jacobian, with the outcome misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("jacobian_necessity", "jacobian_drop_control"): (
        "the same fit drops the inverse derivative of the D1 scale",
        "bias interval must fall entirely outside the margin",
    ),
    ("image_necessity", "declared_image"): (
        "the joint density evaluates the flag map at each preimage's natural first dose, with "
        "the outcome misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("image_necessity", "shifted_read_control"): (
        "the same fit evaluates the flag map at the value's own first dose",
        "bias interval must fall entirely outside the margin",
    ),
    ("double_robustness", "multi_arm_treatment_correct"): (
        "three arms with a multinomial lasso and a constant outcome regression, on the "
        "contrast of arm 1.0 against arm 0.0",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "missing_outcome_treatment_correct"): (
        "outcomes missing at random with a correct response learner, and an outcome GLM "
        "that omits a confounder",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "cross_fitted_treatment_correct"): (
        "five cross-fitting folds, a consistent lasso mechanism, and an outcome GLM that "
        "omits a confounder",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "both_wrong_lasso"): (
        "the lasso sequence with a constant outcome regression, so both nuisances are misspecified",
        "bias interval must fall entirely outside the margin",
    ),
    ("double_robustness", "both_wrong_learners"): (
        "the declared learners with a constant outcome regression, so both nuisances are "
        "misspecified",
        "bias interval must fall entirely outside the margin",
    ),
    ("double_robustness", "lasso_outcome_correct"): (
        "only the outcome regression is correct, and no lasso candidate is a correct mechanism",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "lasso_treatment_correct"): (
        "only the treatment mechanism is correct, and the lasso path contains it",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "learners_outcome_correct"): (
        "only the outcome regression is correct, and no declared learner is a correct mechanism",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "learners_treatment_correct"): (
        "only the treatment mechanism is correct, and the terminal learner specifies it",
        "bias interval inside the equivalence margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("generated_design", "oracle_design"): (
        "the outcome-adaptive design is supplied rather than estimated",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("generated_design", "estimated"): (
        "the same design is estimated from the data, as a real fit does",
        "SE ratio and coverage intervals both inside their calibration bands; the paired "
        "deficit is reported only",
    ),
    ("mechanism_requirement", "both_correct"): (
        "both the outcome regression and treatment mechanism are correctly specified",
        "bias interval inside the equivalence margin",
    ),
    ("mechanism_requirement", "outcome_wrong"): (
        "the treatment mechanism is correct and the outcome regression is misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("mechanism_requirement", "mechanism_wrong"): (
        "the wrong treatment mechanism is held fixed when the incremental target is evaluated",
        "bias interval must fall entirely outside the margin",
    ),
    ("mar_robustness", "both_correct"): (
        "the outcome regression, treatment mechanism and observation mechanism are correct",
        "bias interval inside the equivalence margin",
    ),
    ("mar_robustness", "outcome_correct"): (
        "only the outcome regression is correct",
        "bias interval inside the equivalence margin",
    ),
    ("mar_robustness", "mechanisms_correct"): (
        "the treatment and observation mechanisms are correct and the outcome regression is not",
        "bias interval inside the equivalence margin",
    ),
    ("mar_robustness", "treatment_wrong"): (
        "only the observation mechanism is correct",
        "bias interval must fall entirely outside the margin",
    ),
    ("mar_robustness", "observation_wrong"): (
        "only the treatment mechanism is correct",
        "bias interval must fall entirely outside the margin",
    ),
    ("mar_robustness", "only_outcome_wrong"): (
        "only the outcome regression is wrong",
        "bias interval inside the equivalence margin",
    ),
    ("mar_robustness", "only_treatment_wrong"): (
        "only the treatment mechanism is wrong",
        "bias interval inside the equivalence margin",
    ),
    ("mar_robustness", "only_response_wrong"): (
        "only the observation mechanism is wrong",
        "bias interval inside the equivalence margin",
    ),
    ("mar_robustness", "product_only"): (
        "the outcome regression and observation mechanism are wrong, and the product of the "
        "treatment and observation mechanisms is correct at the reference arm",
        "bias interval must fall entirely outside the margin",
    ),
    ("mar_robustness", "outcome_and_response_wrong"): (
        "the outcome regression and the observation mechanism are both wrong",
        "bias interval must fall entirely outside the margin",
    ),
    ("missingness_necessity", "declared"): (
        "the observation indicator is declared, so correct mechanisms carry a wrong outcome model",
        "bias interval inside the equivalence margin",
    ),
    ("missingness_necessity", "complete_case_control"): (
        "the identical estimator silently discards unobserved outcomes and ignores selection",
        "bias interval must fall entirely outside the margin",
    ),
    ("interval_calibration", "correctly_specified"): (
        "both nuisances are correctly specified",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "in_sample"): (
        "the internal lasso is consistent for the main-terms treatment law, and the outcome "
        "regression is a correct GLM",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "cross_fitted"): (
        "the same law and nuisances, cross-fitted over five folds",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "multi_arm"): (
        "three arms with a multinomial lasso, on the contrast of arm 1.0 against arm 0.0",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "missing_outcome"): (
        "outcomes are missing at random, with a correct response learner",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "flexible_learning"): (
        "separate depth-five trees fit the outcome and response nuisances out of fold; on this "
        "six-cell law each tree fits the saturated, correct model",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "treatment_correct"): (
        "the randomized treatment mechanism is correct while the outcome regression omits effect modification",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "learned_nuisances"): (
        "separate depth-five trees fit the outcome, treatment and observation nuisances out of "
        "fold; each law has nine or fewer covariate cells, so each tree can fit the saturated model",
        "SE ratio and coverage intervals both inside their calibration bands",
    ),
    ("interval_calibration", "shrunken_se_control"): (
        "the reported standard errors are multiplied by a declared factor below one",
        "the SE-ratio interval must fall below the calibration band",
    ),
    ("interval_calibration", "inflated_se_control"): (
        "the reported standard errors come from a curve that is too wide on this law",
        "the SE-ratio interval must fall above the calibration band",
    ),
    ("interval_calibration", "noise_control"): (
        "one efficiency-bound unit of independent noise is added to each estimate",
        "the empirical efficiency ratio must rise above the band",
    ),
    ("warning_rate", "rule"): (
        "the calibration-slope rule, which warns when the Bonferroni interval over the tested "
        "models lies above 0 and excludes 1",
        "rejection upper bound at or below the type-I ceiling",
    ),
    ("warning_rate", "fixed_band"): (
        "the band before RM15 on the same fits, which warns when the pooled one-intercept slope "
        "of the propensity or the outcome lies outside 0.7 to 1.4",
        "rejection lower bound above the type-I ceiling",
    ),
    ("power", "rule"): (
        "the calibration-slope rule, on a learner whose limit slope is not 1",
        "rejection lower bound clears the minimum power",
    ),
    ("power", "randomized_alternative"): (
        "the same test applied to the randomized law's own nonzero contrast",
        "rejection lower bound clears the minimum power",
    ),
    ("power", "ate"): (
        "the same test applied to the binary missing-treatment law's ATE of 0.21, at n = 1,000",
        "rejection lower bound clears the minimum power",
    ),
    ("power", "alternative"): (
        "the same test applied to a law with a real effect",
        "rejection lower bound clears the minimum power",
    ),
    ("isotonic_projection", "moved"): (
        "per replication, the distance the projection moved the level, against a truth of zero",
        "none. The row is a diagnostic and states no verdict",
    ),
    ("simultaneous_coverage", "simultaneous_band"): (
        "the max-t multiplier band over every estimand the law reports, from the same-row "
        "centered influence curves",
        "joint coverage interval inside the calibration coverage band",
    ),
    ("simultaneous_coverage", "pointwise_joint_control"): (
        "the pointwise 95% intervals of the same fits, read jointly",
        "joint coverage upper endpoint must fall below the nominal rate",
    ),
    # band-t-reference: the t band, its paired normal-reference control and its df arms.
    ("simultaneous_coverage", "t_band"): (
        "the default multiplier band with band_reference='t', which reads each estimate's "
        "critical value on a Student t reference with max(Kish, 5) degrees of freedom",
        "joint coverage interval inside the calibration coverage band",
    ),
    ("simultaneous_coverage", "normal_reference_control"): (
        "the default band, on the normal reference, from the same fits, draws and critical value",
        "none. The paired gain of the t band over it is reported and gates nothing",
    ),
    ("simultaneous_coverage", "moment_df_diagnostic"): (
        "the t band with the moment-matched df 2K / (1 - K/m) in place of the Kish count",
        "none. The row is a diagnostic and states no verdict",
    ),
    ("simultaneous_coverage", "model_df_diagnostic"): (
        "the t band with the Kish count of the covariate-cell means of the squared curve",
        "none. The row is a diagnostic and states no verdict",
    ),
    ("simultaneous_coverage", "common_df_copula_diagnostic"): (
        "the t band with one df, the floored smallest Kish count, for every estimate",
        "none. The row is a diagnostic and states no verdict",
    ),
    ("simultaneous_coverage", "common_df_mvt_diagnostic"): (
        "the band from the multivariate t with one shared df, the floored smallest Kish count",
        "none. The row is a diagnostic and states no verdict",
    ),
    ("simultaneous_coverage", "floor_2_diagnostic"): (
        "the t band with the df floor 2 in place of 5",
        "none. The row is a diagnostic and states no verdict",
    ),
    ("simultaneous_coverage", "floor_10_diagnostic"): (
        "the t band with the df floor 10 in place of 5",
        "none. The row is a diagnostic and states no verdict",
    ),
    ("repeat_stability", "three_repeats"): (
        "the median ATE over three fold draws across labelled base seeds",
        "the paired spread-ratio upper endpoint must fall below the declared boundary",
    ),
    ("repeat_stability", "one_repeat"): (
        "the ATE from each repeated fit's first actual fold draw, alone on the same fixed "
        "sample; the base of both spread ratios",
        "the pair's verdict: the spread of the median over this spread stays under the "
        "declared boundary",
    ),
    ("repeat_stability", "second_draw_control"): (
        "the ATE from each repeated fit's second actual fold draw, alone",
        "the spread of an independent single draw over the first draw's spread must not fall "
        "below the declared boundary (no reduction exists to read)",
    ),
    ("projection_necessity", "declared_weights"): (
        "the working model uses its declared nonuniform projection weights",
        "bias interval inside the equivalence margin",
    ),
    ("projection_necessity", "uniform_weights"): (
        "the identical working model is projected under uniform weights",
        "bias interval must fall entirely outside the margin",
    ),
    ("projection_necessity", "stratified"): (
        "the stratified logit-MSM fit with an outcome regression that omits the stratum, so "
        "the per-stratum score blocks do all the adjusting",
        "bias interval inside the equivalence margin",
    ),
    ("projection_necessity", "marginal_fluctuation"): (
        "the same outcome regression with the marginal MSM fluctuation, its targeted "
        "regression projected on the stratum's rows",
        "bias interval must fall entirely outside the margin",
    ),
    ("interval_calibration", "estimated_mechanisms"): (
        "n = 8,000, in sample, main-terms logistic mechanisms estimated, quasibinomial GLM outcome "
        "regressions, every horizon",
        "SE-ratio and coverage intervals inside the calibration bands",
    ),
    ("interval_calibration", "crossfit_glm"): (
        "n = 8,000, five folds, main-terms logistic mechanisms estimated, quasibinomial GLM outcome "
        "regressions",
        "SE-ratio and coverage intervals inside the calibration bands",
    ),
    ("interval_calibration", "crossfit_boosted"): (
        "n = 8,000, five folds, main-terms logistic mechanisms estimated, a depth-2 booster of 50 rounds "
        "with an L2 penalty for both outcome learners",
        "SE-ratio and coverage intervals inside the calibration bands",
    ),
    ("interval_calibration", "continuous_gaussian"): (
        "n = 8,000, the three-value outcome law, least-squares outcome regressions, main-terms logistic "
        "mechanisms estimated",
        "SE-ratio and coverage intervals inside the calibration bands",
    ),
    ("small_sample_calibration", "estimated_mechanisms"): (
        "the in-sample binary calibration arm at n = 2,000",
        "reported, no verdict",
    ),
    ("small_sample_calibration", "continuous_gaussian"): (
        "the in-sample continuous calibration arm at n = 2,000",
        "reported, no verdict",
    ),
    ("repeated_outcome_necessity", "repeated"): (
        "the repeated-outcome fit, mechanisms estimated, GLM outcome regressions",
        "bias interval inside the equivalence margin",
    ),
    ("repeated_outcome_necessity", "absorbing_reading"): (
        "an end-of-study fit of the maximum of the outcomes through the horizon, cell means "
        "with a GLM on an unseen cell",
        "bias interval outside the margin, and inside it around the maximum's own truth",
    ),
    ("outcome_history_necessity", "repeated"): (
        "the repeated-outcome fit, mechanisms estimated, GLM outcome regressions",
        "bias interval inside the equivalence margin",
    ),
    ("outcome_history_necessity", "history_free"): (
        "an end-of-study fit with no earlier outcome in any history, cell-mean outcome "
        "regressions: the earlier outcomes are confounders, and the fit leaves them out of "
        "the outcome regression and both mechanisms",
        "bias interval outside the margin, and inside it around the coarse g-formula",
    ),
    ("full_history_necessity", "full_history"): (
        "an outcome regression of cell means on the full history, with intercept-only "
        "mechanisms, so the regression alone carries the estimate",
        "bias interval inside the equivalence margin",
    ),
    ("full_history_necessity", "markov_history"): (
        "the same fit with the outcome regression on the previous node only, "
        "[W, Y_{t-1}, L_t], and the same intercept-only mechanisms",
        "bias interval outside the margin, and inside it around the exact limit of the "
        "previous-node fit",
    ),
    ("rule_necessity", "declared"): (
        "the declared covariate-dependent rule assigns both treatment arms",
        "bias interval inside the equivalence margin",
    ),
    ("rule_necessity", "static_control"): (
        "the same fit replaces the rule with an always-treated static plan",
        "bias interval must fall entirely outside the margin",
    ),
    ("rule_necessity", "declared_rule"): (
        "the declared categorical rule selects its second-node arm from the history",
        "bias interval inside the equivalence margin",
    ),
    ("rule_necessity", "reversed_rule"): (
        "the same fit reverses the rule's two history-specific arm assignments",
        "bias interval must fall entirely outside the margin",
    ),
    ("categorical_probability_necessity", "assigned_probability"): (
        "the clever covariate selects the assigned third arm's own probability",
        "bias interval inside the equivalence margin",
    ),
    ("categorical_probability_necessity", "binary_complement"): (
        "the same fit replaces the third arm's probability with a binary complement",
        "bias interval must fall entirely outside the margin",
    ),
    ("inverse_necessity", "declared_inverse"): (
        "the density ratio reads each piece at its declared inverse",
        "bias interval inside the equivalence margin",
    ),
    ("inverse_necessity", "inverse_dropped_control"): (
        "the same fit reads each moving piece at the dose itself",
        "bias interval must fall entirely outside the margin",
    ),
    ("crossfit_overfitting", "cross_fitted_mtp_ltmle"): (
        "five-fold policy LTMLE with interpolating extra-trees outcome learners",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("policy_necessity", "declared_policy"): (
        "the recursion integrates over the declared policy at each node",
        "bias interval inside the equivalence margin",
    ),
    ("policy_necessity", "uniform_control"): (
        "the same fit replaces each declared policy with a uniform distribution",
        "bias interval must fall entirely outside the margin",
    ),
    ("randomizer_projection", "integrated"): (
        "the integrated estimator, with the policy-weighted recursion and the ratio q / g",
        "bias interval inside the equivalence margin; the sd ratio bound below one",
    ),
    ("randomizer_projection", "recorded_randomizer"): (
        "the same sample with a recorded uniform randomizer per node and the rule that reads it",
        "bias interval inside the equivalence margin",
    ),
    ("crossfit_overfitting", "cross_fitted_policy_ltmle"): (
        "five-fold policy LTMLE with fully grown outcome trees",
        "SE ratio clears the overfitting floor and stays inside the sanity band",
    ),
    ("density_necessity", "declared"): (
        "the estimator integrates over the declared covariate-dependent treatment density",
        "bias interval inside the equivalence margin",
    ),
    ("density_necessity", "uniform_control"): (
        "the same fit replaces the declared density with a uniform distribution",
        "bias interval must fall entirely outside the margin",
    ),
    ("ratio_necessity", "declared"): (
        "the shifted-to-natural density ratio is used in the declared direction",
        "bias interval inside the equivalence margin",
    ),
    ("ratio_necessity", "reversed_control"): (
        "the density probabilities are deliberately inverted before the pooled-hazard ratio is formed",
        "bias interval must fall entirely outside the margin",
    ),
    ("ratio_necessity", "unit_ratio_control"): (
        "the same fit replaces the density ratio with one, with the outcome misspecified",
        "bias interval must fall entirely outside the margin",
    ),
    ("ratio_necessity", "learned_classifier"): (
        "the declared classifier estimates the density ratio, with the outcome misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("censoring_necessity", "learned_censoring"): (
        "a learned censoring model enters the weights, with the outcome misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("censoring_necessity", "prior_censoring_control"): (
        "the same fit replaces the censoring model with the marginal retention rate, with the "
        "outcome misspecified",
        "bias interval must fall entirely outside the margin",
    ),
    ("double_robustness", "outcome_wrong_learned_classifier"): (
        "the outcome is misspecified and the declared classifier estimates the density ratio",
        "bias interval inside the equivalence margin, with the reported standard error on the "
        "scale of the empirical spread",
    ),
    ("double_robustness", "both_wrong_control"): (
        "the outcome is misspecified and the density ratio is one",
        "bias interval must fall entirely outside the margin, with the reported standard "
        "error still on the scale of the empirical spread",
    ),
    ("classifier_split", "unit_folds"): (
        "each unit's natural and assigned rows share an outer fold, with the outcome misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("classifier_split", "row_folds_control"): (
        "the outer folds are drawn over stacked rows, so a unit's copy trains its own classifier",
        "bias interval must fall entirely outside the margin",
    ),
    ("interval_calibration", "term_dropped_control"): (
        "the reported standard error omits the tuning term of the curve",
        "the SE-ratio interval must fall below the calibration band",
    ),
    ("interval_calibration", "population_truth_control"): (
        "the fold-average rows are scored on the population target",
        "the SE-ratio interval must fall below the calibration band",
    ),
    ("jacobian_necessity", "declared"): (
        "the density ratio reads each piece's inverse slope, with an outcome model blind to "
        "the second dose",
        "bias interval inside the equivalence margin",
    ),
    ("jacobian_necessity", "jacobian_dropped_control"): (
        "the same fit replaces each inverse slope with one",
        "bias interval must fall entirely outside the margin",
    ),
    ("branch_necessity", "declared"): (
        "the density ratio sums over both inverse branches, with the outcome misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("branch_necessity", "one_branch_control"): (
        "the same fit sums over the first branch only",
        "bias interval must fall entirely outside the margin",
    ),
    ("atom_necessity", "declared"): (
        "the ratio at the atom adds the mass of the interval sent to it, with the outcome "
        "misspecified",
        "bias interval inside the equivalence margin",
    ),
    ("atom_necessity", "mass_dropped_control"): (
        "the same fit drops that mass, so the ratio at the atom is one",
        "bias interval must fall entirely outside the margin",
    ),
    ("cap_necessity", "declared_cap"): (
        "the 0.5 shift leaves doses unchanged when the declared cap would be crossed",
        "bias interval inside the equivalence margin",
    ),
    ("cap_necessity", "uncapped_control"): (
        "the same named policy removes the cap and shifts every dose",
        "bias interval must fall entirely outside the margin",
    ),
    ("static_reduction", "regime"): (
        "the never-treated target is requested through the regime axis",
        "the paired estimate must equal the treatment-arm estimate exactly",
    ),
    ("static_reduction", "arm"): (
        "the same target is requested as the ordinary untreated-arm mean",
        "the paired estimate must equal the regime estimate exactly",
    ),
    ("natural_course_identity", "shift"): (
        "the zero-shift policy is evaluated through the continuous-policy axis",
        "the paired estimate must equal the observed sample mean exactly",
    ),
    ("natural_course_identity", "ipsi"): (
        "the odds multiplier one is evaluated through the incremental axis",
        "the paired estimate must equal the observed sample mean exactly",
    ),
    ("natural_course_identity", "mean"): (
        "the observed sample mean is retained as the identity control",
        "the paired intervention estimate must equal it exactly",
    ),
    ("treatment_score_necessity", "full_eif"): (
        "the incremental mean uses the complete efficient influence curve",
        "the reported-to-empirical SE-ratio interval must stay inside the declared band",
    ),
    ("treatment_score_necessity", "regime_curve_control"): (
        "the same point estimates use an influence curve with the treatment-score term removed",
        "the SE-ratio interval must fall below the calibration band",
    ),
    ("robustness_contract", "outcome_correct"): (
        "the outcome regression is correct and the mechanism is not",
        "bias interval inside the equivalence margin",
    ),
    ("robustness_contract", "outcome_wrong"): (
        "the outcome regression is misspecified",
        "bias interval must fall entirely outside the margin",
    ),
    ("robustness_contract", "natural_course_insample"): (
        "missing outcomes, in-sample per-arm design, n = 2,250, natural-course estimands",
        "bias interval inside the equivalence margin, SE ratio inside (0.1, 10)",
    ),
    ("robustness_contract", "missing_outcome_crossfit"): (
        "missing outcomes, five-fold cross-fitted per-arm design, n = 2,000",
        "bias interval inside the equivalence margin, SE ratio inside (0.1, 10)",
    ),
    ("robustness_contract", "strata_missing"): (
        "three strata with missing outcomes, cross-fitted per-arm design per stratum, n = 3,000",
        "bias interval inside the equivalence margin, SE ratio inside (0.1, 10)",
    ),
    ("robustness_contract", "weighted_strata_missing"): (
        "the strata law under the declared known weight 0.5 + 1{W1 > 0}, n = 3,000",
        "bias interval inside the equivalence margin, SE ratio inside (0.1, 10)",
    ),
    ("robustness_contract", "strata_missing_outcome_wrong"): (
        "the strata law with the outcome regression without W1, n = 3,000",
        "bias interval must fall entirely outside the margin, SE ratio inside (0.1, 10)",
    ),
    ("root_n_and_efficiency", "n_6000"): (
        "bias, coverage and SE calibration at n = 6,000",
        "",  # the smallest rung's rule depends on its role; :func:`cell` sets it
    ),
    ("root_n_and_efficiency", "n_24000"): (
        "bias, coverage and SE calibration at n = 24,000",
        "",  # the smallest rung's rule depends on its role; :func:`cell` sets it
    ),
    ("root_n_and_efficiency", "n_64000"): (
        "bias, coverage and SE calibration at n = 64,000",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_96000"): (
        "bias, coverage and SE calibration at n = 96,000",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_500"): (
        "bias, coverage and SE calibration at n = 500",
        "",  # the smallest rung's rule depends on its role; :func:`cell` sets it or raises
    ),
    ("root_n_and_efficiency", "n_1000"): (
        "bias, coverage and SE calibration at n = 1,000",
        "",  # the smallest rung's rule depends on its role; :func:`cell` sets it
    ),
    ("root_n_and_efficiency", "n_1500"): (
        "bias, coverage and SE calibration at n = 1,500",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_2000"): (
        "bias, coverage and SE calibration at n = 2,000",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_4000"): (
        "bias, coverage and SE calibration at n = 4,000",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_8000"): (
        "bias, coverage and SE calibration at n = 8,000",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_16000"): (
        "bias, coverage and SE calibration at n = 16,000",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_32000"): (
        "bias, coverage and SE calibration at n = 32,000",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_and_efficiency", "n_4500"): (
        "bias, coverage and SE calibration at n = 4,500",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    ),
    ("root_n_rate", "empirical_sd"): (
        "log empirical spread of the estimates regressed on log n across three sizes",
        "slope interval inside the root-n band and excluding -1/4",
    ),
    ("root_n_rate", "reported_se"): (
        "the same regression applied to the mean reported standard error",
        "slope interval inside the root-n band and excluding -1/4",
    ),
    ("selector_necessity", "collaborative"): (
        "the selector chooses its own mechanism path",
        "bias interval inside the equivalence margin",
    ),
    ("selector_necessity", "greedy"): (
        "the greedy selector chooses its own mechanism path",
        "bias interval inside the equivalence margin, and RMSE below the control's by the "
        "declared ratio",
    ),
    ("selector_necessity", "ordered"): (
        "the ordered selector chooses how far along a fixed covariate order to go",
        "bias interval inside the equivalence margin, and RMSE below the control's by the "
        "declared ratio",
    ),
    ("selector_necessity", "discrete"): (
        "the discrete selector chooses among a declared candidate ladder",
        "bias interval inside the equivalence margin, and RMSE below the control's by the "
        "declared ratio",
    ),
    ("selector_necessity", "empty_control"): (
        "the selector is forced to stop at an empty path",
        "bias interval must fall entirely outside the margin",
    ),
    ("selector_necessity", "lasso_collaborative"): (
        "the selector chooses its own penalty along the lasso sequence",
        "bias interval inside the equivalence margin, and RMSE at most the declared ratio of "
        "the paired control's",
    ),
    ("selector_necessity", "learners_collaborative"): (
        "the selector chooses its own learner along the declared nested sequence",
        "bias interval inside the equivalence margin, a declared expected red, and RMSE at most "
        "the declared ratio of the paired control's",
    ),
    ("multi_arm", "lasso_treatment_correct"): (
        "the lasso sequence on the three-arm law, with a constant outcome regression",
        "bias interval inside the equivalence margin",
    ),
    ("multi_arm", "empty_control"): (
        "the selector is forced to stop at an empty path on the three-arm law",
        "bias interval must fall entirely outside the margin",
    ),
    # "misspecified" rather than "constant", and "fit" rather than "backward recursion":
    # six studies register this family and the description is shared by all of them.  The
    # longitudinal ones fluctuate a sample-prior constant over a two-node recursion; the
    # point-treatment MSM projection fluctuates a deliberately inverted oracle over one node.
    # Naming either study's construction here published a false sentence on the other's page.
    ("fold_locality", "fold_local"): (
        "a random forest learns each fold's rule on the fold's training rows",
        "bias interval inside the equivalence margin",
    ),
    ("fold_locality", "validation_rows"): (
        "the same fit, with each fold's rule learned on the fold's own validation rows",
        "bias interval must fall entirely outside the margin",
    ),
    ("stratum_targeting_necessity", "stratified"): (
        "the stratified fit with an outcome regression that omits the stratum, so the "
        "per-stratum score blocks do all the adjusting",
        "bias interval inside the equivalence margin",
    ),
    ("stratum_targeting_necessity", "marginal_fluctuation"): (
        "the same outcome regression with one marginal fluctuation per arm, averaged inside "
        "each stratum",
        "bias interval must fall entirely outside the margin",
    ),
    ("targeting_necessity", "targeted"): (
        "the estimator fluctuates a misspecified outcome model, so targeting does all the "
        "adjusting",
        "bias interval inside the equivalence margin",
    ),
    ("targeting_necessity", "untargeted"): (
        "the identical fit with every fluctuation step removed",
        "bias interval must fall entirely outside the margin",
    ),
    ("survival_recursion_necessity", "survival"): (
        "the survival estimator keeps failures in their event node and removes them afterward",
        "bias interval inside the equivalence margin",
    ),
    ("survival_recursion_necessity", "survivor_only"): (
        "the same horizon-two outcome analyzed only among first-node survivors",
        "bias interval must fall entirely outside the margin",
    ),
    ("competing_risk_recursion_necessity", "all_cause"): (
        "the estimator removes every first-node event from the later risk set",
        "bias interval inside the equivalence margin",
    ),
    ("competing_risk_recursion_necessity", "cause_specific_control"): (
        "the same recursion wrongly lets the competing cause remain at risk",
        "bias interval must fall entirely outside the margin",
    ),
    ("type_i_error", "sharp_null"): (
        "a confounded law whose true contrast is exactly zero",
        "one-sided rejection bound stays under the declared type-I ceiling",
    ),
    ("type_i_error", "randomized_sharp_null"): (
        "a randomized law whose two compared arms share one outcome regression, so the "
        "contrast is exactly zero",
        "one-sided rejection bound stays under the declared type-I ceiling, and coverage clears "
        "the floor",
    ),
    ("type_i_error", "target_null"): (
        "a selected law whose weighted target contrast is exactly zero",
        "one-sided rejection bound stays under the declared type-I ceiling",
    ),
}


ONE_WRONG_EXAMPLES = {
    "q_wrong_g_known__ate__valid": "Known",
    "q_wrong_g_glm__ate__conservative": "In-sample GLM",
    "q_wrong_g_glm_cf__ate__conservative": "Cross-fitted GLM",
}

#: The settings of the DR-TMLE one-wrong witness study, by the stem its cells start with.
#: Mirrored from ``tests.studies.drtmle_one_wrong.SETTINGS``, which this module cannot import;
#: ``tests/unit/test_drtmle_one_wrong_design.py`` checks every published cell is described.
_ONE_WRONG_SETTINGS = {
    "q_wrong_g_glm": "law L, outcome regression on A and W1 (wrong), mechanism a correct "
    "logistic GLM, in sample",
    "q_wrong_g_known": "law L, outcome regression on A and W1 (wrong), declared mechanism, "
    "the draws of q_wrong_g_glm",
    "q_wrong_g_glm_cf": "law L, outcome regression on A and W1 (wrong), mechanism a correct "
    "logistic GLM, cross-fitted over the default folds",
    "q_wrong_g_slow": "law L, outcome regression on A and W1 (wrong), mechanism a correct "
    "GLM plus the constructed logit offset n^(-1/3) W2",
    "q_slow_g_wrong": "law L, outcome regression a correct GLM plus the constructed logit "
    "offset 3 n^(-1/3) (2 W1 + W2) / sqrt(5), mechanism a GLM on W2 (wrong)",
    "mar_q_wrong_pi_slow": "law M, randomized missing outcome with the declared treatment "
    "probability 1/2, outcome regression on A and W1 (wrong), response mechanism a correct "
    "GLM plus the constructed logit offset 2 n^(-1/3) W2",
}
_ONE_WRONG_RULES = {
    "conservative": "SE-ratio interval wholly above the calibration band, coverage clears "
    "the floor, bias inside the margin",
    "valid": "coverage clears the floor, bias inside the margin, SE ratio inside the sanity band",
    "first_order": "bias interval wholly beyond the margin on the predicted negative side, SE "
    "ratio between 0.1 and 10",
    "growth": "the lower bound of the 99% interval of the signed growth of bias/SD from "
    "n = 1,000 to n = 16,000 lies above zero",
}
_ONE_WRONG_ESTIMANDS = {"ate": "ATE", "ey1": "arm-1 mean", "ey0": "arm-0 mean"}
_ONE_WRONG_REPORTED = "reported: bias, SE ratio and coverage, with no verdict"


def _one_wrong(family: str, stem: str, estimand: str, kind: str, size: int = 0) -> None:
    setting = _ONE_WRONG_SETTINGS[stem]
    tested = f"{_ONE_WRONG_ESTIMANDS[estimand]}: {setting}"
    if size:
        stem, tested = f"{stem}_n{size}", f"{tested}, at n = {size:,}"
    rule = _ONE_WRONG_REPORTED if kind == "reported" else _ONE_WRONG_RULES[kind]
    CELLS[family, f"{stem}__{estimand}__{kind}"] = (tested, rule)


for _stem in ("q_wrong_g_glm", "q_wrong_g_known", "q_wrong_g_glm_cf"):
    _one_wrong(
        "one_wrong_inference",
        _stem,
        "ate",
        "valid" if _stem == "q_wrong_g_known" else "conservative",
    )
    for _arm in ("ey1", "ey0"):
        _one_wrong("one_wrong_inference", _stem, _arm, "valid")
for _stem in ("q_wrong_g_slow", "q_slow_g_wrong"):
    _one_wrong("one_wrong_inference", _stem, "ate", "growth")
    for _size in (1_000, 4_000, 16_000):
        _one_wrong("one_wrong_inference", _stem, "ate", "first_order", _size)
        for _arm in ("ey1", "ey0"):
            _one_wrong("one_wrong_reported", _stem, _arm, "reported", _size)
for _arm in ("ey1", "ey0"):
    _one_wrong("one_wrong_inference", "mar_q_wrong_pi_slow", _arm, "first_order")
_one_wrong("one_wrong_reported", "mar_q_wrong_pi_slow", "ate", "reported")


class Undescribed(LookupError):
    """A committed result names a key this module does not describe."""


#: A study-specific reading of a generic cell kind, keyed by family, arm prefix and kind.
#: The generic entry in :data:`CELLS` says what the kind does; this says how one study built it.
ARM_CELLS: dict[tuple[str, str, str], tuple[str, str]] = {
    (family, arm, "inflated_se_control"): (
        "the standard errors come from the curve of nu^2 without the conditioning-share term, "
        "as before RM22",
        "the SE-ratio interval must fall above the calibration band",
    )
    for family in ("interval_calibration",)
    for arm in ("att_lower", "att_upper")
}
ARM_CELLS.update(
    {
        ("stratum_targeting_necessity", f"v{stratum}_ey_x2", "marginal_fluctuation"): (
            "the same outcome regression in the unstratified incremental fit, its targeted "
            "mixture averaged inside the stratum",
            "bias interval must fall entirely outside the margin",
        )
        for stratum in (0, 2)
    }
)
ARM_CELLS.update(
    {
        ("interval_calibration", arm, "inflated_se_control"): (
            "the cross-covariance of the two parent curves is dropped, so the standard error "
            "adds the natural-course and reference-arm variances as if independent",
            "the SE-ratio interval must fall above the calibration band",
        )
        for arm in ("par", "paf")
    }
)
ARM_CELLS.update(
    {
        ("rule_necessity", arm, "reversed_rule"): (
            "the same fit treats after a zero outcome instead of after an outcome of one",
            "bias interval must fall entirely outside the margin, and inside it around the "
            "reversed rule's own truth",
        )
        for arm in ("rule_t2", "rule_t3")
    }
)
ARM_CELLS.update(
    {
        ("double_robustness", label, "both_wrong"): (
            "outcome regression of cell means on the baseline covariate alone, and "
            "intercept-only treatment and censoring mechanisms",
            "bias interval must fall entirely outside the margin, and inside it around the "
            "exact limit of that fit, with the reported standard error still on the scale of "
            "the empirical spread",
        )
        for label in (
            "never_t3",
            "always_t3",
            "rule_t3",
            "always_vs_never_t3",
            "rule_vs_never_t3",
        )
    }
)
ARM_CELLS.update(
    {
        ("targeting_necessity", label, "untargeted"): (
            "the iterated cell means on the baseline covariate among the units that followed "
            "the plan, with no fluctuation step",
            "bias interval must fall entirely outside the margin, and inside it around the "
            "baseline-only plug-in limit",
        )
        for label in (
            "never_t3",
            "always_t3",
            "rule_t3",
            "always_vs_never_t3",
            "rule_vs_never_t3",
        )
    }
)
#: A reading of a label or a cell kind that holds for one study only, keyed by study slug.  A
#: label such as ``rule_t3`` names different estimands in different studies, and the shared
#: tables above cannot say which.
STUDY_ARMS: dict[tuple[str, str], str] = {
    ("point-survival-curve", "rule_t3"): (
        "difference of the rule that treats where W1 is one and arm 0 at visit 3, three arms "
        "without L_t"
    ),
}
#: Cells described for one study only, keyed by ``(slug, family, cell)``, for a study whose
#: family and cell names coincide with another study's but whose cells differ.
STUDY_CELLS: dict[tuple[str, str, str], tuple[str, str]] = {}

STUDY_ARM_CELLS: dict[tuple[str, str, str, str], tuple[str, str]] = {
    ("point-survival-curve", "clustered_inference", label, "cluster_robust"): (
        "the cluster-robust interval from the cluster-level influence curve of a single-fold "
        "hazard fit",
        "SE-ratio and coverage intervals both stay inside their calibration bands",
    )
    for label in ("clustered_t5", "clustered_t5_per_horizon")
}
STUDY_ARM_CELLS[
    "longitudinal-mtp", "interval_calibration", "categorical_mtp", "correctly_specified"
] = (
    "estimated saturated cell proportions and working outcome regressions (additive logistic at node 2 and additive linear at node 1)",
    CELLS["interval_calibration", "correctly_specified"][1],
)

_CLUSTER_REQUIREMENT = CELLS["clustered_inference", "cluster_robust"][1]
STUDY_ARM_CELLS.update(
    {
        ("point-treatment-survival", "clustered_inference", "clustered_t5", "cluster_robust"): (
            "in-sample LTMLE (one fold) with a cluster-robust interval for that risk",
            _CLUSTER_REQUIREMENT,
        ),
        ("longitudinal-incremental-dropout", "clustered_inference", "mean_x2", "cluster_robust"): (
            "five-fold longitudinal IPSI with a cluster-robust interval for the mean under doubled treatment odds",
            _CLUSTER_REQUIREMENT,
        ),
    }
)
STUDY_CELLS["ctmle-derivative", "clustered_inference", "cluster_robust"] = (
    "five-fold derivative C-TMLE0 with cluster-robust ATE inference",
    _CLUSTER_REQUIREMENT,
)

STUDY_ARM_CELLS.update(
    {
        ("omitted-variable-bound-plugin-se", "interval_calibration", label, kind): words
        for scenario in _PLUGIN_SCENARIOS
        for token in _PLUGIN_PARAMETERS[scenario]
        if not token.startswith("ate")
        for row in _PLUGIN_ROWS
        for label in (f"{scenario}_{token}_{row}",)
        for kind, words in (
            (
                "inflated_se_control",
                (
                    "the standard errors come from the package curve of nu^2 minus the "
                    "mechanism term the study rebuilt, which is too wide at a correct model",
                    "the SE-ratio interval must fall above the calibration band",
                ),
            ),
            (
                "shrunken_se_control",
                (
                    "the standard errors come from the known-mechanism curve plus the "
                    "mechanism term of a study-side logistic fit, which is too narrow for a "
                    "declared mechanism",
                    "the SE-ratio interval must fall below the calibration band",
                ),
            ),
        )
        if (kind == "shrunken_se_control") == (scenario == "binary_known")
    }
)

#: The re-declared ``longitudinal-sdr`` band cell (band-finite-sample declaration): one set of
#: cross-fitted fits read by the declared band, its two controls and three reporting rows.
_SDR_BAND = ("longitudinal-sdr", "simultaneous_coverage", "six_regimens")
_DIAGNOSTIC_REQUIRED = "none. The row is a diagnostic and states no verdict"
STUDY_ARM_CELLS.update(
    {
        (*_SDR_BAND, "simultaneous_band"): (
            "the max-t band with each regimen mean on its logit scale and each contrast on its "
            "atanh scale, at the Mammen multiplier critical value from 10,000 draws; a band the "
            "fit refuses for an estimate on its range boundary counts as not covering",
            "joint coverage interval inside the calibration coverage band",
        ),
        (*_SDR_BAND, "pointwise_joint_control"): (
            "the pointwise 95% intervals of the same fits, read jointly",
            "joint coverage upper endpoint must fall below the nominal rate",
        ),
        (*_SDR_BAND, "identity_scale_control"): (
            "the same band on the identity scale at the band's own critical value",
            "the 99% lower bound of the paired coverage gain of the band over this row is at "
            "least 0.0001",
        ),
        (*_SDR_BAND, "shipped_band_reporting"): (
            "the default band before band-finite-sample: identity scale, Rademacher multiplier, "
            "2,000 draws",
            _DIAGNOSTIC_REQUIRED,
        ),
        (*_SDR_BAND, "rademacher_band_reporting"): (
            "the band on the logit and atanh scales with the Rademacher multiplier at 10,000 draws",
            _DIAGNOSTIC_REQUIRED,
        ),
        (*_SDR_BAND, "refused_band"): (
            "per replication, whether the fit refused the declared band because an estimate "
            "sat on its range boundary; its coverage column is the share of fits refused",
            _DIAGNOSTIC_REQUIRED,
        ),
    }
)


#: The ``longitudinal-repeated-ipsi`` cells, keyed by label, which only this study publishes.
#: The labels mirror
#: ``tests.studies.canonical_ipsi_repeated.LABELS``, which this module cannot import (descriptions
#: stay out of every study's hashed module list).  ``tests/unit/test_ipsi_repeated_method_study.py``
#: pins the two equal.
_IPSI_LABELS = (
    *(f"ipsi_{delta}_t{horizon}" for delta in (0.5, 1.0, 2.0) for horizon in (1, 2, 3)),
    *(f"ipsi_{delta}_vs_1.0_t{horizon}" for delta in (0.5, 2.0) for horizon in (1, 2, 3)),
)
_IPSI_BAND = "SE-ratio and coverage intervals inside the calibration bands"
_IPSI_FITS: dict[tuple[str, str], tuple[str, str]] = {
    ("interval_calibration", "in_sample"): (
        "in sample, cell-mean outcome regressions with a backoff, main-terms quasibinomial "
        "treatment and censoring mechanisms, n = 8,000",
        _IPSI_BAND,
    ),
    ("interval_calibration", "crossfit"): (
        "five folds, cell-mean outcome regressions with a backoff, main-terms quasibinomial "
        "treatment and censoring mechanisms, n = 8,000",
        _IPSI_BAND,
    ),
    ("interval_calibration", "continuous"): (
        "the three-value outcome law, in sample, cell-mean outcome regressions with a backoff, "
        "main-terms quasibinomial mechanisms, outcome bounds (0, 1), n = 8,000",
        _IPSI_BAND,
    ),
    ("booster_calibration", "crossfit_boosted"): (
        "five folds, a shallow regularized booster for both outcome learners, main-terms "
        "quasibinomial mechanisms, n = 8,000",
        "reported, no verdict",
    ),
    ("small_sample_calibration", "in_sample"): (
        "the in-sample binary calibration arm at n = 2,000",
        "reported, no verdict",
    ),
    ("small_sample_calibration", "continuous"): (
        "the continuous calibration arm at n = 2,000",
        "reported, no verdict",
    ),
    ("single_robustness", "w_only_m"): (
        "the outcome regression reads the baseline covariate and the current arm alone, which is "
        "wrong for the history, with the correctly specified mechanisms, n = 2,000",
        "bias interval inside the equivalence margin",
    ),
    ("single_robustness", "one_step_necessity"): (
        "the tilt plug-in with the same wrong regression and the same fitted treatment "
        "mechanism, written without `cleverly`",
        "bias interval outside the margin, and inside it around the plug-in's exact limit",
    ),
    ("repeated_outcome_necessity", "repeated"): (
        "the repeated-outcome fit, correctly specified mechanisms, cell-mean outcome regressions",
        "bias interval inside the equivalence margin",
    ),
    ("repeated_outcome_necessity", "absorbing_reading"): (
        "an end-of-study fit of the maximum of the outcomes through the horizon, with the earlier "
        "outcomes in the history",
        "bias interval outside the margin, and inside it around the absorbing tilt functional",
    ),
    ("outcome_history_necessity", "repeated"): (
        "the repeated-outcome fit, correctly specified mechanisms, cell-mean outcome regressions",
        "bias interval inside the equivalence margin",
    ),
    ("outcome_history_necessity", "history_free"): (
        "an end-of-study fit with no earlier outcome in any history, cell-mean outcome "
        "regressions and mechanisms on the coarse key",
        "bias interval outside the margin, and inside it around the coarse tilt functional",
    ),
}
for _label in _IPSI_LABELS:
    for (_family, _base), _words in _IPSI_FITS.items():
        ARM_CELLS[(_family, _label, _base)] = _words

#: The ``longitudinal-repeated-sdr`` cells.  The labels are those of the X32a repeated-outcome
#: study, so the shared tables describe a cell by another study's fit.  The entries below say what
#: this study fits.  Mirrored from ``tests.studies.sdr_repeated_properties``, which this module
#: cannot import (descriptions stay out of every study's hashed module list).
#: ``tests/unit/test_sdr_repeated_method_study.py`` pins the labels equal.
_SDR_SLUG = "longitudinal-repeated-sdr"
_SDR_GATED = ("never_t3", "always_t3", "rule_t3", "always_vs_never_t3", "rule_vs_never_t3")
_SDR_BAND = "SE-ratio and coverage intervals inside the calibration bands"
_SDR_MECHANISMS = "main-terms quasibinomial treatment and censoring mechanisms"
_SDR_FITS: dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, str]]] = {
    ("interval_calibration", "in_sample"): (
        (
            *_SDR_GATED,
            "never_t1",
            "never_t2",
            "always_t1",
            "always_t2",
            "rule_t2",
            "always_vs_never_t1",
            "always_vs_never_t2",
            "rule_vs_never_t2",
        ),
        (
            f"in sample, cell-mean outcome regressions with a backoff, {_SDR_MECHANISMS}, "
            "n = 32,000",
            _SDR_BAND,
        ),
    ),
    ("interval_calibration", "crossfit"): (
        _SDR_GATED,
        (
            f"five folds, cell-mean outcome regressions with a backoff, {_SDR_MECHANISMS}, "
            "n = 8,000",
            _SDR_BAND,
        ),
    ),
    ("interval_calibration", "continuous"): (
        _SDR_GATED,
        (
            "the three-value outcome law, in sample, cell-mean outcome regressions with a "
            f"backoff, {_SDR_MECHANISMS}, outcome bounds (0, 1), n = 32,000",
            _SDR_BAND,
        ),
    ),
    ("interval_calibration", "crossfit_boosted"): (
        _SDR_GATED,
        (
            "five folds, a shallow regularized booster for both outcome learners (depth 2, 50 "
            f"rounds, an L2 penalty), {_SDR_MECHANISMS}, n = 8,000",
            "the lower ends of the SE-ratio and coverage intervals at or above the lower ends "
            "of the calibration bands",
        ),
    ),
    ("small_sample_calibration", "in_sample"): (
        _SDR_GATED,
        ("the in-sample binary calibration arm at n = 2,000", "reported, no verdict"),
    ),
    ("small_sample_calibration", "continuous"): (
        _SDR_GATED,
        ("the continuous calibration arm at n = 2,000", "reported, no verdict"),
    ),
    ("correction_necessity", "corrected"): (
        _SDR_GATED,
        (
            "the sequential regression on the baseline covariate alone, with the correction "
            "and correctly specified mechanisms",
            "bias interval inside the equivalence margin",
        ),
    ),
    ("correction_necessity", "uncorrected"): (
        _SDR_GATED,
        (
            "the same sequential regression carried back with no correction, written without "
            "`cleverly`",
            "bias interval outside the margin, and inside it around the plug-in's exact limit",
        ),
    ),
    ("repeated_outcome_necessity", "repeated"): (
        ("never_t2", "never_t3", "always_t2", "always_t3", "rule_t2", "rule_t3"),
        (
            f"the repeated-outcome fit, cell-mean outcome regressions with a backoff, "
            f"{_SDR_MECHANISMS}",
            "bias interval inside the equivalence margin",
        ),
    ),
    ("repeated_outcome_necessity", "absorbing_reading"): (
        ("never_t2", "never_t3", "always_t2", "always_t3", "rule_t2", "rule_t3"),
        (
            "an end-of-study fit of the maximum of the outcomes through the horizon, with the "
            "earlier outcomes in the history",
            "bias interval outside the margin, and inside it around the absorbing g-formula",
        ),
    ),
    ("outcome_history_necessity", "repeated"): (
        ("never_t3", "always_t3", "always_vs_never_t3"),
        (
            f"the repeated-outcome fit, cell-mean outcome regressions with a backoff, "
            f"{_SDR_MECHANISMS}",
            "bias interval inside the equivalence margin",
        ),
    ),
}
for (_family, _base), (_cell_labels, _words) in _SDR_FITS.items():
    for _label in _cell_labels:
        STUDY_ARM_CELLS[(_SDR_SLUG, _family, _label, _base)] = _words
STUDY_ARMS[(_SDR_SLUG, "always_t2")] = "mean under always at horizon t = 2, repeated binary outcome"
ARM_CELLS[("interval_calibration", "par", "correctly_specified")] = (
    "the outcome regression, treatment mechanism and observation mechanism are correct",
    "SE ratio and coverage intervals both inside their calibration bands",
)
ARM_CELLS[("interval_calibration", "paf", "correctly_specified")] = ARM_CELLS[
    ("interval_calibration", "par", "correctly_specified")
]
ARM_CELLS[("missingness_necessity", "par", "declared")] = (
    "the observation indicator is declared and every nuisance is correct",
    "bias interval inside the equivalence margin",
)
ARM_CELLS[("targeting_necessity", "par", "targeted")] = (
    "both fluctuations are solved; the outcome regression is wrong and both mechanisms are correct",
    "bias interval inside the equivalence margin",
)
ARM_CELLS[("targeting_necessity", "par", "untargeted")] = (
    "the identical wrong outcome regression is read without either fluctuation",
    "bias interval must fall entirely outside the margin",
)
ARM_CELLS.update(
    {
        ("corrected_mar_inference", arm, "both_wrong"): (
            "the outcome regression and observation mechanism are both misspecified",
            "bias interval must fall entirely outside the margin, and its distance from zero "
            "must clear the declared floor",
        )
        for arm in ("l3_ate_low", "l3_ate_mid")
    }
)
ARM_CELLS.update(
    {
        ("corrected_mar_inference", arm, configuration): (
            {
                "both_correct": "the outcome regression and the composite mechanism are correct",
                "outcome_drift": (
                    "the outcome regression is misspecified and the composite mechanism is correct"
                ),
                "mechanism_drift": (
                    "the outcome regression is correct and the treatment factor and treatment "
                    "observation factor of the composite mechanism are misspecified"
                ),
                "both_wrong": (
                    "the outcome regression and the composite mechanism are both misspecified"
                ),
            }[configuration],
            (
                "bias interval must fall entirely outside the margin, and its distance from "
                "zero must clear the declared floor"
                if configuration == "both_wrong"
                else "bias interval inside the margin, coverage clears the floor, SE ratio "
                "inside the band"
            ),
        )
        for arm in (
            "composite_observational_ate",
            "composite_binary_ate",
            "composite_three_arm_ate_low",
            "composite_three_arm_ate_mid",
        )
        for configuration in ("both_correct", "outcome_drift", "mechanism_drift", "both_wrong")
    }
)
ARM_CELLS[("corrected_mar_inference", "composite_three_arm_ate_low", "both_wrong")] = (
    "the outcome table's arm columns rolled, a uniform treatment factor, and a wrong treatment "
    "observation factor: a drift of this contrast's own",
    "bias interval must fall entirely outside the margin, and its distance from zero must "
    "clear the declared floor",
)
ARM_CELLS.update(
    {
        ("correction_necessity", "composite_cycle", "closed_score"): (
            "the largest equation-(9) and equation-(10) scores over the arms after the cycle, "
            "under the outcome drift",
            "the upper confidence endpoint is below the declared fraction of the initial-score "
            "lower endpoint",
        ),
        ("correction_necessity", "composite_cycle", "initial_score_control"): (
            "the largest equation-(10) score over the arms before the cycle is run",
            "the lower confidence endpoint clears the declared unresolved-score floor",
        ),
    }
)


#: The ``ctmle-oat-per-arm-parametric`` cells (X58a).  A calibration cell reads one estimand of
#: one fit, so the entries compose the label's description with the estimand's.  The label
#: ``binary_active`` is an :data:`ARMS` key, so its cells resolve through :data:`ARM_CELLS`.
_PARAMETRIC_ESTIMANDS = {
    "ey0": "arm-0 mean",
    "ey1": "arm-1 mean",
    "ate": "ATE",
    "log_rr": "log risk ratio",
    "log_or": "log odds ratio",
}
_PARAMETRIC_CALIBRATION = ("SE ratio and coverage intervals both inside their calibration bands",)
_PARAMETRIC_FITS: dict[str, tuple[str, tuple[str, ...]]] = {
    "auto_bounds": (
        'the stacked curve with the default g_bounds of "auto"',
        ("ey0", "ey1", "ate"),
    ),
    "bounded_outcome": (
        "the stacked curve for an outcome bounded in 2 to 10, fitted with q_bounds on the "
        "scaled outcome",
        ("ey0", "ey1", "ate"),
    ),
    "bounds_active": (
        "the stacked curve with g_bounds of (0.05, 0.95), which clip a share of the rows at the "
        "limit",
        ("ey0", "ey1", "ate"),
    ),
    "kappa_cubic": (
        "the stacked curve on a U-shaped mechanism, with the cubic basis in logit q",
        ("ey0", "ey1", "ate"),
    ),
    "kappa_linear": (
        "the stacked curve on a U-shaped mechanism, with the linear basis in logit q",
        ("ey0", "ey1", "ate"),
    ),
    "n_500": ("the stacked curve at n = 500", ("ey0", "ey1", "ate")),
    "n_2000": ("the stacked curve at n = 2,000", ("ey0", "ey1", "ate")),
    "n_8000": ("the stacked curve at n = 8,000", ("ey0", "ey1", "ate")),
    "pseudo_true": (
        "the stacked curve with W1 dropped from the outcome features, so the interval covers "
        "the limit psi*",
        ("ey0", "ey1", "ate"),
    ),
    "shared_prognosis": (
        "the stacked curve on a law whose two arm means share W1 and W2 in their outcome index",
        ("ate", "log_rr", "log_or"),
    ),
}
for _label, (_fit, _estimands) in _PARAMETRIC_FITS.items():
    for _estimand in _estimands:
        CELLS[("interval_calibration", f"{_label}__{_estimand}__corrected")] = (
            f"{_fit}: {_PARAMETRIC_ESTIMANDS[_estimand]}",
            *_PARAMETRIC_CALIBRATION,
        )
for _estimand in ("ey0", "ey1", "ate"):
    ARM_CELLS[("interval_calibration", "binary_active", f"{_estimand}__corrected")] = (
        f"the stacked curve at n = 1,500: {_PARAMETRIC_ESTIMANDS[_estimand]}",
        *_PARAMETRIC_CALIBRATION,
    )
ARM_CELLS.update(
    {
        ("interval_calibration", "binary_active", "ate__shrunken_se_control"): (
            "the ATE standard errors are multiplied by a declared factor below one",
            "the SE-ratio interval must fall below the calibration band",
        ),
        ("interval_calibration", "binary_active", "ate__noise_control"): (
            "a declared scale of independent noise is added to each ATE estimate",
            "the SE-ratio interval must fall below the calibration band",
        ),
        ("interval_calibration", "binary_active", "ate__shipped_curve__shrunken_se_control"): (
            "the ATE standard errors come from the shipped adaptive-propensity curve of the "
            "same fits, which omits the generated-design term",
            "the SE-ratio interval must fall below the calibration band",
        ),
    }
)
CELLS[
    ("interval_calibration", "shared_prognosis__ate__cross_term_dropped__inflated_se_control")
] = (
    "the ATE standard errors are built from the two arm variances without the cross-arm "
    "covariance, on a law whose arm estimates correlate",
    "the SE-ratio interval must fall above the calibration band",
)

#: The ``ctmle-oat-per-arm-parametric-crossfit`` cells (X58b1).  Each calibration label names a
#: cross-fitted fit of the exact V-fold stack at five folds; a cell reads one estimand of it.
_CROSSFIT_FITS: dict[str, tuple[str, tuple[str, ...]]] = {
    "crossfit_1500": (
        "the cross-fitted stacked curve at n = 1,500, five folds",
        ("ey0", "ey1", "ate", "log_rr", "log_or"),
    ),
    "crossfit_500": (
        "the cross-fitted stacked curve at n = 500, five folds",
        ("ey0", "ey1", "ate"),
    ),
    "crossfit_8000": (
        "the cross-fitted stacked curve at n = 8,000, five folds",
        ("ey0", "ey1", "ate"),
    ),
    "crossfit_pseudo_true": (
        "the cross-fitted stacked curve with W1 dropped from the outcome features, so the "
        "interval covers the limit psi*",
        ("ey0", "ey1", "ate"),
    ),
    "repeats": (
        "the median over three cross-fitting draws, with the split-adjusted variance of the "
        "stacked curve",
        ("ey0", "ey1", "ate"),
    ),
}
for _label, (_fit, _estimands) in _CROSSFIT_FITS.items():
    for _estimand in _estimands:
        CELLS[("interval_calibration", f"{_label}__{_estimand}__corrected")] = (
            f"{_fit}: {_PARAMETRIC_ESTIMANDS[_estimand]}",
            *_PARAMETRIC_CALIBRATION,
        )
    CELLS[("interval_calibration", f"{_label}__ate__shrunken_se_control")] = (
        "the ATE standard errors are multiplied by a declared factor below one",
        "the SE-ratio interval must fall below the calibration band",
    )
    CELLS[("interval_calibration", f"{_label}__ate__noise_control")] = (
        "a declared scale of independent noise is added to each ATE estimate",
        "the SE-ratio interval must fall below the calibration band",
    )
CELLS[("interval_calibration", "crossfit_1500__ate__shipped_curve__shrunken_se_control")] = (
    "the ATE standard errors come from the shipped adaptive-propensity curve of the same "
    "cross-fitted fits, which omits the generated-design term",
    "the SE-ratio interval must fall below the calibration band",
)
CELLS[("interval_calibration", "repeats__ate__shipped_curve__shrunken_se_control")] = (
    "the ATE standard errors are the median over the three draws of the shipped "
    "adaptive-propensity standard error, with the split-adjusted variance",
    "the SE-ratio interval must fall below the calibration band",
)

#: The ``ctmle-oat-per-arm-parametric-extensions`` cells (X58b2).  Each calibration label names one
#: fit of the stacked curve; a cell reads one estimate of it.  The names follow
#: ``tests.studies.canonical_ctmle_oat_per_arm_parametric_extensions.slug``: ``ate[0 vs 1]`` is
#: ``ate_0_vs_1`` and ``par[1]`` is ``par_1``.
_EXTENSION_SLUG = "ctmle-oat-per-arm-parametric-extensions"
#: The label ``weighted`` is an :data:`ARMS` key of other studies, so the cell lookup strips it
#: as an arm prefix.  Its cells are therefore keyed by study in :data:`STUDY_ARM_CELLS`, and the
#: fit description is the study's reading of the arm.
_EXTENSION_ARM_LABELS = ("weighted",)


def _extension_put(family: str, name: str, tested: str, required: str) -> None:
    """Register one cell of the extensions study under :data:`CELLS` or its study-keyed arm."""
    label, _, rest = name.partition("__")
    if label in _EXTENSION_ARM_LABELS:
        STUDY_ARM_CELLS[(_EXTENSION_SLUG, family, label, rest)] = (tested, required)
    else:
        CELLS[(family, name)] = (tested, required)


_EXTENSION_FITS: dict[str, tuple[str, tuple[str, ...]]] = {
    "three_arm": (
        "the stacked curve on the three-arm law, in sample, reference arm 1",
        (
            "ey_0",
            "ey_1",
            "ey_2",
            "ate_0_vs_1",
            "ate_2_vs_1",
            "log_rr_0_vs_1",
            "log_rr_2_vs_1",
            "log_or_0_vs_1",
            "log_or_2_vs_1",
            "par_1",
            "paf_1",
            "ey_obs",
        ),
    ),
    "three_arm_shared": (
        "the stacked curve on a three-arm law whose arms share W1 and W2 in their outcome index, "
        "in sample, reference arm 1",
        ("ey_0", "ey_1", "ey_2", "ate_0_vs_1", "ate_2_vs_1"),
    ),
    "binary_population": (
        "the stacked curve of the population targets on the two-arm law, in sample",
        ("par", "paf", "ey_obs"),
    ),
    "three_arm_crossfit": (
        "the cross-fitted stacked curve on the three-arm law, five folds, reference arm 0",
        ("ey_0", "ey_1", "ey_2", "ate_1_vs_0", "ate_2_vs_0"),
    ),
    "weighted": (
        "the stacked curve on the two-arm law under the known weight 0.5 + 1{W1 > 0}, in sample",
        ("ey0", "ey1", "ate", "log_rr", "log_or", "par", "paf", "ey_obs"),
    ),
    "weighted_crossfit": (
        "the cross-fitted stacked curve on the two-arm law under the known weight, five folds",
        ("ey0", "ey1", "ate"),
    ),
    "composition": (
        "the cross-fitted stacked curve on the three-arm law under the known weight, five folds, "
        "reference arm 1",
        ("ey_0", "ey_1", "ey_2", "ate_0_vs_1", "ate_2_vs_1"),
    ),
}
_EXTENSION_ESTIMATES = {
    "ey0": "arm-0 mean",
    "ey1": "arm-1 mean",
    "ate": "ATE",
    "ey_obs": "observed mean of the outcome",
    "log_rr": "log risk ratio",
    "log_or": "log odds ratio",
    "par": "population attributable risk against reference arm 0",
    "paf": "population attributable fraction against reference arm 0",
}


def _extension_estimate(token: str) -> str:
    """The reader-facing name of an estimate slug of the extensions study."""
    if token in _EXTENSION_ESTIMATES:
        return _EXTENSION_ESTIMATES[token]
    for prefix, words in (
        ("ey_", "mean of arm {0}"),
        ("par_", "population attributable risk against reference arm {0}"),
        ("paf_", "population attributable fraction against reference arm {0}"),
    ):
        if token.startswith(prefix):
            return words.format(token[len(prefix) :])
    for prefix, words in (
        ("ate_", "ATE, arm {0} versus arm {1}"),
        ("log_rr_", "log risk ratio, arm {0} versus arm {1}"),
        ("log_or_", "log odds ratio, arm {0} versus arm {1}"),
    ):
        if token.startswith(prefix):
            first, second = token[len(prefix) :].split("_vs_")
            return words.format(first, second)
    raise KeyError(token)


for _label, (_fit, _tokens) in _EXTENSION_FITS.items():
    for _token in _tokens:
        _extension_put(
            "interval_calibration",
            f"{_label}__{_token}__corrected",
            _extension_estimate(_token)
            if _label in _EXTENSION_ARM_LABELS
            else f"{_fit}: {_extension_estimate(_token)}",
            *_PARAMETRIC_CALIBRATION,
        )
for _label, _contrast in (
    ("three_arm", "ate_0_vs_1"),
    ("three_arm_shared", "ate_0_vs_1"),
    ("binary_population", "par"),
    ("three_arm_crossfit", "ate_1_vs_0"),
    ("weighted", "ate"),
    ("weighted_crossfit", "ate"),
    ("composition", "ate_0_vs_1"),
):
    _extension_put(
        "interval_calibration",
        f"{_label}__{_contrast}__shrunken_se_control",
        "the standard errors of this contrast are multiplied by a declared factor below one",
        "the SE-ratio interval must fall below the calibration band",
    )
    _extension_put(
        "interval_calibration",
        f"{_label}__{_contrast}__noise_control",
        "a declared scale of independent noise is added to each estimate of this contrast",
        "the SE-ratio interval must fall below the calibration band",
    )
for _label, _token in (
    ("three_arm", "ey_1"),
    ("three_arm_crossfit", "ey_1"),
    ("binary_population", "par"),
    ("weighted", "ey0"),
):
    _extension_put(
        "interval_calibration",
        f"{_label}__{_token}__shipped_curve__shrunken_se_control",
        f"the standard errors of {_extension_estimate(_token)} come from the shipped "
        "adaptive-propensity curve of the same fits, which omits the generated-design term",
        "the SE-ratio interval must fall below the calibration band",
    )
CELLS[
    (
        "interval_calibration",
        "three_arm_shared__ate_0_vs_1__cross_term_dropped__inflated_se_control",
    )
] = (
    "the standard errors of the contrast are built from the two arm variances without the "
    "cross-arm covariance, on a law whose arm estimates correlate",
    "the SE-ratio interval must fall above the calibration band",
)
for _label in ("three_arm", "three_arm_crossfit", "binary_population"):
    CELLS[("simultaneous_coverage", f"{_label}__simultaneous_band")] = (
        "the max-t multiplier band over the declared set of stacked estimates, from the "
        "same-row stacked influence curves",
        "joint coverage interval inside the calibration coverage band",
    )
for _label in ("three_arm", "binary_population"):
    CELLS[("simultaneous_coverage", f"{_label}__pointwise_joint_control")] = (
        "the pointwise 95% intervals of the same fits, read jointly",
        "joint coverage upper endpoint must fall below the nominal rate",
    )
    CELLS[("simultaneous_coverage", f"{_label}__shipped_curve_band_control")] = (
        "the max-t band built from the shipped adaptive-propensity curves of the same estimates",
        "joint coverage upper endpoint must fall below the nominal rate",
    )
for _contrast in ("ate_1_vs_0", "ate_2_vs_0"):
    ARM_CELLS[("generated_design", "three_arm_active", f"oracle_design__{_contrast}")] = (
        "the outcome-adaptive design is supplied rather than estimated, cross-fitted, "
        f"{_extension_estimate(_contrast)}",
        "SE ratio and coverage intervals both inside their calibration bands",
    )
    ARM_CELLS[("generated_design", "three_arm_active", f"estimated__{_contrast}")] = (
        "the same design is estimated from the data, as a real fit does, cross-fitted, "
        f"{_extension_estimate(_contrast)}",
        "SE ratio and coverage intervals both inside their calibration bands; the paired "
        "deficit is reported only",
    )
for _contrast in ("ate_0_vs_1", "ate_2_vs_1"):
    CELLS[("type_i_error", f"three_arm_null__{_contrast}")] = (
        "the three-arm law whose arms share one outcome index, so every contrast is zero: "
        f"{_extension_estimate(_contrast)}",
        "one-sided rejection bound stays under the declared type-I ceiling",
    )

STUDY_ARMS[(_EXTENSION_SLUG, "weighted")] = _EXTENSION_FITS["weighted"][0]

# ---------------------------------------------------------------- repeated longitudinal fits
# The repeated cross-fitted longitudinal study (X46).  Its keys are declared in
# ``tests/studies/longitudinal_repeated_crossfit.py`` and in its properties module.

IMPLEMENTATIONS["cleverly-repeated-longitudinal"] = (
    "`cleverly` repeated cross-fitted longitudinal fit, three outer splits"
)
SCENARIOS.update(
    {
        "law_d_ltmle": (
            "two-node censored law, `LTMLE` with five folds, three fold draws and saturated "
            "cell means"
        ),
        "law_d_sdr": (
            "the same two-node censored law, `SDR` with five folds, three fold draws and "
            "saturated cell means"
        ),
        "law_s": (
            "three-node survival law with an absorbing event, `LTMLE` with five folds and "
            "three fold draws"
        ),
        "law_c": (
            "clusters of ten units on a two-node law, `LTMLE` with `id=`, five folds and "
            "three fold draws"
        ),
        "law_m": (
            "the two-node law with an identity working model on treatment duration, `LTMLE`, "
            "five folds and three fold draws"
        ),
    }
)
REGIMENS["treat_if_l2"] = "treat first, then treat at the second time only where L2 equals one"
PROPERTIES.update(
    {
        "repeat_increment": (
            "the median over three draws moves the SE ratio of the survival risk difference at "
            "horizon 3 by less than the declared ceiling, against the first draw alone"
        ),
        "ipsi_primary": (
            "the repeated `IPSI` means and contrasts at n = 80,000 sit inside the primary "
            "bias, coverage and SE-ratio rules"
        ),
        "single_draw_reading": (
            "the first draw's SE ratio and coverage, reported beside the median for reading"
        ),
        "split_displacement": (
            "the share of the reported variance that comes from the displacement of the draws, "
            "reported for reading"
        ),
    }
)

_REPEATED_LABELS = {
    "d_ltmle_static": "`LTMLE` risk difference of always against never on the two-node law",
    "d_ltmle_dynamic": "`LTMLE` difference of treat-if-L2 against never on the two-node law",
    "d_sdr_static": "`SDR` difference of always against never on the two-node law",
    "d_sdr_dynamic": "`SDR` difference of treat-if-L2 against never on the two-node law",
    "i_contrast_x2": "`IPSI` contrast of odds multiplier 2 against 1 on the incremental law",
    "i_contrast_x0_5": "`IPSI` contrast of odds multiplier 0.5 against 1 on the incremental law",
    "s_contrast_h2": "`LTMLE` risk difference of always against never at horizon 2 on the survival law",
    "c_static": "`LTMLE` difference of always against never on the clustered law",
    "m_duration": "`LTMLE` duration coefficient of the working model",
}
_REPEATED_BANDS = {
    "d_ltmle": "every mean and contrast of `LTMLE` on the two-node law",
    "d_sdr": "every mean and contrast of `SDR` on the two-node law",
    "i_ipsi": "every mean and contrast of `IPSI` on the incremental law",
    "s_ltmle": "every risk and risk difference of `LTMLE` at horizons 1 to 3 on the survival law",
    "c_ltmle": "the means and the contrast of `LTMLE` on the clustered law",
    "m_ltmle": "both coefficients of the working model",
}
_REPEATED_DRAW = "the median over three fold draws"
_REPEATED_SLUG = "longitudinal-repeated-crossfit"
_REPEATED_ARM_WORDS = {
    "contrast_x0_5": "contrast of odds multiplier 0.5 against 1",
    "contrast_x2": "contrast of odds multiplier 2 against 1",
    "mean_x0_5": "mean under odds multiplier 0.5",
    "mean_x1": "mean under the natural course",
    "mean_x2": "mean under odds multiplier 2",
}


class _RepeatedCells:
    """File a cell of the repeated study, under its study arm when the key opens with one."""

    def __setitem__(self, index: tuple[str, str], value: tuple[str, str]) -> None:
        family, key = index
        arm = _ARM.match(key)
        if arm is None:
            CELLS[(family, key)] = value
            return
        name = arm.group("arm")
        STUDY_ARMS[(_REPEATED_SLUG, name)] = _REPEATED_ARM_WORDS.get(name, name)
        STUDY_ARM_CELLS[(_REPEATED_SLUG, family, name, arm.group("cell"))] = value


_REPEATED_CELLS = _RepeatedCells()
for _label, _words in _REPEATED_LABELS.items():
    _REPEATED_CELLS[("interval_calibration", f"{_label}__correctly_specified")] = (
        f"{_words}; {_REPEATED_DRAW} and its split-adjusted variance",
        "SE ratio and coverage intervals both inside their calibration bands",
    )
    _REPEATED_CELLS[("interval_calibration", f"{_label}__shrunken_se_control")] = (
        f"{_words}, with each reported SE multiplied by 0.70",
        "the SE-ratio interval must fall below the calibration band",
    )
    _REPEATED_CELLS[("single_draw_reading", f"{_label}__draw_0")] = (
        f"{_words}; the first of the three draws alone",
        "reported only; no verdict",
    )
    _REPEATED_CELLS[("split_displacement", f"{_label}__share")] = (
        f"{_words}; the share of the reported variance that is the squared displacement of "
        "the draws",
        "reported only; no verdict",
    )
for _label, _words in _REPEATED_BANDS.items():
    _REPEATED_CELLS[("simultaneous_coverage", f"{_label}__simultaneous_band")] = (
        f"the shipped band over {_words}",
        "joint coverage interval inside the calibration coverage band",
    )
    _REPEATED_CELLS[("simultaneous_coverage", f"{_label}__pointwise_joint_control")] = (
        f"the pointwise 95% intervals over {_words}, read jointly",
        "joint coverage upper endpoint must fall below the nominal rate",
    )
for _label in (
    "d_ltmle_static",
    "d_ltmle_dynamic",
    "d_sdr_static",
    "d_sdr_dynamic",
    "i_contrast_x2",
):
    _REPEATED_CELLS[("repeat_stability", f"{_label}__three_repeats")] = (
        f"{_REPEATED_LABELS[_label]}; {_REPEATED_DRAW} on one fixed sample, over many fold seeds",
        "the spread of the median over the spread of its first draw stays under the declared "
        "boundary, above the spread floor",
    )
    _REPEATED_CELLS[("repeat_stability", f"{_label}__one_repeat")] = (
        f"{_REPEATED_LABELS[_label]}; the first draw alone on the same fixed sample; the base "
        "of the pair's spread ratio",
        "the pair's verdict: the spread of the median over this spread stays under the "
        "declared boundary, above the spread floor",
    )
    _REPEATED_CELLS[("repeat_stability", f"{_label}__second_draw_control")] = (
        f"{_REPEATED_LABELS[_label]}; the second draw of the same three-draw fit, alone",
        "the spread of an independent single draw over the first draw's spread must not fall "
        "below the declared boundary (no reduction exists to read), above the spread floor",
    )
for _horizon in (1, 2, 3):
    _reading = f"survival risk difference at horizon {_horizon}, the SE ratio of "
    _role = "gated" if _horizon == 3 else "reported only"
    _REPEATED_CELLS[("repeat_increment", f"h{_horizon}__repeat_median")] = (
        f"{_reading}the median over three draws",
        "the increment over the first draw stays under its ceiling"
        if _horizon == 3
        else "reported only; no verdict",
    )
    _REPEATED_CELLS[("repeat_increment", f"h{_horizon}__single_draw")] = (
        f"{_reading}the first draw alone",
        "the first-draw ratio, the base of the increment"
        if _horizon == 3
        else "reported only; no verdict",
    )
_REPEATED_CELLS[("repeat_increment", "h3__inflated_se_control")] = (
    "the horizon-3 median with its reported SE multiplied by 1.05",
    "the increment must reach or exceed the ceiling",
)
for _label, _words in {
    "mean_x0_5": "the mean under odds multiplier 0.5",
    "mean_x1": "the mean under the natural course",
    "mean_x2": "the mean under odds multiplier 2",
    "contrast_x0_5": "the contrast of odds multiplier 0.5 against 1",
    "contrast_x2": "the contrast of odds multiplier 2 against 1",
}.items():
    _REPEATED_CELLS[("ipsi_primary", f"{_label}__repeated")] = (
        f"`IPSI` at n = 80,000, {_words}; {_REPEATED_DRAW}",
        "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
    )
for _fit, _name in (("ltmle_static", "`LTMLE`"), ("sdr_static", "`SDR`")):
    for _n in (2000, 8000, 32000):
        _REPEATED_CELLS[("root_n_and_efficiency", f"{_fit}__n_{_n}")] = (
            f"{_name} static contrast on the two-node law at n = {_n:,}; {_REPEATED_DRAW}",
            "bias inside the margin, coverage clears the floor, SE ratio inside the band",
        )
    _REPEATED_CELLS[("root_n_rate", f"{_fit}__empirical_sd")] = (
        f"{_name} static contrast; the log-log slope of the empirical SD over the three sizes",
        "the slope interval lies inside the root-n band",
    )
    _REPEATED_CELLS[("root_n_rate", f"{_fit}__reported_se")] = (
        f"{_name} static contrast; the log-log slope of the mean reported SE over the three sizes",
        "the slope interval lies inside the root-n band",
    )


#: The ``drtmle-foldwise`` cells (X83).  Each cell names its nuisance regime: the leak pair and
#: four variants fit ``treatment_correct``, ``bivariate_oc`` and the stratified cells fit
#: ``outcome_correct``, and the control fits ``both_wrong``.  The fits are cross-fitted with
#: fold-wise reduced regressions unless a cell says otherwise.
_FOLDWISE_SLUG = "drtmle-foldwise"
_FOLDWISE_POSITIVE = (
    "bias interval inside the equivalence margin, with the reported standard error on the "
    "scale of the empirical spread"
)
STUDY_ARMS[(_FOLDWISE_SLUG, "multi_arm_drtmle")] = "medium-versus-high ATE of the three-arm law"
for (_family, _arm, _base), _words in {
    ("fold_locality", "ate", "foldwise"): (
        "only the treatment mechanism is correct, n = 1,000, ten folds; each fold's reduced "
        "regressions train on leave-two-out designs",
        "bias interval inside the equivalence margin",
    ),
    ("fold_locality", "ate", "pooled"): (
        "the same draw with pooled reduced regressions, R drtmle's cvFolds construction, which "
        "lets each fold's data reach its own reduced regressions",
        "bias interval must fall entirely outside the margin",
    ),
    ("double_robustness", "ate", "benkeser_order"): (
        "only the treatment mechanism is correct, n = 3,000, the published six-step round order",
        _FOLDWISE_POSITIVE,
    ),
    ("double_robustness", "ate", "bivariate"): (
        "only the treatment mechanism is correct, n = 3,000, the single bivariate reduced "
        "mechanism",
        _FOLDWISE_POSITIVE,
    ),
    ("double_robustness", "ate", "bivariate_oc"): (
        "only the outcome regression is correct, n = 3,000, the single bivariate reduced mechanism",
        _FOLDWISE_POSITIVE,
    ),
    ("double_robustness", "ate", "k5"): (
        "only the treatment mechanism is correct, n = 3,000, five folds",
        _FOLDWISE_POSITIVE,
    ),
    ("double_robustness", "ate", "spline_qr"): (
        "only the treatment mechanism is correct, n = 3,000, a cubic-spline reduced outcome "
        "regression Q_r with the canonical GLMs for g_r1 and g_r2; "
        "piecewise-constant reduced learners (capped boosting, k-NN) reached max_outer = 100 "
        "under both constructions on the pilot, so the study covers smooth reduced learners only",
        _FOLDWISE_POSITIVE,
    ),
    ("double_robustness", "ate", "both_wrong"): (
        "both nuisances are misspecified, n = 3,000, ten folds",
        "bias interval must fall entirely outside the margin, with the reported standard error "
        "on the scale of the empirical spread",
    ),
    ("double_robustness", "multi_arm_drtmle", "treatment_correct"): (
        "only the treatment mechanism is correct, n = 2,000, five folds, on the draws of the "
        "registered multi-arm cell",
        _FOLDWISE_POSITIVE,
    ),
    **{
        ("double_robustness", _label, "stratified"): (
            "the stratified paper law; only the outcome regression is correct, n = 2,000, ten "
            "folds",
            _FOLDWISE_POSITIVE,
        )
        for _label in ("marginal_ate", "v0_ate", "v1_ate", "v2_ate")
    },
}.items():
    STUDY_ARM_CELLS[(_FOLDWISE_SLUG, _family, _arm, _base)] = _words


#: ``stratified-drtmle-foldwise`` (Fix-6): the fold-wise default's stratified ladder.
_STRATIFIED_FOLDWISE_SLUG = "stratified-drtmle-foldwise"
for _label in ("marginal_ate", "v0_ate", "v1_ate", "v2_ate"):
    for _base, _words in {
        "treatment_correct": (
            "only the treatment mechanism is correct, on the stratified paper law",
            "SE-ratio interval inside the sanity band; bias and coverage published",
        ),
        "both_wrong": (
            "both nuisances are misspecified, on the stratified paper law",
            "published and not read; the control's slope row carries its verdict",
        ),
        "rate_treatment_correct": (
            "log absolute bias regressed on log n across three sizes, only the treatment "
            "mechanism correct",
            "for the marginal ATE and stratum 1, the 99% slope interval ends below -1/2 with a "
            "half-width of at most 0.25; for strata 0 and 2, published and not read",
        ),
        "rate_both_wrong": (
            "the same regression with both nuisances misspecified",
            "for the marginal ATE and stratum 1, the slope interval must end at or above -1/2, "
            "so the control fails to contract; for strata 0 and 2, published and not read",
        ),
    }.items():
        STUDY_ARM_CELLS[(_STRATIFIED_FOLDWISE_SLUG, "stratified_contraction", _label, _base)] = (
            _words
        )


STUDY_SETUP = {
    "longitudinal-mtp": {
        "node regressions": (
            "a quasibinomial GLM at the last node and least squares at the first. On the six-level law these additive working models miss interactions. The `categorical_mtp__correctly_specified` stream uses a separate finite-law efficiency bound",
            "`SL.glm` on the same columns",
        ),
        "density ratio": (
            "an oracle binned density at a continuous node, with `ceil(320 (n / 2000)^(2/3))` bins (320 at n = 2,000), and estimated treatment proportions within each observed history at a categorical node",
            "the same ratio array, read from the replicate data",
        ),
    },
    "cumulative-bound-rate": {
        "fits": (
            "`LTMLE` and `SDR` in sample and with five folds use logistic regressions for outcome, treatment and censoring (`max_iter=1000`) and linear regression for pseudo-outcomes under each bound",
        ),
        "two estimators": (
            "the automatic bound was tested with the specified regressions. The Super Learner ensembles selected when learner arguments are omitted were not studied",
        ),
    },
}


#: The families whose positive cells read each calibration band, in the order a page names them.
CALIBRATION_BAND_READERS = {
    "coverage": ("interval_calibration", "clustered_inference", "simultaneous_coverage"),
    "SE ratio": ("interval_calibration", "clustered_inference"),
}


def calibration_source(quantity: str, source: str, families: Collection[str]) -> str:
    """Correct a stale unused-band annotation, naming the ``families`` that read the band."""
    if "No cell of this study reads it" not in source:
        return source
    metric = "coverage" if "_coverage_" in quantity else "SE ratio"
    side = quantity.rsplit("_", 1)[1]
    readers = [f"`{name}`" for name in CALIBRATION_BAND_READERS[metric] if name in families]
    named = " and ".join(filter(None, (", ".join(readers[:-1]), readers[-1])))
    return f"{side} limit for the {metric} interval of positive {named} cells"


def implementation(key: str) -> str:
    """The reader-facing name of an implementation column value."""
    try:
        return IMPLEMENTATIONS[key]
    except KeyError:
        raise Undescribed(f"no description for implementation {key!r}") from None


#: Scenario descriptions that one study scopes, by ``(slug, scenario)``. A study whose
#: recorded scenario key another study already describes names its own law here.
STUDY_SCENARIOS: dict[tuple[str, str], str] = {}


def scenario(key: str, *, slug: str | None = None) -> str:
    """The law a scenario samples, read from the study's own entry first."""
    if slug is not None and (slug, key) in STUDY_SCENARIOS:
        return STUDY_SCENARIOS[slug, key]
    try:
        return SCENARIOS[key]
    except KeyError:
        raise Undescribed(f"no description for scenario {key!r}") from None


#: Estimand descriptions that one study scopes, by ``(slug, estimand)``.  A study whose row key
#: another study already describes, such as ``ate_lower`` at another strength, names its own
#: reading here.
STUDY_ESTIMANDS: dict[tuple[str, str], str] = {}


def estimand(key: str, *, outcome_kind: str = "absorbing", slug: str | None = None) -> str:
    """What an estimand key names, including a bracketed longitudinal regimen.

    ``outcome_kind`` is the study record's declaration.  It decides the wording of a
    horizon-indexed contrast, which reads the same on a survival and a repeated outcome.
    ``slug`` selects the study's own entry in :data:`STUDY_ESTIMANDS` first.
    """
    if slug is not None and (slug, key) in STUDY_ESTIMANDS:
        return STUDY_ESTIMANDS[slug, key]
    if slug in LONG_HORIZON_SLUGS:
        return _long_horizon_estimand(key)
    stratum = _STRATUM.match(key)
    if stratum is not None:
        base = estimand(stratum.group("base"), outcome_kind=outcome_kind)
        return f"{base}, in stratum {stratum.group('stratum')}"
    match = _PARAMETERISED.match(key)
    if match is None:
        try:
            return ESTIMANDS[key]
        except KeyError:
            raise Undescribed(f"no description for estimand {key!r}") from None
    name, argument = match.group("name"), match.group("argument")
    if name == "blip":
        treatment, level, feature = argument.split(":")
        words = f"blip of treatment {treatment}"
        words += " per unit dose" if level == "dose" else f" at level {float(level):g}"
        return words if feature == "intercept" else f"{words}, coefficient of {feature}"
    if name == "ey":
        return f"counterfactual mean under treatment arm {argument!r}"
    if name in {"par", "paf"}:
        return f"{ESTIMANDS[name]}, natural course versus reference arm {argument!r}"
    if name in {"ate", "rr", "or"}:
        contrast = argument.replace(" vs ", " versus ")
        if name == "ate":
            return f"difference in counterfactual means, {contrast}"
        ratio = "risk ratio" if name == "rr" else "odds ratio"
        return f"marginal {ratio}, {contrast}, reported on the log scale"
    if name in {"msm", "msm_regimen"}:
        try:
            term = TERMS[argument]
        except KeyError:
            raise Undescribed(f"no description for MSM term {argument!r}") from None
        construction = "point-treatment" if name == "msm" else "longitudinal regimen"
        return f"{construction} MSM projection {term}"
    if name not in PARAMETERISED:
        raise Undescribed(f"no description for parameterised estimand {name!r}")
    parameter = PARAMETERISED[name]
    # ``ey_regime`` and ``ey_policy`` are point-treatment parameters, ``ey_regimen`` the
    # longitudinal one.
    point = name in {"ey_regime", "ate_regime", "ey_policy", "ate_policy"}
    if _HORIZON not in argument:
        return f"{parameter} {regimen(argument, point=point)}"
    # Two constructions index a regimen mean by horizon, and the bracket is what tells them
    # apart.  A competing-risk key carries a cause beside the plan --
    # ``ate_regimen[always vs never, relapse @ t=2]`` -- and a single-event key does not.
    # Cumulative *incidence* and cumulative *risk* are different parameters, so each gets its
    # own wording rather than inheriting the other's.
    #
    # This reads the notation.  What actually settles it is the study's declared
    # ``outcome_kind``, and that is out of reach here: this function is handed a key, not a
    # record.  The notation is sufficient while these two constructions are the only ones that
    # index by horizon.  A third would need its own infix, or this function would need the
    # record -- it must not be added by widening one of the two branches below.  The repeated
    # outcome is that third construction, and the record's ``outcome_kind`` settles it.
    if _CAUSE in argument:
        plan_and_cause, horizon = argument.rsplit(_HORIZON, 1)
        plan, cause = plan_and_cause.rsplit(_CAUSE, 1)
        if name == "cif_regimen":
            incidence = f"cumulative incidence of {cause} under the plan"
        elif name == "ate_regimen":
            incidence = f"difference in cumulative incidence of {cause} between the plans"
        else:
            raise Undescribed(
                f"{key!r} carries a cause as well as a horizon, so it is a cumulative "
                f"incidence; {name!r} has no cause-specific description"
            )
        return f"{incidence} {regimen(plan)} at horizon t = {horizon}"
    if outcome_kind == "repeated":
        if name not in {"ey_regimen", "ate_regimen"}:
            raise Undescribed(f"{key!r} is not a parameter of a repeated outcome")
        plan, horizon = argument.rsplit(_HORIZON, 1)
        mean = (
            "mean of the repeated outcome under the plan"
            if name == "ey_regimen"
            else "difference in the mean of the repeated outcome between the plans"
        )
        return f"{mean} {_repeated_plans(plan)} at horizon t = {horizon}"
    if name == "ate_regimen":
        parameter = "difference in cumulative risk between the plans"
    return f"{parameter} {regimen(argument, point=point)}"


def _repeated_plans(argument: str) -> str:
    """A plan or a contrast of two plans of the repeated-outcome study, in words."""
    labels = argument.split(" vs ", 1)
    try:
        words = [REPEATED_REGIMENS[label] for label in labels]
    except KeyError:
        raise Undescribed(f"no description for repeated-outcome plan {argument!r}") from None
    if len(words) == 1:
        return words[0]
    return f'"{words[0]}" against "{words[1]}"'


def regimen(argument: str, *, point: bool = False) -> str:
    """A regimen label, or a contrast written as one label against another.

    Parameters
    ----------
    argument : str
        The bracketed half of an estimand key, which may be one label or ``"a vs b"``.
    point : bool, optional
        Whether the parameter is the point-treatment one. A label listed in
        :data:`POINT_REGIMENS` reads differently there.

    Returns
    -------
    str
        The label in words.
    """
    if _HORIZON in argument:
        label, horizon = argument.rsplit(_HORIZON, 1)
        return f"{regimen(label, point=point)} at horizon t = {horizon}"
    if " vs " in argument:
        treated, reference = argument.split(" vs ", 1)
        treated_words = regimen(treated, point=point)
        reference_words = regimen(reference, point=point)
        return f'"{treated_words}" against "{reference_words}"'
    if point and argument in POINT_REGIMENS:
        return POINT_REGIMENS[argument]
    try:
        return REGIMENS[argument]
    except KeyError:
        raise Undescribed(f"no description for regimen {argument!r}") from None


def claim(family: str) -> str:
    """The property a family tests."""
    try:
        return PROPERTIES[family]
    except KeyError:
        raise Undescribed(f"no description for property family {family!r}") from None


def cell(
    family: str,
    key: str,
    *,
    exact_efficiency: bool = False,
    role: str | None = None,
    nuisance_count: int = 2,
    response_nuisance: bool = False,
    slug: str | None = None,
) -> tuple[str, str]:
    """What a property cell configures, and what its verdict requires.

    The arm prefix a longitudinal study puts on a cell name selects the plan rather than the
    configuration, so it is stripped and reported beside the shared description.
    """
    if slug in LONG_HORIZON_SLUGS:
        return _long_horizon_cell(family, key, role, slug)
    arm = _ARM.match(key)
    base = arm.group("cell") if arm else key
    term = _TERM.match(base)
    if term is not None:
        base = term.group("cell")
    # A contraction ladder names one configuration at three sizes, so the size is a suffix on
    # a shared description rather than three near-identical entries.  Stripped the same way
    # the arm prefix is, and reattached below, so a rung says which size it is.
    size = _SIZE.match(base) if family in _LADDER_FAMILIES else None
    if size is not None:
        base = size.group("cell")
    scoped = STUDY_ARM_CELLS.get((slug, family, arm.group("arm"), base)) if arm and slug else None
    if slug is not None and (slug, family, key) in STUDY_CELLS:
        return STUDY_CELLS[slug, family, key]
    try:
        tested, required = (
            scoped
            or (ARM_CELLS.get((family, arm.group("arm"), base)) if arm else None)
            or CELLS[family, base]
        )
    except KeyError:
        raise Undescribed(f"no description for cell {key!r} of {family!r}") from None
    if size is not None:
        tested = f"{tested}, at n = {int(size.group('size')):,}"
    if family == "interval_calibration" and base == "correctly_specified" and scoped is None:
        if nuisance_count == 2:
            tested = "both nuisances are correctly specified"
        else:
            words = {3: "three", 4: "four"}
            count = words.get(nuisance_count, str(nuisance_count))
            tested = f"all {count} required nuisance functions are correctly specified"
    if family == "double_robustness" and base == "both_correct" and response_nuisance:
        tested = "both the outcome regression and the outcome-response mechanism are correct"
    if family == "interval_calibration" and base == "correctly_specified" and exact_efficiency:
        tested += " with an independently computed efficiency bound"
        required += ", with both efficiency-ratio intervals inside their bands"
    if (
        family == "interval_calibration"
        and base == "noise_control"
        and not exact_efficiency
        and scoped is None
    ):
        tested = "a declared scale of independent noise is added to each estimate"
        required = "the SE-ratio interval must fall below the calibration band"
    if family in UNION_MODEL_FAMILIES and family != "double_robustness":
        low, high = UNION_MODEL_SE_BAND
        required += f", SE ratio must remain between {low} and {high}"
    if family == "targeting_necessity" and arm is not None:
        if arm.group("arm") == "mechanism":
            tested = (
                "the treatment mechanism is fluctuated after outcome targeting"
                if base == "targeted"
                else "the identical targeted outcome regression is evaluated at the unfluctuated mechanism"
            )
        elif arm.group("arm") == "outcome":
            tested = (
                "the outcome regression is fluctuated before the incremental target is evaluated"
                if base == "targeted"
                else "the identical targeted mechanism is evaluated with the initial outcome regression"
            )
    if family == "root_n_and_efficiency" and base in {"n_500", "n_1000", "n_24000"}:
        # The smallest rung is a positive cell in some studies and a retained small-sample
        # control in others, and the two are held to opposite rules.  Publishing one rule
        # beside the other role's verdict is the failure this branch exists to prevent, so an
        # unrecognised role raises rather than printing something true of neither.
        if role == "positive":
            required = "bias inside the margin, coverage clears the floor, SE ratio inside the band"
        elif role == "control":
            required = "coverage interval lies below nominal or clears the declared floor"
        else:
            raise Undescribed(
                f"cell {key!r} of {family!r} needs role='positive' or role='control'; "
                f"{role!r} selects neither, and the two rules are not interchangeable"
            )
    if arm is not None:
        words = STUDY_ARMS.get((slug, arm.group("arm"))) if slug else None
        tested = f"{words or ARMS[arm.group('arm')]}: {tested}"
    if term is not None:
        tested = f"{TERMS[term.group('term')]}: {tested}"
    return tested, required


#: The ``few_cluster_reference`` cells of ``clustered-few-cluster-tmle``: one entry per fit,
#: size law, cluster count and arm, composed forward from the four parts.
#: Mirrored from ``tests.studies.clustered_few_cluster_tmle.CLUSTER_COUNTS``, which this module
#: cannot import (descriptions stay out of every study's hashed module list).
#: ``tests/unit/test_clustered_unequal_study.py`` pins the two equal.
_FEW_CLUSTER_COUNTS = (10, 20, 30)
_FEW_CLUSTER_FITS = {
    "tmle_crossfit": "stacked CV-TMLE",
    "tmle_cv_evaluation": "fold-evaluated CV-TMLE",
    "tmle_in_sample": "in-sample TMLE",
    "drtmle_crossfit": "cross-fitted DR-TMLE",
    "ltmle_in_sample": "in-sample LTMLE on one node",
}
_FEW_CLUSTER_SIZES = {
    "equal10": "clusters of 10 rows",
    "unequal_informative": "clusters of size uniform on 2 to 18, the size in the outcome",
}
_FEW_CLUSTER_ARMS = {
    "t_reference": (
        "the reported interval, t with J - 2 degrees of freedom, or J - V for the "
        "fold-evaluated fit",
        "exact coverage lower bound clears the floor, bias inside the margin",
    ),
    "iid_t_control": (
        "the same point and t quantile with the IID row standard error",
        "the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper "
        "endpoint below 0.80, and the paired t_reference arm's SE-ratio upper endpoint is at "
        "most 1.20",
    ),
    "normal_reference": (
        "the cluster-robust standard error with the normal quantile",
        "reported only",
    ),
    "t_j_minus_2_reference": (
        "the fold-evaluated standard error with t at J - 2 degrees of freedom",
        "reported only",
    ),
}
CELLS.update(
    {
        (
            "few_cluster_reference",
            f"{fit}__{sizes}__j{clusters}__{arm}",
        ): (
            f"{fit_text}, {clusters} {size_text}: {arm_text}",
            required,
        )
        for fit, fit_text in _FEW_CLUSTER_FITS.items()
        for sizes, size_text in _FEW_CLUSTER_SIZES.items()
        for clusters in _FEW_CLUSTER_COUNTS
        for arm, (arm_text, required) in _FEW_CLUSTER_ARMS.items()
        if arm != "t_j_minus_2_reference" or fit == "tmle_cv_evaluation"
        if fit != "ltmle_in_sample" or clusters >= 20
        # ``cv_evaluation=True`` refuses clusters of unequal size (Fix-4).
        if (fit, sizes) != ("tmle_cv_evaluation", "unequal_informative")
    }
)


#: The ``few_cluster_reference`` cells of ``few-cluster-cross-fitted-ltmle``. Mirrored from
#: ``tests.studies.few_cluster_crossfit_ltmle``; ``tests/unit/test_clustered_crossfit_ltmle_design.py``
#: pins the two equal.
_CROSSFIT_FEW_CLUSTER_COUNTS = (20, 30)
_CROSSFIT_FEW_CLUSTER_SIZES = {
    "equal40": "clusters of 40 rows",
    "unequal40": "clusters of size uniform on 10 to 70",
}
# ``ltmle_crossfit`` is an arm prefix of :data:`ARMS`, so ``cell`` strips it and reads these by
# ``(family, arm, rest)``; the arm text is printed before each description.
ARM_CELLS.update(
    {
        ("few_cluster_reference", "ltmle_crossfit", f"{sizes}__j{clusters}__{arm}"): (
            f"with id= and five whole-cluster folds, {clusters} {size_text}: {arm_text}",
            required,
        )
        for sizes, size_text in _CROSSFIT_FEW_CLUSTER_SIZES.items()
        for clusters in _CROSSFIT_FEW_CLUSTER_COUNTS
        for arm, (arm_text, required) in _FEW_CLUSTER_ARMS.items()
        if arm != "t_j_minus_2_reference"
    }
)

#: ``longitudinal-mtp`` reads its mechanism-only arms at 320 oracle bins.  With the outcome
#: regressions wrong, the binned density's error enters the bias at first order: 0.54 to 0.60
#: standardized at 80 bins, 0.21 to 0.24 at 160 (100 draws of 8,000 rows).  These cells
#: therefore witness the targeting with a nearly exact ratio, not the shipped default density.
ARM_CELLS[("double_robustness", "up", "mechanism_correct")] = (
    "only the mechanisms are correctly specified, read from 320 oracle bins so the binned "
    "density's own first-order error stays below the margin",
    "bias interval inside the equivalence margin, with the reported standard error "
    "on the scale of the empirical spread",
)
ARM_CELLS[("targeting_necessity", "up", "targeted")] = (
    "the targeted fit with only the mechanisms correct, at 320 oracle bins",
    "bias interval inside the equivalence margin",
)
ARM_CELLS[("inverse_necessity", "history", "declared_inverse")] = (
    "the density ratio reads each piece at its declared inverse, at 320 oracle bins",
    "bias interval inside the equivalence margin",
)
ARM_CELLS[("inverse_necessity", "history", "inverse_dropped_control")] = (
    "the same fit reads each moving piece at the dose itself, at 320 oracle bins",
    "bias interval must fall entirely outside the margin",
)
ARM_CELLS[("interval_calibration", "classifier_route", "correctly_specified")] = (
    "the ratio by stacked classification, with a logistic model on the true log ratio, so the "
    "classifier is correctly specified",
    "SE ratio and coverage intervals both inside their calibration bands",
)


#: The cells of ``longitudinal-incremental`` and ``longitudinal-incremental-dropout`` (X19)
#: that no other study shares.  The arm prefix names the plan (:data:`ARMS`).
CELLS.update(
    {
        ("mechanism_term_necessity", "full_eif"): (
            "the reported standard error from the full influence curve",
            "the SE-ratio interval inside the efficiency-ratio band",
        ),
        ("mechanism_term_necessity", "mechanism_term_dropped"): (
            "the same estimates with the treatment-mechanism term, on the outcome's own scale, "
            "removed from the curve",
            "the SE-ratio interval must fall below the calibration band",
        ),
        ("single_robustness", "mechanism_correct__n_48000"): (
            "cell-mean treatment mechanism and linear outcome regressions, at n = 48,000",
            "bias inside the margin at n = 48,000 and at n = 96,000",
        ),
        ("single_robustness", "mechanism_correct__n_96000"): (
            "cell-mean treatment mechanism and linear outcome regressions, at n = 96,000",
            "bias inside the margin at n = 48,000 and at n = 96,000",
        ),
        ("single_robustness", "mechanism_constant"): (
            "constant treatment mechanism and cell-mean outcome regressions, beside the "
            "exact-law limit",
            "reported only",
        ),
        ("targeting_necessity", "one_step"): (
            "the one-step estimate with linear outcome regressions",
            "bias inside the margin",
        ),
        ("targeting_necessity", "plug_in"): (
            "the mean of the first-node regression before the correction, on the same fits",
            "bias interval outside the margin",
        ),
        ("mechanism_term_necessity", "binary_blip"): (
            "the same estimates with the mechanism term read from the first two levels only",
            "the SE-ratio interval must fall below the calibration band",
        ),
        ("single_robustness", "mechanism_correct__n_8000"): (
            "cell-frequency treatment mechanism and a constant outcome regression, at n = 8,000",
            "bias inside the margin at n = 8,000 and at n = 16,000",
        ),
        ("single_robustness", "mechanism_correct__n_16000"): (
            "cell-frequency treatment mechanism and a constant outcome regression, at n = 16,000",
            "bias inside the margin at n = 8,000 and at n = 16,000",
        ),
        ("in_sample_fit", "one_fold"): (
            "the same histories fitted with one fold, beside the exact-law truth",
            "reported only",
        ),
        ("mechanism_targeting", "mechanism_targeted"): (
            "the treatment mechanism is tilted along the T_a mechanism score by 2 / sqrt(n), "
            "then the full targeting runs",
            "bias inside the margin and the SE-ratio interval inside the efficiency-ratio band",
        ),
        ("mechanism_targeting", "outcome_targeted_only"): (
            "the same tilted mechanism with the outcome fluctuation alone",
            "bias interval must fall above zero and entirely outside the margin",
        ),
        ("censoring_complete_case", "complete_case"): (
            "a fit to the rows that never drop out, without a censoring model, beside the "
            "exact-law limit",
            "reported only",
        ),
    }
)


#: The ``sequential_double_robustness`` cells of ``longitudinal-sdr``: one pattern of wrong
#: nuisances per node, at two sizes, and at a third for the exact-ratio pair.  Mirrored from
#: ``tests.studies.longitudinal_sdr_properties.PATTERN_NUISANCES`` and the sizes of
#: ``tests.studies.canonical_longitudinal_sdr.SDR_PATTERN_SIZES``.
_SDR_PATTERNS = {
    "both_correct": (
        "every outcome regression and mechanism is correct",
        "bias inside the margin, SE ratio inside the union-model band, coverage clears the floor",
    ),
    "P_C": (
        "both mechanisms are correct and both outcome regressions are wrong",
        "bias inside the margin, SE ratio inside the union-model band, coverage clears the floor",
    ),
    "P_A": (
        "both outcome regressions are correct and both mechanisms are wrong",
        "absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio "
        "inside the union-model band",
    ),
    "P_B": (
        "node 1 outcome regression wrong, node 2 mechanism wrong",
        "absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio "
        "inside the union-model band",
    ),
    "P_D": (
        "node 1 mechanism wrong, node 2 outcome regression wrong, the pattern LTMLE misses",
        "absolute bias + 2 MCSE at n = 8,000 below 0.01 and below its value at n = 2,000, SE ratio "
        "inside the union-model band",
    ),
}
#: The exact-ratio patterns at n = 2,000, below twice the tail size of the contrast, where the
#: coverage clause reports.
_SDR_BELOW_TAIL_SIZE = (
    "bias inside the margin, SE ratio inside the union-model band; coverage clears the floor, "
    "a reporting clause because n is below twice the tail size of the contrast"
)
CELLS.update(
    {
        ("sequential_double_robustness", f"{pattern}__n_{size}"): (
            f"{tested}, at n = {size:,}",
            _SDR_BELOW_TAIL_SIZE
            if pattern in {"both_correct", "P_C"} and size == 2_000
            else required,
        )
        for pattern, (tested, required) in _SDR_PATTERNS.items()
        for size in (
            (2_000, 4_800, 8_000) if pattern in {"both_correct", "P_C"} else (2_000, 8_000)
        )
    }
)
CELLS.update(
    {
        ("sequential_double_robustness", "node2_both_wrong_control"): (
            "SDR with the outcome regression and the mechanism both wrong at node 2",
            "bias interval at least 3 empirical standard deviations from zero, SE ratio inside "
            "the union-model band",
        ),
        ("sequential_double_robustness", "ltmle_P_D_control"): (
            "LTMLE in pattern P_D, where its recursion needs the node 2 outcome regression",
            "bias interval at least 3 empirical standard deviations from zero, SE ratio inside "
            "the union-model band",
        ),
        ("crossfit_overfitting", "cross_fitted_sdr"): (
            "five-fold SDR with fully grown outcome trees and the known mechanism",
            "SE ratio clears the overfitting floor and stays inside the sanity band",
        ),
        ("construction_diagnostic", "stitched_cross_fit"): (
            "the stitched construction: each row's node 2 transform comes from the fold that "
            "holds it out, and node 1 regresses the stitched transforms",
            "reported only",
        ),
        ("construction_diagnostic", "estimated_flexible_mechanism"): (
            "the shipped construction with a tree mechanism estimated in each fold, under the "
            "default bounds (0.01, 1)",
            "reported only",
        ),
        ("sdr_tmle_agreement", "static"): (
            "the absolute difference of SDR and LTMLE over the SE of SDR, for always against never, "
            "on the calibration draws",
            "reported only",
        ),
        ("clustered_calibration", "known_ratio"): (
            "grouped folds, the known ratio and GLM outcome regressions",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        ("weighted_calibration", "correctly_specified"): (
            "every nuisance is correct; no efficiency ratio is claimed (RM18-fixed-weights)",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        ("weighted_calibration", "shrunken_se_control"): (
            "the reported standard errors are multiplied by a declared factor below one",
            "the SE-ratio interval must fall below the calibration band",
        ),
        ("weighted_calibration", "noise_control"): (
            "one efficiency-bound unit of independent noise is added to each estimate",
            "the SE-ratio interval must fall below the calibration band",
        ),
        ("clustered_calibration", "shrunken_se_control"): (
            "the reported standard errors are multiplied by a declared factor below one",
            "the SE-ratio interval must fall below the calibration band",
        ),
        ("clustered_calibration", "noise_control"): (
            "a declared scale of independent noise is added to each estimate",
            "the SE-ratio interval must fall below the calibration band",
        ),
    }
)
#: The weighted positive at n = 2,000 is below twice the tail size of the weighted contrast, so
#: both of its Wald clauses report; its twin at n = 2,400 gates them.
STUDY_ARM_CELLS[
    ("longitudinal-sdr", "weighted_calibration", "selection_weighted", "correctly_specified")
] = (
    CELLS["weighted_calibration", "correctly_specified"][0],
    "SE ratio and coverage intervals both inside their calibration bands, reporting clauses "
    "because n is below twice the tail size of the contrast",
)


# ------------------------------------------------------------------ sequential-baselines
IMPLEMENTATIONS["cleverly-sequential-baselines"] = (
    "`cleverly` sequential g-computation (ICE) and sequential IPW, Hajek and Horvitz-Thompson, "
    "with GLM nuisances"
)
SCENARIOS.update(
    {
        **{
            f"d2_{estimator}": f"law D2: two nodes, a three-arm second node, censoring; {words}"
            for estimator, words in _BASELINE_ESTIMATORS.items()
        },
        **{
            f"g_{estimator}": f"law G: three nodes, a continuous outcome, censoring; {words}"
            for estimator, words in _BASELINE_ESTIMATORS.items()
        },
    }
)
REGIMENS.update(
    {
        "static_12": "assign arm 1 first, then arm 2",
        "static_00": "assign arm 0 at both times",
        "policy": "assign arm 1 first, then draw the arm from the known policy (0.2, 0.3, 0.5)",
        "treat_all": "treat at each of the three times",
        "treat_none": "treat at none of the three times",
        "down": "lower each dose by 0.5 where the result stays in its conditional support",
    }
)
PROPERTIES.update(
    {
        "misspecification_control": (
            "with every main-terms GLM wrong, the interval covers the misspecified limit, so the "
            "calibration rule fails"
        ),
        "fixed_mechanism_se": (
            "the IPW standard error that treats the fitted mechanism as known, against the "
            "empirical spread"
        ),
        "first_node_se": (
            "the ICE standard error of the first-node term alone, against the empirical spread"
        ),
        "adaptive_learners": (
            "points with the default learner library, reported without an interval"
        ),
    }
)
CELLS.update(
    {
        ("misspecification_control", "main_terms"): (
            "main-terms GLM outcome regressions and mechanisms on law X, where both are wrong",
            "declared red: the calibration rule must fail",
        ),
        ("fixed_mechanism_se", "fixed_mechanism"): (
            "the mechanism is fitted, and the standard error omits its estimation term",
            "where gated, the SE-ratio interval must rise above the calibration band; "
            "otherwise reported",
        ),
        ("first_node_se", "first_node"): (
            "the spread of the first-node term alone, without the later chain terms",
            "the SE-ratio interval must fall below the calibration band",
        ),
        **{
            ("adaptive_learners", f"n_{size}"): (
                f"the default learner library on law X, at n = {size:,}",
                "reported only",
            )
            for size in (1_000,)
        },
    }
)


# ------------------------------------------------------------- structural-nested-mean
IMPLEMENTATIONS["cleverly-structural-nested-mean"] = (
    "`cleverly` structural nested mean model, g-estimation with GLM nuisances (a shallow "
    "booster on law N)"
)
IMPLEMENTATIONS["econml"] = (
    "EconML 0.17.0 `DynamicDML`, full-history state, the subject's folds and `GLM` design"
)
ESTIMANDS["ey_reference"] = "mean outcome with every treatment at its reference level"
SCENARIOS.update(
    {
        "s2": "law S2: two binary nodes, a constant blip at each node",
        "s3": "law S3: three binary nodes with a path from each treatment to the later ones",
        "k": "law K: two nodes of three levels with unequal level effects",
        "c": "law C: two doses on -1, 0, 1, every conditional mean linear in the history",
        "h": "law H: blip features of the baseline at node 1 and of the baseline and the past "
        "treatment at node 2",
        "p": "law P: the second blip depends on the first treatment",
        "m": "law M: the second treatment and the outcome read the first covariate",
        "l": "law L: the second blip depends on the second covariate, which the feature declares",
        "n": "law N: nonlinear nuisances on a nine-point baseline, fitted by a shallow booster",
        "s2w": "law S2 with the known weight 0.5 + 1.5 W, target the reweighted population",
        "s2c": "law S2 in clusters of ten that share the baseline and an outcome intercept",
    }
)
# -------------------------------------------------------------- structural-nested-mean-repeated
IMPLEMENTATIONS["cleverly-structural-nested-mean-repeated"] = (
    "`cleverly` structural nested mean model, g-estimation with GLM nuisances, two outer folds "
    "and the median of eleven drawn splits (one five-fold split on the `_k5` cells)"
)
PROPERTIES["split_variance_witness"] = (
    "the repeated fit's interval against two of its parts: whether the calibration rule sees a "
    "collapsed split variance, and what the first split alone and the median without its spread "
    "term report"
)
_SPLIT_WITNESSES = {
    "indep": (
        "the median point with variance median(s_r^2) / 11, as if the eleven splits were "
        "independent samples",
        "the 99% SE-ratio interval must lie wholly below the calibration band (a must-fail "
        "witness: the row passes when the rule rejects it)",
    ),
    "draw0": (
        "the first split's own estimate and interval, as one two-fold split would report them",
        "reported only",
    ),
    "nospread": (
        "the median point with variance median(s_r^2), without the spread of the split estimates",
        "reported only",
    ),
}
CELLS.update(
    {
        ("split_variance_witness", f"{prefix}{name}"): (
            f"{tested}{suffix}",
            required,
        )
        for name, (tested, required) in _SPLIT_WITNESSES.items()
        for prefix, suffix in (
            ("", ", at n = 2,000"),
            ("n_500_", ", ladder rung n = 500"),
            ("n_2000_", ", ladder rung n = 2,000"),
            ("n_8000_", ", ladder rung n = 8,000"),
        )
    }
)
# -------------------------------------------------------------------- parametric-gformula
IMPLEMENTATIONS["cleverly-parametric-gformula"] = (
    "`cleverly` parametric g-formula (NICE), a forward simulation of node-specific GLMs"
)
SCENARIOS.update(
    {
        "g1_nice": (
            "law G1: three nodes, a binary covariate, censoring and a binary end-of-study outcome"
        ),
        "g2_nice": (
            "law G2: three nodes, a Gaussian then a binary covariate per node and a continuous "
            "outcome"
        ),
        "g3_nice": ("law G3: four nodes, a binary covariate, censoring and two competing causes"),
        "g4_nice": (
            "law G4: three nodes, a Gaussian covariate and a continuous dose per node, and a "
            "continuous outcome"
        ),
        "g5_nice": (
            "law G5: three nodes, a binary and a three-level categorical covariate, a binary "
            "treatment and a continuous outcome"
        ),
    }
)
REGIMENS.update(
    {
        "r00": "assign no treatment at both nodes",
        "r11": "assign treatment at both nodes",
        "r10": "assign treatment at the first node only",
        "r01": "assign treatment at the second node only",
        "r000": "assign no treatment at the three nodes",
        "r111": "assign treatment at the three nodes",
        "r101": "assign treatment at the first and third nodes only",
        "r12": "assign level 1 at the first node and level 2 at the second",
        "r21": "assign level 2 at the first node and level 1 at the second",
        "dose0": "assign dose 0 at both nodes",
        "dose_mid": "assign dose 0.5 at the first node and 0.25 at the second",
        "dose_high": "assign dose 1 at the first node and -0.5 at the second",
        "treat_all_4": "treat at each of the four times",
        "treat_none_4": "treat at none of the four times",
        "policy_b": "treat with probability 0.3 + 0.4 B_t at each of the three times",
        "shift_half": "add 0.5 to the dose at each of the three times",
        "dose_half": "assign the fixed dose 0.5 at each of the three times",
        "rule_dose": "assign the dose 0.5 + 0.5 L_t at each of the three times",
    }
)
PROPERTIES["blip_feature_control"] = (
    "with a blip feature missing, the regimen estimates move off the g-formula truth, and the "
    "bias interval shows it"
)
PROPERTIES["positivity_reporting"] = (
    "the bias, coverage and SE ratio of the structural estimator when some treatment "
    "probabilities reach 0.05 and 0.94, reported rather than gated"
)
PROPERTIES["unclustered_se"] = (
    "the standard error that ignores the cluster column, against the empirical spread"
)
CELLS.update(
    {
        ("blip_feature_control", "too_few_features"): (
            "the structural fit with the second-node blip feature the law needs left out",
            "the bias interval must lie beyond the margin on the side of the computed gap",
        ),
        ("warning_rate", "model_check"): (
            "the structural model check against the nonparametric contrasts, with the "
            "structural model correct; the rejection rate is published beside the verdict, and on "
            "the sparse-positivity law the covariance has few degrees of freedom, so the check "
            "can reject above its nominal level there",
            "rejection upper bound at or below the type-I ceiling",
        ),
        ("power", "model_check"): (
            "the same check on a law whose second blip reads a covariate the structural "
            "model omits",
            "rejection lower bound clears the minimum power",
        ),
        ("positivity_reporting", "weak_positivity"): (
            "the structural fit on a law with weak positivity, correct blip features",
            "reported with no verdict",
        ),
        ("unclustered_se", "unclustered"): (
            "the fit without the cluster column, on the clustered draws",
            "the gated cells `s2c_ey0` and `s2c_ey_r11` need the SE-ratio interval below the "
            "calibration band, and the result column reads reported; the other cells state no "
            "verdict",
        ),
    }
)
PROPERTIES.update(
    {
        "monte_carlo_accounting": (
            "with one simulated history per unit, the interval that includes the simulation "
            "error is calibrated, and a curve without that term is too narrow"
        ),
        "ice_necessity": (
            "the main-terms ICE fit is biased where the parametric g-formula is not, on the "
            "same draws"
        ),
        "ice_reported": (
            "the main-terms ICE fit beside the parametric g-formula on the same draws, reported "
            "without a verdict"
        ),
        "shared_target": (
            "the targeted estimator beside the parametric g-formula on the same draws, reported "
            "without a verdict"
        ),
        "extrapolation_report": (
            "a main-terms fit extrapolates to a fixed dose where the outcome has a quadratic "
            "dose term, reported without a verdict"
        ),
    }
)
CELLS.update(
    {
        ("monte_carlo_accounting", "n_draws_1"): (
            "one simulated history per unit behind the estimate",
            "bias inside the margin, SE-ratio and coverage intervals inside their calibration "
            "bands",
        ),
        ("monte_carlo_accounting", "mc_removed"): (
            "the estimate of the one-history fit, with the standard error of an independent fit "
            "of 500 histories per unit, so the simulation term is absent from the curve",
            "reported only: the SE-ratio interval, with no verdict",
        ),
        ("ice_necessity", "nice"): (
            "the parametric g-formula with main-terms models",
            "bias inside the margin",
        ),
        ("ice_necessity", "ice"): (
            "the main-terms ICE fit on the same draws",
            "bias outside the margin, and displaced from the parametric g-formula by the "
            "declared threshold",
        ),
        ("ice_reported", "nice"): (
            "the parametric g-formula with main-terms models",
            "reported only",
        ),
        ("ice_reported", "ice"): ("the main-terms ICE fit on the same draws", "reported only"),
        ("shared_target", "nice"): (
            "the parametric g-formula with main-terms models",
            "reported only",
        ),
        ("shared_target", "ltmle"): (
            "`LTMLE` with GLM nuisances on the same draws, which targets the same parameter; a "
            "replicate whose cumulative bound withholds inference (`truncated_cumulative_plugin`) "
            "contributes its plug-in interval, a diagnostic, and the cell prints how many withheld "
            "and the coverage of the shown replicates alone",
            "reported only",
        ),
        ("shared_target", "ipsi"): (
            "`IPSI` with GLM nuisances on the same draws, which targets the same parameter",
            "reported only",
        ),
        ("extrapolation_report", "main_terms"): (
            "a main-terms model of a law with a quadratic dose term, fitted and extrapolated to "
            "a fixed dose",
            "reported only",
        ),
    }
)


# ``survival-node-bounds`` (X33): a point-treatment survival law with five visits and node bounds.
SCENARIOS.update(
    {
        "mean_model": (
            "point-treatment survival law with five visits, binary arm and two binary baseline "
            "covariates; the iterated-mean fit, every node bounded"
        ),
        "hazard_model": (
            "the same law; the pooled-hazard fit with per-horizon targeting, every node's hazard "
            "bounded"
        ),
    }
)
PROPERTIES.update(
    {
        "reported_calibration": (
            "the bounded fits' intervals for the parameters the bounds do not gate, reported "
            "without a verdict"
        ),
        "binding_witness": (
            "the declared bounds bind: the unbounded fit leaves them on at least half of the "
            "draws, and the bounded estimates differ from the unbounded ones on at least half"
        ),
        "unbounded_fit": (
            "the same fits without node bounds on the same draws, with the RMSE of the bounded "
            "and unbounded fits side by side, reported without a verdict"
        ),
        "bound_necessity": (
            "bounds that exclude the truth bias the bounded estimate beyond the margin, and valid "
            "bounds do not"
        ),
    }
)
CELLS.update(
    {
        ("reported_calibration", "reported"): (
            "the bounded fit on the draws of the calibration cells, for a parameter the bounds "
            "do not gate",
            "reported with no verdict",
        ),
        ("binding_witness", "binding"): (
            "the share of draws on which the unbounded fit leaves the valid bounds on a node "
            "follower, and the share on which the bounded and unbounded estimates of the risk "
            "by visit 5 under arm 1 or of the risk difference differ by more than 1e-4",
            "both shares at least one half for the iterated-mean fit; the hazard fit reports "
            "its shares without a verdict",
        ),
        ("unbounded_fit", "unbounded"): (
            "the identical fit with no node bounds, on the draws of the calibration cells",
            "reported with no verdict",
        ),
        ("bound_necessity", "valid_bounds"): (
            "the valid bounds, a saturated outcome regression and an intercept-only treatment "
            "mechanism",
            "bias interval must fall inside the margin",
        ),
        ("bound_necessity", "excluding_bound"): (
            "the upper bound at every node lowered to half the way from the arm-1 follower mean "
            "of the true iterated mean to its largest value, so it excludes the truth in the "
            "high-risk covariate cells",
            "the displacement from the valid-bounds fit must reach one quarter of the "
            "valid-bounds standard deviation, and the bias interval must fall beyond the margin",
        ),
    }
)


# ------------------------------------------------------------------------- adaptive-iptw (X21)
#: ``p_ey0`` is an arm of another study with another reading.
STUDY_ARMS[("adaptive-iptw", "p_ey0")] = "arm-0 mean"

IMPLEMENTATIONS["adaptive_iptw"] = (
    "`cleverly` `AdaptiveIPTW`, the Horvitz-Thompson mean with a targeted propensity"
)
SCENARIOS["known_arms"] = (
    "effect-modified two-arm law with a continuous and a binary covariate; the cross-fitted "
    "targeted fit of the arm means and the ATE with the treatment mechanism declared known"
)

PROPERTIES.update(
    {
        "bias": (
            "the point estimate of the fit is unbiased in the unit of its own spread: the "
            "standardized bias lies inside the margin where the learner is consistent for the "
            "mechanism, and outside it where the learner is not"
        ),
        "root_n_points": (
            "the estimate under a mechanism that converges at the cube-root rate keeps a "
            "standardized bias inside the margin at each of three sizes"
        ),
        "spread": (
            "the plug-in standard error divided by the empirical spread of the estimates, "
            "reported without a verdict"
        ),
    }
)


def _adaptive_cells() -> None:
    """The cells of ``adaptive-iptw`` that no other study shares.

    A cell name is ``<key label>__<configuration>``.  The key label is an arm of :data:`ARMS`,
    so :func:`cell` reads the configuration here, and prints the key beside it.  A
    configuration that another study already describes would be overwritten silently, so this
    raises instead.
    """
    positive = "bias interval inside the equivalence margin"
    control = "bias interval must fall entirely outside the margin"
    band = "SE-ratio and coverage intervals both inside their calibration bands"
    flexible = (
        "bias interval inside the equivalence margin; pre-routed to reporting if it is red, "
        "because the learner's rate is not shown"
    )
    table: dict[tuple[str, str], tuple[str, str]] = {}
    for fit, words in (
        ("known_arms", "arm fit"),
        ("known_regimes", "regime fit"),
    ):
        for form, form_words in (("", "targeted"), ("one_step_", "one-step")):
            table[("interval_calibration", f"{form}{fit}__correctly_specified")] = (
                f"the {form_words} {words} with the declared mechanism of the effect-modified "
                f"two-arm law, so the validity term is zero and the interval is published",
                band,
            )
    for cell_name, law in (
        ("known_weighted", "the weighted law"),
        ("known_clustered", "the clustered law with unequal cluster sizes"),
        ("known_stratified", "the stratified law, one target per stratum"),
    ):
        table[("interval_calibration", f"{cell_name}__correctly_specified")] = (
            f"the targeted fit on {law} with its declared mechanism",
            band,
        )
    table[("simultaneous_coverage", "known_band__simultaneous_band")] = (
        "the simultaneous band over the arm means, the effect, the risk ratio and the odds "
        "ratio, with the declared mechanism",
        "the band covers the whole truth vector at the nominal joint rate",
    )
    for bias_cell, words, required in (
        (
            "correct",
            "the correct logistic mechanism, cross-fitted, on the law with a correct reduced regression",
            positive,
        ),
        (
            "rate",
            "a mechanism whose logit is off by 2 n^(-1/3) (1 + W2), cross-fitted, on the law with a correct reduced regression",
            positive,
        ),
        ("insample_correct", "the correct logistic mechanism, fitted in sample", positive),
        (
            "wrong_mechanism",
            "a main-terms logistic mechanism that omits the W1 W2 interaction of the true mechanism",
            control,
        ),
        ("flexible", "a gradient-boosting mechanism, cross-fitted", flexible),
        ("three_arm", "the correct multinomial mechanism on a three-arm law, five folds", positive),
        (
            "rate_reduced",
            "a multinomial mechanism shrunk toward uniform by 2 n^(-1/3), five folds, on a law where the reduced regression is not exact; each arm probability stays a function of the true one, so the level sets survive",
            positive,
        ),
        (
            "composite_l1",
            "the composite mechanism of treatment and response on a finite two-arm law, cross-fitted",
            positive,
        ),
        (
            "composite_l3",
            "the composite mechanism on a finite three-arm law, cross-fitted",
            positive,
        ),
        (
            "insample_composite_l1",
            "the composite mechanism on a finite two-arm law, fitted in sample",
            positive,
        ),
        (
            "insample_composite_l3",
            "the composite mechanism on a finite three-arm law, fitted in sample",
            positive,
        ),
        (
            "weighted",
            "an estimated mechanism on the weighted law, on the draws of the known-mechanism cell",
            positive,
        ),
        (
            "clustered",
            "an estimated mechanism on the clustered law, on the draws of the known-mechanism cell",
            positive,
        ),
        (
            "stratified",
            "an estimated mechanism on the stratified law, on the draws of the known-mechanism cell",
            positive,
        ),
        (
            "regime",
            "the regime fit with the mechanism logit scaled by 1 + 2 n^(-1/3), on the effect-modified law, where the scaling keeps the level sets",
            positive,
        ),
        (
            "natural_course",
            "the natural-course fit with a response mechanism off by a multiple of n^(-1/3)",
            positive,
        ),
        (
            "insample_regime_missing",
            "the regime fit with a missing outcome, fitted in sample",
            positive,
        ),
        (
            "insample_missing_treatment",
            "the arm fit with a missing treatment and a missing outcome, fitted in sample",
            positive,
        ),
        (
            "insample_regime_missing_treatment",
            "the regime fit with a missing treatment and a missing outcome, fitted in sample",
            positive,
        ),
        (
            "missing_treatment_crossfit",
            "the arm fit with a missing treatment and a missing outcome, cross-fitted",
            positive,
        ),
        (
            "level_set_breaking",
            "a mechanism whose error moves across the level sets of the true mechanism (it adds n^(-1/3) W2 to the logit), on a law where the reduced regression is not exact",
            control,
        ),
        (
            "level_set_breaking_h1",
            "the same mechanism error on a law where the reduced regression is exact",
            positive,
        ),
        (
            "parametric_q_ne_qr",
            "the correct logistic mechanism on a law where the reduced regression is not exact",
            positive,
        ),
    ):
        table[("bias", bias_cell)] = (words, required)
    for rung in (500, 1_500, 4_500):
        table[("root_n_points", f"n_{rung}")] = (
            f"the average treatment effect at n = {rung:,} under a mechanism off by a multiple "
            f"of n^(-1/3)",
            positive,
        )
    table[("spread", "parametric_q_ne_qr")] = (
        "the plug-in standard error over the empirical spread of the estimates, for the correct "
        "logistic mechanism on a law where the reduced regression is not exact",
        "reported only: the ratio and its interval, with no verdict",
    )
    for key, value in table.items():
        if key in CELLS:
            raise ValueError(f"{key} is already described")
        CELLS[key] = value
    for label in ("p_ey0", "p_ey1", "p_ate", "pd_d", "pd_s", "cn_ey_obs", "rm_d"):
        STUDY_ARM_CELLS[("adaptive-iptw", "targeting_necessity", label, "targeted")] = (
            "the targeted estimate of the fit",
            positive,
        )
        STUDY_ARM_CELLS[("adaptive-iptw", "targeting_necessity", label, "untargeted")] = (
            "the Horvitz-Thompson mean of the same fit at the estimated mechanism, before the "
            "targeting step, on the same draws",
            "the displacement from the targeted estimate must reach one standard deviation of "
            "the targeted estimate, and the bias interval must fall entirely outside the margin",
        )


_adaptive_cells()


# ------------------------------------------------------------ adaptive-iptw-pairing (X21)
IMPLEMENTATIONS["drtmle"] = (
    "R `drtmle` `adaptive_iptw`, given this package's initial mechanism as `gn`"
)


def _adaptive_pairing_text() -> None:
    """The scenarios and regime keys of ``adaptive-iptw-pairing``.

    The regime labels ``d`` and ``s`` name a different rule on law PD and on the composite
    laws, so the study scopes its own wording.
    """
    slug = "adaptive-iptw-pairing"
    pd = "law PD (law P's covariates and mechanism, effect-modified outcome)"
    forms = {"": "targeted", "_one_step": "one-step"}
    for form, words in forms.items():
        STUDY_SCENARIOS[(slug, f"pd_known_arms{form}")] = (
            f"{pd}; the cross-fitted {words} fit of the arm means, ATE, RR and OR with the "
            f"declared known mechanism"
        )
        STUDY_SCENARIOS[(slug, f"pd_known_regimes{form}")] = (
            f"{pd}; the cross-fitted {words} fit of never treat, the rule and the stochastic "
            f"regime with the declared known mechanism"
        )
    composite = {
        "c_l1": "the binary composite law with a missing outcome",
        "c_l3": "the three-arm composite law with a missing outcome",
        "cn": "the binary composite law, natural course",
        "ma": "the binary law with a missing treatment and a missing outcome",
    }
    for law, words in composite.items():
        STUDY_SCENARIOS[(slug, f"{law}_crossfit")] = (
            f"{words}; the cross-fitted targeted fit with the oracle mechanism factors"
        )
        STUDY_SCENARIOS[(slug, f"{law}_crossfit_one_step")] = (
            f"{words}; the cross-fitted one-step fit with the oracle mechanism factors"
        )
    STUDY_SCENARIOS.update(
        {
            (slug, "st_known"): (
                "the stratified law with three baseline strata; the cross-fitted targeted fit of "
                "the ATE within each stratum and pooled, with the declared known mechanism"
            ),
            (slug, "p_insample"): (
                "law P of Benkeser et al. (2017); the in-sample targeted fit with the correct "
                "logistic mechanism"
            ),
            (slug, "p_rate_insample"): (
                "law P; the in-sample targeted fit with a mechanism whose logit is off by "
                "2 n^(-1/3) (1 + W2)"
            ),
            (slug, "m_insample"): (
                "the three-arm law; the in-sample targeted fit with the correct multinomial "
                "mechanism"
            ),
            (slug, "m_rate_insample"): (
                "the three-arm law; the in-sample targeted fit with the multinomial mechanism "
                "shrunk toward uniform by 2 n^(-1/3)"
            ),
            (slug, "c_l1_insample"): (
                "the binary composite law with a missing outcome; the in-sample targeted fit "
                "with the oracle mechanism factors"
            ),
            (slug, "c_l3_insample"): (
                "the three-arm composite law with a missing outcome; the in-sample targeted "
                "fit with the oracle mechanism factors"
            ),
            (slug, "pd_regimes_insample"): (
                f"{pd}; the in-sample targeted fit of the three regimes with the mechanism "
                f"logit scaled by 1 + 2 n^(-1/3)"
            ),
            (slug, "cn_insample"): (
                "the binary composite law, natural course; the in-sample targeted fit with the "
                "oracle mechanism factors"
            ),
            (slug, "rm"): (
                "the binary composite law with a missing outcome; the in-sample targeted fit "
                "of the rule 1{W != 0} and the tilt (0.2, 0.8, 0.8)"
            ),
            (slug, "ma_arms"): (
                "the binary law with a missing treatment and a missing outcome; the in-sample "
                "targeted fit of the arm means and the ATE"
            ),
            (slug, "ma_regime"): (
                "the binary law with a missing treatment and a missing outcome; the in-sample "
                "targeted fit of the rule 1{W != 0}"
            ),
        }
    )
    rule = "the rule (1{W1 > 0} on law PD, 1{W != 0} on the composite laws)"
    tilt = "the stochastic regime (expit(W1) on law PD, the tilt (0.2, 0.8, 0.8) on law RM)"
    STUDY_ESTIMANDS.update(
        {
            (slug, "ey_regime[d]"): f"mean under {rule}",
            (slug, "ey_regime[s]"): f"mean under {tilt}",
            (slug, "ate_regime[d vs never]"): f"difference in means, {rule} versus never treat",
            (slug, "ate_regime[s vs never]"): f"difference in means, {tilt} versus never treat",
            (slug, "ate_regime[s vs d]"): (
                "difference in means, the tilt (0.2, 0.8, 0.8) versus the rule 1{W != 0}"
            ),
        }
    )


_adaptive_pairing_text()


def _refuter_calibration_cells() -> None:
    """The longitudinal refutation study (X82 SL): its laws, families and 40 cells."""
    slug = "refuter-calibration-longitudinal"
    STUDY_SCENARIOS[(slug, "end_of_study")] = (
        "law E, two nodes, a Gaussian outcome and a time-varying confounder; `SDR` at five folds"
    )
    STUDY_SCENARIOS[(slug, "survival")] = (
        "law S, the registered censored survival law, risk at t = 2; `LTMLE` at five folds"
    )
    IMPLEMENTATIONS["cleverly-refute-longitudinal"] = (
        "`cleverly` fit that the longitudinal refutation rules read"
    )
    PROPERTIES["refuter_size"] = (
        "under its null a refutation rule rejects in no more than 17 of 200 trials"
    )
    PROPERTIES["refuter_power"] = (
        "a refutation rule detects a declared defect in at least 38 of 50 trials"
    )
    fits = {
        "L1": "LTMLE, law S",
        "S1": "SDR, law E",
        "I1": "IPSI at odds x2, law E",
        "B1": "SequentialGComputation, law E",
        "B2": "SequentialIPW, law E",
        "B3": "ParametricGFormula, law E",
        "SN1": "StructuralNestedMean, law E",
    }
    size = "no more than 17 rejections in 200 trials"
    power = "at least 38 detections in 50 trials"
    readings = {
        "placebo": "the placebo t rule against the exact Markov null",
        "subset": "the subset rho rule, both tails",
        "negative_control": "the negative-control z rule on a valid control",
    }
    defects = {
        "placebo_stale_rows": "the placebo t rule, with a declared share of stale rows",
        "subset_half_se": "the subset rho rule, at the reported SE halved",
        "subset_double_se": "the subset rho rule, at the reported SE doubled",
        "negative_control_confounded": (
            "the negative-control z rule, on a control that reads an unmeasured cause of A1"
        ),
    }
    table: dict[tuple[str, str], tuple[str, str]] = {}
    for cell, fit in fits.items():
        for reading, words in readings.items():
            if cell == "L1" and reading == "negative_control":
                continue
            table[("refuter_size", f"{cell}__{reading}")] = (f"{fit}: {words}", size)
        for defect, words in defects.items():
            if cell == "L1" and defect.startswith("negative_control"):
                continue
            table[("refuter_power", f"{cell}__{defect}")] = (f"{fit}: {words}", power)
    for key, value in table.items():
        if key in CELLS:
            raise ValueError(f"{key} is already described")
        CELLS[key] = value


_refuter_calibration_cells()


# ------------------------------------------------------------------ X82 SG limit coverage

#: The rows of ``ovb-limit-coverage`` and ``evalue-limit-coverage``.  Mirrored from
#: ``tests.studies.ovb_limit_coverage.CELLS`` and ``tests.studies.evalue_limit_coverage``, which
#: this module cannot import; ``tests/unit/test_sensitivity_limit_coverage_registry.py`` pins
#: that every published key resolves.
IMPLEMENTATIONS["cleverly-ovb-limit"] = "`cleverly` omitted-variable bound limits (X82 part G)"
IMPLEMENTATIONS["cleverly-evalue-limit"] = "`cleverly` risk-ratio interval behind the E-value limit"
STUDY_SCENARIOS.update(
    {
        (_SG_OVB, "O1"): "part G law, outcome missing at random given A and W; saturated GLMs",
        (_SG_OVB, "O2"): "part G law with a binary intermediate Z; saturated GLMs",
        (_SG_OVB, "O3"): "part G law, complete data, three regimes; saturated GLMs",
        (_SG_OVB, "O4"): "part G law, complete data, linear MSM with modifier W2; saturated GLMs",
        (_SG_OVB, "O5"): "`tests.discrete_law_shift` on its four dose atoms; saturated GLMs",
        (_SG_EVALUE, "E3"): "`stratified_law`, three strata, as `canonical-stratified-tmle` fits",
        (_SG_EVALUE, "E4"): "the `survival` law of `point-treatment-survival`, hazard LTMLE",
    }
)
STUDY_ESTIMANDS.update({(_SG_OVB, row): words for row, (_, words) in _SG_OVB_ROWS.items()})
STUDY_ESTIMANDS[_SG_EVALUE, "rr_t5"] = _SG_EVALUE_ROWS["E4_rr_t5"]
STUDY_ARM_CELLS.update(
    {
        (slug, "interval_calibration", label, kind): words
        for slug, labels in (
            (_SG_OVB, [f"{cell}_{row}" for row, (cell, _) in _SG_OVB_ROWS.items()]),
            (_SG_EVALUE, list(_SG_EVALUE_ROWS)),
        )
        for label in labels
        for kind, words in (
            (
                "correctly_specified",
                (
                    "every nuisance is correctly specified, and the row reads its reported limit",
                    "SE ratio and coverage intervals both inside their calibration bands",
                ),
            ),
            (
                "inflated_se_control",
                (
                    "the reported standard error is multiplied by 1.5",
                    "the SE-ratio interval must fall above the calibration band",
                ),
            ),
        )
    }
)
PROPERTIES["response_mask_necessity"] = (
    "the response mask in sigma^2 is what puts the response-mechanism bound at its truth"
)
CELLS[("response_mask_necessity", "masked")] = (
    "the package bound, whose sigma^2 is the masked mean over all rows",
    "bias interval inside the equivalence margin",
)
CELLS[("response_mask_necessity", "unmasked_sigma2")] = (
    "sigma^2 read as the mean over the observed rows only",
    "bias interval must fall entirely outside the margin",
)


def _refuter_point_cells() -> None:
    """The point-treatment refutation study (X82 SP): its laws and 27 cells."""
    slug = "refuter-calibration-point"
    STUDY_SCENARIOS[(slug, "gaussian")] = (
        "the point law with 20 covariates and a Gaussian outcome; TMLE at five folds"
    )
    STUDY_SCENARIOS[(slug, "binomial")] = (
        "the point law with 20 covariates and a binary outcome of prevalence 0.100; "
        "TMLE at five folds"
    )
    IMPLEMENTATIONS["cleverly-refute-point"] = (
        "`cleverly` fit that the point-treatment refutation rules read"
    )
    fits = {
        "T1": "TMLE with GLM nuisances, Gaussian outcome",
        "T2": "TMLE with GLM nuisances, binary outcome",
        "T3": "TMLE with a depth-2 booster, binary outcome",
        "C1": "greedy C-TMLE, binary outcome",
        "D1": "DR-TMLE with a declared mechanism, binary outcome",
        "D2": "DR-TMLE with an estimated mechanism, binary outcome",
    }
    readings = {
        "T1": ("placebo", "subset", "negative_control"),
        "T2": ("placebo", "subset", "negative_control"),
        "T3": ("placebo",),
        "C1": ("placebo",),
        "D1": ("placebo", "subset", "negative_control"),
        "D2": ("placebo",),
    }
    size = "no more than 17 rejections in 200 trials"
    power = "at least 38 detections in 50 trials"
    words = {
        "placebo": "the placebo t rule against the exact permutation null",
        "subset": "the subset rho rule, both tails",
        "negative_control": "the negative-control z rule on a valid control",
    }
    defects = {
        "placebo": {
            "placebo_stale_rows": "the placebo t rule, with a declared share of stale rows"
        },
        "subset": {
            "subset_half_se": "the subset rho rule, at the reported SE halved",
            "subset_double_se": "the subset rho rule, at the reported SE doubled",
        },
        "negative_control": {
            "negative_control_confounded": (
                "the negative-control z rule, on a control that reads an unmeasured cause of A"
            )
        },
    }
    table: dict[tuple[str, str], tuple[str, str]] = {}
    for cell, fit in fits.items():
        for reading in readings[cell]:
            table[("refuter_size", f"{cell}__{reading}")] = (f"{fit}: {words[reading]}", size)
            for defect, text in defects[reading].items():
                table[("refuter_power", f"{cell}__{defect}")] = (f"{fit}: {text}", power)
    for key, value in table.items():
        if key in CELLS:
            raise ValueError(f"{key} is already described")
        CELLS[key] = value


_refuter_point_cells()


def _refuter_band_cells() -> None:
    """The band-rank placebo study (X82 SJ): its point law and four cells."""
    slug = "refuter-calibration-band"
    STUDY_SCENARIOS[(slug, "point")] = (
        "law P: a continuous dose in a band [L(W), U(W)] whose location and width read W; "
        "TMLE of a capped +0.5 shift at five folds"
    )
    IMPLEMENTATIONS["cleverly-refute-band"] = "`cleverly` fit that the band-rank placebo rule reads"
    fits = {
        "PJ1": "TMLE of a capped dose shift on law P",
        "LJ1": "LTMLE of a dose shift at three nodes on the pricing-shaped law L",
    }
    size = "no more than 20 rejections in 200 trials"
    power = "at least 38 detections in 50 trials"
    for cell, fit in fits.items():
        for key, value in {
            ("refuter_size", f"{cell}__placebo"): (
                f"{fit}: the placebo t rule against the exact band-rank null",
                size,
            ),
            ("refuter_power", f"{cell}__placebo_stale_rows"): (
                f"{fit}: the placebo t rule, with a declared share of stale rows",
                power,
            ),
        }.items():
            if key in CELLS:
                raise ValueError(f"{key} is already described")
            CELLS[key] = value


_refuter_band_cells()


def _refuter_continuous_survival_cells() -> None:
    """The continuous-time survival refutation study (X101): eight size and twelve power cells."""
    slug = "refuter-calibration-continuous-survival"
    STUDY_SCENARIOS[(slug, "size")] = (
        "the registered two-cause continuous-time survival law at n = 1,000; the default "
        "ContinuousSurvivalTMLE at ten folds"
    )
    IMPLEMENTATIONS["cleverly-refute-continuous-survival"] = (
        "`cleverly` fit that the continuous-time survival refutation rules read"
    )
    estimands = {
        f"c{cause}_t{time}": f"the cause-{cause} risk difference at t = {time}"
        for cause in (1, 2)
        for time in ("1.12", "2.32")
    }
    for cause in (1, 2):
        for time in ("1.12", "2.32"):
            STUDY_ESTIMANDS[(slug, f"ate_regimen[treated vs control, cause{cause} @ t={time}]")] = (
                f"difference in the risk of cause {cause} by t = {time} between treatment and no "
                "treatment"
            )
    size = "no more than 122 rejections in 1000 trials"
    power = "at least 38 detections in 50 trials"
    readings = {
        "placebo": (
            "the placebo t rule against the exact null 0",
            {
                "placebo_stale_rows": "the placebo t rule, with 35% of rows keeping their treatment",
            },
        ),
        "subset": (
            "the subset rho rule against the fit's standard error",
            {
                "subset_half_se": "the subset rho rule, at the reported SE halved",
                "subset_double_se": "the subset rho rule, at the reported SE doubled",
            },
        ),
    }
    for key, estimand in estimands.items():
        for reading, (words, defects) in readings.items():
            table = {("refuter_size", f"{key}__{reading}"): (f"{estimand}: {words}", size)}
            for defect, text in defects.items():
                table[("refuter_power", f"{key}__{defect}")] = (f"{estimand}: {text}", power)
            for cell, value in table.items():
                if cell in CELLS:
                    raise ValueError(f"{cell} is already described")
                CELLS[cell] = value


_refuter_continuous_survival_cells()


def _refuter_sampled_cells() -> None:
    """The sampled-refutation study (X106 H): size, relative size, power and the mutation."""
    slug = "refuter-sampled"
    STUDY_SCENARIOS[(slug, "gaussian")] = (
        "the point refutation study's linear Gaussian law at n = 2,000; TMLE at five folds, "
        "refuted on its whole data"
    )
    IMPLEMENTATIONS["cleverly-refute-sampled"] = (
        "`cleverly` fit that the sampled refutation rules read"
    )
    PROPERTIES["refuter_size_relative"] = (
        "a refutation rule on a sample of m units rejects at the rate of the same rule on a fit "
        "of m units, within 0.05"
    )
    PROPERTIES["refuter_mutation"] = (
        "a subset reading that takes the full fit's SE and unit count fails both size gates"
    )
    PROPERTIES["refuter_reported"] = "a refutation rate reported with no verdict"
    cells = {
        "I2-F": "independent rows, n = 2,000 and m = 2,000 (a limit that does not bind)",
        "I2-H": "independent rows, n = 4,000 and a sample of m = 2,000",
        "I2-T": "independent rows, n = 20,000 and a sample of m = 2,000",
        "I1-F": "independent rows, n = 1,000 and m = 1,000 (a limit that does not bind)",
        "I1-T": "independent rows, n = 10,000 and a sample of m = 1,000",
        "C-F": "400 clusters of five, with m = 400 clusters (a limit that does not bind)",
        "C-H": "800 clusters of five and a sample of m = 400 whole clusters",
        "C-T": "4,000 clusters of five and a sample of m = 400 whole clusters",
        "P-4k": "independent rows, n = 4,000, refuted in full",
        "P-20k": "independent rows, n = 20,000, refuted in full",
    }
    readings = {
        "placebo": "the placebo t rule against the exact null 0",
        "subset": "the subset rho rule against the sampled baseline",
        "negative_control": "the negative-control rule on an outcome the treatment does not move",
    }
    defects = {
        "placebo_stale_rows": "the placebo rule, with 5% of rows keeping their treatment",
        "subset_half_se": "the subset rule, at the sampled baseline's SE halved",
        "subset_double_se": "the subset rule, at the sampled baseline's SE doubled",
        "control_confounded": "the negative-control rule, on a control confounded by U at 0.45",
    }
    weak = {
        "placebo_stale_rows": "the placebo rule, with 2.5% of rows keeping their treatment",
        "subset_half_se": "the subset rule, at the sampled baseline's SE times 0.75",
        "subset_double_se": "the subset rule, at the sampled baseline's SE times 1.43",
        "control_confounded": "the negative-control rule, on a control confounded by U at 0.15",
    }
    size = "no more than 73 rejections in 1,000 trials"
    power = "at least 38 detections in 50 trials"
    relative = (
        "the 90% interval of the sampled rate minus the full-data rate lies inside -0.05 to 0.05"
    )
    diagnostic = "none. The row is a diagnostic and states no verdict"
    table: dict[tuple[str, str], tuple[str, str]] = {}
    for cell, words in cells.items():
        for reading, text in readings.items():
            row = (f"{words}: {text}", size)
            if cell in ("I2-F", "I2-H", "I2-T"):
                table[("refuter_size", f"{cell}__{reading}")] = row
            else:
                table[("refuter_reported", f"{cell}__{reading}")] = (
                    f"{words}: the rejection rate of {text}",
                    diagnostic,
                )
            if cell.endswith(("-H", "-T")):
                table[("refuter_size_relative", f"{cell}__{reading}")] = (
                    f"{words}: {text}, beside its full-data partner",
                    relative,
                )
                table[("refuter_size_relative", f"{cell}__{reading}__partner")] = (
                    f"the full-data partner of {words}: {text}",
                    diagnostic,
                )
        for defect, text in defects.items():
            if cell in ("I2-F", "I2-H", "I2-T"):
                table[("refuter_power", f"{cell}__{defect}")] = (f"{words}: {text}", power)
            else:
                table[("refuter_reported", f"{cell}__{defect}")] = (
                    f"{words}: the rejection rate of {text}",
                    diagnostic,
                )
            table[("refuter_reported", f"{cell}__{defect}_weak")] = (
                f"{words}: the rejection rate of {weak[defect]}",
                diagnostic,
            )
    for cell in ("I2-T", "I1-T", "C-T"):
        table[("refuter_mutation", f"{cell}__subset_full_reference")] = (
            f"{cells[cell]}: the subset rule read against the full-data fit, the mutation that "
            "skips the sampled baseline",
            "the rejection count exceeds 73 of 1,000, and the 90% interval of its rate minus "
            "the full cell's subset rate lies wholly outside -0.05 to 0.05",
        )
    for key, value in table.items():
        if key in CELLS:
            raise ValueError(f"{key} is already described")
        CELLS[key] = value


_refuter_sampled_cells()


# ------------------------------------------------------------------ X82 SH limit coverage


def _marginal_bound_cells() -> None:
    """The marginal sensitivity bound limit study (X82 SH): two laws, two ends each.

    Mirrored from ``tests.studies.marginal_bound_coverage``, which this module cannot
    import; ``tests/unit/test_marginal_bound_limit_registry.py`` pins that every published
    key resolves.
    """
    slug = "marginal-bound-limit-coverage"
    IMPLEMENTATIONS["cleverly-msm-bound-limit"] = (
        "`cleverly` marginal sensitivity bound limits (X82 part H)"
    )
    STUDY_SCENARIOS.update(
        {
            (slug, "SH1"): "Gaussian linear outcome, 20 covariates, logistic propensity; GLMs",
            (slug, "SH2"): "logistic outcome, prevalence near 0.33, 20 covariates; GLMs",
        }
    )
    ends = {
        end: f"{end} end of the ATE bound under the marginal sensitivity model at Gamma 1.5"
        for end in ("lower", "upper")
    }
    rows = {f"ate_{end}": words for end, words in ends.items()}
    STUDY_ESTIMANDS.update({(slug, row): words for row, words in rows.items()})
    labels = {f"{cell}_{row}" for cell in ("SH1", "SH2") for row in rows}
    kinds = {
        "correctly_specified": (
            "every nuisance is correctly specified, and the row reads its reported standard error",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        "inflated_se_control": (
            "the reported standard error is multiplied by 1.5",
            "the SE-ratio interval must fall above the calibration band",
        ),
        "wrong_gamma_control": (
            "the end at Gamma 1.25, read against the Gamma 1.5 truth",
            "the coverage interval must fall below the calibration band",
        ),
    }
    STUDY_ARM_CELLS.update(
        {
            (slug, "interval_calibration", label, kind): words
            for label in labels
            for kind, words in kinds.items()
        }
    )


_marginal_bound_cells()


# ------------------------------------------------------------------ A2 targeted missingness tilt


def _missingness_tilt_cells() -> None:
    """The targeted missingness tilt interval study (A2): six scenarios, three tilts each.

    Mirrored from ``tests.studies.missingness_tilt_inference``, which this module cannot
    import; ``tests/unit/test_missingness_tilt_interval_registry.py`` pins that every cell a
    registry row cites is published.
    """
    slug = "missingness-tilt-inference"
    IMPLEMENTATIONS["cleverly-missingness-tilt"] = (
        "`cleverly` targeted missingness tilt (`missingness_tilt`)"
    )
    law = "binary outcome missing at random given A, W1, W2; correctly specified GLMs"
    STUDY_SCENARIOS.update(
        {
            (slug, "in_sample"): f"in-sample TMLE at n = 1,000; {law}",
            (slug, "in_sample_4k"): f"in-sample TMLE at n = 4,000; {law}",
            (slug, "cross_fit"): f"stacked CV-TMLE, 10 folds, at n = 1,000; {law}",
            (slug, "cv_evaluation"): f"fold-evaluated CV-TMLE, 10 folds, at n = 1,000; {law}",
            (slug, "weighted"): (
                f"in-sample TMLE with weights exp(0.5 W1) at n = 1,000; {law}; truths of the "
                "weight-tilted covariate law"
            ),
            (slug, "natural_course"): f"in-sample natural-course TMLE at n = 1,000; {law}",
        }
    )
    targets = {
        "ey1": "tilted arm-1 mean",
        "ey0": "tilted arm-0 mean",
        "ate": "tilted ATE",
        "att": "tilted ATT",
        "rr": "tilted risk ratio, on the log scale",
        "ey_obs": "tilted observed-outcome mean under the natural course",
        "par": "tilted PAR, natural course versus arm 0",
    }
    STUDY_ESTIMANDS.update(
        {
            (slug, f"{target}[gamma={gamma:g}]"): f"{words} at gamma {gamma:g}"
            for target, words in targets.items()
            for gamma in (-1.0, 1.0, 2.0)
        }
    )
    STUDY_ARM_CELLS.update(
        {
            (slug, "interval_calibration", "ate_gamma2", "correctly_specified"): (
                "the targeted tilt's Wald interval, every nuisance correctly specified, read",
                "SE ratio and coverage intervals inside their calibration bands",
            ),
            (slug, "interval_calibration", "ate_gamma2", "shrunken_se_control"): (
                "the reported standard error is multiplied by 0.70",
                "the SE-ratio interval must fall below the calibration band",
            ),
            (slug, "interval_calibration", "ate_gamma2", "noise_control"): (
                "one efficiency unit of independent noise is added to each estimate",
                "the empirical efficiency-ratio interval must rise above its band",
            ),
            (slug, "interval_calibration", "ate_gamma2", "mar_variance_control"): (
                "the untargeted tilted plug-in with the fit's missing-at-random standard error, "
                "the interval the tilt published before targeting",
                "the SE-ratio interval must fall below the calibration band",
            ),
            (slug, "targeting_necessity", "ate_gamma2", "targeted"): (
                "the outcome regression omits the A W1 term and the tilt is targeted",
                "bias equivalent to zero within the margin",
            ),
            (slug, "targeting_necessity", "ate_gamma2", "untargeted"): (
                "the same regression and the untargeted tilted plug-in",
                "bias discriminated from the targeted arm, displaced by at least 0.25 SDs",
            ),
        }
    )


_missingness_tilt_cells()


# ------------------------------------------------------------------------------ long horizon
#: The three long-horizon studies (X39).  Their keys follow one grammar, so the description of
#: an estimand and of a cell is composed from its parts instead of listed row by row.
LONG_HORIZON_SLUGS = frozenset(
    {"long-horizon-ltmle", "long-horizon-categorical-ltmle", "long-horizon-sdr"}
)
_LH_PLANS = {
    "never": "never treat",
    "always": "treat at every decision",
    "low": "assign the lowest arm at every decision",
    "high": "assign the highest arm at every decision",
    "respond": (
        "assign the highest arm where the covariate rule is on (W of at least 2 at the first "
        "decision, L_t = 1 afterwards) and the lowest arm otherwise"
    ),
    "switch": "assign the highest arm at every decision but the last, and the lowest arm at the last",
    "coin": "draw the arm at each decision from a known policy that reads the covariate",
    "coinlast": (
        "draw the arm from the known policy `coin` at every decision but the last, and assign "
        "the lowest arm at the last"
    ),
    "mix": (
        "draw the arm at each decision from a known policy that reads the covariate and the "
        "previous arm"
    ),
    "mixlast": (
        "draw the arm from the known policy `mix` at every decision but the last, and assign "
        "the lowest arm at the last"
    ),
    "taper": (
        "assign the highest arm at the first decision, then draw from the known policy `mix`"
    ),
}
_LH_ESTIMAND = re.compile(
    r"^(?P<name>ey_regimen|ate_regimen|msm_regimen)\[(?P<argument>.+?)\](?P<bca>__bca)?$"
)
_LH_BCA = ", read from the BCa interval of the refit bootstrap at B = 199"


def _long_horizon_plan(label: str) -> str:
    try:
        return _LH_PLANS[label]
    except KeyError:
        raise Undescribed(f"no description for regimen {label!r}") from None


def _long_horizon_estimand(key: str) -> str:
    """The parameter of a long-horizon row, with the interval kind of a ``__bca`` row."""
    match = _LH_ESTIMAND.match(key)
    if match is None:
        raise Undescribed(f"no description for estimand {key!r}")
    name, argument = match.group("name"), match.group("argument")
    if name == "msm_regimen":
        try:
            term = TERMS[argument]
        except KeyError:
            raise Undescribed(f"no description for MSM term {argument!r}") from None
        words = f"working-model coefficient of treatment duration over the horizon: the {term}"
    elif name == "ey_regimen":
        words = f"counterfactual mean outcome under the plan: {_long_horizon_plan(argument)}"
    else:
        first, _, second = argument.partition(" vs ")
        words = (
            "difference in counterfactual mean outcome between the plans "
            f'"{_long_horizon_plan(first)}" against "{_long_horizon_plan(second)}"'
        )
    return words + (_LH_BCA if match.group("bca") else "")


_LH_TARGETS = {
    "respond_vs_ref": (
        "the contrast of the covariate rule `respond` against the reference plan of the lowest arm"
    ),
    "policy": "the mean under the known stochastic policy",
    "policy_vs_ref": "the contrast of the known stochastic policy against the lowest-arm plan",
    "policy_vs_policylast": (
        "the paired contrast of the known stochastic policy against the same policy that "
        "assigns the lowest arm at the last decision"
    ),
    "static_contrast": "the contrast of the highest-arm plan against the lowest-arm plan",
    "msm_duration": "the duration coefficient of the working model (identity link, unit weights)",
    "respond": "the mean under the covariate rule `respond`",
    "static": "the mean under the static plan",
}
_LH_ARMS = {"binary": "two arms", "categorical": "three arms"}
_LH_BIAS_POSITIVE = "bias interval inside the equivalence margin"
_LH_BIAS_CONTROL = "bias interval must fall entirely outside the margin"
_LH_REPORTED = "reported: bias, SE ratio and coverage, with no verdict"
_LH_CALIBRATION = "SE ratio and coverage intervals both inside their calibration bands"
_LH_FITS = re.compile(
    r"^(?:(?P<arms>binary|categorical)_)?(?P<what>[a-z_]+?)__k(?P<K>\d)(?P<xf>_crossfit)?(?:__(?P<rest>.+))?$"
)


def _long_horizon_target(what: str) -> str:
    try:
        return _LH_TARGETS[what]
    except KeyError:
        raise Undescribed(f"no description for long-horizon target {what!r}") from None


def _long_horizon_cell(family: str, key: str, role: str | None, slug: str) -> tuple[str, str]:
    """What a long-horizon property cell configures, and what its verdict requires."""
    undescribed = Undescribed(f"no description for cell {key!r} of {family!r}")
    if family == "sequential_double_robustness":
        patterns = {
            "P_odd": "the mechanisms are correct at decisions 1, 3 and 5 and the outcome regressions at 2 and 4",
            "P_even": "the mechanisms are correct at decisions 2 and 4 and the outcome regressions at 1, 3 and 5",
        }
        stem, _, size = key.partition("__")
        if stem in patterns:
            tested = f"five decisions, three arms, the mean under `respond`: {patterns[stem]}"
            if size == "n4000":
                return f"{tested}, at n = 4,000", _LH_REPORTED
            if size == "":
                return tested, _LH_BIAS_POSITIVE
        if key == "odd_nodes_both_wrong_control":
            return (
                "pattern P_odd with the mechanism also wrong at decisions 1, 3 and 5, so no "
                "decision has a correct nuisance",
                _LH_BIAS_CONTROL,
            )
        if key == "ltmle_P_odd_control":
            return (
                "`LTMLE` on pattern P_odd, which is not sequentially doubly robust",
                _LH_BIAS_CONTROL,
            )
        raise undescribed
    if family == "simultaneous_coverage":
        band = (
            "the studentized bootstrap sup-t band at B = 199"
            if slug == "long-horizon-categorical-ltmle"
            else "the Wald-curve band of the influence curves"
        )
        if key == "k5__simultaneous_band":
            return (
                f"{band} over the six plans of the five-decision fit, read as one joint set",
                "joint coverage interval inside the calibration coverage band",
            )
        if key == "k5__ic_band":
            return (
                "the Wald-curve band of the influence curves, from the same fit as the bootstrap band",
                _LH_REPORTED,
            )
        if key == "k5__pointwise_joint_control":
            return (
                "the pointwise 95% intervals of the same fits, read as one joint set",
                "joint coverage upper endpoint must fall below the nominal rate",
            )
        raise undescribed
    match = _LH_FITS.match(key)
    if match is None:
        raise undescribed
    what, K, rest = match.group("what"), int(match.group("K")), match.group("rest") or ""
    crossfit = ", cross-fitted over five folds" if match.group("xf") else ""
    arms = _LH_ARMS.get(match.group("arms") or "", "")
    arms = f" with {arms}" if arms else ""
    where = f"{K} decisions{arms}{crossfit}"
    if family == "interval_calibration":
        target = _long_horizon_target(what)
        controls = {
            "known_mechanism": (
                f"{target} at {where}, with the declared mechanism passed as known probabilities",
                _LH_CALIBRATION,
            ),
            "shrunken_se_control": (
                f"{target} at {where}: the reported standard errors are multiplied by a "
                "declared factor below one",
                "the SE-ratio interval must fall below the calibration band",
            ),
            "noise_control": (
                f"{target} at {where}: a declared scale of independent noise is added to each "
                "estimate",
                "the SE-ratio interval must fall below the calibration band",
            ),
            "inflated_se_control": (
                f"{target} at {where}: the standard error comes from the two plan variances "
                "alone, which is too wide for a paired contrast",
                "the SE-ratio interval must fall above the calibration band",
            ),
        }
        if rest not in controls:
            raise undescribed
        return controls[rest]
    if family == "root_n_and_efficiency":
        size = re.fullmatch(r"n_(\d+)", rest)
        if size is None:
            raise undescribed
        tested = (
            f"{_long_horizon_target(what)} at {where}: bias, coverage and SE calibration at "
            f"n = {int(size.group(1)):,}"
        )
        if role == "control":
            return tested, "coverage interval lies below nominal or clears the declared floor"
        return (
            tested,
            "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
        )
    if family == "root_n_rate":
        rates = {
            "empirical_sd": "log empirical spread of the estimates regressed on log n across three sizes",
            "reported_se": "the same regression applied to the mean reported standard error",
        }
        if rest not in rates:
            raise undescribed
        return (
            f"{_long_horizon_target(what)} at {where}: {rates[rest]}",
            "slope interval inside the root-n band and excluding -1/4",
        )
    if family == "double_robustness":
        arms_words = {
            "both_correct": "both the outcome regression and the treatment mechanism are correctly specified",
            "outcome_correct": "only the outcome regression is correctly specified",
            "mechanism_correct": "only the treatment and censoring mechanisms are correctly specified",
            "both_wrong": "both nuisances are misspecified",
        }
        if rest not in arms_words:
            raise undescribed
        required = _LH_BIAS_CONTROL if rest == "both_wrong" else _LH_BIAS_POSITIVE
        return f"{_long_horizon_target(what)} at {where}: {arms_words[rest]}", required
    if family == "targeting_necessity":
        words = {
            "targeted": "the estimator fluctuates a misspecified outcome regression, so targeting does all the adjusting",
            "untargeted": "the identical fit with every fluctuation step removed",
        }
        if rest not in words:
            raise undescribed
        required = _LH_BIAS_CONTROL if rest == "untargeted" else _LH_BIAS_POSITIVE
        return f"{_long_horizon_target(what)} at {where}: {words[rest]}", required
    if family == "censoring_necessity":
        words = {
            "declared": "the censoring mechanism is the declared one",
            "ignored": "the same fit sets the retention probability to one, so it ignores censoring",
        }
        if rest not in words:
            raise undescribed
        required = _LH_BIAS_CONTROL if rest == "ignored" else _LH_BIAS_POSITIVE
        return f"{_long_horizon_target(what)} at {where}: {words[rest]}", required
    if family == "categorical_probability_necessity":
        words = {
            "assigned_probability": "the clever covariate selects the assigned third arm's own probability",
            "binary_complement": "the same fit replaces the third arm's probability with a binary complement",
        }
        if what != "third_arm" or rest not in words:
            raise undescribed
        required = _LH_BIAS_CONTROL if rest == "binary_complement" else _LH_BIAS_POSITIVE
        return f"{words[rest]}, at {where}", required
    if family == "rule_necessity":
        words = {
            "declared_rule": "the declared covariate rule assigns the highest arm where it is on",
            "reversed_rule": "the same fit reverses the rule's two assignments",
        }
        if rest not in words:
            raise undescribed
        required = _LH_BIAS_CONTROL if rest == "reversed_rule" else _LH_BIAS_POSITIVE
        return f"{_long_horizon_target(what)} at {where}: {words[rest]}", required
    if family == "policy_necessity":
        words = {
            "declared_policy": "the recursion integrates over the declared policy at each decision",
            "mix_reversed_control": "the same fit reverses the arm probabilities of the policy at every decision",
            "mix_node1_control": "the same fit uses the policy of the first decision at every decision",
        }
        if rest not in words:
            raise undescribed
        required = _LH_BIAS_POSITIVE if rest == "declared_policy" else _LH_BIAS_CONTROL
        return f"{_long_horizon_target(what)} at {where}: {words[rest]}", required
    if family == "type_i_error":
        if rest != "sharp_null":
            raise undescribed
        return (
            f"{_long_horizon_target(what)} at {where}, on a law whose outcome does not read "
            "any arm: the Wald test of the contrast",
            "rejection interval below the type-I ceiling, and coverage above the floor",
        )
    if family == "power":
        if rest != "alternative":
            raise undescribed
        return (
            f"{_long_horizon_target(what)} at {where}: the same test on a law with a real effect",
            "rejection lower bound clears the minimum power",
        )
    if family == "crossfit_overfitting":
        words = {
            "cross_fitted": (
                "five-fold fit with fully grown outcome trees",
                "SE ratio clears the overfitting floor and stays inside the sanity band",
            ),
            "in_sample_control": (
                "the same flexible learner fitted in sample, with no cross-fitting",
                "SE ratio must fall below the overfitting ceiling",
            ),
        }
        if rest not in words:
            raise undescribed
        tested, required = words[rest]
        return f"{_long_horizon_target(what)} at {where}: {tested}", required
    if family == "support_loss":
        size = re.fullmatch(r"n(\d+)__(default_bounds|no_bounds)", rest)
        if size is None:
            raise undescribed
        bounds = (
            "the default mechanism bounds of 0.01"
            if size.group(2) == "default_bounds"
            else "no mechanism bounds"
        )
        return (
            f"{_long_horizon_target(what)} at {where}, n = {int(size.group(1)):,}, with {bounds}",
            _LH_REPORTED,
        )
    if family == "learned_mechanism":
        if rest != "learned":
            raise undescribed
        return (
            f"{_long_horizon_target(what)} at {where}: the treatment mechanism is learned from "
            "the data instead of declared",
            _LH_REPORTED,
        )
    raise undescribed


def _long_horizon_study_text() -> None:
    """The implementation, scenario and property-family descriptions of the three studies."""
    for slug, name in (
        ("long-horizon-ltmle", "cleverly-long-horizon-ltmle"),
        ("long-horizon-categorical-ltmle", "cleverly-long-horizon-categorical-ltmle"),
        ("long-horizon-sdr", "cleverly-long-horizon-sdr"),
    ):
        estimator = "SDR" if slug.endswith("sdr") else "LTMLE"
        IMPLEMENTATIONS[name] = (
            f"`cleverly` `{estimator}` at three to five decisions, with the declared mechanism"
        )
    base = "law L_R (B = 1, s = 0.1, c0 = 3.5)"
    scenarios = {
        "long-horizon-ltmle": {
            "binary_k3": f"three binary decisions on {base}",
            "binary_k4": f"four binary decisions on {base}",
            "binary_k5": f"five binary decisions on {base}",
            "binary_k5_msm": (
                f"five binary decisions on {base}, with the working model of treatment duration"
            ),
        },
        "long-horizon-categorical-ltmle": {
            "categorical_k3": f"three decisions with three arms on {base}",
            "categorical_k4": f"four decisions with three arms on {base}",
            "categorical_k4_high": "four decisions with three arms on law (B, s, c0) = (0.75, 0.1, 3.5)",
            "categorical_k4_static": "four decisions with three arms on law (B, s, c0) = (1, 0, 4.5)",
            "categorical_k5": f"five decisions with three arms on {base}",
            "categorical_k5_crossfit": (
                f"five decisions with three arms on {base}, cross-fitted over five folds"
            ),
            "categorical_k5_static": "five decisions with three arms on law (B, s, c0) = (0.5, 0.05, 3.5)",
            "categorical_k5_switch": "five decisions with three arms on law (B, s, c0) = (0.5, 0.1, 3.5)",
            "categorical_k5_high": "five decisions with three arms on law (B, s, c0) = (0.25, 0, 3.5)",
            "categorical_k5_mix": "five decisions with three arms on law (B, s, c0) = (1, 0.05, 3.5)",
        },
        "long-horizon-sdr": {
            "sdr_binary_k3": f"three binary decisions on {base}",
            "sdr_binary_k4": f"four binary decisions on {base}",
            "sdr_binary_k5": f"five binary decisions on {base}",
            "sdr_categorical_k5": f"five decisions with three arms on {base}",
            "sdr_categorical_k5_crossfit": (
                f"five decisions with three arms on {base}, cross-fitted over five folds"
            ),
            "sdr_categorical_k5_static": "five decisions with three arms on law (B, s, c0) = (0.5, 0.05, 3.5)",
            "sdr_categorical_k5_switch": "five decisions with three arms on law (B, s, c0) = (0.5, 0.1, 3.5)",
            "sdr_categorical_k5_high": "five decisions with three arms on law (B, s, c0) = (0.25, 0, 3.5)",
            "sdr_categorical_k5_mix": "five decisions with three arms on law (B, s, c0) = (1, 0.05, 3.5)",
            "sdr_policy_k5": f"five decisions with three arms on {base}, with known stochastic policies",
            "sdr_policy_k5_mix": "five decisions with three arms on law (B, s, c0) = (1, 0.05, 3.5), with known stochastic policies",
            "sdr_policy_k5_taper": "five decisions with three arms on law (B, s, c0) = (1, 0, 3.5), with known stochastic policies",
        },
    }
    for slug, table in scenarios.items():
        STUDY_SCENARIOS.update({(slug, name): words for name, words in table.items()})
    PROPERTIES.update(
        {
            "censoring_necessity": (
                "the declared censoring mechanism, rather than a mechanism that ignores "
                "censoring, determines the target"
            ),
            "support_loss": (
                "what the default mechanism bounds do to the estimate when the plan has "
                "little support, reported rather than gated"
            ),
            "learned_mechanism": (
                "the same contrast with a learned treatment mechanism, reported rather than gated"
            ),
        }
    )


_long_horizon_study_text()


#: ``learned-rule-compositions`` (X11 PR A): the learned-rule value with fold targeting, known
#: weights and clusters. The laws are those of ``tests/studies/_learned_rule_compositions_law.py``.
_COMPOSITIONS_SLUG = "learned-rule-compositions"
IMPLEMENTATIONS["cleverly-learned-rule-compositions"] = (
    "`cleverly` fold-evaluated CV-TMLE of the learned-rule value, with fold targeting, known "
    "weights or clusters"
)
STUDY_SCENARIOS.update(
    {
        (_COMPOSITIONS_SLUG, "fold_targeted"): (
            "learned-rule law with the blip 0.1 + W1, fold targeting"
        ),
        (_COMPOSITIONS_SLUG, "weighted"): (
            "learned-rule law with the blip 0.8 W1 + W1^2 - 0.3 and the known weight "
            "1 + 1.5 * 1{W1 > 0}, a misspecified outcome learner"
        ),
        (_COMPOSITIONS_SLUG, "clustered"): (
            "learned-rule law with the blip 0.1 + W1 and a cluster effect of SD 1.5 on the logit "
            "scale, 200 clusters of 10 rows"
        ),
    }
)
STUDY_ARMS.update(
    {
        (_COMPOSITIONS_SLUG, "weighted"): (
            "the learned-rule law with the blip 0.8 W1 + W1^2 - 0.3 and the known weight "
            "1 + 1.5 * 1{W1 > 0}"
        ),
        (_COMPOSITIONS_SLUG, "clustered"): (
            "the learned-rule law with the blip 0.1 + W1 and a cluster effect, in 200 clusters "
            "of 10 rows"
        ),
    }
)
STUDY_ARM_CELLS.update(
    {
        (_COMPOSITIONS_SLUG, "interval_calibration", label, "declared"): (
            "the declared fit with the study's logistic learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in ("fold_targeted", "weighted", "clustered", "clustered_few")
    }
)
STUDY_ARM_CELLS[
    (_COMPOSITIONS_SLUG, "interval_calibration", "clustered", "row_variance_control")
] = (
    "the same estimate with the row-level standard error that ignores the clusters",
    "the SE-ratio interval must fall below the calibration band",
)


#: ``learned-rule-split-mean`` (X11 PR B): the learned-rule value as the mean over five splits.
#: It reads the shared RM30 laws, so only its implementation, its estimand and its
#: independent-splits control need words.
_SPLIT_MEAN_SLUG = "learned-rule-split-mean"
STUDY_ARMS[_SPLIT_MEAN_SLUG, "non_exceptional"] = (
    "the learned-rule law with the blip 0.1 + W1, whose logistic outcome learner is correct"
)
IMPLEMENTATIONS["cleverly-learned-rule-split-mean"] = (
    "`cleverly` fold-evaluated CV-TMLE of the learned-rule value, as the mean over five "
    "independent ten-fold splits"
)
STUDY_ESTIMANDS[_SPLIT_MEAN_SLUG, "ey_learned_rule[learned rule]"] = (
    "mean over five splits of the fold average of the value of the rule learned on each "
    "fold's training rows"
)
STUDY_ARM_CELLS.update(
    {
        (_SPLIT_MEAN_SLUG, "interval_calibration", label, "declared"): (
            "the declared fit with five splits and the study's logistic learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in ("non_exceptional", "misspecified_limit")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_SPLIT_MEAN_SLUG, "interval_calibration", label, "independent_splits_control"): (
            "the same estimate with the mean single-split standard error over the square root "
            "of five, which treats the five splits as independent samples",
            "the SE-ratio interval must fall below the calibration band",
        )
        for label in ("non_exceptional", "misspecified_limit")
    }
)


#: ``learned-rule-fold-covariance`` (X332): the learned-rule interval with the covariance between
#: its folds. The settings, readings and gates are those of
#: ``tests/studies/learned_rule_fold_covariance.py``, restated here.
_LFC_SLUG = "learned-rule-fold-covariance"
PROPERTIES.update(
    {
        "settled_calibration": (
            "where the fold rules settle on one rule, the interval with the covariance between the "
            "folds stays calibrated"
        ),
        "unsettled_coverage": (
            "where the treatment has no effect or a small one, so that the fold rules do not settle, "
            "the interval of the learned value and of its contrasts keeps its coverage"
        ),
        "contrast_calls": (
            "a contrast that `result.contrast()` forms from the learned value and a known regime "
            "keeps its coverage where the fold rules do not settle"
        ),
        "rule_learner_coverage": (
            "the interval keeps its coverage under each other rule learner, where no unit has an "
            "effect"
        ),
        "composition_coverage": (
            "the interval of the learned value keeps its coverage under each composition that "
            "carries the term, where no unit has an effect"
        ),
        "composition_contrasts": (
            "what the intervals of the contrasts with a known regime cover under each composition"
        ),
        "coverage_limits": (
            "what the interval covers for learners whose fold rules jump between two rules, for an "
            "effect that most units lack, for few clusters and for boosted trees"
        ),
        "term_necessity": (
            "the study can see the term: without it the interval covers too little, and with the "
            "squares of the transfers in its place the standard error is too large"
        ),
    }
)
IMPLEMENTATIONS["cleverly-learned-rule-fold-covariance"] = (
    "`cleverly` fold-evaluated CV-TMLE of the learned-rule value, its variance with the "
    "covariance between the folds"
)
STUDY_SCENARIOS[_LFC_SLUG, "exceptional"] = (
    "learned-rule law with no treatment effect for any unit, known treatment mechanism"
)
STUDY_ESTIMANDS[_LFC_SLUG, "ey_learned_rule[learned rule]"] = (
    "fold average of the value of the rule learned on each fold's training rows"
)
_LFC_SETTINGS = {
    "settled": "blip 0.1 + W1",
    "settled_20_covariates": "blip 0.1 + W1, 20 covariates",
    "no_effect": "no effect",
    "weak_effect": "blip 0.15 W1",
    "constant_effect": "constant blip 0.05",
    "no_effect_5_folds": "no effect, 5 folds",
    "no_effect_500_rows": "no effect, 500 rows",
    "blip_learner": "no effect, `LearnedRule(loss='blip')`",
    "classification_learner": "no effect, `LearnedRule(loss='weighted_classification')`",
    "ep_learner": "no effect, `LearnedRule(loss='ep')`",
    "weights": "no effect, observation weights",
    "strata": "no effect, baseline strata on W2",
    "levels": "no effect, an intermediate held at each level",
    "clusters_200": "no effect, 200 clusters of 10 rows",
    "fold_targeting": "no effect, `targeting_scheme='fold'`",
    "stacked": "no effect, the stacked report",
    "estimated_mechanism": "no effect, treatment mechanism estimated by a correct model",
    "five_splits": "no effect, the mean over five splits",
    "clusters_30": "no effect, 30 clusters of 34 rows",
    "bic_10_folds": "constant blip 0.20, outcome terms chosen by BIC, 10 folds",
    "bic_5_folds": "constant blip 0.20, outcome terms chosen by BIC, 5 folds",
    "boosting": "no effect, boosted trees on 4 covariates, 1,000 rows, 5 folds",
    "main_terms_05_10_folds": "constant blip 0.05, main-terms outcome model, 10 folds",
    "main_terms_10_10_folds": "constant blip 0.10, main-terms outcome model, 10 folds",
    "main_terms_05_5_folds": "constant blip 0.05, main-terms outcome model, 5 folds",
    "main_terms_10_5_folds": "constant blip 0.10, main-terms outcome model, 5 folds",
    "no_effect_for_most": "no effect for 60% of units, a correct outcome model",
}
_LFC_TAGS = {
    "value": "the learned value",
    "none": "its contrast with treating no one",
    "all": "its contrast with treating everyone",
}
_LFC_PARTS = {
    "w2_0": " in the stratum W2 = 0",
    "w2_1": " in the stratum W2 = 1",
    "z0": " at level 0",
    "z1": " at level 1",
}
_LFC_RATIO_OF_CONTRASTS = (
    "settled",
    "no_effect",
    "weak_effect",
    "constant_effect",
    "no_effect_5_folds",
)


def _lfc_reading(tag: str) -> str:
    name, _, part = tag.partition("_")
    return _LFC_TAGS[name] + (_LFC_PARTS[part] if part else "")


def _lfc_required(family: str, setting: str, tag: str) -> str:
    if family in ("composition_contrasts", "coverage_limits"):
        return _DIAGNOSTIC_REQUIRED
    rules = ["the 99% coverage interval at or above 0.92"]
    if family == "settled_calibration":
        rules = ["the 99% coverage interval inside 0.92 to 0.98"]
    if family != "contrast_calls" and (
        tag.startswith("value") or setting in _LFC_RATIO_OF_CONTRASTS
    ):
        rules.append("the 99% SE-ratio interval inside 0.93 to 1.07")
    return "; ".join(rules)


_LFC_CELLS: dict[str, tuple[str, ...]] = {
    "settled_calibration": ("settled", "settled_20_covariates"),
    "unsettled_coverage": (
        "no_effect",
        "weak_effect",
        "constant_effect",
        "no_effect_5_folds",
        "no_effect_500_rows",
    ),
    "contrast_calls": ("no_effect", "weak_effect", "constant_effect", "no_effect_5_folds"),
    "rule_learner_coverage": ("blip_learner", "classification_learner", "ep_learner"),
    "composition_coverage": (
        "weights",
        "strata",
        "levels",
        "clusters_200",
        "fold_targeting",
        "stacked",
        "estimated_mechanism",
        "five_splits",
    ),
    "coverage_limits": (
        "clusters_30",
        "bic_10_folds",
        "bic_5_folds",
        "boosting",
        "main_terms_05_10_folds",
        "main_terms_10_10_folds",
        "main_terms_05_5_folds",
        "main_terms_10_5_folds",
        "no_effect_for_most",
    ),
}
_LFC_CELLS["composition_contrasts"] = _LFC_CELLS["composition_coverage"]


def _lfc_tags(family: str, setting: str) -> tuple[str, ...]:
    if setting in (
        "blip_learner",
        "classification_learner",
        "ep_learner",
        "clusters_30",
        "boosting",
    ):
        return ("value",)
    names = {
        "contrast_calls": ("none", "all"),
        "composition_coverage": ("value",),
        "composition_contrasts": ("none", "all"),
    }.get(family, ("value", "none", "all"))
    parts = {"strata": ("", "_w2_0", "_w2_1"), "levels": ("_z0", "_z1")}.get(setting, ("",))
    return tuple(f"{name}{part}" for name in names for part in parts)


STUDY_CELLS.update(
    {
        (_LFC_SLUG, family, f"{setting}__{tag}"): (
            f"{_LFC_SETTINGS[setting]}: {_lfc_reading(tag)}"
            + (" from `result.contrast()`" if family == "contrast_calls" else ""),
            _lfc_required(family, setting, tag),
        )
        for family, settings in _LFC_CELLS.items()
        for setting in settings
        for tag in _lfc_tags(family, setting)
    }
)
STUDY_CELLS.update(
    {
        (_LFC_SLUG, "term_necessity", f"no_effect__{tag}__curve_alone"): (
            f"no effect: {words}, the same fits without the term",
            "control: the 99% coverage interval below 0.92",
        )
        for tag, words in _LFC_TAGS.items()
    }
)
STUDY_CELLS[_LFC_SLUG, "term_necessity", "no_effect__value__squared_transfers"] = (
    "no effect: the learned value, the same fits with the squares of the transfers as the term",
    "control: the 99% SE-ratio interval above 1.07",
)


#: ``learned-rule-optimal-regret`` (X331): the interval of the optimal rule's value with the
#: allowance for the learned rules' regret. The settings, readings and gates are those of
#: ``tests/studies/learned_rule_optimal_regret.py``, restated here.
_LOR_SLUG = "learned-rule-optimal-regret"
PROPERTIES.update(
    {
        "regret_coverage": (
            "the interval of the optimal rule's value stays calibrated as covariates are added, "
            "with 5 folds and with 500 rows"
        ),
        "regret_large_sample": (
            "the interval keeps its coverage at 10,000 rows, where the gap it allows for is a small "
            "share of the value and still a large share of a standard error"
        ),
        "allowance_necessity": (
            "the study can see the allowance: without it, and with it on the wrong end, the interval "
            "covers too little"
        ),
        "regret_compositions": (
            "what the interval covers for contrasts, strata, weights, an intermediate held at each "
            "level and an EP rule learner"
        ),
        "regret_limits": (
            "what the interval covers where effects are small or absent, and for outcome models that "
            "choose or shrink their terms"
        ),
    }
)
IMPLEMENTATIONS["cleverly-learned-rule-optimal-regret"] = (
    "`cleverly` fold-evaluated CV-TMLE of the optimal rule's value, its interval with the allowance "
    "for regret"
)
STUDY_SCENARIOS[_LOR_SLUG, "non_exceptional"] = (
    "learned-rule law with blip 0.1 + W1 and 2 covariates, known treatment mechanism"
)
STUDY_ESTIMANDS[_LOR_SLUG, "ey_optimal_rule[learned rule]"] = "value of the optimal rule"
_LOR_SETTINGS = {
    "covariates_2": "blip 0.1 + W1, 2 covariates",
    "covariates_20": "blip 0.1 + W1, 20 covariates",
    "covariates_30": "blip 0.1 + W1, 30 covariates",
    "covariates_20_5_folds": "blip 0.1 + W1, 20 covariates, 5 folds",
    "covariates_10_500_rows": "blip 0.1 + W1, 10 covariates, 500 rows",
    "covariates_40_10000_rows": "blip 0.1 + W1, 40 covariates, 10,000 rows",
    "weights": "20 covariates, observation weights",
    "strata": "20 covariates, baseline strata on W2",
    "contrasts": "20 covariates, contrasts with known regimes",
    "contrasts_reversed": "20 covariates, the learned rule as the reference of the contrasts",
    "levels": "20 covariates, an intermediate held at each level",
    "ep_learner": "2 covariates, `LearnedRule(loss='ep')`",
    "weak_effect": "blip 0.15 W1",
    "small_constant_effect": "constant blip 0.15",
    "very_weak_effect": "blip 0.05 W1",
    "very_small_constant_effect": "constant blip 0.05",
    "bic_learner": "constant blip 0.20, outcome terms chosen by BIC, 5 folds",
    "ridge_learner": "blip 0.1 + W1, 20 covariates, a ridge outcome model",
    "no_effect": "no effect, 20 covariates",
}
_LOR_READINGS = {
    "value": "the optimal value",
    "none": "its contrast with treating no one",
    "all": "its contrast with treating everyone",
    "value_w2_0": "the optimal value in the stratum W2 = 0",
    "value_w2_1": "the optimal value in the stratum W2 = 1",
    "value_z0": "the optimal value at level 0",
    "value_z1": "the optimal value at level 1",
}
_LOR_GATES = {
    "regret_coverage": "the 99% coverage interval inside 0.92 to 0.98",
    "regret_large_sample": "the 99% coverage interval at or above 0.92",
    "regret_compositions": _DIAGNOSTIC_REQUIRED,
    "regret_limits": _DIAGNOSTIC_REQUIRED,
}
_LOR_CELLS: dict[str, dict[str, tuple[str, ...]]] = {
    "regret_coverage": dict.fromkeys(
        (
            "covariates_2",
            "covariates_20",
            "covariates_30",
            "covariates_20_5_folds",
            "covariates_10_500_rows",
        ),
        ("value",),
    ),
    "regret_large_sample": {"covariates_40_10000_rows": ("value",)},
    "regret_compositions": {
        "weights": ("value",),
        "strata": ("value", "value_w2_0", "value_w2_1"),
        "contrasts": ("value", "none", "all"),
        "contrasts_reversed": ("value", "none", "all"),
        "levels": ("value_z0", "value_z1"),
        "ep_learner": ("value",),
    },
    "regret_limits": dict.fromkeys(
        (
            "weak_effect",
            "small_constant_effect",
            "very_weak_effect",
            "very_small_constant_effect",
            "bic_learner",
        ),
        ("value", "none", "all"),
    )
    | {"ridge_learner": ("value",), "no_effect": ("value",)},
}
STUDY_CELLS.update(
    {
        (_LOR_SLUG, family, f"{setting}__{tag}"): (
            f"{_LOR_SETTINGS[setting]}: {_LOR_READINGS[tag]}",
            _LOR_GATES[family],
        )
        for family, settings in _LOR_CELLS.items()
        for setting, tags in settings.items()
        for tag in tags
    }
)
STUDY_CELLS.update(
    {
        (_LOR_SLUG, "allowance_necessity", f"covariates_20__value__{kind}"): (
            f"{_LOR_SETTINGS['covariates_20']}: the optimal value, the same fits {words}",
            "control: the 99% coverage interval below 0.92",
        )
        for kind, words in (
            ("no_allowance", "without the allowance"),
            ("wrong_side", "with the allowance on the other end"),
        )
    }
)


#: ``learned-rule-learners`` (X11 PR C): the learned-rule value when a blip or a
#: weighted-classification rule learner sets each fold's rule.
_LEARNERS_SLUG = "learned-rule-learners"
IMPLEMENTATIONS["cleverly-learned-rule-learners"] = (
    "`cleverly` fold-evaluated CV-TMLE of the learned-rule value, with a rule learner fitted to "
    "the blip pseudo-outcome on each fold's training rows"
)
_LEARNERS_LAW = "the learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, whose logistic outcome learner has no W1^2 term"
STUDY_ARMS.update(
    {
        (_LEARNERS_SLUG, "blip"): (
            f"{_LEARNERS_LAW}, with `LearnedRule(loss='blip')` on a quadratic basis and linear "
            "regression"
        ),
        (_LEARNERS_SLUG, "weighted_classification"): (
            f"{_LEARNERS_LAW}, with `LearnedRule(loss='weighted_classification')` on a "
            "quadratic basis and logistic regression"
        ),
    }
)
STUDY_SCENARIOS.update(
    {
        (_LEARNERS_SLUG, "blip"): (
            "learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, a misspecified outcome learner, "
            "and a blip rule learner"
        ),
        (_LEARNERS_SLUG, "weighted_classification"): (
            "learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, a misspecified outcome learner, "
            "and a weighted-classification rule learner"
        ),
    }
)
STUDY_ESTIMANDS[_LEARNERS_SLUG, "ey_learned_rule[learned rule]"] = (
    "fold average of the value of the rule that a rule learner fits on each fold's training rows"
)
STUDY_ARM_CELLS.update(
    {
        (_LEARNERS_SLUG, "interval_calibration", label, "declared"): (
            "the declared fit with the study's rule learner and logistic nuisance learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in ("blip", "weighted_classification")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_LEARNERS_SLUG, "interval_calibration", label, "validation_rule_control"): (
            "the same sample and folds with each fold's rule learner fitted on that fold's own "
            "validation rows, so the rule has seen the rows that evaluate it",
            "the coverage interval must fall below the calibration band",
        )
        for label in ("blip", "weighted_classification")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_LEARNERS_SLUG, "small_sample_diagnostic", label, "n1000"): (
            "the declared fit at n = 1,000, reported without a verdict",
            "none. The cell reports the SE ratio, coverage and bias at the smaller size",
        )
        for label in ("blip", "weighted_classification")
    }
)


#: ``fold-evaluated-strata`` (X11 PR E1, X28): fold-evaluated CV-TMLE with baseline strata.
_STRATA_SLUG = "fold-evaluated-strata"
IMPLEMENTATIONS["cleverly-fold-evaluated-strata"] = (
    "`cleverly` fold-evaluated CV-TMLE with baseline strata: each stratum estimate is the fold "
    "average of the stratum plug-ins, and the marginal is their share mixture"
)
_STRATA_LAW = (
    "W1 ~ U(-1, 1), W2 ~ Bernoulli(0.5), logit g0 = 0.3 W1 - 0.2 W2, and three strata cut "
    "from W1 at shares 0.2, 0.35 and 0.45"
)
STUDY_SCENARIOS.update(
    {
        (_STRATA_SLUG, "unweighted"): (
            f"{_STRATA_LAW}; a beta outcome with the blip 0.1 + 1.5 W1, rows only"
        ),
        (_STRATA_SLUG, "weighted"): (
            f"{_STRATA_LAW}; a beta outcome with the blip 0.1 + 1.5 W1 and the known weight "
            "1 + 1.5 W2"
        ),
        (_STRATA_SLUG, "binary_unweighted"): (
            f"{_STRATA_LAW}; a binary outcome with the blip 0.1 - 0.3 W1, rows only"
        ),
        (_STRATA_SLUG, "binary_weighted"): (
            f"{_STRATA_LAW}; a binary outcome with the blip 0.1 - 0.3 W1 and the known weight "
            "1 + 1.5 W2"
        ),
    }
)
_STRATA_CALIBRATION = [
    f"{setting}_{target}_{part}"
    for setting in ("unweighted", "weighted", "binary_unweighted", "binary_weighted")
    for target in _STRATA_TARGETS
    for part in _STRATA_PARTS
]
_STRATA_BELOW = "the SE-ratio interval must fall below the calibration band"
STUDY_ARM_CELLS.update(
    {
        (_STRATA_SLUG, "interval_calibration", label, "declared"): (
            "the declared fold-evaluated stratified fit with correctly specified learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in _STRATA_CALIBRATION
    }
)
STUDY_ARM_CELLS.update(
    {
        (_STRATA_SLUG, "interval_calibration", label, "unnormalised_curve_control"): (
            "the same fit with each fold's stratum curve not divided by the fold's own stratum "
            "share, so its SE is about the stratum share times the reported one",
            _STRATA_BELOW,
        )
        for label in _STRATA_CALIBRATION
        if not label.endswith("_all")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_STRATA_SLUG, "interval_calibration", label, "share_dropped_control"): (
            "the same fit with the marginal curve missing its share term, the spread of the "
            "stratum estimates over the strata",
            _STRATA_BELOW,
        )
        for label in (
            "unweighted_ate_all",
            "unweighted_ey1_all",
            "weighted_ate_all",
            "weighted_ey1_all",
        )
    }
)
_STRATA_NECESSITY = [
    f"unweighted_{target}_{part}" for target in _STRATA_TARGETS for part in ("s0", "s1", "s2")
]
STUDY_ARM_CELLS.update(
    {
        (_STRATA_SLUG, "targeting_necessity", label, "targeted"): (
            "the fit with an outcome learner that sees neither W1 nor the stratum, so its "
            "initial plug-in is nearly the same in every stratum and targeting does the "
            "stratum adjusting",
            "bias interval inside the equivalence margin",
        )
        for label in _STRATA_NECESSITY
    }
)
STUDY_ARM_CELLS.update(
    {
        (_STRATA_SLUG, "targeting_necessity", label, "untargeted"): (
            "the same fit without its fluctuation: the fold average of the stratum-blind "
            "initial stratum plug-ins",
            "bias interval must fall entirely outside the margin",
        )
        for label in _STRATA_NECESSITY
    }
)
STUDY_ARM_CELLS.update(
    {
        (_STRATA_SLUG, "sparse_event_diagnostic", f"binary_sparse_{target}_{part}", "diagnostic"): (
            "the declared fit and the stacked stratified fit (cv_evaluation=False) on the same "
            "samples and folds at n = 1,000, reported without a verdict",
            "none. The cell reports both fits' coverage and SE ratio and the stratum-arm event "
            "count",
        )
        for target in _STRATA_TARGETS
        for part in _STRATA_PARTS
    }
)


#: ``learned-rule-strata`` (X11 PR E2, X11 (m)): the learned-rule value inside baseline strata.
# X158-F2: the continuous-dose MSM interval-calibration and wrong-outcome cells of the
# stratified incremental and MSM study.  Every n = 2,000 calibration cell, every intercept
# under the wrong outcome model, and the logit v1 slope's control are diagnostic readings.
_DOSE_SLUG = "canonical-stratified-incremental-msm"
_DOSE_SCOPES = ("marginal", "v0", "v1", "v2")
_DOSE_FIT = (
    "the in-sample dose MSM fit with the correct outcome regression on (A, W, V, A V) and the "
    "interval-normal hazard, which contains the law's binned dose density"
)
STUDY_ARM_CELLS.update(
    {
        (_DOSE_SLUG, "interval_calibration", f"dose_{link}_n{n}_{scope}_{term}", control): (
            tested,
            required if n == 8000 else _DIAGNOSTIC_REQUIRED,
        )
        for link in ("identity", "logit")
        for n in (8000, 2000)
        for scope in _DOSE_SCOPES
        for term in ("intercept", "a")
        for control, tested, required in (
            (
                "correctly_specified",
                _DOSE_FIT,
                "SE ratio and coverage intervals both inside their calibration bands",
            ),
            (
                "shrunken_se_control",
                "the same fits with the reported standard errors multiplied by a declared "
                "factor below one",
                "the SE-ratio interval must fall below the calibration band",
            ),
            (
                "noise_control",
                "the same fits with independent noise, sized by the coefficient's asymptotic standard deviation, "
                "added to each estimate",
                "the SE-ratio interval must fall below the calibration band",
            ),
        )
    }
)
STUDY_ARM_CELLS.update(
    {
        (_DOSE_SLUG, "double_robustness", f"dose_{link}_{scope}_{term}", "treatment_correct"): (
            "the outcome regression sees only (A, W), so it omits V and A V, while the "
            "interval-normal hazard is correct; n = 2,000",
            "bias interval inside the equivalence margin, with the reported standard error on "
            "the scale of the empirical spread"
            if term == "a"
            else _DIAGNOSTIC_REQUIRED,
        )
        for link in ("identity", "logit")
        for scope in _DOSE_SCOPES
        for term in ("intercept", "a")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_DOSE_SLUG, "double_robustness", f"dose_{link}_{scope}_{term}", "untargeted"): (
            "the untargeted initial projection of the same wrong outcome model",
            "bias interval must fall entirely outside the margin"
            if term == "a" and (link, scope) != ("logit", "v1")
            else _DIAGNOSTIC_REQUIRED,
        )
        for link in ("identity", "logit")
        for scope in _DOSE_SCOPES
        for term in ("intercept", "a")
    }
)
_LEARNED_STRATA_SLUG = "learned-rule-strata"
IMPLEMENTATIONS["cleverly-learned-rule-strata"] = (
    "`cleverly` fold-evaluated learned-rule value with baseline strata: each stratum estimate "
    "is the fold average of the stratum plug-ins at the fold's learned rule, and the marginal "
    "is their share mixture"
)
STUDY_SCENARIOS.update(
    {
        (_LEARNED_STRATA_SLUG, "unweighted"): (
            f"{_STRATA_LAW}; a beta outcome with the blip 0.1 + 1.5 W1, rows only"
        ),
        (_LEARNED_STRATA_SLUG, "weighted"): (
            f"{_STRATA_LAW}; a beta outcome with the blip 0.1 + 1.5 W1 and the known weight "
            "1 + 1.5 W2"
        ),
        (_LEARNED_STRATA_SLUG, "binary_steep"): (
            f"{_STRATA_LAW}; a binary outcome with the blip -1.2 + 3.0 W1, rows only"
        ),
        (_LEARNED_STRATA_SLUG, "binary_steep_weighted"): (
            f"{_STRATA_LAW}; a binary outcome with the blip -1.2 + 3.0 W1 and the known weight "
            "1 + 1.5 W2"
        ),
    }
)
_LEARNED_STRATA_CALIBRATION = [
    f"{setting}_{part}"
    for setting in ("unweighted", "weighted", "binary_steep", "binary_steep_weighted")
    for part in _STRATA_PARTS
]
STUDY_ARM_CELLS.update(
    {
        (_LEARNED_STRATA_SLUG, "interval_calibration", label, "declared"): (
            "the declared stratified learned-rule fit with correctly specified learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in _LEARNED_STRATA_CALIBRATION
    }
)
STUDY_ARM_CELLS.update(
    {
        (_LEARNED_STRATA_SLUG, "interval_calibration", label, "unnormalised_curve_control"): (
            "the same fit with each fold's stratum curve not divided by the fold's own stratum "
            "share, so its SE is about the stratum share times the reported one",
            _STRATA_BELOW,
        )
        for label in _LEARNED_STRATA_CALIBRATION
        if not label.endswith("_all")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_LEARNED_STRATA_SLUG, "interval_calibration", label, "share_dropped_control"): (
            "the same fit with the marginal curve missing its share term, the spread of the "
            "stratum estimates over the strata",
            _STRATA_BELOW,
        )
        for label in ("unweighted_all", "weighted_all")
    }
)
_LEARNED_STRATA_NECESSITY = [f"unweighted_{part}" for part in ("s0", "s1", "s2")]
STUDY_ARM_CELLS.update(
    {
        (_LEARNED_STRATA_SLUG, "targeting_necessity", label, "targeted"): (
            "the fit with an outcome learner that sees neither W1 nor the stratum, so its "
            "initial plug-in is nearly the same in every stratum and its rule reads W2 alone; "
            "the truth is the harness refit with that learner",
            "bias interval inside the equivalence margin",
        )
        for label in _LEARNED_STRATA_NECESSITY
    }
)
STUDY_ARM_CELLS.update(
    {
        (_LEARNED_STRATA_SLUG, "targeting_necessity", label, "untargeted"): (
            "the same fit without its fluctuation: the fold average of the stratum-blind "
            "initial stratum plug-ins at the fit's rule",
            "bias interval must fall entirely outside the margin",
        )
        for label in _LEARNED_STRATA_NECESSITY
    }
)
STUDY_ARM_CELLS.update(
    {
        (_LEARNED_STRATA_SLUG, "weak_margin_diagnostic", f"{setting}_{part}", "diagnostic"): (
            "the declared fit and the same fit without strata on the same samples and folds at "
            "n = 1,000, reported without a verdict",
            "none. The cell reports both fits' coverage and SE ratio and the boundary "
            "stratum's fold-rule disagreement",
        )
        for setting in ("binary_weak", "binary_moderate")
        for part in _STRATA_PARTS
    }
)


#: ``learned-rule-stacked`` (X11 PR F1, X11 (e)): the stacked report of the learned-rule value.
#: The laws are those of ``tests/studies/_learned_rule_stacked_law.py``.
_STACKED_SLUG = "learned-rule-stacked"
IMPLEMENTATIONS["cleverly-learned-rule-stacked"] = (
    "`cleverly` stacked report of the learned-rule value: one pooled fluctuation over every "
    "validation row, each fold weighted by its share of the weight mass, and the curve centred "
    "at the pooled estimate"
)
STUDY_ESTIMANDS[_STACKED_SLUG, "ey_learned_rule[learned rule]"] = (
    "fold-mass-weighted average of the value of the rule learned on each fold's training rows"
)
STUDY_SCENARIOS.update(
    {
        (_STACKED_SLUG, "rows"): (
            "learned-rule law with the blip 0.1 + W1, rows only, ten equal folds"
        ),
        (_STACKED_SLUG, "weighted"): (
            "learned-rule law with the blip 0.8 W1 + W1^2 - 0.3 and the known weight "
            "1 + 1.5 * 1{W1 > 0}, a misspecified outcome learner"
        ),
        (_STACKED_SLUG, "clustered"): (
            "learned-rule law with the blip 0.1 + W1 and a cluster effect of SD 1.0 on the logit "
            "scale, 200 clusters of size 5 + Binomial(10, expit(1.5 z)) that rises with the "
            "effect"
        ),
    }
)
STUDY_ARMS.update(
    {
        (_STACKED_SLUG, "weighted"): (
            "the learned-rule law with the blip 0.8 W1 + W1^2 - 0.3 and the known weight "
            "1 + 1.5 * 1{W1 > 0}"
        ),
        (_STACKED_SLUG, "clustered"): (
            "the learned-rule law with the blip 0.1 + W1 and a cluster effect, in 200 clusters "
            "whose size rises with the effect"
        ),
    }
)
STUDY_ARM_CELLS.update(
    {
        (_STACKED_SLUG, "interval_calibration", label, "declared"): (
            "the declared stacked fit with the study's logistic learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in ("rows", "weighted", "clustered")
    }
)
STUDY_ARM_CELLS[(_STACKED_SLUG, "interval_calibration", "clustered", "row_variance_control")] = (
    "the same estimate with the row-level centred standard error that ignores the clusters",
    "the SE-ratio interval must fall below the calibration band",
)
STUDY_ARM_CELLS[(_STACKED_SLUG, "fold_evaluated_reporting", "clustered", "fold_evaluated")] = (
    "the fold-evaluated fit (cv_evaluation=True) on every clustered calibration draw, with the "
    "same folds and rules, read against the 1/V average of the same fold values",
    "none. The cell reports the fold-evaluated bias beside the stacked bias and their paired "
    "error difference",
)


#: ``learned-rule-in-sample`` (X11 PR F2, X11 (a)): one rule learned on every row and its value
#: estimated on the same rows (``cross_fit=False``). The laws are RM30's; the learners are those
#: of ``tests/studies/_learned_rule_in_sample_law.py``.
_IN_SAMPLE_SLUG = "learned-rule-in-sample"
IMPLEMENTATIONS["cleverly-learned-rule-in-sample"] = (
    "`cleverly` in-sample TMLE of the learned-rule value: one plug-in rule learned from the "
    "outcome regression fitted on every row, and one regime fluctuation at that rule on the "
    "same rows"
)
STUDY_ESTIMANDS[_IN_SAMPLE_SLUG, "ey_learned_rule[learned rule]"] = (
    "value of the one rule learned on every row"
)
STUDY_SCENARIOS.update(
    {
        (_IN_SAMPLE_SLUG, "non_exceptional"): (
            "learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome "
            "learner"
        ),
        (_IN_SAMPLE_SLUG, "misspecified_limit"): (
            "learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, an interaction logistic "
            "outcome learner with no W1^2 term"
        ),
    }
)
STUDY_ARMS.update(
    {
        (_IN_SAMPLE_SLUG, "non_exceptional"): (
            "the learned-rule law with the blip 0.1 + W1, whose interaction logistic outcome "
            "learner is correct"
        ),
        (_IN_SAMPLE_SLUG, "misspecified_limit"): (
            "the learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, whose interaction "
            "logistic outcome learner has no W1^2 term"
        ),
    }
)
STUDY_ARM_CELLS.update(
    {
        (_IN_SAMPLE_SLUG, "interval_calibration", label, "declared"): (
            "the declared in-sample fit with the study's parametric logistic learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in ("non_exceptional", "misspecified_limit")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_IN_SAMPLE_SLUG, "target_distinction", label, "fold_average"): (
            "every declared calibration fit read against the fold average (1/10) sum_v "
            "Psi_{d_v}(P0) of the rules the declared learner learns on ten training folds of "
            "the same draw",
            "none. The cell reports the mean gap between the two targets, its SD over the "
            "error SD, and the share of the grid on which the fold rules differ from the "
            "full-sample rule",
        )
        for label in ("non_exceptional", "misspecified_limit")
    }
)
STUDY_ARM_CELLS[
    (_IN_SAMPLE_SLUG, "interval_calibration", "non_exceptional", "interpolating_control")
] = (
    "an interpolating tree (min_samples_leaf=1, probabilities clipped to [0.01, 0.99]), an "
    "adaptive outcome learner fitted in sample on the same draw and read against the value of "
    "its own rule",
    "the SE-ratio interval must fall below the calibration band",
)
STUDY_ARM_CELLS.update(
    {
        (_IN_SAMPLE_SLUG, "targeting_necessity", "non_exceptional", "targeted"): (
            "the in-sample fit with WithoutW1MainLogistic, a parametric outcome learner with "
            "no W1 main term, so targeting does the adjusting",
            "bias interval inside the equivalence margin",
        ),
        (_IN_SAMPLE_SLUG, "targeting_necessity", "non_exceptional", "untargeted"): (
            "the same fit's initial plug-in mean at its own rule, with no fluctuation",
            "bias interval must fall entirely outside the margin",
        ),
    }
)
#: ``non_exceptional_drop_w1`` is no arm of :data:`ARMS`, so these cells are read whole.
CELLS.update(
    {
        ("weak_limit_necessity", "non_exceptional_drop_w1__targeted"): (
            "the learned-rule law with the blip 0.1 + W1: the in-sample fit with RM30's "
            "drop_w1 outcome learner, whose limit benefit (0.037 and 0.049) is too weak at "
            "n = 2,000 for its rule to settle",
            "none. The cell reports the bias, the share of draws whose rule flipped, and the "
            "bias on settled and on flipped draws",
        ),
        ("weak_limit_necessity", "non_exceptional_drop_w1__untargeted"): (
            "the learned-rule law with the blip 0.1 + W1: the same drop_w1 fit's initial "
            "plug-in mean at its own rule, with no fluctuation",
            "none. The cell reports the bias and the displacement from the targeted arm",
        ),
    }
)


#: ``learned-rule-contrast`` (X11 PR G, X11 (c)): the learned rule beside ``Static(1)`` and
#: ``Static(0)`` in one fit, with each known value and each contrast. The laws and learners are
#: RM30's; the cell names are those of ``tests/studies/learned_rule_contrast.py``.
_CONTRAST_SLUG = "learned-rule-contrast"
IMPLEMENTATIONS["cleverly-learned-rule-contrast"] = (
    "`cleverly` cross-validated TMLE of the learned-rule value beside two known regimes: each "
    "fold's plug-in rule and Static(1) and Static(0) as columns of one regime set on the same "
    "folds, one pooled fluctuation over every column, and each contrast's curve the difference "
    "of the two curves"
)
STUDY_ESTIMANDS.update(
    {
        (_CONTRAST_SLUG, "ey_learned_rule[learned rule]"): (
            "fold average of the values of the rules learned on each training fold"
        ),
        (_CONTRAST_SLUG, "ey_known_regime[always 1]"): "mean outcome if everyone is treated",
        (_CONTRAST_SLUG, "ey_known_regime[always 0]"): "mean outcome if no one is treated",
        (_CONTRAST_SLUG, "ate_learned_rule[learned rule vs always 1]"): (
            "the learned-rule value minus the mean outcome if everyone is treated"
        ),
        (_CONTRAST_SLUG, "ate_learned_rule[learned rule vs always 0]"): (
            "the learned-rule value minus the mean outcome if no one is treated"
        ),
    }
)
STUDY_SCENARIOS[(_CONTRAST_SLUG, "non_exceptional")] = (
    "learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner, "
    "fold-evaluated report"
)
STUDY_ARM_CELLS.update(
    {
        (_CONTRAST_SLUG, "interval_calibration", f"non_exceptional_{report}_{tag}", "declared"): (
            "the declared fit beside Static(1) and Static(0), with the study's logistic learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for report in _CONTRAST_REPORTS
        for tag in _CONTRAST_TAGS
    }
)
STUDY_ARM_CELLS.update(
    {
        (
            _CONTRAST_SLUG,
            "conservative_coverage",
            f"misspecified_limit_{report}_{tag}",
            "declared",
        ): (
            "the declared fit beside Static(1) and Static(0), with the correct logistic "
            "treatment model fitted by maximum likelihood",
            "bias interval inside the margin, and the coverage interval's lower end at or "
            "above 0.92; the SE ratio is read by no verdict",
        )
        for report in _CONTRAST_REPORTS
        for tag in _CONTRAST_TAGS
    }
)
STUDY_ARM_CELLS.update(
    {
        (
            _CONTRAST_SLUG,
            "conservative_coverage",
            f"misspecified_limit_{report}_{tag}",
            "shrunken_coverage_control",
        ): (
            "the declared fit's standard errors multiplied by 0.60",
            "the coverage interval must lie wholly below 0.92",
        )
        for report in _CONTRAST_REPORTS
        for tag in _CONTRAST_TAGS
    }
)
_CONTRAST_SE_CELLS = {
    ("contrast_covariance", "correlation_one_control"): (
        "the declared contrast with the standard error abs(se_L - se_K), which it would have if "
        "the learned and the known value had correlation one",
        "the coverage interval must lie wholly below 0.80",
    ),
    ("independent_se_diagnostic", "independent_se"): (
        "the declared contrast with the standard error sqrt(se_L^2 + se_K^2), which it would "
        "have if the learned and the known value were independent",
        "none. The cell reports the SE ratio and the coverage",
    ),
}
STUDY_ARM_CELLS.update(
    {
        (_CONTRAST_SLUG, family, f"{law}_{report}_{tag}", kind): words
        for (family, kind), words in _CONTRAST_SE_CELLS.items()
        for law in _CONTRAST_LAWS
        for report in _CONTRAST_REPORTS
        for tag in ("contrast_1", "contrast_0")
    }
)
STUDY_ARM_CELLS.update(
    {
        (_CONTRAST_SLUG, "targeting_necessity", "drop_w1_contrast_0", "targeted"): (
            "the declared fit beside Static(1) and Static(0) with drop_w1, a saturated outcome "
            "learner in (A, W2) with no W1 term, so targeting does the adjusting",
            "bias interval inside the equivalence margin",
        ),
        (_CONTRAST_SLUG, "targeting_necessity", "drop_w1_contrast_0", "untargeted"): (
            "the same fit's initial plug-in contrast, the difference of the fold-weighted "
            "untargeted values, with no fluctuation",
            "bias interval must fall entirely outside the margin",
        ),
    }
)


#: ``learned-rule-contrast-comparators`` (X123 (d)): the learned rule beside ``Static(0)``, two
#: known stochastic regimes and the natural course in one fit (fit C), and beside the natural
#: course alone (fit N). The laws and learners are RM30's; the cell names are those of
#: ``tests/studies/learned_rule_contrast_comparators.py``.
_COMPARATORS_SLUG = "learned-rule-contrast-comparators"
_FIT_C = "the declared fit beside Static(0), coin, offer and the natural course"
_FIT_N = "the declared fit beside the natural course alone"
IMPLEMENTATIONS["cleverly-learned-rule-contrast-comparators"] = (
    "`cleverly` cross-validated TMLE of the learned-rule value beside known stochastic regimes "
    "and the natural course: each fold's plug-in rule and each known regime as columns of one "
    "regime set under one pooled fluctuation, the natural course the fold mean of the observed "
    "outcome outside it, and each contrast's curve the difference of the two curves"
)
_COMPARATOR_ESTIMANDS = {
    "ey_learned_rule[learned rule]": (
        "fold average of the values of the rules learned on each training fold"
    ),
    "ey_known_regime[always 0]": "mean outcome if no one is treated",
    "ey_known_regime[coin]": "mean outcome if each person is treated with probability 0.5",
    "ey_known_regime[offer]": (
        "mean outcome if each person with W1 > 0 is treated with probability 0.5 and no one else"
    ),
    "ey_natural_course[natural course]": "mean outcome under the treatment people actually got",
    "ate_learned_rule[learned rule vs always 0]": (
        "the learned-rule value minus the mean outcome if no one is treated"
    ),
    "ate_learned_rule[learned rule vs coin]": (
        "the learned-rule value minus the mean outcome under the coin regime"
    ),
    "ate_learned_rule[learned rule vs offer]": (
        "the learned-rule value minus the mean outcome under the offer regime"
    ),
    "ate_learned_rule[learned rule vs natural course]": (
        "the learned-rule value minus the mean outcome under the treatment people actually got"
    ),
}
STUDY_ESTIMANDS.update(
    {(_COMPARATORS_SLUG, name): words for name, words in _COMPARATOR_ESTIMANDS.items()}
)
STUDY_ESTIMANDS.update(
    {
        (_COMPARATORS_SLUG, f"natural course alone: {name}"): f"{words}, from the fit beside "
        "the natural course alone"
        for name, words in _COMPARATOR_ESTIMANDS.items()
        if name.startswith(("ey_learned_rule", "ate_learned_rule[learned rule vs natural"))
    }
)
STUDY_SCENARIOS[(_COMPARATORS_SLUG, "non_exceptional")] = (
    "learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner, "
    "fold-evaluated report"
)
_COMPARATOR_CONTRASTS = (
    "contrast_0",
    "contrast_coin",
    "contrast_offer",
    "contrast_natural",
    "alone_contrast_natural",
)


def _comparator_fit(tag: str) -> str:
    return _FIT_N if tag.startswith("alone_") else _FIT_C


STUDY_ARM_CELLS.update(
    {
        (
            _COMPARATORS_SLUG,
            "interval_calibration",
            f"non_exceptional_{report}_{tag}",
            "declared",
        ): (
            f"{_comparator_fit(tag)}, with the study's logistic learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for report in _CONTRAST_REPORTS
        for tag in _COMPARATOR_TAGS
    }
)
STUDY_ARM_CELLS.update(
    {
        (
            _COMPARATORS_SLUG,
            "conservative_coverage",
            f"misspecified_limit_{report}_{tag}",
            "declared",
        ): (
            f"{_comparator_fit(tag)}, with the correct logistic treatment model fitted by "
            "maximum likelihood",
            "bias interval inside the margin, and the coverage interval's lower end at or "
            "above 0.92; the SE ratio is read by no verdict",
        )
        for report in _CONTRAST_REPORTS
        for tag in _COMPARATOR_CONTRASTS
    }
)
STUDY_ARM_CELLS.update(
    {
        (
            _COMPARATORS_SLUG,
            "conservative_coverage",
            f"misspecified_limit_{report}_{tag}",
            "shrunken_coverage_control",
        ): (
            "the declared fit's standard errors multiplied by 0.60",
            "the coverage interval must lie wholly below 0.92",
        )
        for report in _CONTRAST_REPORTS
        for tag in _COMPARATOR_CONTRASTS
    }
)
STUDY_ARM_CELLS.update(
    {
        (_COMPARATORS_SLUG, family, f"{law}_{report}_{tag}", kind): (
            words[0].replace("the known value", "the comparator's value").replace("se_K", "se_C"),
            words[1],
        )
        for (family, kind), words in _CONTRAST_SE_CELLS.items()
        for law in _CONTRAST_LAWS
        for report in _CONTRAST_REPORTS
        for tag in _COMPARATOR_CONTRASTS
    }
)
STUDY_ARM_CELLS.update(
    {
        (_COMPARATORS_SLUG, "targeting_necessity", "drop_w1_contrast_offer", "targeted"): (
            f"{_FIT_C} with drop_w1, a saturated outcome learner in (A, W2) with no W1 term, so "
            "targeting does the adjusting",
            "bias interval inside the equivalence margin",
        ),
        (_COMPARATORS_SLUG, "targeting_necessity", "drop_w1_contrast_offer", "untargeted"): (
            "the same fit's initial plug-in contrast, the difference of the fold-weighted "
            "untargeted values, with no fluctuation",
            "bias interval must fall entirely outside the margin",
        ),
    }
)


#: ``learned-rule-arms`` (X11 PR H, X11 (d)): the plug-in rule over three arms, the argmax of
#: each fold's outcome model with a tie to the lowest arm code. The law and learners are those
#: of ``tests/studies/_learned_rule_arms_law.py``; the cell names are those of
#: ``tests/studies/learned_rule_arms.py``.
_ARMS_SLUG = "learned-rule-arms"
IMPLEMENTATIONS["cleverly-learned-rule-arms"] = (
    "`cleverly` cross-validated TMLE of the learned-rule value over three arms: each fold's "
    "rule the argmax of its outcome model over the arms, a tie to the lowest arm code, one "
    "pooled fluctuation and the fold-evaluated report"
)
STUDY_ESTIMANDS[_ARMS_SLUG, "ey_learned_rule[learned rule]"] = (
    "fold average of the values of the three-arm rules learned on each training fold"
)
STUDY_SCENARIOS[(_ARMS_SLUG, "three_arms")] = (
    "three-arm law with a multinomial logistic treatment mechanism, a correct arm-interacted "
    "logistic outcome learner, fold-evaluated report"
)
STUDY_ARM_CELLS.update(
    {
        (_ARMS_SLUG, "interval_calibration", "three_arms", "declared"): (
            "the declared fit with the study's logistic learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        (_ARMS_SLUG, "conservative_coverage", "missing_quadratic", "declared"): (
            "the declared fit with the correct multinomial logistic treatment model fitted by "
            "maximum likelihood",
            "bias interval inside the margin, and the coverage interval's lower end at or above "
            "0.92; the SE ratio is read by no verdict",
        ),
        (_ARMS_SLUG, "conservative_coverage", "missing_quadratic", "shrunken_coverage_control"): (
            "the declared fit's standard errors multiplied by 0.60",
            "the coverage interval must lie wholly below 0.92",
        ),
        (_ARMS_SLUG, "targeting_necessity", "drop_w1", "targeted"): (
            "the declared fit with that learner, so targeting does the adjusting",
            "bias interval inside the equivalence margin",
        ),
        (_ARMS_SLUG, "targeting_necessity", "drop_w1", "untargeted"): (
            "the same fit's untargeted fold average of the initial plug-ins at its fold rules, "
            "with no fluctuation",
            "bias interval must fall entirely outside the margin",
        ),
    }
)
STUDY_ARM_CELLS.update(
    {
        (_ARMS_SLUG, "rule_margin_diagnostic", label, "rule_margin"): (
            "the declared fit's rules on every draw of the law cell, read against the outcome "
            "learner's limit rule",
            "none. The cell reports the mean share of rows whose rule differs from the limit "
            "rule, the mean share whose own fold's top two arms lie within 0.01, the mean "
            "smallest arm share and the share of draws that leave an arm with no rows",
        )
        for label in ("three_arms", "missing_quadratic")
    }
)


#: ``learned-rule-optimal-value`` (X11 PR I, X11 (f)): the value of the optimal rule, read from
#: the fold-evaluated CV-TMLE of the learned-rule value against the fixed truth Psi_d0. The laws
#: and learners are those of ``tests/studies/_learned_rule_optimal_law.py``; the cell names are
#: those of ``tests/studies/learned_rule_optimal_value.py``. Every cell also publishes the mean
#: regret and the readings against the realized rule value, which no verdict reads.
_OPTIMAL_SLUG = "learned-rule-optimal-value"
IMPLEMENTATIONS["cleverly-learned-rule-optimal-value"] = (
    "`cleverly` cross-validated TMLE of the value of the optimal rule: the fold-evaluated "
    "learned-rule fit with the plug-in rule, one pooled fluctuation and the known treatment "
    "mechanism, read against the fixed optimal value"
)
STUDY_ESTIMANDS[_OPTIMAL_SLUG, "ey_optimal_rule[learned rule]"] = (
    "value of the optimal rule, E Qbar0(d0(W), W) with d0(w) = 1{Qbar0(1, w) > Qbar0(0, w)}, a "
    "fixed parameter"
)
STUDY_SCENARIOS[(_OPTIMAL_SLUG, "non_exceptional")] = (
    "learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner and "
    "the known treatment mechanism, fold-evaluated report"
)
STUDY_ARM_CELLS.update(
    {
        (_OPTIMAL_SLUG, "interval_calibration", "non_exceptional_known_g", "declared"): (
            "the declared fit with the known treatment mechanism",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        (
            _OPTIMAL_SLUG,
            "optimal_target_control",
            "wrong_limit_known_g",
            "target_gap_control",
        ): (
            "the declared fit's own estimate and SE, read against the value of the optimal rule, "
            "0.0452 above the value of the learner's limit rule",
            "the coverage interval must lie wholly below 0.92",
        ),
        (_OPTIMAL_SLUG, "estimated_g_report", "non_exceptional_estimated_g", "estimated_g"): (
            "the declared fit with the logistic treatment model fitted in place of the known g",
            "none. The cell reports its bias, SE ratio and coverage against the value of the "
            "optimal rule, with the mean regret and the readings against the realized rule value",
        ),
        (
            _OPTIMAL_SLUG,
            "exceptional_law_report",
            "partially_exceptional_known_g",
            "exceptional",
        ): (
            "the declared fit with the known treatment mechanism",
            "none. The cell reports its bias, SE ratio and coverage against the value of the "
            "optimal rule, with the mean regret, the readings against the realized rule value "
            "and the range of the fold-rule disagreement",
        ),
    }
)


#: ``learned-rule-optimal-compositions`` (X11 (f3)): the value of the optimal rule under the
#: five compositions X11 PR 2 admits, each with the known treatment mechanism and RM30's
#: interaction logistic outcome learner, read against fixed truths by quadrature. The laws are
#: those of ``tests/studies/_learned_rule_optimal_compositions_law.py``; the labels and cells are
#: those of ``tests/studies/learned_rule_optimal_compositions.py``.
_OPTIMAL_COMPOSITIONS_SLUG = "learned-rule-optimal-compositions"
IMPLEMENTATIONS["cleverly-learned-rule-optimal-compositions"] = (
    "`cleverly` cross-validated TMLE of the value of the optimal rule under a composition: the "
    "learned-rule fit with the same setting, the plug-in rule, one pooled fluctuation and the "
    "known treatment mechanism, read against the fixed optimal value of the setting"
)
_RM30_NON_EXCEPTIONAL = (
    "the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner "
    "and the known treatment mechanism"
)
STUDY_SCENARIOS.update(
    {
        (_OPTIMAL_COMPOSITIONS_SLUG, "weighted"): (
            "the learned-rule law with the blip 0.1 + W1 and the observation weight 1 + A Y, a "
            "correct interaction logistic outcome learner and the weighted population's own "
            "treatment mechanism, fold-evaluated report"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "strata"): (
            f"{_RM30_NON_EXCEPTIONAL}, strata of W2, fold-evaluated report"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "known_regimes"): (
            f"{_RM30_NON_EXCEPTIONAL}, beside Static(1) and Static(0), fold-evaluated report"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "in_sample"): (
            f"{_RM30_NON_EXCEPTIONAL}, the outcome learner marked parametric, in-sample fit"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "intermediate"): (
            "the learned-rule law with a binary intermediate Z after A and the level blips "
            "0.1 + W1 - 0.6 z, correct interaction logistic outcome and intermediate learners and "
            "the known treatment mechanism, intermediate held at each level, fold-evaluated report"
        ),
    }
)
STUDY_ESTIMANDS.update(
    {
        (_OPTIMAL_COMPOSITIONS_SLUG, "ey_optimal_rule[learned rule]"): (
            "value of the optimal rule of the setting, a fixed parameter: under weights the "
            "optimal value of the weighted population, otherwise E Qbar0(d0(W), W)"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "ey_optimal_rule[learned rule][W2=0.0]"): (
            "value of the optimal rule within the stratum W2 = 0, E[Qbar0(d0(W), W) given W2 = 0]"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "ey_optimal_rule[learned rule][W2=1.0]"): (
            "value of the optimal rule within the stratum W2 = 1, E[Qbar0(d0(W), W) given W2 = 1]"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "ate_optimal_rule[learned rule vs always 1]"): (
            "value of the optimal rule minus the mean outcome when everyone is treated"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "ate_optimal_rule[learned rule vs always 0]"): (
            "value of the optimal rule minus the mean outcome when no one is treated"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "ey_optimal_rule[learned rule][Z=0]"): (
            "value of the optimal rule with the intermediate held at 0, "
            "E Qbar0(d0^0(W), 0, W) with d0^0(w) = argmax_a Qbar0(a, 0, w)"
        ),
        (_OPTIMAL_COMPOSITIONS_SLUG, "ey_optimal_rule[learned rule][Z=1]"): (
            "value of the optimal rule with the intermediate held at 1, "
            "E Qbar0(d0^1(W), 1, W) with d0^1(w) = argmax_a Qbar0(a, 1, w)"
        ),
    }
)
STUDY_ARMS.update(
    {
        (_OPTIMAL_COMPOSITIONS_SLUG, label): words
        for label, words in _OPTIMAL_COMPOSITION_LABELS.items()
    }
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_OPTIMAL_COMPOSITIONS_SLUG, "interval_calibration", label, "declared"): (
                "the declared fit of the setting with the known treatment mechanism",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for label in _OPTIMAL_COMPOSITION_LABELS
        },
        **{
            (
                _OPTIMAL_COMPOSITIONS_SLUG,
                "interval_calibration",
                label,
                "unnormalised_curve_control",
            ): (
                "the same fit with each fold's stratum curve not divided by the fold's own "
                "stratum share, so its SE is about the stratum share times the reported one",
                "the SE-ratio interval must fall below the calibration band",
            )
            for label in ("strata_s0", "strata_s1")
        },
        (
            _OPTIMAL_COMPOSITIONS_SLUG,
            "weighted_target_control",
            "weighted",
            "target_gap_control",
        ): (
            "the weighted fit's own estimate and SE, read against the unweighted optimal value "
            "0.577115, 0.1130 below the target, which a fit that dropped the weights would cover",
            "the coverage interval must lie wholly below 0.92",
        ),
        (
            _OPTIMAL_COMPOSITIONS_SLUG,
            "weighted_target_control",
            "weighted",
            "unweighted_rule_control",
        ): (
            "the weighted fit's own estimate and SE, read against the weighted value of the "
            "unweighted optimal rule 0.662385, 0.0277 below the target, which a fit that learned "
            "its rule without the weights would cover",
            "the coverage interval must lie wholly below 0.92",
        ),
    }
)


#: ``learned-rule-ep`` (P1 part (c)): the learned-rule value when the sign of the EP curve of
#: the effect given (W1, W2) sets each fold's rule. The laws and learners are those of
#: ``tests/studies/_learned_rule_ep_law.py``; the cell names are those of
#: ``tests/studies/learned_rule_ep_properties.py``.
_EP_RULE_SLUG = "learned-rule-ep"
IMPLEMENTATIONS["cleverly-learned-rule-ep"] = (
    "`cleverly` fold-evaluated CV-TMLE of the learned-rule value, each fold's rule the sign of "
    "the EP curve of the effect given (W1, W2) fitted on the fold's training rows, from the "
    "sieve and final stage the law names"
)
STUDY_ESTIMANDS[_EP_RULE_SLUG, "ey_learned_rule[learned rule]"] = (
    "fold average of the value of the rule that the EP curve fitted on each fold's training rows "
    "sets"
)
_EP_RULE_LAWS = {
    "non_exceptional": (
        "the learned-rule law with the blip 0.1 + W1, whose main-terms interaction logistic "
        "outcome learner is correct"
    ),
    "misspecified_limit": (
        "the learned-rule law with the blip 0.8 W1 + W1^2 - 0.3, whose main-terms interaction "
        "logistic outcome learner has no W1^2 term"
    ),
}
STUDY_SCENARIOS.update(
    {
        (_EP_RULE_SLUG, name): (
            f"{words.removeprefix('the ')}, with `LearnedRule(loss='ep')` on the default sieve"
        )
        for name, words in _EP_RULE_LAWS.items()
    }
)
STUDY_ARMS.update(
    {
        **{
            (_EP_RULE_SLUG, name): f"{words}, with `LearnedRule(loss='ep')` on the default sieve"
            for name, words in _EP_RULE_LAWS.items()
        },
        (_EP_RULE_SLUG, "optimal_known_g"): (
            "the value of the optimal rule at the learned-rule law with the blip 0.1 + W1, with "
            "`LearnedRule(loss='ep')` on both adjustment columns and the treatment mechanism "
            "known, read against the fixed optimal value 0.577115"
        ),
        (_EP_RULE_SLUG, "exceptional"): (
            "the learned-rule law with no effect anywhere (RM30 `exceptional`), with "
            "`LearnedRule(loss='ep')` on the default sieve"
        ),
    }
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_EP_RULE_SLUG, "interval_calibration", label, "declared"): (
                "the declared fit at n = 16,000 with the study's logistic nuisance learners",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for label in ("non_exceptional", "misspecified_limit", "optimal_known_g")
        },
        (_EP_RULE_SLUG, "interval_calibration", "non_exceptional", "validation_rule_control"): (
            "the same fit at n = 2,000 with each fold's EP curve fitted on that fold's own "
            "validation rows, so the rule has seen the rows that evaluate it",
            "the coverage interval must fall below the calibration band",
        ),
        **{
            (_EP_RULE_SLUG, "small_sample_diagnostic", label, "n1000"): (
                "the declared fit at n = 1,000, reported without a verdict",
                "none. The cell reports the SE ratio, coverage and bias at the smaller size",
            )
            for label in ("non_exceptional", "misspecified_limit")
        },
        (_EP_RULE_SLUG, "exceptional_law_report", "exceptional", "n2000"): (
            "the declared fit at n = 2,000, where condition C3 fails because the fold curves "
            "have no fixed sign",
            "none. The cell reports its coverage with the declared reading: an upper 99% "
            "coverage endpoint below 0.95 reads under-coverage",
        ),
    }
)


#: ``learned-rule-ep-declared`` (P1 PR 1): the learned-rule value when the EP rule is fitted
#: from a declared sieve (``S``) or a declared final learner (``L``). The laws and learners are
#: those of ``learned-rule-ep``; the cell names are those of
#: ``tests/studies/learned_rule_ep_declared.py``.
_EP_DECLARED_SLUG = "learned-rule-ep-declared"
_EP_DECLARED_CURVES = {
    "S": (
        "`LearnedRule(loss='ep')` on the declared sieve Additive(BSpline(['W1'], 4), "
        "Indicators('W2')) at its fixed size 4"
    ),
    "L": (
        "`LearnedRule(loss='ep')` on the default sieve with its size chosen by cross-validation "
        "and the declared final learner HistGradientBoostingRegressor(max_depth=2)"
    ),
}
_EP_DECLARED_LAWS = {"nonexc": "non_exceptional", "misspec": "misspecified_limit"}
STUDY_ESTIMANDS[_EP_DECLARED_SLUG, "ey_learned_rule[learned rule]"] = (
    "fold average of the value of the rule that the EP curve, from the declared sieve or final "
    "learner, fitted on each fold's training rows sets"
)
STUDY_SCENARIOS.update(
    {
        (_EP_DECLARED_SLUG, f"{curve}_{label}_2k"): (
            f"{_EP_RULE_LAWS[law].removeprefix('the ')}, with {words}"
        )
        for curve, words in _EP_DECLARED_CURVES.items()
        for label, law in _EP_DECLARED_LAWS.items()
    }
)
STUDY_CELLS.update(
    {
        **{
            (_EP_DECLARED_SLUG, "interval_calibration", f"{label}__{curve}"): (
                f"{_EP_RULE_LAWS[law]}, with {words}: the declared fit at n = 16,000 with the "
                "study's logistic nuisance learners",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for curve, words in _EP_DECLARED_CURVES.items()
            for label, law in _EP_DECLARED_LAWS.items()
        },
        (_EP_DECLARED_SLUG, "interval_calibration", "optimal__S"): (
            "the value of the optimal rule at the learned-rule law with the blip 0.1 + W1, with "
            f"{_EP_DECLARED_CURVES['S']} on both adjustment columns and the treatment mechanism "
            "known, read against the fixed optimal value 0.577115: the declared fit at "
            "n = 16,000",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        (_EP_DECLARED_SLUG, "interval_calibration", "optimal__L"): (
            "the value of the optimal rule at the learned-rule law with the blip 0.1 + W1, with "
            f"{_EP_DECLARED_CURVES['L']} on both adjustment columns and the treatment mechanism "
            "known, read against the fixed optimal value 0.577115: the declared fit at "
            "n = 16,000, which measures the learner's regret",
            "none. The cell reports its coverage, its SE ratio with its interval and the mean "
            "regret, with no verdict",
        ),
        (_EP_DECLARED_SLUG, "interval_calibration", "nonexc_S__shrunken_se_control"): (
            f"{_EP_RULE_LAWS['non_exceptional']}, with {_EP_DECLARED_CURVES['S']}: the "
            "reported standard errors are multiplied by a declared factor below one",
            "the SE-ratio interval must fall below the calibration band",
        ),
        (_EP_DECLARED_SLUG, "interval_calibration", "nonexc_L__validation_rule_control"): (
            f"{_EP_RULE_LAWS['non_exceptional']}, with {_EP_DECLARED_CURVES['L']}: the same "
            "fit at n = 2,000 with each fold's EP curve fitted on that fold's own validation "
            "rows, so the rule has seen the rows that evaluate it",
            "the coverage interval must fall below the calibration band",
        ),
    }
)


#: ``learned-rule-intermediate`` (X11 PR J, X11 (j)): the plug-in rule at A with a binary
#: intermediate held at each level, and the known rule 1{W1 > 0} through the same
#: fold-evaluated controlled-direct-effect path. The law and learners are those of
#: ``tests/studies/_learned_rule_intermediate_law.py``; the cell names are those of
#: ``tests/studies/learned_rule_intermediate.py``.
_INTERMEDIATE_SLUG = "learned-rule-intermediate"
IMPLEMENTATIONS["cleverly-learned-rule-intermediate"] = (
    "`cleverly` cross-validated TMLE of the learned-rule value with the intermediate held at each "
    "level: each fold's rule at level z the plug-in rule of its outcome model at (a, z), one "
    "pooled fluctuation and the fold-evaluated report"
)
STUDY_ESTIMANDS[_INTERMEDIATE_SLUG, "ey_learned_rule[learned rule]"] = (
    "at each level z, the fold average of the values E Qbar0(d_v(W), z, W) of the rules learned "
    "at that level on each training fold"
)
STUDY_SCENARIOS.update(
    {
        (_INTERMEDIATE_SLUG, f"cde_z{z}"): (
            "learned-rule law with a binary intermediate Z after A, correct logistic outcome, "
            f"treatment and intermediate learners, the level Z = {z}, fold-evaluated report"
        )
        for z in (0, 1)
    }
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_INTERMEDIATE_SLUG, "interval_calibration", f"{kind}_z{z}", "declared"): (
                f"the declared fit {rule} with the study's logistic learners",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for z in (0, 1)
            for kind, rule in (
                ("learned", "of the learned rule"),
                ("known", "of the known rule 1{W1 > 0}"),
            )
        },
        **{
            (_INTERMEDIATE_SLUG, "interval_calibration", f"{kind}_z{z}", "term_dropped_control"): (
                "the declared fit's estimate with the standard error of its curve rebuilt "
                "without the factor 1{Z = z} / q of the clever covariate",
                "the SE-ratio interval must fall below the calibration band",
            )
            for z in (0, 1)
            for kind in ("learned", "known")
        },
        **{
            (_INTERMEDIATE_SLUG, "targeting_necessity", f"drop_w1_z{z}", "targeted"): (
                "the declared fit with that learner, so targeting does the adjusting",
                "bias interval inside the equivalence margin",
            )
            for z in (0, 1)
        },
        **{
            (_INTERMEDIATE_SLUG, "targeting_necessity", f"drop_w1_z{z}", "untargeted"): (
                "the same fit's untargeted fold average of the initial plug-ins at its fold "
                "rules, with no fluctuation",
                "bias interval must fall entirely outside the margin",
            )
            for z in (0, 1)
        },
    }
)


#: ``learned-regimen-ltmle`` (X11 PR K, X11 (b)): the learned two-node regimen of ``LTMLE``,
#: each fold's rule pair learned by backward plug-in Q-learning on its training rows. The law
#: and learners are those of ``tests/studies/_learned_regimen_law.py``; the cell names are those
#: of ``tests/studies/learned_regimen_ltmle.py``.
_REGIMEN_SLUG = "learned-regimen-ltmle"
IMPLEMENTATIONS["cleverly-learned-regimen-ltmle"] = (
    "`cleverly` cross-validated longitudinal TMLE of a learned two-node regimen: each fold's "
    "rule pair learned by backward plug-in Q-learning on its training rows, each validation row "
    "evaluated under its own fold's pair, one pooled fluctuation per node"
)
STUDY_ESTIMANDS[_REGIMEN_SLUG, "ey_regimen[learned regimen]"] = (
    "the fold-size-weighted average of the values of the rule pairs learned on each training "
    "fold, sum_v (n_v / n) Psi_{d_nv}(P_0)"
)
STUDY_SCENARIOS[(_REGIMEN_SLUG, "two_node")] = (
    "censored two-node panel with binary treatments and an end-of-study binary outcome, the "
    "declared learners, correct treatment and censoring models, ten folds"
)
STUDY_ARM_CELLS.update(
    {
        (_REGIMEN_SLUG, "interval_calibration", "two_node", "declared"): (
            "the declared fit with the study's learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        (_REGIMEN_SLUG, "conservative_coverage", "squared_w1", "declared"): (
            "the declared fit with that node-1 learner and the correct treatment and censoring "
            "models",
            "bias interval inside the margin, and the coverage interval's lower end at or above "
            "0.92; the SE ratio is read by no verdict",
        ),
        (_REGIMEN_SLUG, "conservative_coverage", "squared_w1", "shrunken_coverage_control"): (
            "the declared fit's standard errors multiplied by 0.80",
            "the coverage interval must lie wholly below 0.92",
        ),
        **{
            (_REGIMEN_SLUG, "targeting_necessity", label, "targeted"): (
                "the declared fit with those learners, so targeting does the adjusting",
                "bias interval inside the equivalence margin",
            )
            for label in ("squared_w1", "two_node")
        },
        **{
            (_REGIMEN_SLUG, "targeting_necessity", label, "untargeted"): (
                "the same fit's untargeted plug-in, the mean of its stitched node-1 initial "
                "values, with no fluctuation",
                "bias interval must fall entirely outside the margin",
            )
            for label in ("squared_w1", "two_node")
        },
        (_REGIMEN_SLUG, "fold_locality", "two_node", "fold_local"): (
            "the declared fit, each fold's rule pair learned on the fold's training rows",
            "bias interval inside the equivalence margin",
        ),
        (_REGIMEN_SLUG, "fold_locality", "two_node", "validation_rows"): (
            "the same sample and folds, with each fold's rule pair learned on the fold's own "
            "validation rows, read against the value of those pairs",
            "bias interval must fall entirely outside the margin",
        ),
    }
)


#: ``learned-regimen-ltmle-three-node`` (X11 (b2)(1)): the learned regimen of ``LTMLE`` at three
#: nodes, each fold's rule sequence learned by backward plug-in Q-learning on its training rows.
#: The law and learners are those of ``tests/studies/_learned_regimen_k3_law.py``; the cell
#: names are those of ``tests/studies/learned_regimen_ltmle_three_node.py``.
_REGIMEN_K3_SLUG = "learned-regimen-ltmle-three-node"
IMPLEMENTATIONS["cleverly-learned-regimen-ltmle-three-node"] = (
    "`cleverly` cross-validated longitudinal TMLE of a learned three-node regimen: each fold's "
    "rule sequence learned by backward plug-in Q-learning, stratified by the arms before each "
    "node, on its training rows, each validation row evaluated under its own fold's sequence, "
    "one pooled fluctuation per node"
)
STUDY_ESTIMANDS[_REGIMEN_K3_SLUG, "ey_regimen[learned regimen]"] = (
    "the fold-size-weighted average of the values of the rule sequences learned on each "
    "training fold, sum_v (n_v / n) Psi_{d_nv}(P_0)"
)
STUDY_SCENARIOS[(_REGIMEN_K3_SLUG, "three_node")] = (
    "censored three-node panel with binary treatments and an end-of-study binary outcome, the "
    "declared learners, correct treatment and censoring models, ten folds"
)
STUDY_ARM_CELLS.update(
    {
        (_REGIMEN_K3_SLUG, "interval_calibration", "three_node", "declared"): (
            "the declared fit with the study's learners",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        (_REGIMEN_K3_SLUG, "conservative_coverage", "squared_w1_three_node", "declared"): (
            "the declared fit with that pseudo-outcome learner and the correct treatment and "
            "censoring models",
            "bias interval inside the margin, and the coverage interval's lower end at or above "
            "0.92; the SE ratio is read by no verdict",
        ),
        (
            _REGIMEN_K3_SLUG,
            "conservative_coverage",
            "squared_w1_three_node",
            "shrunken_coverage_control",
        ): (
            "the declared fit's standard errors multiplied by 0.80",
            "the coverage interval must lie wholly below 0.92",
        ),
        **{
            (_REGIMEN_K3_SLUG, "targeting_necessity", label, "targeted"): (
                "the declared fit with those learners, so targeting does the adjusting",
                "bias interval inside the equivalence margin",
            )
            for label in ("squared_w1_three_node", "three_node")
        },
        **{
            (_REGIMEN_K3_SLUG, "targeting_necessity", label, "untargeted"): (
                "the same fit's untargeted plug-in, the mean of its stitched node-1 initial "
                "values, with no fluctuation",
                "bias interval must fall entirely outside the margin",
            )
            for label in ("squared_w1_three_node", "three_node")
        },
        (_REGIMEN_K3_SLUG, "fold_locality", "three_node", "fold_local"): (
            "the declared fit, each fold's rule sequence learned on the fold's training rows",
            "bias interval inside the equivalence margin",
        ),
        (_REGIMEN_K3_SLUG, "fold_locality", "three_node", "validation_rows"): (
            "the same sample and folds, with each fold's rule sequence learned on the fold's own "
            "validation rows, read against the value of those sequences",
            "bias interval must fall entirely outside the margin",
        ),
    }
)


#: ``learned-regimen-ltmle-three-node-adaptive`` (X11 (b2)(1)): the same fit and law as
#: ``learned-regimen-ltmle-three-node`` with every nuisance learned by a data-adaptive sieve. The
#: learners are those of ``tests/studies/_learned_regimen_k3_law.py`` (cell ``adaptive``); the
#: cell names are those of ``tests/studies/learned_regimen_ltmle_three_node_adaptive.py``.
_REGIMEN_K3A_SLUG = "learned-regimen-ltmle-three-node-adaptive"
IMPLEMENTATIONS["cleverly-learned-regimen-ltmle-three-node-adaptive"] = (
    "`cleverly` cross-validated longitudinal TMLE of a learned three-node regimen, as in "
    "`learned-regimen-ltmle-three-node`, with every nuisance fitted by a data-adaptive sieve"
)
STUDY_ESTIMANDS[_REGIMEN_K3A_SLUG, "ey_regimen[learned regimen]"] = STUDY_ESTIMANDS[
    _REGIMEN_K3_SLUG, "ey_regimen[learned regimen]"
]
STUDY_SCENARIOS[(_REGIMEN_K3A_SLUG, "adaptive_three_node")] = (
    "censored three-node panel with binary treatments and an end-of-study binary outcome, every "
    "nuisance a data-adaptive sieve, ten folds"
)
STUDY_ARM_CELLS[(_REGIMEN_K3A_SLUG, "interval_calibration", "adaptive_three_node", "adaptive")] = (
    "the declared fit with the sieve learners",
    "SE ratio and coverage intervals both inside their calibration bands",
)


#: ``conditional-projection`` (P1 part (a)): the projection TMLE of a conditional contrast on
#: ``Linear(W1, W3)``.  The laws, groups and cell names are those of
#: ``tests/studies/conditional_projection.py``.
_PROJECTION_SLUG = "conditional-projection"
IMPLEMENTATIONS["cleverly-projection-tmle"] = (
    "`cleverly` projection TMLE of a conditional contrast: the coefficients of the "
    "least-squares projection of the CATE on a fixed basis, targeted jointly, with an "
    "influence-curve Wald interval"
)
STUDY_SCENARIOS[(_PROJECTION_SLUG, "obs_4k")] = (
    "observational law with a CATE that is not linear in W3, spline GLM learners, n = 4,000"
)
STUDY_ESTIMANDS.update(
    {
        (_PROJECTION_SLUG, f"cate_projection[{term}]"): (
            f"the {words} of the least-squares projection of the CATE on (1, W1, W3)"
        )
        for term, words in (
            ("(intercept)", "intercept"),
            ("W1", "W1 slope"),
            ("W3", "W3 slope"),
        )
    }
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_PROJECTION_SLUG, "interval_calibration", arm, "correctly_specified"): (
                "the declared fit with consistent nuisance learners",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for arm in (
                *(f"{group}_{term}" for group in _PROJECTION_LAWS for term in _PROJECTION_TERMS),
                *(f"assess_score_2k_{name}" for name in _PROJECTION_ASSESS),
            )
        },
        **{
            (_PROJECTION_SLUG, "interval_calibration", f"clustered_4k_{term}", kind): (
                "the same fits with the row-level standard error, which ignores the clusters",
                "the SE-ratio interval must fall below the calibration band",
            )
            for term in ("intercept", "W1")
            for kind in ("row_variance_control",)
        },
        (_PROJECTION_SLUG, "type_i_error", "heterogeneity", "sharp_null"): (
            "slope s = 0, so the effect does not vary, n = 2,000",
            "the 99% upper end of the rejection rate at most 0.10",
        ),
        (_PROJECTION_SLUG, "power", "heterogeneity", "slope_0.10"): (
            "slope s = 0.10, n = 4,000",
            "the rejection rate's lower end at least 0.80",
        ),
    }
)
_PROJECTION_BIAS_ROWS = {
    "slow_1k": "the slow-nuisance ladder at n = 1,000",
    "slow_4k": "the slow-nuisance ladder at n = 4,000",
    "slow_16k": "the slow-nuisance ladder at n = 16,000",
    "noweight_dr_4k": "the wide-overlap law with a declared wrong outcome regression, n = 4,000",
    "missing_dr_4k": (
        "the missing-outcome law with a declared wrong outcome regression correlated with the "
        "observation probability, n = 4,000"
    ),
}
_PROJECTION_BIAS_CONTROLS = {
    "ipw_1k": ("slow_1k", "the projection of (2A - 1) Y / pi_n(A, W), with no outcome fit"),
    "ipw_4k": ("slow_4k", "the projection of (2A - 1) Y / pi_n(A, W), with no outcome fit"),
    "ipw_16k": ("slow_16k", "the projection of (2A - 1) Y / pi_n(A, W), with no outcome fit"),
    "t_learner_4k": ("slow_4k", "the projection of mu_n(1) - mu_n(0), with no targeting"),
    "no_weight_4k": (
        "noweight_dr_4k",
        "the one-step with unit weights in place of 1 / pi_n",
    ),
    "missing_ignored_4k": ("missing_dr_4k", "the one-step without the 1 / Pi weight"),
    "weights_ignored_2k": (
        "weighted_sl_2k",
        "the same draws fitted with the spline GLM and without the sampling weights, read "
        "against the weighted truth",
    ),
}
#: The coefficients each control publishes, the ones its displacement moves.
_PROJECTION_CONTROL_TERMS = {
    "ipw": ("W1", "W3"),
    "t_learner": ("W1",),
    "no_weight": ("intercept", "W1"),
    "missing_ignored": ("intercept", "W3"),
    "weights_ignored": ("intercept",),
}
_PROJECTION_LADDER = (
    "both nuisances the correct-family logistic GLM with a logit offset 5 n^(-1/3) h(W), "
    "h = W1^2 - 1/3 + W1 W3"
)
CELLS.update(
    {
        **{
            ("bias", f"{group}_{term}"): (
                f"{words}"
                + (f", {_PROJECTION_LADDER}" if group.startswith("slow") else "")
                + f": the projection TMLE's {_PROJECTION_TERMS[term]}",
                "the 99% interval of the standardized bias inside +-0.25",
            )
            for group, words in _PROJECTION_BIAS_ROWS.items()
            for term in _PROJECTION_TERMS
        },
        **{
            ("bias", f"{control}_{term}"): (
                f"{_PROJECTION_BIAS_ROWS.get(group, _PROJECTION_LAWS.get(group, group))}: "
                f"{words}, {_PROJECTION_TERMS[term]}",
                "the 99% interval of the standardized bias must lie wholly outside +-0.25",
            )
            for control, (group, words) in _PROJECTION_BIAS_CONTROLS.items()
            for term in _PROJECTION_CONTROL_TERMS[control.rsplit("_", 1)[0]]
        },
    }
)


#: Each calibration arm's reading of the group's fit.
_PC_KINDS = {
    "wald_diff": "the influence-curve Wald interval",
    "boot_diff": "the full-refit bootstrap percentile interval, 200 replicates",
    "wald_crr": "the influence-curve Wald interval",
    "boot_crr": "the full-refit bootstrap percentile interval, 200 replicates",
    "boot_stacked": (
        "the bootstrap percentile interval of the cross-fitted fit, 200 replicates; diagnostic, "
        "no verdict"
    ),
    "mtreat": "the Wald interval of the composite route",
    "mtreat_both": "the Wald interval of the composite route",
    "mtreat_crr": "the Wald interval of the composite route",
    "strata": "the Wald interval, marginal and stratum coefficients targeted jointly",
    "strata_crr": (
        "the Wald interval; the stratum coefficients from the stratified fluctuation and the "
        "marginal ones from the unstratified log-ratio group"
    ),
    "rep3": "the median-rule Wald interval over three fold draws",
    "rep3_crr": "the median-rule Wald interval over three fold draws",
}
_PC_ARM_OF = {
    "insample_2k": ("wald_diff", "boot_diff"),
    "insample_crr_2k": ("wald_crr", "boot_crr"),
    "boot_stacked_2k": ("boot_stacked",),
    "mtreat_4k": ("mtreat",),
    "mtreat_both_4k": ("mtreat_both",),
    "mtreat_crr_4k": ("mtreat_crr",),
    "strata_4k": ("strata",),
    "strata_crr_4k": ("strata_crr",),
    "rep3_obs_4k": ("rep3",),
    "rep3_crr_4k": ("rep3_crr",),
}
_PC_CALIBRATION_CONTROLS = {
    "insample_2k": (
        "shrunken_se_control",
        "the percentile interval shrunk by 0.70 about the replicates' median",
    ),
    "rep3_obs_4k": (
        "independent_splits_control",
        "the reported SE divided by sqrt(3), as if the three fold draws were independent samples",
    ),
}
STUDY_SCENARIOS[(_PC_SLUG, "mtreat_4k")] = _PC_GROUPS["mtreat_4k"]
STUDY_ESTIMANDS.update(
    {
        (_PC_SLUG, f"cate_projection[{term}]"): (
            f"the {words} of the least-squares projection of the CATE on (1, W1)"
        )
        for term, words in (("(intercept)", "intercept"), ("W1", "W1 slope"))
    }
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_PC_SLUG, "interval_calibration", label, kind): (
                _PC_KINDS[kind],
                (
                    "publishes its coverage and SE-ratio intervals; no verdict"
                    if kind == "boot_stacked"
                    else "SE ratio and coverage intervals both inside their calibration bands"
                ),
            )
            for group, kinds in _PC_ARM_OF.items()
            for label in _pc_arms(group)
            for kind in kinds
        },
        **{
            (_PC_SLUG, "interval_calibration", f"{group}_{term}", kind): (
                words,
                "the SE-ratio interval must fall below the calibration band",
            )
            for group, (kind, words) in _PC_CALIBRATION_CONTROLS.items()
            for term in _PC_TERMS[group]
        },
        (_PC_SLUG, "type_i_error", "heterogeneity", "rep3_sharp_null"): (
            "slope s = 0, so the effect does not vary, repeats=3, n = 2,000",
            "the 99% upper end of the rejection rate at most 0.10",
        ),
        (_PC_SLUG, "power", "heterogeneity", "rep3_slope_0.10"): (
            "slope s = 0.10, repeats=3, n = 4,000",
            "the rejection rate's lower end at least 0.80",
        ),
    }
)
CELLS.update(
    {
        **{
            ("bias", f"mtreat_dr_4k_{term}"): (
                "the missing-treatment law with a declared wrong outcome regression, n = 4,000: "
                f"the composite TMLE's {_PROJECTION_TERMS[term]}",
                "the 99% interval of the standardized bias inside +-0.25",
            )
            for term in ("intercept", "W1")
        },
        ("bias", "complete_case_4k_intercept"): (
            "the missing-treatment law, n = 4,000: the projection fitted on the rows with a "
            "recorded treatment, with the same learners, intercept",
            "the 99% interval of the standardized bias must lie wholly outside +-0.25",
        ),
        ("bias", "no_treatment_observation_4k_intercept"): (
            "the missing-treatment law with a declared wrong outcome regression, n = 4,000: the "
            "one-step with the treatment-recording probability replaced by 1, intercept",
            "the 99% interval of the standardized bias must lie wholly outside +-0.25",
        ),
        **{
            ("bias", f"marginal_as_stratum_4k_{term}"): (
                "the two-stratum law, n = 4,000: the marginal coefficient read against the "
                f"stratum S = 1 truth, {_PROJECTION_TERMS[term]}",
                "the 99% interval of the standardized bias must lie wholly outside +-0.25",
            )
            for term in ("intercept", "W1")
        },
    }
)


#: ``projection-evidence`` (P1 PR 2): the projection of a controlled direct effect at each level
#: of a binary intermediate, the pooled outcome regression and the simultaneous band.  The groups
#: and cell names are those of ``tests/studies/projection_evidence.py``, which this module cannot
#: import; ``tests/unit/test_projection_evidence_design.py`` pins the two equal.
_PE_SLUG = "projection-evidence"
_PE_CDE_LAW = (
    "the cde_obs law, a binary intermediate Z between the treatment and the binary outcome, "
    "with P(Z = 1) = expit(-0.2 + 0.8 A + 1.2 W3 - 0.4 W1) given A and W"
)
_PE_GROUPS = {
    "cde_4k": (
        f"{_PE_CDE_LAW}, a spline GLM per arm with the raw Z and logistic treatment and "
        "intermediate models, five outer folds, n = 4,000"
    ),
    "cde_crr_4k": (
        f"{_PE_CDE_LAW}, on the log-ratio scale, a spline GLM per arm with the raw Z, five outer "
        "folds, n = 4,000"
    ),
    "cde_dr_4k": (
        f"{_PE_CDE_LAW}, with a declared wrong outcome regression and the true treatment and "
        "intermediate mechanisms, five outer folds, n = 4,000"
    ),
    "cde_total_4k": f"{_PE_CDE_LAW}, fitted without the intermediate, n = 4,000",
    "pooled_4k": (
        "the observational law, one pooled outcome regression (a spline GLM in W with A and "
        "A x spline(W)), n = 4,000"
    ),
    "pooled_crr_4k": (
        "the observational law on the log-ratio scale, one pooled outcome regression (a spline "
        "GLM in W with A and A x spline(W)), n = 4,000"
    ),
    "band_obs_4k": "the observational law, a spline GLM per arm, n = 4,000",
    "band_crr_4k": "the observational law on the log-ratio scale, a spline GLM per arm, n = 4,000",
    "band_clustered_4k": (
        "the clustered law, 800 clusters of 5 rows with W1 and the treatment at cluster level, "
        "a spline GLM per arm, n = 4,000"
    ),
    "band_rep3_4k": (
        "the observational law, a spline GLM per arm with repeats=3 and the median rule, n = 4,000"
    ),
}
_PE_CDE_GROUPS = ("cde_4k", "cde_crr_4k", "cde_dr_4k", "cde_total_4k")
_PE_LEVELS = {0: "with Z held at 0", 1: "with Z held at 1"}
_PE_TERMS = {"intercept": "intercept", "W1": "W1 slope", "W3": "W3 slope"}


def _pe_target(group: str, term: str, level: int | None) -> str:
    """The coefficient a ``projection-evidence`` row reads, in words."""
    if group in _PE_CDE_GROUPS:
        scale = "log CRR" if "crr" in group else "CDE"
        return (
            f"the {_PE_TERMS[term]} of the projection of the {scale} {_PE_LEVELS[level]} on (1, W1)"
        )
    effect = "log CRR" if "crr" in group else "CATE"
    return f"the {_PE_TERMS[term]} of the projection of the {effect} on (1, W1, W3)"


_PE_CALIBRATION = {
    ("cde_4k", "__cde_z0", 0): ("intercept", "W1"),
    ("cde_4k", "__cde_z1", 1): ("intercept", "W1"),
    ("cde_crr_4k", "__cde_crr_z0", 0): ("intercept", "W1"),
    ("cde_crr_4k", "__cde_crr_z1", 1): ("intercept", "W1"),
    ("pooled_4k", "__pooled", None): ("intercept", "W1", "W3"),
    ("pooled_crr_4k", "__pooled_crr", None): ("intercept", "W1", "W3"),
}
_PE_BIAS_POSITIVE = "the 99% interval of the standardized bias inside +-0.25"
_PE_BIAS_CONTROL = "the 99% interval of the standardized bias must lie wholly outside +-0.25"
_PE_CONTROLS = {
    "plugin_stratum": (
        "cde_4k",
        "the targeted contrast projected over the Z = z rows only, read against the CDE truth",
    ),
    "no_selection": (
        "cde_dr_4k",
        "the TMLE with the selection 1{Z = z} dropped from the observed clever covariate",
    ),
    "no_intermediate_weight": (
        "cde_dr_4k",
        "the TMLE with the intermediate density q_z omitted from the clever covariate",
    ),
    "plugin_wrong": (
        "cde_dr_4k",
        "the plug-in of the declared wrong outcome regression, with no targeting",
    ),
    "total_effect": (
        "cde_total_4k",
        "the total-effect projection, fitted without the intermediate, read against the CDE truth",
    ),
}
_PE_CONTROL_TERMS = {
    "plugin_stratum": "intercept",
    "no_selection": "intercept",
    "no_intermediate_weight": "intercept",
    "plugin_wrong": "W1",
    "total_effect": "intercept",
}
_PE_BANDS = {
    "band_obs_4k": "a 3 x 3 grid of (W1, W3) in {-0.8, 0, 0.8}",
    "band_crr_4k": "a 3 x 3 grid of (W1, W3) in {-0.8, 0, 0.8}",
    "band_clustered_4k": "a 3 x 3 grid of (W1, W3) in {-0.8, 0, 0.8}",
    "band_rep3_4k": "a 3 x 3 grid of (W1, W3) in {-0.8, 0, 0.8}",
}
_PE_DIAGNOSTIC_BANDS = {
    "cde_4k_z0": ("cde_4k", "five points W1 in [-0.8, 0.8], with Z held at 0"),
    "cde_4k_z1": ("cde_4k", "five points W1 in [-0.8, 0.8], with Z held at 1"),
    "pooled_4k": ("pooled_4k", "a 3 x 3 grid of (W1, W3) in {-0.8, 0, 0.8}"),
}
_PE_BAND = (
    "the Rademacher multiplier band of effect_curve(grid=) with 1,000 draws, on the identity "
    "scale with the normal reference"
)
_PE_NO_VERDICT = "none. The row is a diagnostic and states no verdict"


def _pe_level_suffix(level: int | None) -> str:
    return "" if level is None else f"_z{level}"


STUDY_SCENARIOS[(_PE_SLUG, "cde_4k")] = _PE_GROUPS["cde_4k"]
STUDY_ESTIMANDS.update(
    {
        (_PE_SLUG, f"z{level}:cate_projection[(intercept)]"): (
            f"the intercept of the least-squares projection of the CDE {_PE_LEVELS[level]} on "
            "(1, W1)"
        )
        for level in (0, 1)
    }
)
STUDY_CELLS.update(
    {
        **{
            (
                _PE_SLUG,
                "interval_calibration",
                f"{group}{_pe_level_suffix(level)}_{term}{arm}",
            ): (
                f"{_PE_GROUPS[group]}: the influence-curve Wald interval of "
                f"{_pe_target(group, term, level)}",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for (group, arm, level), terms in _PE_CALIBRATION.items()
            for term in terms
        },
        (_PE_SLUG, "interval_calibration", "cde_4k_z0_intercept__shrunken_se_control"): (
            f"{_PE_GROUPS['cde_4k']}: the reported SE of {_pe_target('cde_4k', 'intercept', 0)} "
            "times 0.70",
            "the SE-ratio interval must fall below the calibration band",
        ),
        **{
            (_PE_SLUG, "bias", f"cde_dr_4k_z{level}_{term}"): (
                f"{_PE_GROUPS['cde_dr_4k']}: the TMLE of {_pe_target('cde_dr_4k', term, level)}",
                _PE_BIAS_POSITIVE,
            )
            for level in (0, 1)
            for term in ("intercept", "W1")
        },
        **{
            (_PE_SLUG, "bias", f"{control}_4k_z{level}_{_PE_CONTROL_TERMS[control]}"): (
                f"{_PE_GROUPS[group]}: {words}, "
                f"{_pe_target('cde_4k', _PE_CONTROL_TERMS[control], level)}",
                _PE_BIAS_CONTROL,
            )
            for control, (group, words) in _PE_CONTROLS.items()
            for level in (0, 1)
        },
        **{
            (_PE_SLUG, "simultaneous_coverage", f"{group}__simultaneous_band"): (
                f"{_PE_GROUPS[group]}: {_PE_BAND}, over {grid}",
                "joint coverage interval inside the calibration coverage band",
            )
            for group, grid in _PE_BANDS.items()
        },
        **{
            (_PE_SLUG, "simultaneous_coverage", f"{group}__pointwise_joint_control"): (
                f"{_PE_GROUPS[group]}: the pointwise 95% intervals over {grid}, read jointly",
                "joint coverage upper endpoint must fall below the nominal rate",
            )
            for group, grid in _PE_BANDS.items()
        },
        **{
            (_PE_SLUG, "simultaneous_coverage", f"{label}__simultaneous_band"): (
                f"{_PE_GROUPS[group]}: {_PE_BAND}, over {grid}",
                _PE_NO_VERDICT,
            )
            for label, (group, grid) in _PE_DIAGNOSTIC_BANDS.items()
        },
    }
)

#: ``in-sample-design-width`` (X237): each design of ``tests/studies/_design_width_law.py``, which
#: this module cannot import; ``tests/unit/test_in_sample_design_width_design.py`` pins the names.
_DW_SLUG = "in-sample-design-width"
_DW_LOGISTIC = "a correct logistic regression"
_DW_AT_LIMIT = {
    "ols_1k": "least squares, 20 columns on 1,000 rows",
    "ols_4k": "least squares, 80 columns on 4,000 rows",
    "ridge_1k": "ridge regression on a decaying spectrum, 20 columns on 1,000 rows",
    "logistic_1k": f"{_DW_LOGISTIC}, 20 columns on 1,000 rows",
    "logistic_4k": f"{_DW_LOGISTIC}, 80 columns on 4,000 rows",
    "logistic_8k": f"{_DW_LOGISTIC}, 160 columns on 8,000 rows",
    "confounded_4k": (
        f"{_DW_LOGISTIC} and a fitted logistic mechanism under confounding, 80 columns on 4,000 rows"
    ),
    "confounded_8k": (
        f"{_DW_LOGISTIC} and a fitted logistic mechanism under confounding, 160 columns on "
        "8,000 rows"
    ),
    "skedastic_4k": (
        "least squares with error variance and treatment share that depend on the covariates, "
        "80 columns on 4,000 rows"
    ),
    "quadratic_4k": (
        "a logistic regression on every square and product of 7 covariates, 35 columns within "
        "each treatment group, on 4,000 rows"
    ),
    "weighted_2k": f"{_DW_LOGISTIC} with sampling weights, 31 columns on 2,000 rows",
    "missing_2k": f"{_DW_LOGISTIC} with outcomes missing at random, 22 columns on 2,000 rows",
    "by_arm_2k": "a logistic regression in each arm, 18 columns on 2,000 rows",
    "products_4k": (
        "a logistic regression with treatment-by-covariate products and a tenth of the rows "
        "treated, 7 columns within each treatment group, on 4,000 rows"
    ),
    "whole_200": "4 columns on 200 clusters treated whole",
    "mechanism_4k": "a constant outcome model and a mechanism with 200 columns on 4,000 rows",
    "narrow_ols_1k": "least squares, 3 columns on 1,000 rows",
    "narrow_logistic_1k": f"{_DW_LOGISTIC}, 3 columns on 1,000 rows",
    "whole_40": "3 columns on 40 clusters treated whole, t reference",
    "whole_80": "3 columns on 80 clusters treated whole, normal reference",
    "by_row_100": "20 columns on 100 clusters of 20 rows, treatment randomized by row",
    "site_100": (
        "20 columns on 100 clusters of 20 rows whose treatment shares differ too little for the "
        "test to see"
    ),
}
_DW_PAST = {
    "ols_tenth": "least squares, 100 columns on 1,000 rows",
    "logistic_tenth": f"{_DW_LOGISTIC}, 100 columns on 1,000 rows",
    "ols_quarter": "least squares, 250 columns on 1,000 rows",
    "logistic_quarter": f"{_DW_LOGISTIC}, 250 columns on 1,000 rows",
    "rare_products": (
        "a logistic regression with treatment-by-covariate products and a twentieth of the rows "
        "treated, 39 columns within each treatment group, on 4,000 rows"
    ),
    "whole_60": "11 columns on 60 clusters treated whole",
    "learned_rule": "a rule learned and evaluated on the same 2,000 rows from 39 columns",
}
_DW_PENALTY = {
    "ridge_quarter": "ridge regression, 250 columns on 1,000 rows",
    "ridge_strong_quarter": "ridge regression at 50 times the penalty, 250 columns on 1,000 rows",
}
PROPERTIES.update(
    {
        "narrow_past_limit": "past the width limit the interval of the ATE is too narrow",
        "learned_rule_bias": (
            "a rule that is learned and scored on the same rows reads its value too high past its "
            "studied width"
        ),
        "label_supported": "a fit at the width limit keeps the label `supported`",
        "inside_limit": "the label finds a fit at the width limit inside it",
        "names_width": "the label of a fit past the width limit names the width",
        "arm_means": "the intervals of the arm means at the width limits, reported",
        "penalty_contrast": "the interval past the width limit under two ridge penalties, reported",
    }
)
_DW_NONE = "none. The row is a reading and states no verdict"
_DW_SHARE = "the lower end of the exact 99% interval of the share at or above 0.99"
_DW_REPORTED_SHARES = ("mechanism_4k", "whole_40")
_DW_UNBOUNDED = ("ols_1k", "ols_4k", "ridge_1k", "skedastic_4k", "narrow_ols_1k")
STUDY_SCENARIOS[(_DW_SLUG, "logistic_1k")] = (
    f"{_DW_AT_LIMIT['logistic_1k']}, treatment randomized to half the rows"
)
STUDY_CELLS.update(
    {
        **{
            (_DW_SLUG, "interval_calibration", f"{name}__correctly_specified"): (
                f"{words}: the interval of the ATE",
                "SE ratio and coverage intervals both inside their calibration bands, and the "
                "standardized bias inside +-0.25",
            )
            for name, words in _DW_AT_LIMIT.items()
        },
        **{
            (_DW_SLUG, "narrow_past_limit", name): (
                f"{words}: the interval of the ATE",
                "the SE-ratio interval must end below "
                + ("0.95" if name.endswith("tenth") or name == "whole_60" else "0.93"),
            )
            for name, words in _DW_PAST.items()
            if name != "learned_rule"
        },
        (_DW_SLUG, "learned_rule_bias", "learned_rule"): (
            f"{_DW_PAST['learned_rule']}: the value of the learned rule",
            "the 99% interval of the standardized bias must lie above 0.25",
        ),
        **{
            (_DW_SLUG, "label_supported", name): (
                f"{words}: the share of draws whose interval reads `supported`",
                _DW_NONE if name in _DW_REPORTED_SHARES else _DW_SHARE,
            )
            for name, words in _DW_AT_LIMIT.items()
            if name not in _DW_UNBOUNDED
        },
        **{
            (_DW_SLUG, "inside_limit", name): (
                f"{words}: the share of draws whose label finds the width inside its limit",
                _DW_SHARE,
            )
            for name, words in _DW_AT_LIMIT.items()
        },
        **{
            (_DW_SLUG, "names_width", name): (
                f"{words}: the share of draws whose label names the width",
                "every draw",
            )
            for name, words in _DW_PAST.items()
        },
        **{
            (_DW_SLUG, "arm_means", f"{name}__{mean}"): (
                f"{words}: the interval of the arm-{mean[2]} mean",
                _DW_NONE,
            )
            for name, words in _DW_AT_LIMIT.items()
            for mean in ("ey1", "ey0")
        },
        **{
            (_DW_SLUG, "penalty_contrast", name): (
                f"{words}: the interval of the ATE",
                _DW_NONE,
            )
            for name, words in _DW_PENALTY.items()
        },
    }
)

#: ``in-sample-design-width-longitudinal`` (X237 part B): each design of
#: ``tests/studies/_design_width_longitudinal_law.py``, which this module cannot import;
#: ``tests/unit/test_in_sample_design_width_longitudinal_design.py`` pins the names.  A count of
#: columns is that of the last regression, which the governing limit reads.
_LW_SLUG = "in-sample-design-width-longitudinal"
_LW_RARE = "a rare event over four visits, one treatment held, hazard models"
_LW_UNEVEN = "`LTMLE` with very uneven risks, two visits"
_LW_AT_LIMIT = {
    "ltmle_4k": "`LTMLE`, two visits, 18 columns on 4,000 people",
    "ltmle_16k": "`LTMLE`, two visits, 76 columns on 16,000 people",
    "confounded_4k": (
        "`LTMLE` under confounding with later covariates, two visits, 19 columns on 4,000 people"
    ),
    "confounded_16k": (
        "`LTMLE` under confounding with later covariates, three visits, 39 columns on 16,000 people"
    ),
    "censored_4k": (
        "`LTMLE` under confounding and dropout, two visits, 15 columns on 4,000 people"
    ),
    "bounded_4k": (
        "`LTMLE` of an outcome between 0 and 1 under confounding, two visits, 19 columns on 4,000 "
        "people"
    ),
    "sdr_4k": "`SDR` under confounding, two visits, 19 columns on 4,000 people",
    "sdr_16k": "`SDR` under confounding, three visits, 39 columns on 16,000 people",
    "ipsi_2k": "`IPSI` at three times the odds of treatment, two visits, 40 columns on 2,000 people",
    "policies_2k": "`LTMLE` of two stochastic plans, two visits, 40 columns on 2,000 people",
    "means_held_4k": (
        "survival by iterated means over four visits, one treatment held, 9 columns on 4,000 people"
    ),
    "means_each_8k": (
        "survival by iterated means over three visits, a treatment at each, 5 columns on 8,000 "
        "people"
    ),
    "hazard_held_2k": (
        "survival by hazard models over four visits, one treatment held, iterative targeting, "
        "9 columns on 2,000 people"
    ),
    "one_step_held_2k": (
        "survival by hazard models over four visits, one treatment held, one-step targeting, "
        "9 columns on 2,000 people"
    ),
    "hazard_each_4k": (
        "survival by hazard models over three visits, a treatment at each, 30 columns on 4,000 "
        "people"
    ),
    "continuation_8k": (
        "survival by hazard models with later covariates, three visits, 13 columns on 8,000 people"
    ),
    "pooled_2k": (
        "survival by one hazard model pooled over four visits, 30 columns on 2,000 people"
    ),
    "weighted_5k": "`LTMLE` with sampling weights, two visits, 18 columns on 5,000 people",
    "by_row_100": (
        "`LTMLE` on 100 clusters of 40 people, treatment randomized by person, 18 columns"
    ),
    "whole_1900": "`LTMLE` on 1,900 clusters of 5 people treated whole, 8 columns",
    "msm_4k": (
        "a working model of the number of treated visits, two visits, 18 columns on 4,000 people"
    ),
    "gcomp_2k": "`SequentialGComputation`, two visits, 8 columns on 2,000 people",
    "gformula_2k": "`ParametricGFormula`, two visits, 40 columns on 2,000 people",
    "narrow_2k": "`LTMLE`, two visits, 3 columns on 2,000 people",
    "rare_hazard_10k": f"{_LW_RARE}, 5 columns on 10,000 people",
    "uneven_8k": f"{_LW_UNEVEN}, 6 columns on 8,000 people",
    "products_8k": (
        "`LTMLE` of two stochastic plans with every product of two columns, 36 columns within "
        "each combination of treatments, on 8,000 people"
    ),
    "shift_2k": "`LTMLE` of a shifted dose, two visits, 40 columns on 2,000 people",
    "competing_4k": (
        "two competing causes by hazard models over three visits, one treatment held, 13 columns "
        "on 4,000 people"
    ),
    "closing_240": (
        "`LTMLE` on 240 clusters of 40 people, half of which close before the last visit, 2 columns"
    ),
    "steep_2k": (
        "`LTMLE` with risks spread over the whole range, two visits, 8 columns on 2,000 people"
    ),
    "stratum_16k": (
        "`LTMLE` with the risk and the largest weights in one small group, two visits, 8 columns "
        "on 16,000 people"
    ),
    "early_node_9k": (
        "`LTMLE` with squares and products in the first visit's model, 14 columns there, on 9,000 "
        "people"
    ),
    "gformula_marker_8k": (
        "`ParametricGFormula` with a rare covariate that raises a rare risk, two visits, "
        "10 columns on 8,000 people"
    ),
}
_LW_PAST = {
    "ltmle_fifth": "`LTMLE`, two visits, 100 columns on 2,000 people",
    "ltmle_three_fifth": "`LTMLE`, three visits, 100 columns on 4,000 people",
    "ltmle_audit": (
        "`LTMLE` of an outcome between 0 and 1, two visits, 200 columns on 2,000 people"
    ),
    "sdr_fifth": "`SDR`, two visits, 100 columns on 2,000 people",
    "hazard_each_quarter": (
        "survival by hazard models over three visits, a treatment at each, 103 columns on 1,000 "
        "people"
    ),
    "hazard_held_quarter": (
        "survival by hazard models over four visits, one treatment held, 86 columns on 1,000 people"
    ),
    "whole_200": "`LTMLE` on 200 clusters of 20 people treated whole, 8 columns",
    "closing_200": (
        "`LTMLE` on 200 clusters of 40 people, half of which close before the last visit, "
        "20 columns"
    ),
    "rare_hazard_wide": f"{_LW_RARE}, 65 columns on 3,500 people",
    "uneven_wide": f"{_LW_UNEVEN}, 80 columns on 8,000 people",
}
_LW_PERSISTENT = (
    "`LTMLE` with a small group that nearly always has the event, two visits, 14 columns on 8,000 "
    "people"
)
#: The designs that are read beside a twin, with the twin's columns.
_LW_TWINS = {
    "confounded_4k": 2,
    "sdr_16k": 3,
    "policies_2k": 4,
    "hazard_held_2k": 2,
    "weighted_5k": 1,
    "whole_1900": 1,
    "rare_hazard_10k": 2,
    "uneven_8k": 1,
    "steep_2k": 1,
    "stratum_16k": 1,
}
PROPERTIES.update(
    {
        "early_horizon": "a fit too wide at its last visit names no width at its first",
        "twin_ratio": "the same design at a few columns, whose SE ratio divides the wide one's",
        "levels": "the intervals of the mean under one plan at the width limits, reported",
    }
)
STUDY_SCENARIOS[(_LW_SLUG, "confounded_4k")] = _LW_AT_LIMIT["confounded_4k"]
STUDY_CELLS.update(
    {
        **{
            (_LW_SLUG, "interval_calibration", f"{name}__correctly_specified"): (
                f"{words}: the interval of the effect",
                "SE ratio and coverage intervals both inside their calibration bands, and the "
                "standardized bias inside +-0.25",
            )
            for name, words in _LW_AT_LIMIT.items()
        },
        **{
            (_LW_SLUG, "narrow_past_limit", name): (
                f"{words}: the interval of the effect",
                "the SE-ratio interval must end below "
                + ("0.80" if name == "ltmle_audit" else "0.95"),
            )
            for name, words in _LW_PAST.items()
        },
        **{
            (_LW_SLUG, "inside_limit", name): (
                f"{words}: the share of draws whose label finds the width inside its limit",
                _DW_SHARE,
            )
            for name, words in _LW_AT_LIMIT.items()
        },
        **{
            (_LW_SLUG, "label_supported", name): (
                f"{_LW_AT_LIMIT[name]}: the share of draws whose interval reads `supported`",
                _DW_SHARE,
            )
            for name in ("censored_4k", "means_held_4k", "hazard_each_4k", "continuation_8k")
        },
        **{
            (_LW_SLUG, "names_width", name): (
                f"{words}: the share of draws whose label names the width",
                "every completed fit, and " + _DW_SHARE,
            )
            for name, words in _LW_PAST.items()
        },
        (_LW_SLUG, "early_horizon", "early_horizon_4k"): (
            "survival by iterated means over four visits, one treatment held, 20 columns on 4,000 "
            "people: the share of draws whose label names no width at the first visit and names the "
            "width at the last",
            "every completed fit, and " + _DW_SHARE,
        ),
        **{
            (_LW_SLUG, "twin_ratio", f"{name}_twin"): (
                f"the law and size of `{name}` at {count} column{'s' * (count > 1)}: the interval "
                "of the effect",
                _DW_NONE,
            )
            for name, count in _LW_TWINS.items()
        },
        (_LW_SLUG, "twin_ratio", "persistent_8k"): (
            f"{_LW_PERSISTENT}: the interval of the effect",
            _DW_NONE,
        ),
        (_LW_SLUG, "twin_ratio", "persistent_8k_twin"): (
            "the law and size of `persistent_8k` at 2 columns: the interval of the effect",
            _DW_NONE,
        ),
        **{
            (_LW_SLUG, "levels", name): (
                f"{words}: the interval of the mean under the plan of interest",
                _DW_NONE,
            )
            for name, words in _LW_AT_LIMIT.items()
        },
    }
)

#: ``in-sample-design-width-clusters`` (X342): each design of
#: ``tests/studies/_design_width_clusters_law.py``, which this module cannot import;
#: ``tests/unit/test_in_sample_design_width_clusters_design.py`` pins the names.
_CW_SLUG = "in-sample-design-width-clusters"
_CW_REDRAWN = "treated by row at a share that differs by cluster, at least 40 of them effective"
_CW_EDGE = {
    "j40": f"3 columns on 40 clusters of 200 rows {_CW_REDRAWN}",
    "j50": f"3 columns on 50 clusters of 20 rows {_CW_REDRAWN}",
    "j68": f"3 columns on 68 clusters of 20 rows {_CW_REDRAWN}",
    "j80": "3 columns on 80 clusters of 20 rows, 40 treated whole",
    "j110": "3 columns on 110 clusters of 20 rows, 41 treated whole",
}
_CW_WIDE = "21 columns on 68 clusters of 20 rows treated by row at a share that differs by cluster"
_CW_TARGETS = {
    "ate": "the ATE",
    "ey1": "the arm-1 mean",
    "ey0": "the arm-0 mean",
    "rr": "the log risk ratio",
    "or": "the log odds ratio",
}
STUDY_SCENARIOS[(_CW_SLUG, "j50")] = _CW_EDGE["j50"]
STUDY_CELLS.update(
    {
        **{
            (_CW_SLUG, "interval_calibration", f"{name}__{target}__correctly_specified"): (
                f"{words}: the interval of {what}",
                "SE ratio and coverage intervals both inside their calibration bands, and the "
                "standardized bias inside +-0.25",
            )
            for name, words in _CW_EDGE.items()
            for target, what in _CW_TARGETS.items()
        },
        **{
            (_CW_SLUG, "interval_calibration", f"{name}__ate__shrunken_se_control"): (
                f"{words}: the interval of the ATE at 0.70 of its standard error",
                "the SE-ratio interval must fall below the calibration band",
            )
            for name, words in _CW_EDGE.items()
        },
        (_CW_SLUG, "narrow_past_limit", "j68_wide"): (
            f"{_CW_WIDE}: the interval of the ATE",
            "the SE-ratio interval must end below 0.95",
        ),
        **{
            (_CW_SLUG, "label_supported", name): (
                f"{words}: the share of draws on which all five intervals read `supported`",
                _DW_NONE,
            )
            for name, words in _CW_EDGE.items()
        },
    }
)

#: ``in-sample-design-width-events`` (X237 part B): each design of
#: ``tests/studies/_design_width_events_law.py``, which this module cannot import;
#: ``tests/unit/test_in_sample_design_width_events_design.py`` pins the names.
_EW_SLUG = "in-sample-design-width-events"
_EW_UNEVEN = "a correct logistic regression of an outcome with very uneven risks"
_EW_AT_LIMIT = {
    "uneven_4k": f"{_EW_UNEVEN}, 16 columns on 4,000 rows with about 239 events",
    "rare_4k": (
        "a correct logistic regression of a rare outcome, 5 columns on 4,000 rows with about 86 "
        "events"
    ),
    "by_arm_8k": (
        f"{_EW_UNEVEN} within each arm, 13 columns on 8,000 rows with about 209 events in the "
        "arm that has fewer"
    ),
    "weighted_4k": (
        f"{_EW_UNEVEN} with sampling weights, 12 columns on 4,000 rows with about 192 effective "
        "events"
    ),
}
_EW_PAST = {
    "uneven_wide": f"{_EW_UNEVEN}, 80 columns on 4,000 rows with about 239 events",
    "rare_wide": (
        "a correct logistic regression of a rare outcome, 80 columns on 4,000 rows with about 86 "
        "events"
    ),
}
STUDY_SCENARIOS[(_EW_SLUG, "uneven_4k")] = (
    f"{_EW_AT_LIMIT['uneven_4k']}, treatment randomized to half the rows"
)
STUDY_CELLS.update(
    {
        **{
            (_EW_SLUG, "interval_calibration", f"{name}__correctly_specified"): (
                f"{words}: the ATE interval",
                "SE ratio and coverage intervals both inside their calibration bands, and the "
                "standardized bias inside +-0.25",
            )
            for name, words in _EW_AT_LIMIT.items()
        },
        **{
            (_EW_SLUG, "narrow_past_limit", name): (
                f"{words}: the ATE interval",
                "the SE-ratio interval must end below 0.98",
            )
            for name, words in _EW_PAST.items()
        },
        **{
            (_EW_SLUG, "label_supported", name): (
                f"{words}: the share of draws whose ATE interval reads `supported`",
                _DW_SHARE,
            )
            for name, words in _EW_AT_LIMIT.items()
        },
        **{
            (_EW_SLUG, "inside_limit", name): (
                f"{words}: the share of draws whose label finds the width inside its limit",
                _DW_SHARE,
            )
            for name, words in _EW_AT_LIMIT.items()
        },
        **{
            (_EW_SLUG, "names_width", name): (
                f"{words}: the share of draws whose label names the width",
                "every completed fit, and " + _DW_SHARE,
            )
            for name, words in _EW_PAST.items()
        },
        **{
            (_EW_SLUG, "arm_means", f"{name}__{mean}"): (
                f"{words}: the interval of the arm-{mean[2]} mean",
                _DW_NONE,
            )
            for name, words in _EW_AT_LIMIT.items()
            for mean in ("ey1", "ey0")
        },
    }
)

#: ``projection-methods`` (P1 PR 3): the DR-TMLE projection and the per-arm outcome-adaptive
#: C-TMLE projection on law P, in sample.  The groups and cell names are those of
#: ``tests/studies/projection_methods.py``, which this module cannot import;
#: ``tests/unit/test_projection_methods_design.py`` pins the two equal.
_PM_SLUG = "projection-methods"
IMPLEMENTATIONS["cleverly-projection-methods"] = (
    "`cleverly` DR-TMLE projection on the difference scale, in sample, with guards Q and g, the "
    "univariate reduction and cubic reduced regressions"
)
_PM_LAW = (
    "law P (W1, W2 independent standard normal, P(A = 1) = expit(0.6 W1 + 0.3 W2) given W, "
    "and E[Y] = expit(-0.2 + A (0.5 + 0.6 W1) - W1 + 2 W2) given A and W)"
)
_PM_WRONG_Q = "the wrong outcome regression (a logistic GLM on A and W1)"
_PM_DRTMLE = "the DR-TMLE projection with guards Q and g and cubic reduced regressions"
_PM_GROUPS = {
    "dr_known_4k": (
        f"{_PM_LAW}, {_PM_DRTMLE}, {_PM_WRONG_Q} and the declared mechanism "
        "(treatment_probabilities=), n = 4,000"
    ),
    "dr_both_4k": (
        f"{_PM_LAW}, {_PM_DRTMLE}, the correct logistic outcome regression and the correct "
        "logistic mechanism, n = 4,000"
    ),
    "dr_glm_4k": (
        f"{_PM_LAW}, {_PM_DRTMLE}, {_PM_WRONG_Q} and the correct logistic mechanism, n = 4,000"
    ),
    "dr_slow": (
        f"{_PM_LAW}, {_PM_DRTMLE}, {_PM_WRONG_Q} and the correct logistic mechanism plus the "
        "constructed logit offset n^(-1/3) W2 (1 + W1)"
    ),
    "ctmle_points_4k": (
        f"{_PM_LAW}, the per-arm outcome-adaptive C-TMLE projection with the correct logistic "
        "outcome regression and a logistic per-arm design, n = 4,000"
    ),
}
_PM_TERMS = {"intercept": "intercept", "W1": "W1 slope"}
_PM_TARGET = "of the projection of the CATE on (1, W1)"
_PM_BIAS_POSITIVE = "the 99% interval of the standardized bias inside +-0.25"
_PM_PLUGIN = "the plug-in SE beside the spread, withheld by the fit's status"
_PM_GROWTH = (
    "the lower bound of the 99% interval of the signed growth of bias/SD from n = 4,000 to "
    "n = 64,000 lies above zero"
)

STUDY_SCENARIOS[(_PM_SLUG, "dr_known_4k")] = _PM_GROUPS["dr_known_4k"]
STUDY_ESTIMANDS[(_PM_SLUG, "cate_projection[(intercept)]")] = (
    "the intercept of the least-squares projection of the CATE on (1, W1)"
)
STUDY_CELLS.update(
    {
        (_PM_SLUG, "interval_calibration", "dr_known_4k_intercept__dr_known_intercept"): (
            f"{_PM_GROUPS['dr_known_4k']}: the influence-curve Wald interval of the intercept "
            f"{_PM_TARGET}",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        (_PM_SLUG, "interval_calibration", "dr_known_4k_W1__dr_known_slope"): (
            f"{_PM_GROUPS['dr_known_4k']}: the influence-curve Wald interval of the W1 slope "
            f"{_PM_TARGET}",
            "SE ratio and coverage intervals both inside their calibration bands",
        ),
        (_PM_SLUG, "interval_calibration", "dr_known_4k_intercept__shrunken_se_control"): (
            f"{_PM_GROUPS['dr_known_4k']}: the reported SE of the intercept times 0.70",
            "the SE-ratio interval must fall below the calibration band",
        ),
        **{
            (_PM_SLUG, "bias", f"{group}_{term}"): (
                f"{_PM_GROUPS[group]}: the point estimate of the {words} {_PM_TARGET}",
                _PM_BIAS_POSITIVE,
            )
            for group in ("dr_known_4k", "dr_both_4k", "ctmle_points_4k")
            for term, words in _PM_TERMS.items()
        },
        **{
            (_PM_SLUG, "bias", f"wrong_q_witness_4k_{term}"): (
                f"{_PM_GROUPS['dr_known_4k']}: the plug-in of the wrong outcome regression, "
                f"with no targeting, for the {words} {_PM_TARGET}",
                "the 99% interval of the standardized bias must lie wholly outside +-0.25",
            )
            for term, words in _PM_TERMS.items()
        },
        **{
            (_PM_SLUG, "spread", f"{group}_{term}__plugin_reading"): (
                f"{_PM_GROUPS[group]}: {_PM_PLUGIN}, for the {words} {_PM_TARGET}",
                "none. The row is a reading and states no verdict",
            )
            for group in ("dr_both_4k", "ctmle_points_4k")
            for term, words in _PM_TERMS.items()
        },
        **{
            (_PM_SLUG, "spread", f"dr_known_4k_{term}__d_star_reading"): (
                f"{_PM_GROUPS['dr_known_4k']}: the SE read off the projection's own curve D* "
                f"without the mechanism correction, beside the spread, for the {words} "
                f"{_PM_TARGET}",
                "none. The row is a reading and states no verdict",
            )
            for term, words in _PM_TERMS.items()
        },
        (_PM_SLUG, "one_wrong_inference", "dr_glm__intercept__conservative"): (
            f"{_PM_GROUPS['dr_glm_4k']}: the plug-in Wald interval of the intercept "
            f"{_PM_TARGET}, which the fit's status withholds",
            _ONE_WRONG_RULES["conservative"],
        ),
        (_PM_SLUG, "one_wrong_inference", "dr_glm__W1__valid"): (
            f"{_PM_GROUPS['dr_glm_4k']}: the plug-in Wald interval of the W1 slope "
            f"{_PM_TARGET}, which the fit's status withholds",
            _ONE_WRONG_RULES["valid"],
        ),
        **{
            (_PM_SLUG, "one_wrong_inference", f"dr_slow_n{size}__{term}__first_order"): (
                f"{_PM_GROUPS['dr_slow']}: the {words} {_PM_TARGET}, at n = {size:,}",
                _ONE_WRONG_RULES["first_order"],
            )
            for size in (4_000, 16_000, 64_000)
            for term, words in _PM_TERMS.items()
        },
        **{
            (_PM_SLUG, "one_wrong_inference", f"dr_slow__{term}__growth"): (
                f"{_PM_GROUPS['dr_slow']}: the {words} {_PM_TARGET}, across the ladder",
                _PM_GROWTH,
            )
            for term, words in _PM_TERMS.items()
        },
    }
)

#: ``score-assessment-compositions`` (P1 PR 2): the paired score assessment of
#: ``score-assessment`` in five compositions.  The groups and cell names are those of
#: ``tests/studies/score_assessment_compositions.py``, which this module cannot import;
#: ``tests/unit/test_score_assessment_compositions_design.py`` pins the two equal.
_SAC_SLUG = "score-assessment-compositions"
IMPLEMENTATIONS["cleverly-score-assessment"] = (
    "`cleverly` score assessment in a composition: one pooled TMLE fluctuation of the ATE fit "
    "along the span of the scores' features, with substitution estimates of each score's risk "
    "difference, calibration and the paired risk difference, and influence-curve Wald intervals"
)
_SAC_SCORES = "S = 0.2 + 0.3 W1 against SB = S + 0.15 sin(pi W3), difference scale"
_SAC_GROUPS = {
    "assess_weighted_2k": (
        "the observational law with sampling weights 0.25 + 1.75 expit(6 W3), "
        f"{_SAC_SCORES}, n = 2,000"
    ),
    "assess_clustered_4k": (
        "the clustered law, 800 clusters of 5 rows with W1 and the treatment at cluster level, "
        f"{_SAC_SCORES}, n = 4,000"
    ),
    "assess_missing_4k": (
        f"the observational law with outcomes missing at random, {_SAC_SCORES}, n = 4,000"
    ),
    "assess_arms3_4k": (
        f"the three-arm law, the pair (2, 0) of the ATE fit, {_SAC_SCORES}, n = 4,000"
    ),
    "assess_insample_2k": (
        f"the observational law, an ATE fit that is not cross-fitted, {_SAC_SCORES}, n = 2,000"
    ),
}
_SAC_ARMS = {
    "assess_weighted_2k": ("__w_risk", "__w_cal"),
    "assess_clustered_4k": ("__cl_risk", "__cl_cal"),
    "assess_missing_4k": ("__mis_risk", "__mis_cal"),
    "assess_arms3_4k": ("__k3_risk", "__k3_cal"),
    "assess_insample_2k": ("__in_risk", "__in_cal"),
}
_SAC_RISK_ROWS = {
    "S_risk_difference": "S's MSE for the CATE minus the best constant's",
    "SB_risk_difference": "SB's MSE for the CATE minus the best constant's",
    "paired": "the paired risk difference, S's MSE for the CATE minus SB's",
}
_SAC_CALIBRATION_ROWS = {
    "S_calibration_intercept": "the intercept of the calibration line from S to the CATE",
    "S_calibration_slope": "the slope of the calibration line from S to the CATE",
    "SB_calibration_intercept": "the intercept of the calibration line from SB to the CATE",
    "SB_calibration_slope": "the slope of the calibration line from SB to the CATE",
}
_SAC_CONTROLS = {
    ("assess_weighted_2k", "S_risk_difference", "shrunken_se_control"): (
        "the reported SE times 0.70"
    ),
    ("assess_clustered_4k", "S_risk_difference", "row_variance_control"): (
        "the row-level SE that ignores the clusters, sd(IC) / sqrt(n)"
    ),
    ("assess_clustered_4k", "S_calibration_slope", "row_variance_control"): (
        "the row-level SE that ignores the clusters, sd(IC) / sqrt(n)"
    ),
}
STUDY_SCENARIOS[(_SAC_SLUG, "assess_weighted_2k")] = _SAC_GROUPS["assess_weighted_2k"]
STUDY_ESTIMANDS[(_SAC_SLUG, "risk_difference[S - SB]")] = (
    "the paired risk difference: S's mean squared error for the CATE minus SB's"
)
STUDY_CELLS.update(
    {
        **{
            (_SAC_SLUG, "interval_calibration", f"{group}_{row}{arm}"): (
                f"{_SAC_GROUPS[group]}: the influence-curve Wald interval of {words}",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for group, (risk, calibration) in _SAC_ARMS.items()
            for arm, rows in ((risk, _SAC_RISK_ROWS), (calibration, _SAC_CALIBRATION_ROWS))
            for row, words in rows.items()
        },
        **{
            (_SAC_SLUG, "interval_calibration", f"{group}_{row}__{kind}"): (
                f"{_SAC_GROUPS[group]}: {words}, for "
                f"{_SAC_RISK_ROWS.get(row) or _SAC_CALIBRATION_ROWS[row]}",
                "the SE-ratio interval must fall below the calibration band",
            )
            for (group, row, kind), words in _SAC_CONTROLS.items()
        },
    }
)


#: The EP studies (P1 part (b)).  Every ``oracle_comparison`` row is the mean over replicates
#: of ``log ISE(estimator) - log ISE(oracle)``, paired within a replicate, where the oracle is
#: the least-squares fit (``ep-cate``) or the one-step log-CRR risk minimiser (``ep-crr``) of
#: the pseudo-outcome at the true nuisances on the same sieve.  The laws, groups and cell names
#: are those of ``tests/studies/ep_cate.py``, ``ep_crr.py`` and ``ep_assessment.py``.
_EP_CATE_SLUG, _EP_CRR_SLUG, _EP_ASSESSMENT_SLUG = "ep-cate", "ep-crr", "ep-assessment"
IMPLEMENTATIONS.update(
    {
        f"cleverly-{slug}": (
            "`cleverly` projection TMLE of the CATE on (1, W1, W3), the primary phase of the "
            f"{slug} study: the EP curve has no interval for the primary rows to read"
        )
        for slug in (_EP_CATE_SLUG, _EP_CRR_SLUG, _EP_ASSESSMENT_SLUG)
    }
)
for _slug in (_EP_CATE_SLUG, _EP_CRR_SLUG, _EP_ASSESSMENT_SLUG):
    STUDY_SCENARIOS[(_slug, "obs_4k")] = (
        "conditional-projection's observational law with a CATE that is not linear in W3, "
        "spline GLM learners, n = 4,000, on this study's own seed"
    )
    STUDY_ESTIMANDS.update(
        {
            (_slug, f"cate_projection[{term}]"): (
                f"the {words} of the least-squares projection of the CATE on (1, W1, W3)"
            )
            for term, words in (
                ("(intercept)", "intercept"),
                ("W1", "W1 slope"),
                ("W3", "W3 slope"),
            )
        }
    )
for _law, _words in _EP_CATE_LAWS.items():
    STUDY_ARMS[(_EP_CATE_SLUG, _law)] = _words
for _law, _words in _EP_CRR_LAWS.items():
    STUDY_ARMS[(_EP_CRR_SLUG, _law)] = _words
    for _size in (1, 4):
        STUDY_ARMS[(_EP_CRR_SLUG, f"{_law}_{_size}k")] = f"{_words}, n = {_size},000"

PROPERTIES.update(
    {
        "oracle_comparison": (
            "the EP learner's integrated squared error is close to the oracle learner's, which "
            "fits the same sieve to the pseudo-outcome at the true nuisances (EPL Theorem 5), "
            "and stays close as n grows; with a wrong outcome learner the debiasing keeps it "
            "close while the T-learner on that learner falls far behind"
        ),
        "nuisance_error": (
            "the L2 errors of the outcome regression and the propensity and their product, "
            "reported with no verdict"
        ),
        "oracle_hessian": (
            "the share of replicates whose oracle log-CRR fit has a positive-definite Hessian, "
            "reported with no verdict"
        ),
        "diagnostic": (
            "the paired difference of the EP and projection-TMLE coefficients at a fixed basis, "
            "reported with no verdict"
        ),
        "calibration": (
            "the out-of-fold calibration slope of the EP curve is near 1, and a curve stretched "
            "by 1.5 about its mean reads a slope below the band"
        ),
        "risk_comparison": (
            "the out-of-fold risk difference of the EP curve against the constant has the sign "
            "of its exact value"
        ),
        "stability": (
            "the split sensitivity of the EP curve over five cross-fitting seeds on the same "
            "draw, reported with no verdict"
        ),
    }
)

_EP_REPORTED = "reported with no verdict"
_EP_TERMS = {
    "ep": "EP at the declared schedule k(n) = 3, 4, 5 at n = 1,000, 2,000, 4,000, ensemble learners",
    "t_learner": "the T-learner (no debiasing) on the same sieve and ensemble learners",
    "dr_learner": "the DR-learner on the same sieve and ensemble learners",
    "ep_greedy_hgb": "EP with a gradient-boosting final learner on the same nuisances",
    "ep_misspecified": "EP with the per-arm main-terms linear outcome learner",
    "t_misspecified": "the T-learner on the per-arm main-terms linear outcome learner",
}
_EP_CRR_TERMS = {
    "ep": "EP at the declared schedule k(n) = 3, 5 at n = 1,000, 4,000, ensemble learners",
    "t_learner": "the T-learner (no debiasing) on the same sieve and ensemble learners",
    "ep_misspecified": "EP with the intercept-only outcome learner, which ignores W",
    "t_misspecified": "the T-learner on the intercept-only outcome learner",
    "ep_offset": (
        "EP with the true outcome regression whose treated-arm logit is off by "
        "2 {(sum W)^2 - 1}, outside the additive sieve"
    ),
    "t_offset": "the T-learner on that offset outcome learner",
}


def _ep_ratio(words: str) -> str:
    return f"{words}: log ISE against the oracle's, paired by replicate"


def _ep_bound(side: str, margin: str) -> str:
    return f"one-sided 99% {side} bound {'below' if side == 'upper' else 'above'} {margin}"


def _ep_oracle_cells() -> dict[tuple[str, str, str, str], tuple[str, str]]:
    cells: dict[tuple[str, str, str, str], tuple[str, str]] = {}
    family = "oracle_comparison"
    for law, sizes in _EP_CATE_SIZES.items():
        noise2 = law.endswith("_noise2")
        for size in sizes:
            arm = f"{law}_{size}k"
            largest = size == sizes[-1]
            gated = {
                "ep": largest and not noise2,
                "ep_misspecified": largest and noise2,
                "t_misspecified": largest and noise2,
            }
            for base, words in _EP_TERMS.items():
                if not gated.get(base):
                    required = _EP_REPORTED
                elif base == "t_misspecified":
                    required = f"{_ep_bound('lower', 'log 3')}: the control must fail"
                elif base == "ep_misspecified":
                    required = _ep_bound("upper", "log 3")
                else:
                    required = _ep_bound("upper", "log 1.5")
                cells[(_EP_CATE_SLUG, family, arm, base)] = (_ep_ratio(words), required)
        estimator = "ep_misspecified" if noise2 else "ep"
        cells[(_EP_CATE_SLUG, family, law, f"{estimator}_growth")] = (
            f"the change in the mean log ISE ratio of {_EP_TERMS[estimator]} from n = 1,000 "
            "to n = 4,000, from an independent-samples interval",
            _ep_bound("upper", "log 1.25"),
        )
    cells[(_EP_CATE_SLUG, family, "d3_complex_moderate_2k_cv", "ep")] = (
        _ep_ratio("EP with the default sieve size chosen by cross-validation, ensemble learners"),
        _EP_REPORTED,
    )
    for law in _EP_CRR_LAWS:
        rescue = law == "d3_complex_limited"
        for size in (1, 4):
            arm = f"{law}_{size}k"
            for base, words in _EP_CRR_TERMS.items():
                gated = size == 4 and (base in ("ep",) or rescue)
                if not gated or base == "t_learner":
                    required = _EP_REPORTED
                elif base.startswith("t_"):
                    required = f"{_ep_bound('lower', 'log 1.5')}: the control must fail"
                else:
                    required = _ep_bound("upper", "log 1.5")
                cells[(_EP_CRR_SLUG, family, arm, base)] = (_ep_ratio(words), required)
        for estimator in ("ep", "ep_misspecified", "ep_offset"):
            cells[(_EP_CRR_SLUG, family, law, f"{estimator}_growth")] = (
                f"the change in the mean log ISE ratio of {_EP_CRR_TERMS[estimator]} from "
                "n = 1,000 to n = 4,000, from an independent-samples interval",
                _EP_REPORTED if estimator == "ep_offset" else _ep_bound("upper", "log 1.25"),
            )
    cells[(_EP_CRR_SLUG, family, "d3_complex_moderate_1k_cv", "ep")] = (
        _ep_ratio("EP with the default sieve size chosen by cross-validation, ensemble learners"),
        _EP_REPORTED,
    )
    return cells


def _ep_reported_cells() -> dict[tuple[str, str, str, str], tuple[str, str]]:
    cells: dict[tuple[str, str, str, str], tuple[str, str]] = {}
    nuisance = {
        "mu_l2": "the L2 error of the outcome regression",
        "pi_l2": "the L2 error of the propensity",
        "product": "the product of the two L2 errors",
    }
    learners = {
        _EP_CATE_SLUG: {
            "ensemble": "the ensemble",
            "misspecified": "the main-terms linear outcome learner",
        },
        _EP_CRR_SLUG: {
            "ensemble": "the ensemble",
            "misspecified": "the intercept-only outcome learner",
            "offset": "the offset outcome learner",
        },
    }
    arms = {
        _EP_CATE_SLUG: [
            f"{law}_{size}k" for law, sizes in _EP_CATE_SIZES.items() for size in sizes
        ],
        _EP_CRR_SLUG: [f"{law}_{size}k" for law in _EP_CRR_LAWS for size in (1, 4)],
    }
    for slug, names in arms.items():
        for arm in names:
            for learner, learner_words in learners[slug].items():
                for name, words in nuisance.items():
                    cells[(slug, "nuisance_error", arm, f"{learner}_{name}")] = (
                        f"{words}, {learner_words}",
                        _EP_REPORTED,
                    )
        if slug == _EP_CRR_SLUG:
            for arm in (*names, "d3_complex_moderate_1k_cv"):
                cells[(slug, "oracle_hessian", arm, "oracle_pd")] = (
                    "whether the oracle fit's Hessian is positive definite; a replicate where it "
                    "is not leaves every comparison of its group",
                    "reported with no verdict; a gated row of a group that excluded more than 1% "
                    "of its replicates is red",
                )
    for term, words in _EP_FIXED_TERMS.items():
        cells[(_EP_CATE_SLUG, "diagnostic", f"ep_fixed_obs_4k_{term}", "ep_minus_tmle")] = (
            f"the paired difference of the EP and projection-TMLE {words}s on the same draw",
            _EP_REPORTED,
        )
    assessment = {
        ("calibration", "strong_2k", "slope"): (
            "the mean out-of-fold calibration slope of the EP curve at the schedule size 4",
            "two-sided 99% interval inside 0.85 to 1.15",
        ),
        ("calibration", "strong_2k", "stretched_slope"): (
            "the same slope of the curve stretched by 1.5 about its mean, on the same folds",
            "one-sided 99% upper bound below 0.85: the control must fail",
        ),
        ("calibration", "weak_2k", "slope"): (
            "the mean out-of-fold calibration slope of the EP curve at the schedule size 4",
            _EP_REPORTED,
        ),
        ("stability", "strong_2k", "relative_sd"): (
            "the mean relative SD of the curve over five split seeds on the same draw",
            _EP_REPORTED,
        ),
        ("stability", "weak_2k", "relative_sd"): (
            "the mean relative SD of the curve over five split seeds on the same draw",
            _EP_REPORTED,
        ),
        ("stability", "strong_2k", "warns"): (
            "the share of replicates whose relative SD exceeds 0.5 and warns",
            _EP_REPORTED,
        ),
        ("stability", "weak_2k", "warns"): (
            "the share of replicates whose relative SD exceeds 0.5 and warns",
            _EP_REPORTED,
        ),
        ("risk_comparison", "strong_2k", "sign_agrees"): (
            "the share of replicates whose reported EP-minus-constant DR risk difference has "
            "the sign of the exact difference at the true CATE",
            "one-sided 99% Clopper-Pearson lower bound at least 0.80",
        ),
        ("risk_comparison", "weak_2k", "sign_agrees"): (
            "the share of replicates whose reported EP-minus-constant DR risk difference has "
            "the sign of the exact difference at the true CATE",
            _EP_REPORTED,
        ),
        **{
            ("risk_comparison", arm, "risk_difference"): (
                "the mean reported EP-minus-constant DR risk difference",
                _EP_REPORTED,
            )
            for arm in _EP_ASSESSMENT_LAWS
        },
        **{
            ("risk_comparison", arm, "exact_difference"): (
                "the mean exact EP-minus-constant risk difference at the true CATE",
                _EP_REPORTED,
            )
            for arm in _EP_ASSESSMENT_LAWS
        },
    }
    for (family, arm, base), text in assessment.items():
        cells[(_EP_ASSESSMENT_SLUG, family, arm, base)] = text
    return cells


STUDY_ARM_CELLS.update({**_ep_oracle_cells(), **_ep_reported_cells()})
CELLS.update(
    {
        ("bias", f"ep_fixed_obs_4k_{term}"): (
            "conditional-projection's observational law at n = 4,000 with its spline GLM "
            f"learners: the {words} of the EP fit with model=Linear(['W1', 'W3'])",
            "standardized-bias interval inside +-0.25",
        )
        for term, words in _EP_FIXED_TERMS.items()
    }
)


#: ``ep-outcome-types`` (X159): its primary rows and property cells; its laws are in ARMS above.
_EP_OT_SLUG = "ep-outcome-types"
IMPLEMENTATIONS["cleverly-ep-outcome-types"] = (
    "`cleverly` projection TMLE of the CATE on (1, W1, W3) on a continuous outcome, the primary "
    "phase of the ep-outcome-types study: the EP curve has no interval for the primary rows to "
    "read"
)
STUDY_SCENARIOS[(_EP_OT_SLUG, "continuous_obs_4k")] = (
    "conditional-projection's observational law with a continuous outcome (its conditional means "
    "plus standard normal noise truncated at +-4), identity-link spline learners, n = 4,000, on "
    "this study's own seed"
)
STUDY_ESTIMANDS.update(
    {
        (_EP_OT_SLUG, f"cate_projection[{term}]"): (
            f"the {words} of the least-squares projection of the CATE on (1, W1, W3)"
        )
        for term, words in (("(intercept)", "intercept"), ("W1", "W1 slope"), ("W3", "W3 slope"))
    }
)
for _law, _words in _EP_OT_LAWS.items():
    STUDY_ARMS[(_EP_OT_SLUG, _law)] = _words


def _ep_outcome_types_cells() -> dict[tuple[str, str, str, str], tuple[str, str]]:
    cells: dict[tuple[str, str, str, str], tuple[str, str]] = {}
    family = "oracle_comparison"
    for law, sizes in _EP_OT_SIZES.items():
        rescue = law == "binary_d3_complex_limited"
        for size in sizes:
            arm = f"{law}_{size}k"
            gated = size == 4
            for base, words in _EP_OT_TERMS.items():
                if base.endswith("offset") and not (rescue and size in (1, 4)):
                    continue
                if not gated or base in ("t_learner", "dr_learner"):
                    required = _EP_REPORTED
                elif base == "t_offset":
                    required = f"{_ep_bound('lower', 'log 1.5')}: the control must fail"
                else:
                    required = _ep_bound("upper", "log 1.5")
                cells[(_EP_OT_SLUG, family, arm, base)] = (_ep_ratio(words), required)
        for estimator in ("ep", "ep_offset") if rescue else ("ep",):
            cells[(_EP_OT_SLUG, family, law, f"{estimator}_growth")] = (
                f"the change in the mean log ISE ratio of {_EP_OT_TERMS[estimator]} from "
                "n = 1,000 to n = 4,000, from an independent-samples interval",
                _EP_REPORTED if estimator == "ep_offset" else _ep_bound("upper", "log 1.25"),
            )
    nuisance = {
        "mu_l2": "the L2 error of the outcome regression",
        "pi_l2": "the L2 error of the propensity",
        "product": "the product of the two L2 errors",
    }
    for law, sizes in _EP_OT_SIZES.items():
        for size in sizes:
            learners = {"ensemble": "the ensemble"}
            if law == "binary_d3_complex_limited" and size in (1, 4):
                learners["offset"] = "the offset outcome learner"
            for learner, learner_words in learners.items():
                for name, words in nuisance.items():
                    cells[
                        (_EP_OT_SLUG, "nuisance_error", f"{law}_{size}k", f"{learner}_{name}")
                    ] = (
                        f"{words}, {learner_words}",
                        _EP_REPORTED,
                    )
    for term, words in _EP_FIXED_TERMS.items():
        cells[(_EP_OT_SLUG, "diagnostic", f"continuous_fixed_4k_{term}", "ep_minus_tmle")] = (
            f"the paired difference of the EP and projection-TMLE {words}s on the same draw",
            _EP_REPORTED,
        )
    return cells


STUDY_ARM_CELLS.update(_ep_outcome_types_cells())
CELLS.update(
    {
        **{
            ("bias", f"continuous_fixed_4k_{term}"): (
                _EP_OT_FIXED_ARMS[f"continuous_fixed_4k_{term}"],
                "standardized-bias interval inside +-0.25",
            )
            for term in _EP_FIXED_TERMS
        },
        **{
            ("bias", f"continuous_fixed_4k_rescue_{term}"): (
                f"{_EP_OT_FIXED}: the {words} of the EP fit with model=Linear(['W1', 'W3']) "
                "on a wrong outcome learner, the truth plus an error that moves only the "
                "plug-in projection's W3 slope",
                "standardized-bias interval inside +-0.25",
            )
            for term, words in _EP_FIXED_TERMS.items()
        },
        ("bias", "continuous_fixed_4k_plug_in_W3"): (
            f"{_EP_OT_FIXED}: the W3 slope of the plug-in projection of that wrong outcome "
            "learner's CATE on (1, W1, W3), with no debiasing",
            "standardized-bias interval outside +-0.25: the control must fail",
        ),
        **{
            ("diagnostic", f"continuous_fixed_4k_plug_in_{term}"): (
                f"{_EP_OT_FIXED}: the {words} of the plug-in projection of that wrong outcome "
                "learner's CATE, which its error does not move",
                _EP_REPORTED,
            )
            for term, words in (("intercept", "intercept"), ("W1", "W1 slope"))
        },
    }
)

#: ``eliminated-competing-events`` (X91 part A): the risk of relapse had death been prevented,
#: Young et al. (2020) g-formula (23).  The scenario, estimand and cell names are those of
#: ``tests/studies/eliminated_competing_events.py`` and its properties module.
_ELIMINATED_SLUG = "eliminated-competing-events"
IMPLEMENTATIONS["cleverly-eliminated-ltmle"] = (
    "`cleverly` LTMLE with eliminate=['death']: the relapse risk had death been prevented, "
    "with retention fitted as a censoring factor and a prevented-cause factor"
)
STUDY_SCENARIOS.update(
    {
        (_ELIMINATED_SLUG, "ltmle_time_varying"): (
            "two-node law with a time-varying covariate, censoring, death and relapse, "
            "iterated-mean LTMLE with saturated cell means, one fold, n = 16,000"
        ),
        (_ELIMINATED_SLUG, "ltmle_time_varying_crossfit"): (
            "the same two-node law, two outer folds, the death factor fitted by a clone of the "
            "censoring learner, n = 16,000"
        ),
        (_ELIMINATED_SLUG, "hazard_held_baseline"): (
            "three-node law with a three-level baseline treatment held over time, censoring, "
            "death and relapse, hazard LTMLE with saturated cell means, one fold, n = 16,000"
        ),
    }
)
_ELIMINATED_PLANS = {
    "never": "treat at neither time",
    "always": "treat at both times",
    "continue_if_l2": "treat first, then continue if L2 equals one",
    "a0": "arm 0",
    "a1": "arm 1",
    "a2": "arm 2",
}
STUDY_ESTIMANDS.update(
    {
        **{
            (_ELIMINATED_SLUG, f"risk_regimen[{plan} @ t={t}]"): (
                f"risk of relapse by t = {t} under {words}, had death been prevented"
            )
            for plan, words in _ELIMINATED_PLANS.items()
            for t in (1, 2, 3)
        },
        **{
            (_ELIMINATED_SLUG, f"ate_regimen[{plan} vs {base} @ t={t}]"): (
                f"difference in the risk of relapse by t = {t}, had death been prevented, "
                f"between {_ELIMINATED_PLANS[plan]} and {_ELIMINATED_PLANS[base]}"
            )
            for plan, base in (
                ("always", "never"),
                ("continue_if_l2", "never"),
                ("a1", "a0"),
                ("a2", "a0"),
            )
            for t in (1, 2, 3)
        },
    }
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_ELIMINATED_SLUG, "double_robustness", arm, "mechanism_correct"): (
                "a prior-only outcome model, with the treatment, censoring and prevented-cause "
                "factors correct, so the targeting step does the adjusting",
                "bias interval inside the equivalence margin, with the reported standard error "
                "on the scale of the empirical spread",
            )
            for arm in ("tv_rule_t2", "hb_a1_t2")
        },
        **{
            (_ELIMINATED_SLUG, "double_robustness", arm, "outcome_wrong_competing_wrong"): (
                "a prior-only outcome model and a prior-only prevented-cause factor, with the "
                "treatment and censoring factors correct",
                "bias interval must fall entirely outside the margin",
            )
            for arm in ("tv_never_t2", "hb_a2_t1")
        },
        **{
            (_ELIMINATED_SLUG, "interval_calibration", arm, "correctly_specified"): (
                "every nuisance (outcome, treatment, censoring and prevented-cause factor) is a "
                "saturated cell mean",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for arm in ("ltmle_always_t2", "hazard_a1_t3")
        },
    }
)

#: ``targeting-curves`` (X92 part 5): the TMLE-targeted targeting curve of
#: ``IdentifiedEffect.targeting_curve`` and of ``curve.diagnostics.targeting_curve()``.  The
#: groups, quantities and cells are those of ``tests/studies/targeting_curves.py``.
_TARGETING_SLUG = "targeting-curves"
IMPLEMENTATIONS["cleverly-targeting-curves"] = (
    "`cleverly` targeting curve of an external score: one pooled TMLE fluctuation of the "
    "cross-fitted ATE fit along the span of the rank weights, with a Wald interval from 2,000 "
    "half-sample draws"
)
STUDY_SCENARIOS[(_TARGETING_SLUG, "H")] = (
    "law H, a continuous outcome with effect 1 + W1 and the external score S = W1 + 0.5 W3, "
    "a spline GLM per arm and a logistic treatment model, n = 2,000"
)
STUDY_ESTIMANDS.update(
    {
        (_TARGETING_SLUG, "toc[0.1]"): "the TOC at q = 0.1: the mean effect of the top tenth of S "
        "minus the ATE",
        (_TARGETING_SLUG, "toc[0.5]"): "the TOC at q = 0.5: the mean effect of the top half of S "
        "minus the ATE",
        (_TARGETING_SLUG, "toc[0.9]"): "the TOC at q = 0.9: the mean effect of the top nine "
        "tenths of S minus the ATE",
        (_TARGETING_SLUG, "autoc"): "the AUTOC, the integral of the TOC over q",
        (_TARGETING_SLUG, "qini"): "the Qini coefficient, the integral of q times the TOC over q",
    }
)
_TARGETING_CALIBRATED = (
    "the curve's Wald interval, estimate +- 1.96 times the SD of its 2,000 half-sample draws"
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_TARGETING_SLUG, "interval_calibration", f"{group}_{name}", "correctly_specified"): (
                f"{_TARGETING_CALIBRATED}, with a spline GLM per arm and a logistic treatment "
                "model",
                (
                    "SE ratio and coverage intervals both inside their calibration bands; a "
                    "reporting row, whose one-sided gate needs the lower ends of its SE-ratio "
                    "and coverage intervals at or above 0.93 and 0.92"
                )
                if (group, name) == ("H", "S_minus_S_B_toc_0.1")
                else "SE ratio and coverage intervals both inside their calibration bands",
            )
            for group, names in _TARGETING_ROWS.items()
            if group != "K"
            for name in names
        },
        **{
            (_TARGETING_SLUG, "interval_calibration", f"K_{name}", "known_mechanism"): (
                f"{_TARGETING_CALIBRATED}, with the main-terms outcome regression and the known "
                "treatment mechanism",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for name in _TARGETING_ROWS["K"]
        },
        **{
            (
                _TARGETING_SLUG,
                "interval_calibration",
                f"H_fixed_cut_{name}",
                "inflated_se_control",
            ): (
                "the same estimate with the SE of draws that keep the full-sample cut",
                "the SE-ratio interval must lie above the calibration band",
            )
            for name in _TARGETING_SE_CONTROLS[("H", "fixed_cut")]
        },
        (_TARGETING_SLUG, "interval_calibration", "H_fixed_ranks_autoc", "inflated_se_control"): (
            "the same estimate with the SE of draws that keep the full-sample rank weights",
            "the SE-ratio interval must lie above the calibration band",
        ),
        **{
            (
                _TARGETING_SLUG,
                "interval_calibration",
                f"H_unpaired_{name}",
                "inflated_se_control",
            ): (
                "the same estimate with the SE of draws that resample the two scores separately",
                "the SE-ratio interval must lie above the calibration band",
            )
            for name in _TARGETING_SE_CONTROLS[("H", "unpaired")]
        },
        (_TARGETING_SLUG, "interval_calibration", "K_untargeted_autoc", "shrunken_se_control"): (
            "the same TMLE estimate with the SE of draws of the untargeted one-step scores",
            "the SE-ratio interval must lie below the calibration band",
        ),
        (_TARGETING_SLUG, "bias", "D_toc_0.2", "whole_block"): (
            "the rule S >= cut, which puts the whole tied block at the cut in the top fraction",
            "the 99% interval of the standardized bias must lie wholly outside +-0.25",
        ),
        **{
            (_TARGETING_SLUG, "bias", f"S_{name}", "in_sample"): (
                "the effect curve fitted on the evaluation rows themselves ranks those rows, read "
                "against the truth of that curve",
                "the 99% interval of the standardized bias must lie wholly outside +-0.25",
            )
            for name in _TARGETING_BIAS_CONTROLS[("S", "in_sample")]
        },
        (_TARGETING_SLUG, "simultaneous_coverage", "H_band", "correctly_specified"): (
            "whether the band covers the TOC at every grid point at once",
            "the joint coverage interval inside the calibration coverage band 0.92 to 0.98",
        ),
        (_TARGETING_SLUG, "simultaneous_coverage", "H_band", "pointwise_joint"): (
            "whether the pointwise 95% intervals cover the TOC at every grid point at once",
            "the joint coverage interval must lie below 0.95",
        ),
        **{
            (_TARGETING_SLUG, "type_i_error", f"{group}_band", "null"): (
                "whether the band excludes 0 at some grid point",
                "the 99% upper end of the rejection rate at most 0.10",
            )
            for group in ("U", "N")
        },
        (_TARGETING_SLUG, "power", "P_band", "slope"): (
            "whether the band excludes 0 at some grid point, at the slope where its power is 0.90",
            "the rejection rate's lower end at least 0.80",
        ),
    }
)


#: ``score-assessment`` (X97): the TMLE score assessment of ``IdentifiedEffect.assess_score``.
#: The groups, labels and cells are those of ``tests/studies/score_assessment.py``.
_SCORE_SLUG = "score-assessment"
IMPLEMENTATIONS["cleverly-score-assessment-tmle"] = (
    "`cleverly` score assessment: one pooled TMLE fluctuation of the cross-fitted ATE fit along "
    "the span of the scores' features, with substitution estimates of each score's risk "
    "difference, calibration and the paired risk difference, and influence-curve Wald intervals"
)
STUDY_SCENARIOS[(_SCORE_SLUG, "paired_2k")] = (
    "the observational binary law, S = 0.2 + 0.3 W1 against SB = S + 0.15 sin(pi W3), "
    "difference scale, a spline GLM per arm and a logistic treatment model, n = 2,000"
)
STUDY_ESTIMANDS[(_SCORE_SLUG, "risk_difference[S - SB]")] = (
    "the paired risk difference: S's mean squared error for the CATE minus SB's"
)
_SCORE_CALIBRATED = "the influence-curve Wald interval"
_SCORE_DR_BIAS = "the TMLE under the declared wrong outcome regression and a fitted mechanism"
_SCORE_UNTARGETED = "the plug-in at the declared wrong outcome regression, with no targeting"
STUDY_ARM_CELLS.update(
    {
        **{
            (_SCORE_SLUG, "interval_calibration", f"{group}_{label}", "correctly_specified"): (
                f"{_SCORE_CALIBRATED}, with a spline GLM per arm (a linear spline on law H) and "
                "a logistic treatment model, or the known mechanism on the randomized law",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for group, (_, paired) in _SCORE_GROUPS.items()
            if not group.endswith("dr_4k")
            for label in _SCORE_LABELS
            if (paired or not label.startswith(("SB_", "paired")))
            and (group != "equal_cont_2k" or label == "paired")
        },
        **{
            (_SCORE_SLUG, "interval_calibration", f"{group}_paired", "inflated_se_control"): (
                "the same paired estimate with the SE sqrt(SE_S^2 + SE_SB^2) of the two "
                "single-score risk differences, which ignores their covariance",
                "the SE-ratio interval must lie above the calibration band",
            )
            for group in ("paired_2k", "paired_cont_2k")
        },
        (_SCORE_SLUG, "interval_calibration", "equal_cont_2k_paired", "term_dropped_control"): (
            "the same paired estimate with the SE of its influence curve's plug-in part alone, "
            "without the residual term",
            "the SE-ratio interval must lie below the calibration band",
        ),
        (_SCORE_SLUG, "type_i_error", "paired_wald", "equal_risks"): (
            "S = 1 + 1.5 W1 against SB = 1 + W1 + 0.5 W3, whose risks are equal",
            "the 99% upper end of the rejection rate at most 0.10",
        ),
        (_SCORE_SLUG, "power", "paired_wald", "c_0.13"): (
            "S = 1 + W1 + 0.13 W3 against SB = 1 + W1, where the test's power is 0.90",
            "the rejection rate's lower end at least 0.80",
        ),
    }
)
CELLS.update(
    {
        **{
            ("bias", f"{group}_{label}"): (
                f"{_SCORE_GROUPS[group][0]}: {_SCORE_DR_BIAS}, {_SCORE_LABELS[label]}",
                "the 99% interval of the standardized bias inside +-0.25",
            )
            for group in ("paired_dr_4k", "paired_crr_dr_4k")
            for label in ("paired", "S_risk_difference", "SB_risk_difference")
        },
        **{
            ("bias", f"untargeted_{group[len('paired_') :]}_{label}"): (
                f"{_SCORE_GROUPS[group][0]}: {_SCORE_UNTARGETED}, {_SCORE_LABELS[label]}",
                "the 99% interval of the standardized bias must lie wholly outside +-0.25",
            )
            for group in ("paired_dr_4k", "paired_crr_dr_4k")
            for label in ("paired", "S_risk_difference", "SB_risk_difference")
        },
    }
)


#: ``small-sample-wald`` (Fix-3): the small-sample Wald interval rule, read from the public
#: functions the shipped default will read.  Mirrored from ``tests.studies.small_sample_wald``,
#: which this module cannot import; ``tests/unit/test_small_sample_wald_design.py`` pins the
#: cells described here to the study's.
_SSW_SLUG = "small-sample-wald"
IMPLEMENTATIONS["cleverly-small-sample-wald"] = (
    "`cleverly` stratified TMLE with the small-sample Wald rule: a range-logit normal interval "
    "for a bounded binary mean or difference, the normal interval on its own scale for any "
    "other binary-outcome target, a Student t interval at max(df, 5) for a continuous outcome, "
    "and no interval when an arm's stratum holds one outcome value or the estimate sits on a "
    "bound"
)
STUDY_SCENARIOS[(_SSW_SLUG, "boundary_v2")] = (
    "the binary-outcome law with three unequal baseline strata of `canonical-stratified-tmle`, "
    "whose stratum V = 2 has a treated mean near 1, n = 2,000"
)
STUDY_ESTIMANDS[(_SSW_SLUG, "ey[1][V=2]")] = (
    "mean outcome under treatment in stratum V = 2, with the rule's interval (a withheld one "
    "counts as a miss)"
)
STUDY_ESTIMANDS[(_SSW_SLUG, "ate[V=2]")] = (
    "average treatment effect in stratum V = 2, with the rule's interval (a withheld one counts "
    "as a miss)"
)
PROPERTIES.update(
    {
        "corrected_coverage": (
            "the small-sample rule's interval covers at the owner laws whose Wald interval "
            "under-covers"
        ),
        "diagnosis_bounded": "the rule's interval covers a rare binary mean on a law that chose it",
        "diagnosis_continuous": (
            "the rule's Student t interval covers continuous-outcome targets on laws that chose it"
        ),
        "heldout_coverage": (
            "the rule's interval covers on laws declared before any estimator was fitted on them"
        ),
        "non_h1": (
            "the rule's interval covers with one inconsistent nuisance, and fails when the "
            "treatment model converges slower than root n"
        ),
        "control": "the gated cells' fits read under the rejected candidate intervals",
        "reported": "the rule's interval at other sizes, fits and owner laws, with no verdict",
        "witness": (
            "a deliberately broken interval, or the plug-in interval the rule withholds, misses "
            "where it should, so the instrument can tell"
        ),
        "owner_coverage": (
            "the corrected interval repairs the owner cells it targets, with a paired gain over "
            "today's interval"
        ),
    }
)
_SSW_BOUNDARY = "the stratified law of `canonical-stratified-tmle`, stratified TMLE"
_SSW_LOGNORMAL = (
    "a continuous outcome with a lognormal error, three strata, linear outcome and logistic "
    "treatment models, n = 2,000"
)
#: Each cell's law, fit and target, by cell.
_SSW_CELLS = {
    "boundary_mean": f"{_SSW_BOUNDARY}, treated mean in V = 2, n = 2,000",
    "boundary_mean_n8000": f"{_SSW_BOUNDARY}, treated mean in V = 2, n = 8,000",
    "boundary_mean_n1000_ey1": f"{_SSW_BOUNDARY}, treated mean in V = 2, n = 1,000",
    "boundary_mean_n1000_ate": f"{_SSW_BOUNDARY}, effect in V = 2, n = 1,000",
    "boundary_mean_n500_ey1": f"{_SSW_BOUNDARY}, treated mean in V = 2, n = 500",
    "boundary_mean_n500_ate": f"{_SSW_BOUNDARY}, effect in V = 2, n = 500",
    "logit_msm_v2_a": (
        "the alternating binary law, logistic working MSM (1, a, W), treatment coefficient in "
        "V = 2, n = 2,000"
    ),
    "identity_msm_v2_w": (
        "the alternating Beta-outcome law, identity working MSM, W coefficient in V = 2, n = 2,000"
    ),
    "identity_msm_v2_a": (
        "the alternating Beta-outcome law, identity working MSM, treatment coefficient in "
        "V = 2, n = 2,000"
    ),
    "rare_ey0": "a rare binary outcome, three strata, untreated mean in V = 2, n = 2,000",
    "rare_ey1": "a rare binary outcome, three strata, treated mean in V = 2, n = 2,000",
    "rare_ate": "a rare binary outcome, three strata, effect in V = 2, n = 2,000",
    "student_ey1": (
        "a continuous outcome with a Student t error on 3 df, treated mean in V = 2, n = 2,000"
    ),
    "student_ate": "a continuous outcome with a Student t error on 3 df, effect in V = 2, n = 2,000",
    "lognormal06_ey1": (
        "a continuous outcome with a lognormal error of skewness 2.3, treated mean in V = 2, "
        "n = 2,000"
    ),
    "lognormal_ey1": (
        "a continuous outcome with a lognormal error of skewness 11.2, treated mean in V = 2, "
        "n = 2,000"
    ),
    "leverage_crossfit_ey1": (
        f"{_SSW_BOUNDARY} with a random-forest outcome model, cross-fitted, treated mean in "
        "V = 2, n = 2,000"
    ),
    "leverage_crossfit_ate": (
        f"{_SSW_BOUNDARY} with a random-forest outcome model, cross-fitted, effect in V = 2, "
        "n = 2,000"
    ),
    "leverage_in_sample_ey1": (
        f"{_SSW_BOUNDARY} with a random-forest outcome model, in sample, treated mean in V = 2, "
        "n = 2,000"
    ),
    "leverage_in_sample_ate": (
        f"{_SSW_BOUNDARY} with a random-forest outcome model, in sample, effect in V = 2, n = 2,000"
    ),
    "composite_high": (
        "the three-arm law of `canonical-composite-drtmle`, mean under the high arm, n = 2,000"
    ),
    "mar_multi_arm_ate": (
        "the three-arm law with missing outcomes of `canonical-multi-arm-mar-drtmle`, low "
        "against high, n = 2,000"
    ),
    "drtmle_v2_ey1": (
        "the stratified law of `canonical-stratified-drtmle`, DR-TMLE, treated mean in V = 2, "
        "n = 2,000"
    ),
    "drtmle_v2_ate": (
        "the stratified law of `canonical-stratified-drtmle`, DR-TMLE, effect in V = 2, n = 2,000"
    ),
    "drtmle_v2_ey1_foldwise": (
        "the stratified law of `canonical-stratified-drtmle`, DR-TMLE with fold-wise reduced "
        "regressions, treated mean in V = 2, n = 2,000"
    ),
    "ho_sparse_treat_ey1": (
        "held-out law H1, a sparse treated arm with no strata, treated mean, n = 2,000"
    ),
    "ho_sparse_treat_ate": "held-out law H1, a sparse treated arm with no strata, effect, n = 2,000",
    "ho_sparse_treat_ey0": (
        "held-out law H1, a sparse treated arm with no strata, untreated mean, n = 2,000"
    ),
    "ho_hurdle_ey1": (
        "held-out law H2, a continuous outcome with a point mass at 0 and a gamma part, treated "
        "mean in V = 2, n = 2,000"
    ),
    "ho_hurdle_ate": (
        "held-out law H2, a continuous outcome with a point mass at 0 and a gamma part, effect "
        "in V = 2, n = 2,000"
    ),
    "ho_hurdle_ey0": (
        "held-out law H2, a continuous outcome with a point mass at 0 and a gamma part, "
        "untreated mean in V = 2, n = 2,000"
    ),
    "ho_logit_msm_a": (
        "held-out law H3, logistic working MSM (1, a, W), treatment coefficient in V = 2, n = 2,000"
    ),
    "ho_logit_msm_w": (
        "held-out law H3, logistic working MSM (1, a, W), W coefficient in V = 2, n = 2,000"
    ),
    "ho_logit_msm_intercept": (
        "held-out law H3, logistic working MSM (1, a, W), intercept in V = 2, n = 2,000"
    ),
}
_SSW_GATED = {
    "corrected_coverage": (
        "boundary_mean",
        "boundary_mean_n8000",
        "logit_msm_v2_a",
        "identity_msm_v2_w",
    ),
    "diagnosis_bounded": ("rare_ey0",),
    "diagnosis_continuous": ("student_ey1", "student_ate", "lognormal06_ey1"),
    "heldout_coverage": (
        "ho_sparse_treat_ey1",
        "ho_sparse_treat_ate",
        "ho_hurdle_ey1",
        "ho_hurdle_ate",
        "ho_logit_msm_a",
        "ho_logit_msm_w",
    ),
}
_SSW_TWO_LEGS = (
    "the lower leg's 99% lower end at least 0.92, lost and withheld fits as misses, and the "
    "shown fits' 99% upper end at most 0.98"
)
_SSW_PAIRED = (
    ", and the exact 99.5% lower bound of the paired gain over the normal interval above 1/2"
)
_SSW_CONTROLS = {
    "normal_reference_control": "the normal interval on the identity scale",
    "kish_control": "a Student t interval on the identity scale at max(Kish count, 5)",
    "logit_t_control": "a Student t interval on the range-logit scale at max(df, 5)",
    "capped_t_binary_control": "a Student t interval on the identity scale at max(df, 5)",
}
#: The controls each gated cell is re-read under: the range-logit one on a bounded target,
#: the binary t on a binary-outcome target, the two identity ones everywhere.
_SSW_BINARY = (
    "boundary_mean",
    "boundary_mean_n8000",
    "logit_msm_v2_a",
    "rare_ey0",
    "ho_sparse_treat_ey1",
    "ho_sparse_treat_ate",
    "ho_logit_msm_a",
    "ho_logit_msm_w",
)
_SSW_COEFFICIENT = ("logit_msm_v2_a", "identity_msm_v2_w", "ho_logit_msm_a", "ho_logit_msm_w")


def _ssw_controls(name: str) -> tuple[str, ...]:
    """The controls a gated cell is re-read under, as the study's ``controls_of`` picks them."""
    out = ["normal_reference_control", "kish_control"]
    if name in _SSW_BINARY and name not in _SSW_COEFFICIENT:
        out.append("logit_t_control")
    if name in _SSW_BINARY:
        out.append("capped_t_binary_control")
    return tuple(out)


_SSW_REPORTED = (
    "boundary_mean_n1000_ey1",
    "boundary_mean_n1000_ate",
    "boundary_mean_n500_ey1",
    "boundary_mean_n500_ate",
    "identity_msm_v2_a",
    "rare_ey1",
    "rare_ate",
    "lognormal_ey1",
    "leverage_crossfit_ey1",
    "leverage_crossfit_ate",
    "leverage_in_sample_ey1",
    "leverage_in_sample_ate",
    "composite_high",
    "mar_multi_arm_ate",
    "drtmle_v2_ey1",
    "drtmle_v2_ate",
    "drtmle_v2_ey1_foldwise",
    "ho_sparse_treat_ey0",
    "ho_hurdle_ey0",
    "ho_logit_msm_intercept",
)
CELLS.update(
    {
        **{
            (family, name): (
                f"{_SSW_CELLS[name]}: the rule's interval",
                _SSW_TWO_LEGS + (_SSW_PAIRED if name in ("boundary_mean", "student_ey1") else ""),
            )
            for family, names in _SSW_GATED.items()
            for name in names
        },
        **{
            ("control", f"{name}__{control}"): (
                f"{_SSW_CELLS[name]}: the same fits read under {_SSW_CONTROLS[control]}",
                "reported with no verdict; a falsifier may read it",
            )
            for names in _SSW_GATED.values()
            for name in names
            for control in _ssw_controls(name)
        },
        **{
            ("reported", name): (
                f"{_SSW_CELLS[name]}: the rule's interval",
                "reported with no verdict: both legs, and the SE-ratio interval containing 1"
                if name.startswith("leverage_")
                else "reported with no verdict: both legs",
            )
            for name in _SSW_REPORTED
        },
        ("non_h1", "nonh1_glm_g_cf_ey1"): (
            "law L of `drtmle-one-inconsistent-nuisance`, a wrong outcome regression and a "
            "cross-fitted logistic treatment model, mean under treatment, n = 4,000: the rule's "
            "interval",
            "the lower leg's 99% lower end at least 0.92",
        ),
        ("non_h1", "nonh1_glm_g_cf_ey0"): (
            "law L of `drtmle-one-inconsistent-nuisance`, a wrong outcome regression and a "
            "cross-fitted logistic treatment model, mean under control, n = 4,000: the rule's "
            "interval",
            "the lower leg's 99% lower end at least 0.92",
        ),
        ("non_h1", "nonh1_slow_g_control"): (
            "law L of `drtmle-one-inconsistent-nuisance`, a wrong outcome regression and a "
            "treatment model that converges slower than root n, effect, n = 4,000: the rule's "
            "interval",
            "the coverage's 99% upper end below 0.90",
        ),
        ("witness", "constant_cell_witness"): (
            "the fits of boundary_mean_n500_ey1 whose treated V = 2 cell holds one outcome "
            "value: the plug-in interval on the range-logit scale, the point itself on a bound",
            "reported: its coverage's 99% upper end below 0.50 shows why the interval is withheld",
        ),
    }
)


#: ``asymmetric-wald`` (Fix-3 PR 3): correlated MOVER for a bounded difference and the
#: skew-widened t for a continuous target.  Mirrored from ``tests.studies.asymmetric_wald``,
#: which this module cannot import; ``tests/unit/test_asymmetric_wald_design.py`` pins the
#: cells described here to the study's.  Its family and some cell names coincide with
#: ``small-sample-wald``'s, so its cells are described per study (:data:`STUDY_CELLS`).
_AW_SLUG = "asymmetric-wald"
IMPLEMENTATIONS["cleverly-asymmetric-wald"] = (
    "`cleverly` stratified TMLE with the PR 3 interval rule: correlated MOVER on the two arms' "
    "range-logit intervals for a bounded difference, the range-logit normal interval for a "
    "bounded mean, and the skew-widened t at max(df, 5) for a continuous outcome, with no "
    "interval when an arm's stratum holds one outcome value or an estimate sits on a bound"
)
STUDY_SCENARIOS[(_AW_SLUG, "boundary_v2")] = STUDY_SCENARIOS[(_SSW_SLUG, "boundary_v2")]
STUDY_ESTIMANDS[(_AW_SLUG, "ate[V=2]")] = (
    "average treatment effect in stratum V = 2, with MOVER's interval (a withheld one counts as "
    "a miss)"
)
_AW_CELLS = {
    "d1_ey1": "held-out law D1, a sparse treated arm near 0 in a small stratum, treated mean in "
    "V = 2, n = 3,000",
    "d1_ate": "held-out law D1, a sparse treated arm near 0 in a small stratum, effect in V = 2, "
    "n = 3,000",
    "d1_ey0": "held-out law D1, untreated mean in V = 2, n = 3,000",
    "d1_ate_v0": "held-out law D1, effect in the large stratum V = 0, n = 3,000",
    "d2_ey0": "held-out law D2, a sparse untreated arm near 1 with a continuous covariate, "
    "untreated mean, n = 2,000",
    "d2_ate": "held-out law D2, a sparse untreated arm near 1 with a continuous covariate, "
    "effect, n = 2,000",
    "d2_ey1": "held-out law D2, treated mean, n = 2,000",
    "c1_ey1": "held-out law C1, right-skewed gamma errors scaled by arm, treated mean in V = 2, "
    "n = 2,500",
    "c1_ate": "held-out law C1, right-skewed gamma errors scaled by arm, effect in V = 2, "
    "n = 2,500",
    "c1_ey0": "held-out law C1, untreated mean in V = 2, n = 2,500",
    "c2_ey1": "held-out law C2, a left-skewed Beta outcome with a coarse covariate, treated mean "
    "in V = 2, n = 2,000",
    "c2_ate": "held-out law C2, effect in V = 2, n = 2,000",
    "c2_ey0": "held-out law C2, untreated mean in V = 2, n = 2,000",
    "c3_ey1": "held-out law C3, symmetric Laplace errors (the no-harm control), treated mean in "
    "V = 2, n = 2,500",
    "c3_ate": "held-out law C3, symmetric Laplace errors (the no-harm control), effect in V = 2, "
    "n = 2,500",
    "c3_ey0": "held-out law C3, untreated mean in V = 2, n = 2,500",
    "ho_sparse_treat_ate": "study 1's held-out law H1, a sparse treated arm near 1 with no "
    "strata, effect, n = 2,000",
    "ho_hurdle_ey1": "study 1's held-out law H2, a point mass at 0 and a gamma part, saturated "
    "cell-mean outcome model, treated mean in V = 2, n = 2,000",
    "ho_hurdle_ate": "study 1's held-out law H2, effect in V = 2, n = 2,000",
    "ho_hurdle_ey0": "study 1's held-out law H2, untreated mean in V = 2, n = 2,000",
    "lognormal06_ey1": "a continuous outcome with a lognormal error of skewness 2.3, treated mean "
    "in V = 2, n = 2,000",
    "student_ey1": "a continuous outcome with a Student t error on 3 df, treated mean in V = 2, "
    "n = 2,000",
    "student_ate": "a continuous outcome with a Student t error on 3 df, effect in V = 2, "
    "n = 2,000",
    "lognormal_ey1": "a continuous outcome with a lognormal error of skewness 11.2 (the stated "
    "limit), treated mean in V = 2, n = 2,000",
    "boundary_2000_ate": "the stratified law of `canonical-stratified-tmle`, effect in V = 2, "
    "n = 2,000",
    "boundary_1000_ate": "the stratified law of `canonical-stratified-tmle`, effect in V = 2, "
    "n = 1,000",
    "rare_ate": "a rare binary outcome, three strata, effect in V = 2, n = 2,000",
    "identity_msm_v2_w": "the alternating Beta-outcome law, identity working MSM, W coefficient "
    "in V = 2, n = 2,000",
}
_AW_BINARY = ("d1", "d2", "ho_sparse_treat", "boundary", "rare")


def _aw_kind(name: str) -> str:
    """``difference``, ``mean`` or ``continuous``, as the study's ``kind_of`` reads a cell."""
    if not name.startswith(_AW_BINARY):
        return "continuous"
    return "difference" if "_ate" in name else "mean"


def _aw_rule(name: str) -> str:
    kind = _aw_kind(name)
    return {
        "difference": "MOVER's interval",
        "mean": "the range-logit normal interval",
        "continuous": "the skew-widened t",
    }[kind]


def _aw_controls(name: str) -> tuple[str, ...]:
    """The controls a gated cell is re-read under, as the study's ``controls_of`` picks them."""
    kind = _aw_kind(name)
    if kind == "difference":
        return (
            "normal_reference_control",
            "range_logit_control",
            "logit_t_control",
            "cf_shift_control",
        )
    if kind == "mean":
        return ("normal_reference_control", "logit_t_control")
    return ("normal_reference_control", "capped_t_control", "cf_shift_control")


_AW_GATED = {
    "heldout_coverage": (
        "d1_ey1",
        "d1_ate",
        "d2_ey0",
        "d2_ate",
        "c1_ey1",
        "c1_ate",
        "c2_ey1",
        "c3_ey1",
        "c3_ate",
    ),
    "owner_coverage": ("ho_sparse_treat_ate", "ho_hurdle_ey1", "lognormal06_ey1"),
}
_AW_REPORTED = (
    "d1_ey0",
    "d1_ate_v0",
    "d2_ey1",
    "c1_ey0",
    "c2_ate",
    "c2_ey0",
    "c3_ey0",
    "ho_hurdle_ate",
    "ho_hurdle_ey0",
    "student_ey1",
    "student_ate",
    "lognormal_ey1",
    "boundary_2000_ate",
    "boundary_1000_ate",
    "rare_ate",
    "identity_msm_v2_w",
)
_AW_GAINS = {
    "ho_sparse_treat_ate": "the identity normal interval",
    "ho_hurdle_ey1": "the t interval at max(df, 5)",
    "lognormal06_ey1": "the t interval at max(df, 5)",
}
_AW_LEGS = (
    "on the first 2,000 fits, the lower leg's 99% lower end at least 0.92, lost and withheld "
    "fits as misses, and the shown fits' 99% upper end at most 0.98; on all 4,000, each side's "
    "one-sided miss rate with a 99% lower end at most 0.040"
)
_AW_CONTROLS = {
    "normal_reference_control": "the normal interval on the identity scale",
    "range_logit_control": "the normal interval on the difference's own range-logit scale",
    "logit_t_control": "a Student t interval on the range-logit scale at max(df, 5)",
    "capped_t_control": "a Student t interval at max(df, 5), without the skew widening",
    "cf_shift_control": "the two-sided Cornish-Fisher shift by the curve's acceleration",
}
STUDY_CELLS.update(
    {
        **{
            (_AW_SLUG, family, name): (
                f"{_AW_CELLS[name]}: {_aw_rule(name)}",
                _AW_LEGS
                + (
                    f", and the exact 99.5% lower bound of the paired gain over {_AW_GAINS[name]} "
                    "above 1/2"
                    if name in _AW_GAINS
                    else ""
                ),
            )
            for family, names in _AW_GATED.items()
            for name in names
        },
        **{
            (_AW_SLUG, "control", f"{name}__{control}"): (
                f"{_AW_CELLS[name]}: the same fits read under {_AW_CONTROLS[control]}",
                "reported with no verdict; a falsifier may read it",
            )
            for names in _AW_GATED.values()
            for name in names
            for control in _aw_controls(name)
        },
        **{
            (_AW_SLUG, "reported", name): (
                f"{_AW_CELLS[name]}: {_aw_rule(name)}",
                "reported with no verdict: both legs and both tails",
            )
            for name in _AW_REPORTED
        },
        (_AW_SLUG, "witness", "sign_flip_witness"): (
            "the fits of ho_hurdle_ey1 read under the skew-widened t with the acceleration's sign "
            "flipped, a deliberate mutation",
            "reported: it must fail its heavy-side tail clause, which shows the clause sees a "
            "wrong sign",
        ),
        (_AW_SLUG, "witness", "mover_swap_witness"): (
            "the fits of ho_sparse_treat_ate read under MOVER with each arm's two sides swapped, "
            "a deliberate mutation",
            "reported: it must fail its heavy-side tail clause, which shows the clause sees a "
            "wrong pairing",
        ),
    }
)


#: ``dose-response`` (X93 S1): CV-TMLE of the kernel-smoothed dose-response curve.  The scenario,
#: estimand and cell names are those of ``tests/studies/dose_response.py`` and its properties
#: module.
_DOSE_SLUG = "dose-response"
IMPLEMENTATIONS["cleverly-dose-response"] = (
    "`cleverly` DoseResponseTMLE: CV-TMLE of the kernel-smoothed dose-response curve, one pooled "
    "fluctuation per (bandwidth, dose) pair"
)
_DOSE_LAW = (
    "a dose with a normal location model nonlinear in three normal covariates, and an outcome "
    "whose logit is nonlinear in the dose with a dose-varying covariate slope"
)
STUDY_SCENARIOS.update(
    {
        (_DOSE_SLUG, "binary"): (
            f"{_DOSE_LAW}, binary outcome, 15 (bandwidth, dose) pairs, n = 4,000"
        ),
        (_DOSE_SLUG, "strata"): (
            f"{_DOSE_LAW}, binary outcome, the curve in each stratum of V = 1{{W1 > 0}} at three "
            "doses and bandwidth 1.0, n = 8,000"
        ),
        (_DOSE_SLUG, "gaussian"): (
            f"{_DOSE_LAW}, Gaussian outcome with the linear fluctuation, five doses at bandwidth "
            "1.0, n = 4,000"
        ),
        (_DOSE_SLUG, "tail"): (
            f"{_DOSE_LAW}, binary outcome, bandwidth 0.5 at dose 0.4, where the expected Kish "
            "size is 62 just above the support floor of 60, n = 1,000"
        ),
    }
)


def _dose_words(h: float, a0: float) -> str:
    return (
        f"the counterfactual outcome mean averaged over doses near {a0:g} by the local-linear "
        f"kernel weight of bandwidth {h:g}"
    )


STUDY_ESTIMANDS.update(
    {
        **{
            (_DOSE_SLUG, f"dose_response[h={h:.10g},a={a0:.10g}]"): _dose_words(h, a0)
            for h in (0.5, 1.0, 1.5)
            for a0 in (0.25, 0.4, 1.5, 2.5, 3.5, 4.75)
        },
        **{
            (_DOSE_SLUG, f"dose_response[h=1,a={a0:.10g}][V={v}]"): (
                f"{_dose_words(1.0, a0)}, in stratum V = {v}"
            )
            for a0 in (0.25, 2.5, 4.75)
            for v in (0, 1)
        },
    }
)

#: ``separable-effects`` (X91 part D): the incidence of relapse and of death when the part of
#: the treatment acting on each cause takes its own level, Stensrud et al. (2022)
#: identification (8) with censoring (10).  The scenario, estimand and cell names are those of
#: ``tests/studies/separable_effects.py`` and its properties module.
_SEPARABLE_SLUG = "separable-effects"
IMPLEMENTATIONS["cleverly-separable-ltmle"] = (
    "`cleverly` hazard LTMLE with Separable regimens: the factor-wise one-step targeting of the "
    "death hazard and of the relapse hazard among the death-free"
)
STUDY_SCENARIOS.update(
    {
        (_SEPARABLE_SLUG, "in_sample"): (
            "three-node law with a binary baseline covariate, a three-level baseline treatment "
            "held over time, censoring, death and relapse; hazard LTMLE with saturated cell "
            "means, one fold, n = 16,000"
        ),
        (_SEPARABLE_SLUG, "cross_fitted"): (
            "the same law and fit with two outer folds, so the targeting starts away from the "
            "truth, n = 16,000"
        ),
    }
)
_SEPARABLE_PLANS = {
    "a0": "no treatment",
    "a1": "treatment",
    "sep10": "the relapse component of treatment alone",
    "sep01": "the death component of treatment alone",
}
STUDY_ESTIMANDS.update(
    {
        **{
            (_SEPARABLE_SLUG, f"cif_regimen[{plan}, {cause} @ t={t}]"): (
                f"risk of {cause} by t = {t} under {words}"
            )
            for plan, words in _SEPARABLE_PLANS.items()
            for cause in ("relapse", "death")
            for t in (1, 2, 3)
        },
        **{
            (_SEPARABLE_SLUG, f"ate_regimen[{plan} vs a0, {cause} @ t={t}]"): (
                f"difference in the risk of {cause} by t = {t} between {words} and no treatment"
            )
            for plan, words in _SEPARABLE_PLANS.items()
            if plan != "a0"
            for cause in ("relapse", "death")
            for t in (1, 2, 3)
        },
    }
)
STUDY_ARM_CELLS.update(
    {
        (_DOSE_SLUG, "double_robustness", "h1_a3_5", "outcome_correct_density_wrong"): (
            "the declared outcome sieve, with the dose density replaced by the binned marginal "
            "density, which ignores the covariates",
            "bias interval inside the equivalence margin, with the reported standard error "
            "on the scale of the empirical spread",
        ),
        (_DOSE_SLUG, "double_robustness", "h1_a3_5", "both_wrong"): (
            "an outcome spline in the dose alone and the binned marginal density, so neither "
            "nuisance reads the confounder",
            "bias interval must fall entirely outside the margin",
        ),
        (_DOSE_SLUG, "double_robustness", "h1_a3_5", "outcome_wrong_density_declared"): (
            "an outcome spline in the dose alone with the declared pooled-hazard density, on the "
            "draws of the other robustness cells: the targeted estimate",
            "reported: its bias and the plug-in's give the targeting gain, which the family's "
            "joint clause requires to put the estimate at least 1.5 efficient SEs closer to the "
            "truth than the plug-in",
        ),
        (_DOSE_SLUG, "double_robustness", "h1_a3_5", "outcome_wrong_density_declared_plug_in"): (
            "the untargeted plug-in of the same fit, carrying the targeted fit's standard error",
            "reported: the bias the targeting step has to remove",
        ),
        (_DOSE_SLUG, "interval_calibration", "interior_h1_a2_5", "correctly_specified"): (
            "the declared outcome sieve and pooled-hazard density, read at this pair from each "
            "band fit of the 15-pair declaration",
            "SE ratio and coverage intervals both inside their calibration bands, and the "
            "empirical SD and the mean reported SE each within 0.90 to 1.10 of the exact "
            "efficient SD",
        ),
        (_SEPARABLE_SLUG, "double_robustness", "sep10_relapse_t3", "event_hazard_wrong"): (
            "the relapse hazard among the death-free shifted on the logit scale at the level the "
            "target reads, with the death hazard and the treatment and censoring mechanisms "
            "exact, so the targeting step does the adjusting",
            "bias interval inside the equivalence margin, with the reported standard error on the "
            "scale of the empirical spread",
        ),
        (_SEPARABLE_SLUG, "double_robustness", "sep10_relapse_t3", "competing_hazard_wrong"): (
            "the death hazard shifted on the logit scale at the level the target reads, with the "
            "relapse hazard and the mechanisms exact",
            "bias interval inside the equivalence margin, with the reported standard error on the "
            "scale of the empirical spread",
        ),
        (_SEPARABLE_SLUG, "double_robustness", "sep10_relapse_t3", "both_hazards_wrong"): (
            "both hazards shifted, with the mechanisms exact: no sufficient condition holds",
            "bias interval must fall entirely outside the margin",
        ),
        (_SEPARABLE_SLUG, "double_robustness", "sep10_relapse_t3", "mechanism_wrong"): (
            "saturated hazards fitted out of fold and a treatment model that reads no covariate",
            "bias interval inside the equivalence margin, with the reported standard error on the "
            "scale of the empirical spread",
        ),
        **{
            (_SEPARABLE_SLUG, "interval_calibration", arm, "correctly_specified"): (
                "every nuisance (both hazards, treatment and censoring) is a saturated cell mean",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for arm in ("in_sample_sde_relapse_t3", "cross_fitted_sep01_death_t3")
        },
    }
)


#: ``dose-response-npcausal`` (X93 S2): the smoothed curve against npcausal ``ctseff`` at a law
#: where the curve is a line.  The names are those of ``tests/studies/dose_response_npcausal.py``.
_DOSE_NPCAUSAL_SLUG = "dose-response-npcausal"
STUDY_SCENARIOS[(_DOSE_NPCAUSAL_SLUG, "linear_gaussian")] = (
    "a dose with a normal location model linear in three normal covariates, and a Gaussian "
    "outcome linear in the dose with a dose-varying covariate slope, so the curve is a line; "
    "doses 1.5, 2.5 and 3.5 by triweight bandwidths 2.0 and 2.5, which the R pilot selected from "
    "1.0, 1.5, 2.0 and 2.5, n = 4,000"
)
STUDY_ESTIMANDS.update(
    {
        (_DOSE_NPCAUSAL_SLUG, f"dose_response[h={h:.10g},a={a0:.10g}]"): (
            f"{_dose_words(h, a0)}, which equals the curve at {a0:g} because the curve is a line; "
            "npcausal ctseff estimates the same value with a Gaussian kernel of matched roughness"
        )
        for h in (2.0, 2.5)
        for a0 in (1.5, 2.5, 3.5)
    }
)


#: ``survival-ctmle`` (X91 part B): collaborative TMLE of a risk curve, Stitelman and van der
#: Laan (2010), Sections 12 to 14.  The scenario and estimand names are those of
#: ``tests/studies/survival_ctmle.py``; the record holds its gated cells only.
_SURVIVAL_CTMLE_SLUG = "survival-ctmle"
IMPLEMENTATIONS["cleverly-survival-ctmle"] = (
    "`cleverly` SurvivalCTMLE: per arm, the greedy collaborative selection of main-term "
    "treatment and censoring models, with the hazard fluctuation and the printed penalty"
)
_SURVIVAL_CTMLE_LAW = (
    "five clipped correlated normal covariates, a binary baseline treatment whose odds rise "
    "with W4, which does not affect the event, an event hazard and a censoring hazard at two "
    "time points; the outcome model correct"
)
STUDY_SCENARIOS.update(
    {
        (_SURVIVAL_CTMLE_SLUG, "or1_qcorrect"): (
            f"{_SURVIVAL_CTMLE_LAW}, W4 odds ratio 1, n = 1,000"
        ),
        (_SURVIVAL_CTMLE_SLUG, "or10_qcorrect"): (
            f"{_SURVIVAL_CTMLE_LAW}, W4 odds ratio 10, n = 1,000"
        ),
        (_SURVIVAL_CTMLE_SLUG, "or15_qcorrect"): (
            f"{_SURVIVAL_CTMLE_LAW}, W4 odds ratio 15, n = 1,000"
        ),
        (_SURVIVAL_CTMLE_SLUG, "s2_or10_qcorrect"): (
            f"{_SURVIVAL_CTMLE_LAW}, W4 odds ratio 10 and the W1 coefficient of the treatment "
            "model log 15, n = 1,000"
        ),
        (_SURVIVAL_CTMLE_SLUG, "s2_or15_qcorrect"): (
            f"{_SURVIVAL_CTMLE_LAW}, W4 odds ratio 15 and the W1 coefficient of the treatment "
            "model log 15, n = 1,000"
        ),
        (_SURVIVAL_CTMLE_SLUG, "or15_qcorrect_n2000"): (
            f"{_SURVIVAL_CTMLE_LAW}, W4 odds ratio 15, n = 2,000"
        ),
        (_SURVIVAL_CTMLE_SLUG, "or10_qcorrect_crossfit"): (
            f"{_SURVIVAL_CTMLE_LAW}, W4 odds ratio 10, two outer folds, n = 1,000"
        ),
    }
)
STUDY_ESTIMANDS.update(
    {
        (
            _SURVIVAL_CTMLE_SLUG,
            "risk_regimen[a1 @ t=2]",
        ): "risk of the event by t = 2 under treatment",
        (_SURVIVAL_CTMLE_SLUG, "ate_regimen[a1 vs a0 @ t=2]"): (
            "difference in the risk of the event by t = 2 between treatment and no treatment"
        ),
    }
)


#: ``survival-dr-tmle`` (X91 part F): the drift-corrected survival TMLE of Díaz (2019),
#: Section 5, with the corrected eq. (9).  The scenario, estimand and cell names are those of
#: ``tests/studies/survival_dr_tmle.py`` and its properties module.
_DRIFT_SLUG = "survival-dr-tmle"
IMPLEMENTATIONS["cleverly-survival-dr-tmle"] = (
    "`cleverly` SurvivalDRTMLE: hazard TMLE with the drift loop that also targets the residuals "
    "of the treatment and censoring fits, Díaz (2019) Section 5 with the corrected eq. (9)"
)
_DRIFT_LAW = (
    "two normal covariates, a binary baseline treatment, an event hazard and a censoring hazard "
    "at five time points (law L-S)"
)
STUDY_SCENARIOS.update(
    {
        **{
            (_DRIFT_SLUG, f"both_{k}k"): (
                f"{_DRIFT_LAW}, an observational treatment; every nuisance a correct logistic "
                f"model, ten outer folds, n = {k * 1000:,}"
            )
            for k in (1, 4, 16)
        },
        **{
            (_DRIFT_SLUG, f"known_{k}k"): (
                f"{_DRIFT_LAW}, a randomized treatment; the treatment and censoring probabilities "
                f"declared and held, the hazard model wrong (it omits W2), ten outer folds, "
                f"n = {k * 1000:,}"
            )
            for k in (1, 4, 16)
        },
    }
)
STUDY_ESTIMANDS.update(
    {
        (_DRIFT_SLUG, "risk_regimen[a1 @ t=5]"): "risk of the event by t = 5 under treatment",
        (_DRIFT_SLUG, "risk_regimen[a0 @ t=5]"): "risk of the event by t = 5 under no treatment",
        (_DRIFT_SLUG, "ate_regimen[a1 vs a0 @ t=5]"): (
            "difference in the risk of the event by t = 5 between treatment and no treatment"
        ),
    }
)
STUDY_ARM_CELLS.update(
    {
        (_DRIFT_SLUG, "double_robustness", "a1_t5", "mechanism_correct"): (
            "the hazard model wrong (it omits W2), with correct treatment and censoring models",
            "bias interval inside the equivalence margin",
        ),
        (_DRIFT_SLUG, "double_robustness", "a1_t5", "outcome_correct"): (
            "the hazard model correct, with the treatment model wrong (it omits W2) and a "
            "constant censoring model",
            "bias interval inside the equivalence margin",
        ),
        (_DRIFT_SLUG, "double_robustness", "a1_t5", "both_wrong"): (
            "the hazard, treatment and censoring models all wrong: no sufficient condition holds",
            "bias interval must fall entirely outside the margin",
        ),
        (_DRIFT_SLUG, "interval_calibration", "both_rd", "correctly_specified"): (
            "every nuisance (hazard, treatment and censoring) a correct logistic model, read "
            "against the exact efficient influence-curve spread",
            "SE ratio and coverage intervals both inside their calibration bands, with both "
            "efficiency-ratio intervals inside their bands",
        ),
    }
)


#: ``adaptive-tmle-trial`` (X90 study A): adaptive TMLE of a trial pooled with external rows.  The
#: laws, forms and gated targets are those of ``tests/studies/adaptive_tmle_trial.py``, which this
#: module cannot import; ``tests/unit/test_adaptive_tmle_trial_design.py`` pins the scenario list.
_ATMLE_SLUG = "adaptive-tmle-trial"
IMPLEMENTATIONS["cleverly-adaptive-tmle"] = (
    "`cleverly` adaptive TMLE of a trial pooled with external data: a lasso-selected working "
    "model for the effect and one for the external bias, a refit, and a fluctuation of the "
    "enrollment mechanism, with an influence-curve Wald interval"
)
_ATMLE_SCENARIOS = {
    "a0": "the paper's law (a) with no external bias, cross-validated form, n = 4,000",
    "a1a": "the paper's law (a): external bias 0.2 + 1.1 W1 (1 - A), cross-validated form",
    "a1b": "the paper's law (b): external bias 0.5 + 3.1 W1 (1 - A) + 0.8 W3, cross-validated form",
    "a2c": "the paper's law (c): uniform covariates, external bias with an indicator outside the "
    "dictionary's span",
    "a2d": "the paper's law (d): uniform covariates, external bias with a squared term outside the "
    "dictionary's span",
    "a3": "positivity stress: the enrollment probability depends on W and is small for some W",
    "a3_pi": "the positivity-stress law with a plain logistic regression for the enrollment "
    "probability, which is misspecified",
    "a4": "the paper's law (b) with controls-only external data",
    "a5": "the paper's law (b) with missing outcomes, the external missingness depending on the "
    "outcome",
    "b1y": "reported stress row, passing by declaration: a binary outcome, the external control "
    "risk a shrunken trial risk, so the external bias passes through expit",
    "e1": "the separating law: the selected projection differs from the trial effect by at least "
    "three standard errors",
    "e1_k2_n1000": "the separating law, unpenalized main-terms working model, n = 1,000 (rung of "
    "the bias ladder)",
    "e1_k2_n2000": "the separating law, unpenalized main-terms working model, n = 2,000 (rung of "
    "the bias ladder)",
    "f1a": "the paper's law (a), form='pooled' (no cross-fitting of the working model)",
    "f1b": "the paper's law (b), form='pooled' (no cross-fitting of the working model)",
    "h2_pooled": "a heterogeneous effect, so the effect among all rows differs from the trial's; "
    "the pooled population",
    "h2_trial": "the heterogeneous-effect law with the target population set to the trial rows",
}
for _name, _words in _ATMLE_SCENARIOS.items():
    STUDY_SCENARIOS[(_ATMLE_SLUG, _name)] = _words
STUDY_ESTIMANDS.update(
    {
        (_ATMLE_SLUG, "psi"): (
            "the trial effect over the pooled covariate distribution, which the interval covers "
            "when the working model approximates the external bias"
        ),
        (_ATMLE_SLUG, "projection"): (
            "the working-model projection of the fit's own selected dictionary, which the "
            "interval covers whether or not the dictionary spans the truth"
        ),
        (_ATMLE_SLUG, "psi_2"): "the trial effect over the trial rows' own covariate distribution",
    }
)


#: ``adaptive-tmle-selective`` (X90 study S6): the adaptive TMLE of a trial pooled with external
#: rows under selective enrollment.  The laws and forms are those of
#: ``tests/studies/adaptive_tmle_selective.py``, which this module cannot import.  The study
#: shares the estimands of ``adaptive-tmle-trial``, which it names again under its own slug.
_ATMLE_SELECTIVE_SLUG = "adaptive-tmle-selective"
IMPLEMENTATIONS["cleverly-adaptive-tmle-selective"] = (
    "`cleverly` adaptive TMLE of a trial pooled with external data, with Super Learner nuisances "
    "(spline GLM, shallow regularized gradient boosting, lasso): a lasso-selected working model "
    "for the effect and one for the external bias, a refit, and a fluctuation of the enrollment "
    "mechanism, with an influence-curve Wald interval"
)
STUDY_SCENARIOS[(_ATMLE_SELECTIVE_SLUG, "s6_cv")] = (
    "selective enrollment (the enrollment probability depends on W1 and W2) with a large wiggly "
    "external bias, cross-validated form, Super Learner nuisances, n = 3,200"
)
STUDY_SCENARIOS[(_ATMLE_SELECTIVE_SLUG, "s6_pooled")] = (
    "selective enrollment with a large wiggly external bias, form='pooled' (no cross-fitting of "
    "the working model), Super Learner nuisances, n = 3,200"
)
STUDY_ESTIMANDS.update(
    {
        (_ATMLE_SELECTIVE_SLUG, "psi"): (
            "the trial effect over the pooled covariate distribution, which the interval covers "
            "when the working model approximates the external bias"
        ),
    }
)


#: ``hazard-msm``: the one-step hazard walk on the scores of a working model over the risk
#: curve.  The laws and fits are those of ``tests/studies/hazard_msm_law.py``, which this
#: module cannot import.  The shared ``survival`` and ``competing`` keys describe the laws of
#: ``point-survival-hazard``, so the study names its own.
_HAZARD_MSM_SLUG = "hazard-msm"
STUDY_SCENARIOS.update(
    {
        (_HAZARD_MSM_SLUG, "survival"): (
            "five visits, one cause, a binary baseline treatment, visit dropout; the hazard has "
            "an a x W1 term and the treatment and dropout mechanisms are logistic"
        ),
        (_HAZARD_MSM_SLUG, "competing"): (
            "four visits, two competing causes, a binary baseline treatment, visit dropout; each "
            "cause's hazard has an a x W1 term and both mechanisms are logistic"
        ),
    }
)
_HAZARD_MSM_TERM_WORDS = {
    "(intercept)": "intercept",
    "a": "treatment coefficient",
    "t": "visit coefficient",
    "a_W1": "treatment-by-W1 coefficient",
}
STUDY_ESTIMANDS.update(
    {
        (_HAZARD_MSM_SLUG, f"msm_regimen[{term}]"): (
            f"{words} of the logit working model (1, a, t, a W1) over the risk by each visit "
            "under each static arm"
        )
        for term, words in _HAZARD_MSM_TERM_WORDS.items()
    }
)
STUDY_ESTIMANDS.update(
    {
        (_HAZARD_MSM_SLUG, f"msm_regimen[{term}, {cause}]"): (
            f"{words} of the logit working model (1, a, t, a W1) over the cumulative incidence "
            f"of {cause} by each visit under each static arm"
        )
        for term, words in _HAZARD_MSM_TERM_WORDS.items()
        for cause in ("relapse", "death")
    }
)
PROPERTIES["iterated_mean_difference"] = (
    "reported, not judged: on a law with limited treatment overlap, how far the hazard fit of "
    "the working model sits from the iterated-mean fit of the same model on the same draw, how "
    "each fit's interval calibrates, and how often the iterated-mean risk curve decreases "
    "between visits; and how far the two fits sit apart when both outcome regressions are "
    "misspecified and the treatment and censoring models are correct"
)
CELLS.update(
    {
        ("iterated_mean_difference", "paired_difference"): (
            "the hazard coefficient minus the iterated-mean coefficient of the same working model "
            "on the same draw",
            "no verdict; the SD of the difference over the efficiency-bound standard error is "
            "reported",
        ),
        ("iterated_mean_difference", "hazard_fit"): (
            "the hazard fit of the working model, against the exact coefficient",
            "no verdict; coverage and SE ratio are reported beside the iterated-mean fit's",
        ),
        ("iterated_mean_difference", "iterated_fit"): (
            "the iterated-mean fit of the same working model on the same draw, against the exact "
            "coefficient",
            "no verdict; coverage and SE ratio are reported beside the hazard fit's",
        ),
        ("iterated_mean_difference", "mechanism_correct_difference"): (
            "the hazard coefficient minus the iterated-mean coefficient of the same working model "
            "on the same draw, with both outcome regressions omitting W2 and the treatment and "
            "censoring models correct",
            "no verdict; the SD of the difference over the efficiency-bound standard error is "
            "reported",
        ),
        ("iterated_mean_difference", "iterated_curve_decrease"): (
            "the largest decrease of the iterated-mean risk curve of either arm between "
            "consecutive visits",
            "no verdict; the share of draws whose curve decreases somewhere is reported",
        ),
    }
)


#: ``option-treatment-adjustment`` (X76 part (d)): point TMLE with the treatment mechanism fitted
#: on the declared subset ``(W1, W2)`` of the adjustment set ``(W1, W2, Z)``.  The laws, settings
#: and cells are those of ``tests/studies/_option_adjustment_laws.py`` and its properties module.
_ADJUSTMENT_SLUG = "option-treatment-adjustment"
_ADJUSTMENT_N = "n = 2,000"
STUDY_SCENARIOS[(_ADJUSTMENT_SLUG, "LDA")] = (
    "three standard-normal covariates W1, W2, Z; treatment depends on W1 and W2 only and the "
    "outcome on all three (law LDA); logistic GLMs for the outcome on (A, W1, W2, Z) and for "
    "the treatment on the declared subset (W1, W2), in sample, n = 2,000"
)
STUDY_ARMS.update(
    {
        (_ADJUSTMENT_SLUG, "in_sample"): (
            f"law LDA, the ATE, in sample, {_ADJUSTMENT_N}: the treatment mechanism fitted on the "
            "declared subset (W1, W2), which holds"
        ),
        (_ADJUSTMENT_SLUG, "stacked"): (
            f"law LDA, the ATE, stacked over the default folds, {_ADJUSTMENT_N}: the treatment "
            "mechanism fitted on the declared subset (W1, W2), which holds"
        ),
    }
)
_LDB = (
    "law LDB (treatment also depends on the left-out covariate Z, so the declared restriction "
    "fails), the ATE"
)
PROPERTIES.update(
    {
        "instrument_slow_outcome": (
            "when the declared restriction fails and the outcome regression converges slower "
            "than root-n, the term the restriction hides grows against the standard error"
        ),
        "instrument_slow_outcome_ladder": (
            "the standardized bias of the slow-outcome fit at the smaller sizes, reported"
        ),
        "instrument_slow_outcome_rate": (
            "the rate at which the slow-outcome fit's absolute bias shrinks with n, reported"
        ),
        "instrument_reference": (
            "the same slow outcome regression with the treatment mechanism on the whole "
            "adjustment set, reported beside the declared fit"
        ),
        "instrument_parametric": (
            "the declared fit with a correct parametric outcome regression when the restriction "
            "fails, reported"
        ),
    }
)
CELLS.update(
    {
        ("instrument_slow_outcome", "n16000"): (
            f"{_LDB}, n = 16,000: the outcome GLM plus the constructed logit error n^(-1/4) Z and "
            "the treatment mechanism on the declared subset",
            "the 99% interval of the standardized bias must lie wholly beyond the margin",
        ),
        **{
            ("instrument_slow_outcome_ladder", f"n{n}"): (
                f"{_LDB}, n = {n:,}: the outcome GLM plus the constructed logit error n^(-1/4) Z "
                "and the treatment mechanism on the declared subset",
                _DIAGNOSTIC_REQUIRED,
            )
            for n in (1000, 4000)
        },
        ("instrument_slow_outcome_rate", "bias_slope"): (
            f"{_LDB}: the slope of the log absolute bias on log n over n = 1,000, 4,000 and "
            "16,000 for the slow-outcome fit",
            _DIAGNOSTIC_REQUIRED,
        ),
        **{
            ("instrument_reference", f"n{n}"): (
                f"{_LDB}, n = {n:,}: the same slow outcome regression with the treatment "
                "mechanism on (W1, W2, Z), without the declaration, on the slow-outcome cell's "
                "draws",
                _DIAGNOSTIC_REQUIRED,
            )
            for n in (1000, 4000, 16000)
        },
        ("instrument_parametric", "n2000"): (
            f"{_LDB}, n = 2,000: the correct outcome GLM and the treatment mechanism on the "
            "declared subset",
            _DIAGNOSTIC_REQUIRED,
        ),
    }
)


#: ``option-outcome-by-arm`` (X76 part (b)): point TMLE with one outcome regression per arm.  The
#: laws, settings and cells are those of ``tests/studies/_option_by_arm_law.py`` and its
#: properties module.
_BY_ARM_SLUG = "option-outcome-by-arm"
_BY_ARM_LAWS = {
    "in_sample_binary": "law LB (binary outcome), in sample",
    "in_sample_continuous": "law LB-c (normal outcome), in sample",
    "stacked_binary": "law LB (binary outcome), stacked over five folds",
    "stacked_bounded": "law LB-b (Beta outcome in (0, 1)), stacked over five folds",
}
STUDY_SCENARIOS[(_BY_ARM_SLUG, "LB")] = (
    "two standard-normal covariates, a binary outcome whose regression differs by arm (law LB); "
    "one main-terms logistic GLM per arm and a logistic treatment GLM, in sample, n = 2,000"
)
STUDY_ARMS.update(
    {
        (_BY_ARM_SLUG, label): (
            f"{words}, the ATE, n = 2,000: one main-terms regression per arm, each correct"
        )
        for label, words in _BY_ARM_LAWS.items()
    }
)
PROPERTIES["pooled_outcome"] = (
    "the same fit with one pooled main-terms outcome regression on (A, W), reported beside the "
    "per-arm fit"
)
CELLS.update(
    {
        ("pooled_outcome", label): (
            f"{words}, the ATE, n = 2,000: one pooled main-terms regression on (A, W1, W2), "
            "which misses the arm-by-covariate interaction, beside the correct treatment GLM, "
            "on the calibration cell's draws",
            _DIAGNOSTIC_REQUIRED,
        )
        for label, words in _BY_ARM_LAWS.items()
    }
)


#: ``known-score-att`` (X35): point TMLE with conditional_form="known_score" on a declared
#: treatment mechanism.  The laws, settings and cells are those of
#: ``tests/studies/known_score_att_law.py`` and its properties module.
_KS_SLUG = "known-score-att"
_KS_LAW_S = (
    "law S (W1 uniform on (-sqrt 3, sqrt 3), W2 binary, g0 = expit(-0.3 + W1 + 0.5 W2), effect "
    "1 + 1.5 W1, uniform unit-variance noise), n = 2,000"
)
STUDY_SCENARIOS[(_KS_SLUG, "S")] = (
    f"{_KS_LAW_S}: the declared mechanism, least squares on (1, A, W1, W2, A W1) (correct), "
    "in sample; the known-score ATT and ATC"
)
STUDY_ARMS.update(
    {
        (_KS_SLUG, "att_known_score_in_sample"): f"{_KS_LAW_S}, the known-score ATT, in sample",
        (_KS_SLUG, "atc_known_score_in_sample"): f"{_KS_LAW_S}, the known-score ATC, in sample",
        (_KS_SLUG, "att_known_score_stacked"): (
            f"{_KS_LAW_S}, the known-score ATT, stacked over five folds with q_bounds (-8, 8)"
        ),
        (_KS_SLUG, "atc_known_score_stacked"): (
            f"{_KS_LAW_S}, the known-score ATC, stacked over five folds with q_bounds (-8, 8)"
        ),
        (_KS_SLUG, "att_arm_mean_in_sample"): (
            f"{_KS_LAW_S}, the arm-mean ATT on the same draws, in sample"
        ),
        (_KS_SLUG, "atc_arm_mean_in_sample"): (
            f"{_KS_LAW_S}, the arm-mean ATC on the same draws, in sample"
        ),
        (_KS_SLUG, "att"): f"{_KS_LAW_S}, the ATT",
        (_KS_SLUG, "atc"): f"{_KS_LAW_S}, the ATC",
        (_KS_SLUG, "att_zero_gain"): "law S with a constant effect (law S0), n = 2,000, the ATT",
        (_KS_SLUG, "atc_zero_gain"): "law S with a constant effect (law S0), n = 2,000, the ATC",
        (_KS_SLUG, "s_att"): f"{_KS_LAW_S}, the known-score ATT",
        (_KS_SLUG, "s_atc"): f"{_KS_LAW_S}, the known-score ATC",
        (_KS_SLUG, "b2_att"): "two-arm law B, n = 2,000, the known-score ATT",
        (_KS_SLUG, "b2_atc"): "two-arm law B, n = 2,000, the known-score ATC",
        (_KS_SLUG, "b3_att_1"): "three-arm law B, n = 2,000, the known-score ATT of arm 1",
        (_KS_SLUG, "b3_att_2"): "three-arm law B, n = 2,000, the known-score ATT of arm 2",
        (_KS_SLUG, "b3_atc_1"): "three-arm law B, n = 2,000, the known-score ATC of arm 1",
        (_KS_SLUG, "b3_atc_2"): "three-arm law B, n = 2,000, the known-score ATC of arm 2",
    }
)
PROPERTIES["efficiency_gain"] = (
    "with the mechanism declared, the known-score ATT and ATC vary less than the arm-mean "
    "forms fitted on the same draws, and do not when the effect is constant"
)
PROPERTIES["known_score_accuracy"] = (
    "the known-score ATT and ATC are accurate and their intervals cover with a wrong outcome "
    "regression, and a wrong declared mechanism is detected"
)
_KS_GAIN_RULE = "the 99% paired-bootstrap upper bound of SD(known score) / SD(arm mean)"
STUDY_ARM_CELLS.update(
    {
        **{
            (_KS_SLUG, "efficiency_gain", label, "known_score"): (
                "the known-score fit, paired with the arm-mean fit of the same draws",
                f"{_KS_GAIN_RULE} lies below 0.98",
            )
            for label in ("att", "atc")
        },
        **{
            (_KS_SLUG, "efficiency_gain", label, "known_score"): (
                "the known-score fit where the gain is zero, paired with the arm-mean fit",
                f"{_KS_GAIN_RULE} reaches 0.98",
            )
            for label in ("att_zero_gain", "atc_zero_gain")
        },
        **{
            (_KS_SLUG, "efficiency_gain", label, "arm_mean"): (
                "the arm-mean fit (conditional_form='arm_mean') on the same draws",
                _DIAGNOSTIC_REQUIRED,
            )
            for label in ("att", "atc", "att_zero_gain", "atc_zero_gain")
        },
        **{
            (_KS_SLUG, "known_score_accuracy", label, "q_wrong"): (
                "the declared mechanism with a wrong outcome regression",
                "bias inside the margin, coverage clears the floor, SE ratio inside the sanity band",
            )
            for label in (
                "s_att",
                "s_atc",
                "b2_att",
                "b2_atc",
                "b3_att_1",
                "b3_att_2",
                "b3_atc_1",
                "b3_atc_2",
            )
        },
        (_KS_SLUG, "known_score_accuracy", "s_att", "declared_constant"): (
            "the constant 0.49 declared as the mechanism, correct outcome regression",
            "bias interval lies outside the margin",
        ),
    }
)


#: ``option-ratio-trim`` (X76 part (e)): ``LTMLE`` and ``SDR`` with ``ratio_trim=``.  The law and
#: settings are those of ``tests/studies/_option_trim_law.py`` and its properties module.
_TRIM_SLUG = "option-ratio-trim"
_TRIM_LAW = (
    "law LE (W uniform, two binary treatment nodes with weak support for always-treat at small "
    "W, censoring at both nodes), the mean under always, n = 2,000"
)
STUDY_SCENARIOS[(_TRIM_SLUG, "LE")] = (
    f"{_TRIM_LAW}: in-sample LTMLE with ratio_trim=0.95, linear outcome regressions and "
    "logistic mechanisms; the point estimate only"
)
_TRIM_ESTIMATORS = {"ltmle": "LTMLE", "sdr": "SDR"}
PROPERTIES.update(
    {
        "trim_point": (
            "the trimmed point estimate stays unbiased when every outcome regression is correct"
        ),
        "trim_necessity": (
            "the trim removes double robustness on the trimmed share: with a wrong outcome "
            "regression the trimmed fit is biased where the untrimmed fit is not"
        ),
        "trim_reported": (
            "the fits trimmed at 0.99, the untrimmed fits and the trimmed share, reported"
        ),
    }
)
CELLS.update(
    {
        **{
            ("trim_point", f"{est}_{fold}"): (
                f"{_TRIM_LAW}: {name} with ratio_trim=0.95, linear outcome regressions (correct "
                f"on this law), {words}",
                "bias interval inside the equivalence margin",
            )
            for est, name in _TRIM_ESTIMATORS.items()
            for fold, words in (("in_sample", "in sample"), ("stacked", "five-fold cross-fitted"))
        },
        **{
            ("trim_necessity", f"{est}_trimmed"): (
                f"{_TRIM_LAW}: {name} with ratio_trim=0.95 and an outcome regression that ignores "
                "W, in sample",
                "the 99% interval of the standardized bias must lie wholly beyond the margin",
            )
            for est, name in _TRIM_ESTIMATORS.items()
        },
        **{
            ("trim_necessity", f"{est}_untrimmed"): (
                f"{_TRIM_LAW}: {name} untrimmed with the same outcome regression that ignores W, "
                "in sample",
                "bias interval inside the equivalence margin",
            )
            for est, name in _TRIM_ESTIMATORS.items()
        },
        **{
            ("trim_reported", f"{est}_{q}_{label}"): (
                f"{_TRIM_LAW}: {name} {trim}, {regression}, in sample",
                _DIAGNOSTIC_REQUIRED,
            )
            for est, name in _TRIM_ESTIMATORS.items()
            for q, regression in (
                ("right", "linear outcome regressions"),
                ("wrong", "an outcome regression that ignores W"),
            )
            for label, trim in (("trim99", "with ratio_trim=0.99"), ("untrimmed", "untrimmed"))
            if (q, label) != ("wrong", "untrimmed")
        },
        ("trim_reported", "trimmed_share"): (
            f"{_TRIM_LAW}: the share of per-node ratios the 0.95 trim caps in the in-sample LTMLE "
            "fit, read against its population value",
            _DIAGNOSTIC_REQUIRED,
        ),
    }
)


#: ``option-ratio-trim-hazard`` (X80): the hazard ``LTMLE`` with ``ratio_trim=``, registered
#: (support rows ``G65``).  The law and settings are those of
#: ``tests/studies/_option_trim_hazard_law.py``, and the cells those of ``tests.studies.canonical_option_ratio_trim_hazard``, which this module
#: cannot import.
_TRIM_HAZARD_SLUG = "option-ratio-trim-hazard"
_TRIM_HAZARD_LAW = (
    "law LH (W uniform, one binary treatment with weak support for always-treat at small W, "
    "censoring and one cause at three nodes), the risk at node 3, n = 2,000"
)
STUDY_SCENARIOS[(_TRIM_HAZARD_SLUG, "LH")] = (
    f"{_TRIM_HAZARD_LAW}: the per-horizon hazard LTMLE in sample with ratio_trim=0.95, the "
    "correct node-wise logistic hazards and logistic mechanisms, always-treat; the point "
    "estimate only"
)
_TRIM_HAZARD_ALGORITHMS = {"iterative": "per-horizon", "one_step": "one-step"}
_TRIM_HAZARD_FOLDS = {"in_sample": "in sample", "stacked": "five-fold cross-fitted"}
_TRIM_HAZARD_REGIMENS = {
    "always": "always-treat",
    "policy": "the known policy (treat with probability 0.7)",
    "never": "never-treat",
}
_TRIM_HAZARD_FITS = {
    ("right", "trim95"): "ratio_trim=0.95 and the correct node-wise logistic hazards",
    ("wrong", "trim95"): "ratio_trim=0.95 and hazards that ignore W",
    ("wrong", "untrimmed"): "no trim and hazards that ignore W",
    ("right", "trim99"): "ratio_trim=0.99 and the correct node-wise logistic hazards",
    ("wrong", "trim99"): "ratio_trim=0.99 and hazards that ignore W",
    ("right", "untrimmed"): "no trim and the correct node-wise logistic hazards",
}
_TRIM_HAZARD_REPORTED = {
    ("right", "trim95"): ("never",),
    ("wrong", "trim95"): ("policy", "never"),
    ("wrong", "untrimmed"): ("never",),
    ("right", "trim99"): tuple(_TRIM_HAZARD_REGIMENS),
    ("wrong", "trim99"): tuple(_TRIM_HAZARD_REGIMENS),
    ("right", "untrimmed"): tuple(_TRIM_HAZARD_REGIMENS),
}


def _trim_hazard_fit(algorithm: str, fold: str, hazard: str, trim: str) -> str:
    return (
        f"{_TRIM_HAZARD_LAW}: the {_TRIM_HAZARD_ALGORITHMS[algorithm]} hazard LTMLE "
        f"{_TRIM_HAZARD_FOLDS[fold]} with {_TRIM_HAZARD_FITS[(hazard, trim)]}"
    )


PROPERTIES.update(
    {
        "hazard_trim_point": (
            "the trimmed hazard point estimate stays unbiased when every hazard model is correct"
        ),
        "hazard_trim_necessity": (
            "the trim removes double robustness on the trimmed share: with hazards that ignore W "
            "the trimmed fit is biased where the untrimmed fit is not"
        ),
        "hazard_trim_reported": (
            "never-treat, the policy's W-blind trimmed fits, the fits trimmed at 0.99, the "
            "untrimmed fits and the trimmed share at node 1, the only node the trim binds on "
            "law LH, reported"
        ),
    }
)
CELLS.update(
    {
        **{
            ("hazard_trim_point", f"{algorithm}_{fold}_{regimen}"): (
                f"{_trim_hazard_fit(algorithm, fold, 'right', 'trim95')}, "
                f"{_TRIM_HAZARD_REGIMENS[regimen]}",
                "bias interval inside the equivalence margin",
            )
            for algorithm in _TRIM_HAZARD_ALGORITHMS
            for fold in _TRIM_HAZARD_FOLDS
            for regimen in ("always", "policy")
        },
        **{
            ("hazard_trim_necessity", f"{algorithm}_{fold}_always_trimmed"): (
                f"{_trim_hazard_fit(algorithm, fold, 'wrong', 'trim95')}, always-treat",
                "the 99% interval of the standardized bias must lie wholly beyond the margin, "
                "and its interval about the exact limit wholly inside it",
            )
            for algorithm in _TRIM_HAZARD_ALGORITHMS
            for fold in _TRIM_HAZARD_FOLDS
        },
        **{
            ("hazard_trim_necessity", f"{algorithm}_in_sample_{regimen}_untrimmed"): (
                f"{_trim_hazard_fit(algorithm, 'in_sample', 'wrong', 'untrimmed')}, "
                f"{_TRIM_HAZARD_REGIMENS[regimen]}",
                "bias interval inside the equivalence margin",
            )
            for algorithm in _TRIM_HAZARD_ALGORITHMS
            for regimen in ("always", "policy")
        },
        **{
            ("hazard_trim_reported", f"{algorithm}_{fold}_{hazard}_{trim}_{regimen}"): (
                f"{_trim_hazard_fit(algorithm, fold, hazard, trim)}, "
                f"{_TRIM_HAZARD_REGIMENS[regimen]}, read against its exact-law limit",
                _DIAGNOSTIC_REQUIRED,
            )
            for algorithm in _TRIM_HAZARD_ALGORITHMS
            for (hazard, trim), regimens in _TRIM_HAZARD_REPORTED.items()
            for fold in (_TRIM_HAZARD_FOLDS if trim == "trim95" else ("in_sample",))
            for regimen in regimens
        },
        **{
            ("hazard_trim_reported", f"share_iterative_{fold}_right_{trim}_{regimen}_node1"): (
                f"{_TRIM_HAZARD_LAW}: the share of {_TRIM_HAZARD_REGIMENS[regimen]}'s positive "
                f"node-1 factors that {quantile} caps in the per-horizon fit "
                f"{_TRIM_HAZARD_FOLDS[fold]}, read against its population value",
                _DIAGNOSTIC_REQUIRED,
            )
            for fold, trim, quantile in (
                ("in_sample", "trim95", "ratio_trim=0.95"),
                ("stacked", "trim95", "ratio_trim=0.95"),
                ("in_sample", "trim99", "ratio_trim=0.99"),
            )
            for regimen in _TRIM_HAZARD_REGIMENS
        },
    }
)


#: ``option-markov-order`` (X76 part (f)): ``LTMLE`` on ``LongitudinalData.with_markov_order(k)``.
#: The laws, settings and cells are those of ``tests/studies/_option_markov_law.py`` and its
#: properties module.
_MARKOV_SLUG = "option-markov-order"
_LF1 = (
    "law LF1 (four binary treatment nodes with censoring; treatment reads L_{t-1}, the outcome "
    "reads L_3, so order 1 is the smallest correct window)"
)
_LF2 = (
    "law LF2 (four binary treatment nodes with censoring; treatment reads only A_{t-1}, the "
    "outcome reads L_3)"
)
STUDY_SCENARIOS[(_MARKOV_SLUG, "LF1")] = (
    f"{_LF1}; in-sample LTMLE on the order-1 window with linear outcome regressions and "
    "logistic mechanisms, n = 2,000"
)
STUDY_ESTIMANDS.update(
    {
        (_MARKOV_SLUG, "ey_regimen[always]"): "mean outcome under treatment at all four nodes",
        (_MARKOV_SLUG, "ey_regimen[never]"): "mean outcome under treatment at none of the nodes",
        (_MARKOV_SLUG, "ate_regimen[always vs never]"): (
            "difference in mean outcome between treatment at all four nodes and at none"
        ),
    }
)
STUDY_ARMS.update(
    {
        (_MARKOV_SLUG, "order1_ey"): f"{_LF1}, the mean under always, order 1, n = 2,000",
        (_MARKOV_SLUG, "order1_ate"): f"{_LF1}, always against never, order 1, n = 2,000",
        (_MARKOV_SLUG, "order2_ate"): f"{_LF1}, always against never, order 2, n = 2,000",
    }
)
STUDY_ARM_CELLS.update(
    {
        (_MARKOV_SLUG, "interval_calibration", label, "correctly_specified"): (
            "every outcome regression and mechanism reads the window and is correctly "
            "specified on it",
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        for label in ("order1_ey", "order1_ate", "order2_ate")
    }
)
PROPERTIES.update(
    {
        "order_necessity": (
            "a window too short for both the outcome regression and the mechanisms leaves a bias"
        ),
        "order_double_robustness": (
            "a window too short for the outcome regression alone is rescued by correct "
            "mechanisms, and not by mechanisms that read no history"
        ),
        "markov_reported": "the full-history fit and the order-0 fits, reported",
    }
)
CELLS.update(
    {
        ("order_necessity", "ate"): (
            f"{_LF1}, always against never, n = 2,000: order 0, which drops L_{{t-1}} from the "
            "treatment mechanism and L_3 from the outcome window",
            "the 99% interval of the standardized bias must lie wholly beyond the margin",
        ),
        ("order_double_robustness", "ey_never"): (
            f"{_LF2}, the mean under never, n = 2,000: order 0, the outcome window wrong and "
            "every mechanism correct",
            "bias interval inside the equivalence margin",
        ),
        ("order_double_robustness", "ey_never_blind_mechanisms"): (
            f"{_LF2}, the mean under never, n = 2,000: order 0 with intercept-only treatment and "
            "censoring mechanisms, so no fit removes the outcome error",
            "the 99% interval of the standardized bias must lie wholly beyond the margin",
        ),
        ("markov_reported", "full_history_ey"): (
            f"{_LF1}, the mean under always, n = 2,000: the full-history fit on the calibration "
            "draws",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("markov_reported", "full_history_ate"): (
            f"{_LF1}, always against never, n = 2,000: the full-history fit on the calibration "
            "draws",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("markov_reported", "order0_ey"): (
            f"{_LF1}, the mean under always, n = 2,000: the order-0 fit of the necessity cell",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("markov_reported", "lf2_order0_ey"): (
            f"{_LF2}, the mean under always, n = 2,000: the order-0 fit with correct mechanisms",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("markov_reported", "lf2_order0_ate"): (
            f"{_LF2}, always against never, n = 2,000: the order-0 fit with correct mechanisms",
            _DIAGNOSTIC_REQUIRED,
        ),
    }
)


#: The stopping-rule studies (X76 part (a)): ``option-stopping-point`` and
#: ``option-stopping-ltmle``.  The laws, fits and cells are those of
#: ``tests/studies/_option_stopping_laws.py`` and the two properties modules.
_STOP_POINT = "option-stopping-point"
_STOP_LTMLE = "option-stopping-ltmle"
_RULE_WORDS = {"sv": "stopping='scaled_var'", "ss": "stopping='sample_size'"}
_WALK_WORDS = {"newton": "the Newton walk", "one_step": "the one-step walk"}
_STOP_LAWS = {
    (_STOP_POINT, "binary"): (
        "the canonical-tmle binary law, logistic outcome and treatment GLMs, in sample, "
        "n = 2,000, the ATE"
    ),
    (_STOP_POINT, "continuous"): (
        "the canonical-tmle continuous law, a linear outcome and a logistic treatment GLM, in "
        "sample, n = 2,000, the ATE"
    ),
    (_STOP_LTMLE, "l3"): (
        "law L3 (the canonical-ltmle censored two-node law with its learners), always against "
        "never, n = 2,000"
    ),
    (_STOP_LTMLE, "l4"): (
        "law L4 (the point-survival-curve five-visit survival law, one-step hazard walk, with "
        "its learners), the risk difference at visit 5, n = 2,000"
    ),
}
STUDY_SCENARIOS.update(
    {
        (_STOP_POINT, "binary"): (
            f"{_STOP_LAWS[_STOP_POINT, 'binary']} and the mean under treatment; "
            "stopping='scaled_var' on the one-step walk, the widened interval"
        ),
        (_STOP_POINT, "continuous"): (
            f"{_STOP_LAWS[_STOP_POINT, 'continuous']} and the mean under treatment; "
            "stopping='scaled_var' on the one-step walk, the widened interval"
        ),
        (_STOP_LTMLE, "L3"): (
            f"{_STOP_LAWS[_STOP_LTMLE, 'l3']}; the per-node Newton walk under "
            "stopping='scaled_var', the widened interval"
        ),
        (_STOP_LTMLE, "L4"): (
            f"{_STOP_LAWS[_STOP_LTMLE, 'l4']} and the arm-1 risk; stopping='scaled_var', the "
            "widened interval"
        ),
    }
)


def _stop_fits() -> dict[tuple[str, str], str]:
    fits: dict[tuple[str, str], str] = {}
    for (slug, law), words in _STOP_LAWS.items():
        walks = (
            ("newton", "one_step")
            if slug == _STOP_POINT
            else (("newton",) if law == "l3" else ("one_step",))
        )
        for rule in ("sv", "ss"):
            for walk in walks:
                fits[slug, f"{law}_{rule}_{walk}"] = (
                    f"{words}: {_RULE_WORDS[rule]} on {_WALK_WORDS[walk]}"
                )
        walk = "one_step" if law == "l4" else "newton"
        fits[slug, f"{law}_rel_{walk}"] = f"{words}: stopping='relative' on {_WALK_WORDS[walk]}"
    return fits


_STOP_FITS = _stop_fits()
_LN = (
    "law LN (the outcome regression omits the confounding term V, so the initial score has a "
    "fixed sign), the mean under treatment, n = 2,000"
)
_L4_MC = "law L4 with intercept-only hazard learners and correct mechanisms, n = 2,000"
_STOP_EXTRA = {
    (_STOP_POINT, "binary_ss_newton_step_bound"): (
        f"{_STOP_LAWS[_STOP_POINT, 'binary']}: stopping='sample_size' on the Newton walk with "
        "step_bound=0.05, the tmle3 pairing"
    ),
    (_STOP_POINT, "ln_ey1"): f"{_LN}: one-step stopping='scaled_var', every threshold times 8",
    (_STOP_POINT, "ln_ey1_k1"): f"{_LN}: one-step stopping='scaled_var' at the declared thresholds",
    (_STOP_POINT, "ln_ey1_rel"): f"{_LN}: one-step stopping='relative'",
    **{
        (_STOP_POINT, f"l2_{rule}_one_step_{target}"): (
            f"law L2 (Y = 4 W1 + 0.5 W2 + 0.1 A + noise, correct linear and logistic GLMs), "
            f"{'the ATE' if target == 'ate' else 'the mean under treatment'}, n = 2,000: "
            f"{_RULE_WORDS[rule]} on the one-step walk"
        )
        for rule in ("sv", "ss")
        for target in ("ate", "ey1")
    },
    (_STOP_LTMLE, "l4_mc_risk"): (
        f"{_L4_MC}, the arm-1 risk at visit 5: stopping='scaled_var', every threshold times 8"
    ),
    (_STOP_LTMLE, "l4_mc_k1_risk"): (
        f"{_L4_MC}, the arm-1 risk at visit 5: stopping='scaled_var' at the declared thresholds"
    ),
    (_STOP_LTMLE, "l4_mc_contrast"): (
        f"{_L4_MC}, the risk difference at visit 5: stopping='scaled_var', every threshold times 8"
    ),
    **{
        (_STOP_LTMLE, f"l4_{rule}_one_step_risk"): (
            f"law L4, the arm-1 risk at visit 5, n = 2,000: {_RULE_WORDS[rule]} on the one-step "
            "hazard walk"
        )
        for rule in ("sv", "ss")
    },
}
STUDY_ARMS.update(_STOP_FITS)
STUDY_ARMS.update(_STOP_EXTRA)
PROPERTIES.update(
    {
        "residual_witness": (
            "the rule leaves a score residual: the share of draws whose residual reaches 0.01 "
            "standard errors"
        ),
        "residual_necessity": (
            "where the rule leaves a large residual, the plain interval under-covers and the "
            "widened interval covers"
        ),
        "plain_interval": (
            "the plain Wald interval of each calibration fit, without the residual, reported"
        ),
        "relative_reference": "the fit under stopping='relative' on the same draws, reported",
        "necessity_reference": (
            "the necessity law's fits at the declared thresholds, under the relative rule or on "
            "another estimand, reported"
        ),
        "contrast_residual": (
            "the plain and widened intervals of a one-step fit whose residual is not negligible, "
            "reported"
        ),
        "step_bound": "a rule fit with a step bound, which the support key keeps experimental, reported",
    }
)
_WIDENED_REQUIRED = "SE ratio and coverage intervals both inside their calibration bands"
STUDY_ARM_CELLS.update(
    {
        **{
            (slug, "interval_calibration", arm, "widened"): (
                "the interval adds the remaining score to its half-width",
                _WIDENED_REQUIRED,
            )
            for (slug, arm) in _STOP_FITS
            if "_rel_" not in arm
        },
        **{
            (slug, "residual_witness", arm, "witness"): (
                "the share of draws whose absolute residual is at least 0.01 standard errors",
                (
                    "the lower limit of the share's exact 99% interval at least 0.5"
                    if arm in {"binary_sv_one_step", "continuous_sv_one_step", "l4_sv_one_step"}
                    else _DIAGNOSTIC_REQUIRED
                ),
            )
            for (slug, arm) in _STOP_FITS
            if "_rel_" not in arm
        },
        **{
            (slug, "plain_interval", arm, "plain"): (
                "the plain Wald interval of the same fits, without the residual",
                _DIAGNOSTIC_REQUIRED,
            )
            for (slug, arm) in _STOP_FITS
            if "_rel_" not in arm
        },
        **{
            (slug, "relative_reference", arm, "widened"): (
                "the default rule, whose residual is below tol",
                _DIAGNOSTIC_REQUIRED,
            )
            for (slug, arm) in _STOP_FITS
            if "_rel_" in arm
        },
        (_STOP_POINT, "step_bound", "binary_ss_newton_step_bound", "widened"): (
            "the widened interval",
            _DIAGNOSTIC_REQUIRED,
        ),
        (_STOP_POINT, "residual_necessity", "ln_ey1", "plain"): (
            "the plain interval, without the residual",
            "the upper limit of the coverage's exact 99% interval below 0.92",
        ),
        (_STOP_POINT, "residual_necessity", "ln_ey1", "widened"): (
            "the widened interval of the same fits",
            "the lower limit of the coverage's exact 99% interval at least 0.90",
        ),
        (_STOP_LTMLE, "residual_necessity", "l4_mc_risk", "plain"): (
            "the plain interval, without the residual",
            "the upper limit of the coverage's exact 99% interval below 0.92",
        ),
        (_STOP_LTMLE, "residual_necessity", "l4_mc_risk", "widened"): (
            "the widened interval of the same fits",
            "the lower limit of the coverage's exact 99% interval at least 0.90",
        ),
        **{
            (_STOP_POINT, "necessity_reference", arm, kind): (
                f"the {kind} interval",
                _DIAGNOSTIC_REQUIRED,
            )
            for arm, kinds in (("ln_ey1_k1", ("plain", "widened")), ("ln_ey1_rel", ("widened",)))
            for kind in kinds
        },
        **{
            (_STOP_LTMLE, "necessity_reference", arm, kind): (
                f"the {kind} interval",
                _DIAGNOSTIC_REQUIRED,
            )
            for arm in ("l4_mc_contrast", "l4_mc_k1_risk")
            for kind in ("plain", "widened")
        },
        **{
            (_STOP_POINT, "contrast_residual", f"l2_{rule}_one_step_{target}", kind): (
                f"the {kind} interval",
                _DIAGNOSTIC_REQUIRED,
            )
            for rule in ("sv", "ss")
            for target in ("ate", "ey1")
            for kind in ("plain", "widened")
        },
        **{
            (_STOP_LTMLE, "reported_calibration", f"l4_{rule}_one_step_risk", "widened"): (
                "the widened interval",
                _DIAGNOSTIC_REQUIRED,
            )
            for rule in ("sv", "ss")
        },
    }
)


#: ``option-patience`` (X76 part (c)): ``CTMLE(patience=p)``.  The laws, fits and cells are
#: those of ``tests/studies/_option_patience_laws.py`` and its properties module.
_PATIENCE_SLUG = "option-patience"
_LC1 = "law LC1 (the canonical-ctmle-selector binary law, three covariates), the ATE, n = 2,000"
_LC2 = {
    "lc2_lasso": "law LC2 (the canonical-ctmle-sequences lasso law), the ATE, n = 2,000",
    "lc2_learners": "law LC2 (the canonical-ctmle-sequences learners law), the ATE, n = 2,000",
}
_LC3 = (
    "law LC3 (confounder W1 omitted by the outcome regression, three instruments), the ATE, "
    "n = 2,000"
)
_PATIENCE_STRATEGY = {
    "greedy": "the greedy path",
    "ordered": "the ordered path",
    "discrete": "the discrete path",
    "lasso": "the lasso path",
    "learners": "the learners path",
}
_PATIENCE_LAW = {"lc1": _LC1, "lc3": _LC3, **_LC2}


def _patience_fit(name: str) -> str:
    """The words for one declared fit, ``<stream>_<strategy>_<patience|whole>`` or LC2's."""
    stream, _, kind = name.rpartition("_")
    if stream in _LC2:
        law, strategy = _LC2[stream], stream.removeprefix("lc2_")
    else:
        prefix, _, strategy = stream.partition("_")
        law = _PATIENCE_LAW[prefix]
    patience = {"lc1": 1}.get(stream.partition("_")[0], 2)
    setting = f"with patience={patience}" if kind == "patience" else "scoring the whole path"
    return f"{law}: {_PATIENCE_STRATEGY[strategy]} {setting}, in sample"


def _patience_stream(cell: str) -> tuple[str, str]:
    """The law words and strategy of a stop or displacement cell, ``<stream>_<strategy>``."""
    if cell in _LC2:
        return _LC2[cell], cell.removeprefix("lc2_")
    prefix, _, strategy = cell.partition("_")
    return _PATIENCE_LAW[prefix], strategy


STUDY_SCENARIOS[(_PATIENCE_SLUG, "lc1")] = (
    f"{_LC1}: the greedy path with patience=1, in sample; the point estimate only"
)
_PAIRED_REQUIRED = (
    "the 99% interval of the mean paired difference inside 0.25 SD of the whole-path estimates"
)
_SHARE_REQUIRED = "the lower limit of the share's exact 99% interval at least 0.3"
PROPERTIES.update(
    {
        "patience_bias": (
            "the greedy path with patience stays unbiased where the counter stops it early"
        ),
        "patience_witness": "the counter stops the greedy path before its end",
        "ordered_late_confounder": (
            "a pre-ordered path with patience can stop before the confounder the outcome "
            "regression omits, and stays biased"
        ),
        "late_confounder_stop": (
            "the ordered fits with patience leave out the confounder the outcome regression omits"
        ),
        "ordered_whole_path": "the whole ordered path on the same draws keeps the confounder",
        "greedy_late_confounder": (
            "on the late-confounder law the greedy path with patience returns the whole path's "
            "estimate"
        ),
        "reported_estimate": "every other declared fit's point estimate, reported",
        "reported_stop": "the share of draws on which the counter stops each path early, reported",
        "reported_displacement": (
            "the fit with patience minus its whole path on the same draw, reported"
        ),
    }
)
CELLS.update(
    {
        ("patience_bias", "lc1_greedy"): (
            _patience_fit("lc1_greedy_patience"),
            "bias interval inside the equivalence margin",
        ),
        ("patience_witness", "lc1_greedy"): (
            f"{_patience_fit('lc1_greedy_patience')}: the share of draws the counter stopped "
            "before the path's end",
            _SHARE_REQUIRED,
        ),
        ("ordered_late_confounder", "lc3_ordered"): (
            f"{_patience_fit('lc3_ordered_patience')}, the instruments ordered first",
            "the 99% interval of the standardized bias must lie wholly beyond the margin",
        ),
        ("late_confounder_stop", "lc3_ordered"): (
            f"{_patience_fit('lc3_ordered_patience')}, the instruments ordered first: the share "
            "of draws whose selected treatment model leaves out W1",
            _SHARE_REQUIRED,
        ),
        ("ordered_whole_path", "lc3_ordered"): (
            f"{_patience_fit('lc3_ordered_whole')}, on the draws of the ordered fit with patience",
            "bias interval inside the equivalence margin",
        ),
        ("greedy_late_confounder", "lc3_greedy"): (
            f"{_LC3}: the greedy path with patience=2 minus the greedy whole path on the same draw",
            _PAIRED_REQUIRED,
        ),
        **{
            ("reported_estimate", name): (_patience_fit(name), _DIAGNOSTIC_REQUIRED)
            for name in (
                "lc1_discrete_patience",
                "lc1_discrete_whole",
                "lc1_greedy_whole",
                "lc1_ordered_patience",
                "lc1_ordered_whole",
                "lc2_lasso_patience",
                "lc2_lasso_whole",
                "lc2_learners_patience",
                "lc2_learners_whole",
                "lc3_greedy_patience",
                "lc3_greedy_whole",
            )
        },
        **{
            ("reported_stop", cell): (
                f"{_patience_stream(cell)[0]}: {_PATIENCE_STRATEGY[_patience_stream(cell)[1]]} "
                "with patience, the share of draws the counter stopped before the path's end",
                _DIAGNOSTIC_REQUIRED,
            )
            for cell in ("lc1_discrete", "lc1_ordered", "lc2_lasso", "lc2_learners", "lc3_greedy")
        },
        **{
            ("reported_displacement", cell): (
                f"{_patience_stream(cell)[0]}: {_PATIENCE_STRATEGY[_patience_stream(cell)[1]]} "
                "with patience minus its whole path on the same draw",
                _DIAGNOSTIC_REQUIRED,
            )
            for cell in ("lc1_discrete", "lc1_greedy", "lc1_ordered", "lc2_lasso", "lc2_learners")
        },
    }
)


#: ``isotonic-binding`` (X76 part (g)): ``LTMLE(isotonic=True)`` on law ``LG2``.  The law, fit and
#: cells are those of ``tests/studies/_isotonic_binding_law.py`` and its properties module.
_ISOTONIC_SLUG = "isotonic-binding"
_LG2 = (
    "law LG2 (two nodes, a continuous baseline covariate, a strictly increasing risk), "
    "in-sample LTMLE with isotonic=True, n = 2,000"
)
_LG2_GS2 = "law LG2 with treatment slope 2.0 (larger moves), in-sample LTMLE with isotonic=True"
_NEVER_T1 = "the risk by visit 1 under never treated"
_SHARE_FLOOR_REQUIRED = "the lower limit of the share's exact 99% interval at least {floor}"
STUDY_SCENARIOS[(_ISOTONIC_SLUG, "LG2")] = (
    f"{_LG2}; logistic outcome and mechanism learners, a linear pseudo-outcome learner"
)
STUDY_ARMS[(_ISOTONIC_SLUG, "projected_t1")] = f"{_LG2}: {_NEVER_T1}"
STUDY_ARM_CELLS[(_ISOTONIC_SLUG, "interval_calibration", "projected_t1", "correctly_specified")] = (
    "the interval centred at the projected level with the fit's unprojected SE",
    "SE ratio and coverage intervals both inside their calibration bands",
)
PROPERTIES.update(
    {
        "material_move": "the isotonic projection moves a level by at least 0.1 SE",
        "reported_levels": (
            "the unprojected and horizon-2 levels and the always regimen, reported"
        ),
        "reported_large_move": "the never horizon-1 level on the larger-move law, reported",
    }
)
CELLS.update(
    {
        ("binding_witness", "never_t1"): (
            f"{_LG2}: the share of draws on which the projection moves {_NEVER_T1} by more "
            "than 1e-6 SE",
            _SHARE_FLOOR_REQUIRED.format(floor="0.25"),
        ),
        ("material_move", "never_t1"): (
            f"{_LG2}: the share of draws on which the projection moves {_NEVER_T1} by at "
            "least 0.1 SE",
            _SHARE_FLOOR_REQUIRED.format(floor="0.10"),
        ),
        ("reported_levels", "unprojected_t1"): (
            f"{_LG2}: {_NEVER_T1}, the interval at the unprojected level on the same draws",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "projected_t2"): (
            f"{_LG2}: the risk by visit 2 under never treated, at the projected level, on the "
            "draws that report an SE",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "unprojected_t2"): (
            f"{_LG2}: the risk by visit 2 under never treated, at the unprojected level, on the "
            "draws that report an SE",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "se_present_t2"): (
            f"{_LG2}: the share of draws on which the never horizon-2 level reports an SE",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "always_projected_t1"): (
            f"{_LG2}: the risk by visit 1 under always treated, at the projected level",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "always_binding_t1"): (
            f"{_LG2}: the share of draws on which the projection moves the always horizon-1 "
            "level by more than 1e-6 SE",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "always_projected_t2"): (
            f"{_LG2}: the risk by visit 2 under always treated, at the projected level, on the "
            "draws that report an SE",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "always_se_present_t2"): (
            f"{_LG2}: the share of draws on which the always horizon-2 level reports an SE",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_levels", "stalled_fits"): (
            f"{_LG2}: the share of replications with a logistic fit stopped at max_iter",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_large_move", "projected_t1"): (
            f"{_LG2_GS2}: {_NEVER_T1}, at the projected level",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_large_move", "unprojected_t1"): (
            f"{_LG2_GS2}: {_NEVER_T1}, at the unprojected level on the same draws",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_large_move", "binding_t1"): (
            f"{_LG2_GS2}: the share of draws on which the projection moves {_NEVER_T1} by "
            "more than 1e-6 SE",
            _DIAGNOSTIC_REQUIRED,
        ),
        ("reported_large_move", "stalled_fits"): (
            f"{_LG2_GS2}: the share of replications with a logistic fit stopped at max_iter",
            _DIAGNOSTIC_REQUIRED,
        ),
    }
)


#: ``continuous-time-survival`` (X91 part G): the one-step continuous-time TMLE of Rytgaard and
#: van der Laan (2024) for the risks of two competing causes.  The scenario, estimand and cell
#: names are those of ``tests/studies/continuous_survival.py`` and its properties module.
_CONTINUOUS_SLUG = "continuous-time-survival"
IMPLEMENTATIONS["cleverly-continuous-survival-tmle"] = (
    "`cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal "
    "least favourable path of every cause hazard, both arms tilted, with the default switched "
    "standard error (Rytgaard and van der Laan 2024)"
)
STUDY_SCENARIOS[(_CONTINUOUS_SLUG, "both_cf_1k")] = (
    "a three-level factor and a normal covariate, a binary treatment, two competing causes with "
    "constant hazards and independent censoring (van Hage et al. 2025, scenario 1, with an "
    "arm-specific term); the default Cox libraries and treatment learner, ten outer folds, "
    "n = 1,000"
)
_CONTINUOUS_ARMS = {"treated": "treatment", "control": "no treatment"}
for _arm, _words in _CONTINUOUS_ARMS.items():
    for _cause in (1, 2):
        for _time in ("1.12", "2.32"):
            STUDY_ESTIMANDS[
                (_CONTINUOUS_SLUG, f"cif_regimen[{_arm}, cause{_cause} @ t={_time}]")
            ] = f"risk of cause {_cause} by t = {_time} under {_words}"
for _cause in (1, 2):
    for _time in ("1.12", "2.32"):
        STUDY_ESTIMANDS[
            (_CONTINUOUS_SLUG, f"ate_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"difference in the risk of cause {_cause} by t = {_time} between treatment and no "
            "treatment"
        )
STUDY_ARMS[(_CONTINUOUS_SLUG, "both_rd")] = (
    "the continuous-time competing-risks law, the difference in the risk of cause 1 by "
    "t = 1.12 between treatment and no treatment, ten outer folds, n = 1,000"
)
STUDY_ARM_CELLS.update(
    {
        (_CONTINUOUS_SLUG, "double_robustness", "treated_c1", "mechanism_correct"): (
            "the event hazards wrong (a Cox model on the treatment alone), with the default "
            "treatment learner and censoring library",
            "bias interval inside the equivalence margin",
        ),
        (_CONTINUOUS_SLUG, "double_robustness", "treated_c1", "outcome_correct"): (
            "the default event-hazard library, with the treatment model wrong (it omits the "
            "normal covariate) and the censoring hazard wrong (a Cox model on the treatment "
            "alone)",
            "bias interval inside the equivalence margin",
        ),
        (_CONTINUOUS_SLUG, "double_robustness", "treated_c1", "both_wrong"): (
            "the event hazards, the treatment model and the censoring hazard all wrong: no "
            "sufficient condition holds",
            "bias interval must fall entirely outside the margin",
        ),
        (_CONTINUOUS_SLUG, "interval_calibration", "both_rd", "correctly_specified"): (
            "the default libraries, each of which holds the true model, read against the exact "
            "efficient influence-curve spread",
            "SE ratio and coverage intervals both inside their calibration bands, with both "
            "efficiency-ratio intervals inside their bands",
        ),
    }
)

#: ``continuous-survival-functionals`` (X6 part (c)): the continuous-time TMLE fitted with
#: ``restricted_horizons=(2.32,)``, whose walk targets each restricted mean time lost beside the
#: risks.  The names are those of ``tests/studies/continuous_survival_functionals.py``, its law
#: module and its properties module.
_FUNCTIONALS_SLUG = "continuous-survival-functionals"
IMPLEMENTATIONS["cleverly-continuous-survival-functionals"] = (
    "`cleverly` ContinuousSurvivalTMLE with restricted_horizons=(2.32,): the one-step TMLE whose "
    "walk targets each arm's restricted mean time lost to each cause beside the risks "
    "(Rytgaard and van der Laan 2024)"
)
STUDY_SCENARIOS[(_FUNCTIONALS_SLUG, "functionals_cf_1k")] = (
    "the continuous-time competing-risks law of the continuous-time survival study; the default "
    "Cox libraries and treatment learner, ten outer folds, target times 0.46, 1.12 and 2.32 and "
    "one restricted horizon at 2.32, n = 1,000"
)
for _arm, _words in _CONTINUOUS_ARMS.items():
    for _cause in (1, 2):
        for _time in ("1.12", "2.32"):
            STUDY_ESTIMANDS[
                (_FUNCTIONALS_SLUG, f"cif_regimen[{_arm}, cause{_cause} @ t={_time}]")
            ] = f"risk of cause {_cause} by t = {_time} under {_words}, in the restricted fit"
        STUDY_ESTIMANDS[(_FUNCTIONALS_SLUG, f"rmtl_regimen[{_arm}, cause{_cause} @ t=2.32]")] = (
            f"restricted mean time lost to cause {_cause} up to 2.32 under {_words}"
        )
    STUDY_ESTIMANDS[(_FUNCTIONALS_SLUG, f"rmst_regimen[{_arm} @ t=2.32]")] = (
        f"restricted mean survival time up to 2.32 under {_words}"
    )
for _cause in (1, 2):
    for _time in ("1.12", "2.32"):
        STUDY_ESTIMANDS[
            (_FUNCTIONALS_SLUG, f"ate_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"difference in the risk of cause {_cause} by t = {_time} between treatment and no "
            "treatment, in the restricted fit"
        )
        STUDY_ESTIMANDS[
            (_FUNCTIONALS_SLUG, f"rr_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"ratio of the risks of cause {_cause} by t = {_time} under treatment and no "
            "treatment, on the log scale"
        )
    STUDY_ESTIMANDS[
        (_FUNCTIONALS_SLUG, f"rmtl_regimen[treated vs control, cause{_cause} @ t=2.32]")
    ] = (
        f"difference in the restricted mean time lost to cause {_cause} up to 2.32 between "
        "treatment and no treatment"
    )
STUDY_ESTIMANDS[(_FUNCTIONALS_SLUG, "rmst_regimen[treated vs control @ t=2.32]")] = (
    "difference in the restricted mean survival time up to 2.32 between treatment and no treatment"
)
STUDY_ARMS[(_FUNCTIONALS_SLUG, "rmst_rd")] = (
    "the continuous-time competing-risks law, the difference in the restricted mean survival "
    "time up to 2.32 between treatment and no treatment, in the restricted fit, ten outer "
    "folds, n = 1,000"
)
STUDY_ARM_CELLS[(_FUNCTIONALS_SLUG, "interval_calibration", "rmst_rd", "correctly_specified")] = (
    "the default libraries, each of which holds the true model",
    "SE ratio and coverage intervals both inside their calibration bands",
)

#: ``continuous-survival-variance`` (X6 part (a)): the continuous-time TMLE with its default
#: switched standard error, on five laws that each change one feature of the base law.  The
#: names are those of ``tests/studies/continuous_survival_variance.py`` and its law module.
_VARIANCE_SLUG = "continuous-survival-variance"
IMPLEMENTATIONS["cleverly-continuous-survival-switched"] = (
    "`cleverly` ContinuousSurvivalTMLE with variance='switched': the one-step TMLE's "
    "influence-curve standard error, raised to the predictable variation where the relative SD "
    "of the variance estimate exceeds 0.125 (Rytgaard and van der Laan 2024)"
)
_VARIANCE_FIT = "the default Cox libraries and treatment learner"
STUDY_SCENARIOS.update(
    {
        (_VARIANCE_SLUG, "v1_rare_cause2"): (
            "the base continuous-time competing-risks law with a rarer second cause (cause-2 "
            f"log-hazard intercept -2.6); {_VARIANCE_FIT}, ten outer folds, n = 1,000"
        ),
        (_VARIANCE_SLUG, "v2_heavy_weights"): (
            "reported cell, passing by declaration (three rows at t = 1.12 fall short of the "
            "primary rule): the base continuous-time competing-risks law with heavier control "
            "weights "
            f"(treatment model coefficients 2, -1, 1.5); {_VARIANCE_FIT}, ten outer folds, "
            "n = 1,000"
        ),
        (_VARIANCE_SLUG, "v3_half_n"): (
            f"the base continuous-time competing-risks law; {_VARIANCE_FIT}, ten outer folds, "
            "n = 500"
        ),
        (_VARIANCE_SLUG, "v4_in_sample"): (
            f"the base continuous-time competing-risks law; {_VARIANCE_FIT}, fitted in sample, "
            "n = 1,000"
        ),
        (_VARIANCE_SLUG, "v7_quadratic"): (
            "the base continuous-time competing-risks law with 0.3 (X3^2 - 1) added to the "
            f"cause-1 log hazard, which no default Cox model holds; {_VARIANCE_FIT}, ten outer "
            "folds, n = 1,000"
        ),
    }
)
for _time in ("1.12", "2.32", "1.29", "2.69"):
    for _arm, _words in _CONTINUOUS_ARMS.items():
        for _cause in (1, 2):
            STUDY_ESTIMANDS[(_VARIANCE_SLUG, f"cif_regimen[{_arm}, cause{_cause} @ t={_time}]")] = (
                f"risk of cause {_cause} by t = {_time} under {_words}"
            )
    for _cause in (1, 2):
        STUDY_ESTIMANDS[
            (_VARIANCE_SLUG, f"ate_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"difference in the risk of cause {_cause} by t = {_time} between treatment and no "
            "treatment"
        )

#: ``continuous-survival-early-interval`` (X6 part (a2)): the continuous-time TMLE whose risks
#: and differences read a t at the curve's df, on four fresh laws and a held-out heavy-weight one.
#: The names are those of ``tests/studies/continuous_survival_early_interval.py`` and its law
#: module.
_EARLY_SLUG = "continuous-survival-early-interval"
IMPLEMENTATIONS["cleverly-continuous-survival-curve-t"] = (
    "`cleverly` ContinuousSurvivalTMLE with the default switched standard error and the "
    "candidate Student t reference (CURVE_T_RISKS on; measured and not shipped): each risk and "
    "risk difference read from a t at max(small_sample_df, 5) of its own influence curve, on the "
    "logit scale for a risk and the identity for a difference"
)
_EARLY_FIT = "the default Cox libraries and treatment learner, ten outer folds"
STUDY_SCENARIOS.update(
    {
        (_EARLY_SLUG, "w1_rare_cause1"): (
            "the base continuous-time competing-risks law with a rarer first cause (cause-1 "
            f"log-hazard intercept 1.8 lower); {_EARLY_FIT}, n = 1,000"
        ),
        (_EARLY_SLUG, "w2_weibull_admin"): (
            "the base continuous-time competing-risks law with Weibull cause hazards of shape "
            "0.7 and uniform administrative censoring on (0.4, 2.5); "
            f"{_EARLY_FIT}, n = 1,000"
        ),
        (_EARLY_SLUG, "w3_base_4k"): (
            f"the base continuous-time competing-risks law; {_EARLY_FIT}, n = 4,000"
        ),
        (_EARLY_SLUG, "w4_rare_half_n"): (
            "the base continuous-time competing-risks law with a rarer first cause (cause-1 "
            f"log-hazard intercept 1.0 lower); {_EARLY_FIT}, n = 500"
        ),
        (_EARLY_SLUG, "w5_heavier_weights"): (
            "reported cell, passing by declaration: the base continuous-time competing-risks "
            "law with heavier weights (treatment model coefficients 2.2, -1.2, 1.75); "
            f"{_EARLY_FIT}, n = 1,000"
        ),
    }
)
for _time in ("1.77", "3.75", "0.36", "0.77", "1.57", "3.25", "1.12", "2.32"):
    for _arm, _words in _CONTINUOUS_ARMS.items():
        for _cause in (1, 2):
            STUDY_ESTIMANDS[(_EARLY_SLUG, f"cif_regimen[{_arm}, cause{_cause} @ t={_time}]")] = (
                f"risk of cause {_cause} by t = {_time} under {_words}"
            )
    for _cause in (1, 2):
        STUDY_ESTIMANDS[
            (_EARLY_SLUG, f"ate_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"difference in the risk of cause {_cause} by t = {_time} between treatment and no "
            "treatment"
        )

#: ``continuous-survival-bootstrap`` (X6 part (d)): the full-refit bootstrap of the in-sample
#: continuous-time TMLE, its percentile interval gated on the base law.  The names are those of
#: ``tests/studies/continuous_survival_bootstrap.py``.
_BOOTSTRAP_SLUG = "continuous-survival-bootstrap"
IMPLEMENTATIONS["cleverly-continuous-survival-bootstrap"] = (
    "`cleverly` ContinuousSurvivalTMLE fitted in sample with n_bootstrap=500: the percentile "
    "interval of 500 full refits on resamples of the units, every fold of a refit drawn on its "
    "resample's distinct units, with the bootstrap standard error (the SD of the refits)"
)
STUDY_SCENARIOS[(_BOOTSTRAP_SLUG, "b1_in_sample")] = (
    "the base continuous-time competing-risks law; the default Cox libraries and treatment "
    "learner, fitted in sample, n = 1,000, 500 bootstrap refits per fit"
)
for _time in ("1.12", "2.32"):
    for _arm, _words in _CONTINUOUS_ARMS.items():
        for _cause in (1, 2):
            STUDY_ESTIMANDS[
                (_BOOTSTRAP_SLUG, f"cif_regimen[{_arm}, cause{_cause} @ t={_time}]")
            ] = f"risk of cause {_cause} by t = {_time} under {_words}"
    for _cause in (1, 2):
        STUDY_ESTIMANDS[
            (_BOOTSTRAP_SLUG, f"ate_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"difference in the risk of cause {_cause} by t = {_time} between treatment and no "
            "treatment"
        )

#: ``continuous-survival-bootstrap-cross-fitted`` (X6 part (d)): the same bootstrap of the default,
#: cross-fitted fit, reported with no verdict.  The names are those of
#: ``tests/studies/continuous_survival_bootstrap_cross_fitted.py``.
_BOOTSTRAP_CF_SLUG = "continuous-survival-bootstrap-cross-fitted"
IMPLEMENTATIONS["cleverly-continuous-survival-bootstrap-cross-fitted"] = (
    "`cleverly` ContinuousSurvivalTMLE in its default, cross-fitted, with n_bootstrap=500: the "
    "percentile interval of 500 full refits on resamples of the units, every fold of a refit "
    "drawn on its resample's distinct units, with the bootstrap standard error (the SD of the "
    "refits)"
)
STUDY_SCENARIOS[(_BOOTSTRAP_CF_SLUG, "b2_cross_fitted")] = (
    "the base continuous-time competing-risks law; the default Cox libraries and treatment "
    "learner, cross-fitted on ten outer folds, n = 1,000, 500 bootstrap refits per fit"
)
for _time in ("0.46", "1.12", "2.32"):
    for _arm, _words in _CONTINUOUS_ARMS.items():
        for _cause in (1, 2):
            STUDY_ESTIMANDS[
                (_BOOTSTRAP_CF_SLUG, f"cif_regimen[{_arm}, cause{_cause} @ t={_time}]")
            ] = f"risk of cause {_cause} by t = {_time} under {_words}"
    for _cause in (1, 2):
        STUDY_ESTIMANDS[
            (_BOOTSTRAP_CF_SLUG, f"ate_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"difference in the risk of cause {_cause} by t = {_time} between treatment and no "
            "treatment"
        )

#: ``continuous-survival-causes`` (X6 part (b)): the continuous-time TMLE in its shipped default
#: on the base law with one cause and with three.  The names are those of
#: ``tests/studies/continuous_survival_causes.py``, its law module and its properties module.
_CAUSES_SLUG = "continuous-survival-causes"
IMPLEMENTATIONS["cleverly-continuous-survival-causes"] = (
    "`cleverly` ContinuousSurvivalTMLE: one-step TMLE on the multinomial-logistic universal "
    "least favourable path of every cause hazard, both arms tilted, with the default switched "
    "standard error (Rytgaard and van der Laan 2024), with one cause and with three"
)
_CAUSES_FIT = "the default Cox libraries and treatment learner, ten outer folds, n = 1,000"
STUDY_SCENARIOS.update(
    {
        (_CAUSES_SLUG, "l1_cf_1k"): (
            "the base continuous-time law with its cause-2 hazard removed, so every event is of "
            f"one type; {_CAUSES_FIT}, target times 0.58, 1.48 and 3.24"
        ),
        (_CAUSES_SLUG, "l3_cf_1k"): (
            "the base continuous-time competing-risks law with a third cause of hazard "
            f"exp(-2.5 + 0.5 X1 + 0.5 X3 + 0.5 Z); {_CAUSES_FIT}, target times 0.37, 0.9 and "
            "1.86"
        ),
    }
)
for _time in ("0.58", "1.48", "3.24"):
    for _arm, _words in _CONTINUOUS_ARMS.items():
        STUDY_ESTIMANDS[(_CAUSES_SLUG, f"risk_regimen[{_arm} @ t={_time}]")] = (
            f"risk of the event by t = {_time} under {_words}, one cause"
        )
    STUDY_ESTIMANDS[(_CAUSES_SLUG, f"ate_regimen[treated vs control @ t={_time}]")] = (
        f"difference in the risk of the event by t = {_time} between treatment and no "
        "treatment, one cause"
    )
for _time in ("0.37", "0.9", "1.86"):
    for _cause in (1, 2, 3):
        for _arm, _words in _CONTINUOUS_ARMS.items():
            STUDY_ESTIMANDS[(_CAUSES_SLUG, f"cif_regimen[{_arm}, cause{_cause} @ t={_time}]")] = (
                f"risk of cause {_cause} of three by t = {_time} under {_words}"
            )
        STUDY_ESTIMANDS[
            (_CAUSES_SLUG, f"ate_regimen[treated vs control, cause{_cause} @ t={_time}]")
        ] = (
            f"difference in the risk of cause {_cause} of three by t = {_time} between treatment "
            "and no treatment"
        )
STUDY_ARMS.update(
    {
        (_CAUSES_SLUG, "l1_rd"): (
            "the one-cause law, the difference in the risk of the event by t = 1.48 between "
            "treatment and no treatment, ten outer folds, n = 1,000"
        ),
        (_CAUSES_SLUG, "l3_rd"): (
            "the three-cause law, the difference in the risk of cause 3 by t = 0.9 between "
            "treatment and no treatment, ten outer folds, n = 1,000"
        ),
        (_CAUSES_SLUG, "l1_c1"): (
            "the one-cause law, the treated arm's risk of the event by t = 1.48, ten outer "
            "folds, n = 1,000"
        ),
        (_CAUSES_SLUG, "l3_c1"): (
            "the three-cause law, the treated arm's risk of cause 1 by t = 0.9, ten outer "
            "folds, n = 1,000"
        ),
        (_CAUSES_SLUG, "l3_c3"): (
            "the three-cause law, the treated arm's risk of cause 3 by t = 0.9, ten outer "
            "folds, n = 1,000"
        ),
    }
)
_CAUSES_WRONG = (
    "the event hazards wrong (a Cox model on the treatment alone), with the default treatment "
    "learner and censoring library, which hold the true models"
)
for _label in ("l1_c1", "l3_c1", "l3_c3"):
    STUDY_ARM_CELLS.update(
        {
            (_CAUSES_SLUG, "double_robustness", _label, "mechanism_correct"): (
                f"{_CAUSES_WRONG}; the targeted estimate",
                "bias interval inside the equivalence margin",
            ),
            (_CAUSES_SLUG, "double_robustness", _label, "plug_in_control"): (
                f"{_CAUSES_WRONG}; the initial plug-in of the same fit, before the walk",
                "bias interval must fall entirely outside the margin",
            ),
            (_CAUSES_SLUG, "double_robustness", _label, "factual_tilt_control"): (
                f"{_CAUSES_WRONG}; the same draw fitted with tilt='factual', which tilts only "
                "each unit's received arm",
                "bias interval must fall entirely outside the margin",
            ),
        }
    )
for _label in ("l1_rd", "l3_rd"):
    STUDY_ARM_CELLS[(_CAUSES_SLUG, "interval_calibration", _label, "correctly_specified")] = (
        "the default libraries, each of which holds the true model",
        "SE ratio and coverage intervals both inside their calibration bands",
    )

#: ``continuous-time-longitudinal`` (X6 part (e)): the continuous-time longitudinal TMLE in its
#: shipped default on law CT and its whole-day version.  The names are those of
#: ``tests/studies/continuous_time_longitudinal.py`` and its law module.
_LONGITUDINAL_SLUG = "continuous-time-longitudinal"
IMPLEMENTATIONS["cleverly-continuous-time-longitudinal"] = (
    "`cleverly` ContinuousLongitudinalTMLE: the TMLE of Rytgaard, Gerds and van der Laan (2022) "
    "for a binary treatment and covariates that change at irregular visits, one backward pass "
    "per regime, with the influence-curve standard error"
)
_LONGITUDINAL_FIT = (
    "the default libraries, ten outer folds and five inner folds, n = 1,000, target days 10, 20 "
    "and 30"
)
STUDY_SCENARIOS.update(
    {
        (_LONGITUDINAL_SLUG, "day_cf"): (
            "law CT on whole days: a binary covariate and treatment that change at visits, two "
            "causes and censoring that depend on both, events recorded by day so that ties occur "
            f"every day; always, never and the rule 'treat when L = 1'; {_LONGITUDINAL_FIT}"
        ),
        (_LONGITUDINAL_SLUG, "cont_cf"): (
            "law CT in continuous time: a binary covariate and treatment that change at visits, "
            f"two causes and censoring that depend on both; always and never; {_LONGITUDINAL_FIT}"
        ),
    }
)
_LONGITUDINAL_REGIMES = {
    "always": "treatment at every visit",
    "never": "no treatment at any visit",
    "rule": "the rule that treats when the last covariate is 1",
}
for _time in ("10", "20", "30"):
    for _cause in (1, 2):
        for _regime, _words in _LONGITUDINAL_REGIMES.items():
            STUDY_ESTIMANDS[
                (_LONGITUDINAL_SLUG, f"cif_regimen[{_regime}, cause{_cause} @ t={_time}]")
            ] = f"risk of cause {_cause} by day {_time} under {_words}"
        for _regime in ("always", "rule"):
            STUDY_ESTIMANDS[
                (_LONGITUDINAL_SLUG, f"ate_regimen[{_regime} vs never, cause{_cause} @ t={_time}]")
            ] = (
                f"difference in the risk of cause {_cause} by day {_time} between "
                f"{_LONGITUDINAL_REGIMES[_regime]} and no treatment at any visit"
            )

#: ``hazard-mtp``: a modified treatment policy at the baseline decision on the hazard path, one
#: walk per policy.  The laws and fits are those of ``tests/studies/hazard_mtp_law.py``, which this
#: module cannot import.
_HAZARD_MTP_SLUG = "hazard-mtp"
STUDY_SCENARIOS.update(
    {
        (_HAZARD_MTP_SLUG, "levels"): (
            "five visits, one cause, a baseline dose on six levels with a multinomial-logit "
            "mechanism, logistic visit dropout; the policy raises the dose one level"
        ),
        (_HAZARD_MTP_SLUG, "gaussian_density"): (
            "five visits, one cause, a Gaussian baseline dose truncated to [0, 5.5], logistic "
            "visit dropout; the policy adds one to the dose up to 5.5, its ratio from a binned "
            "truncated Gaussian density"
        ),
        (_HAZARD_MTP_SLUG, "gaussian_classifier"): (
            "the same Gaussian dose law, the policy's ratio from a logistic classifier"
        ),
        (_HAZARD_MTP_SLUG, "vector"): (
            "one visit, a binary arm beside a Gaussian dose, dropout at the visit; the joint "
            "policy adds one to the dose and keeps the arm, its ratio from a logistic classifier"
        ),
    }
)
STUDY_ESTIMANDS.update(
    {
        **{
            (_HAZARD_MTP_SLUG, f"risk_regimen[{label} @ t={t}]"): (
                f"the risk of the event by visit {t} under {words}"
            )
            for label, words in (("shift", "the policy"), ("natural", "the natural course"))
            for t in range(1, 6)
        },
        **{
            (_HAZARD_MTP_SLUG, f"ate_regimen[shift vs natural @ t={t}]"): (
                f"the risk by visit {t} under the policy minus the risk under the natural course"
            )
            for t in range(1, 6)
        },
    }
)
CELLS.update(
    {
        ("iterated_mean_difference", "isotonic_difference"): (
            "the hazard estimate minus the isotonic iterated-mean estimate of the same plans on "
            "the same draw",
            "no verdict; the SD of the difference over the efficiency-bound standard error is "
            "reported",
        ),
    }
)
_HAZARD_MTP_DIFFERENCE_CELLS = {
    "paired_difference": (
        "the hazard estimate minus the iterated-mean estimate of the same plans on the same draw",
        "no verdict; the SD of the difference over the efficiency-bound standard error is reported",
    ),
    "hazard_fit": (
        "the hazard fit of the plans, against the exact value",
        "no verdict; coverage and SE ratio are reported beside the iterated-mean fit's",
    ),
    "iterated_fit": (
        "the iterated-mean fit of the same plans on the same draw, against the exact value",
        "no verdict; coverage and SE ratio are reported beside the hazard fit's",
    ),
    "mechanism_correct_difference": (
        "the hazard estimate minus the iterated-mean estimate of the same plans on the same "
        "draw, with both outcome regressions omitting W and the treatment and censoring models "
        "correct",
        "no verdict; the SD of the difference over the efficiency-bound standard error is reported",
    ),
}
STUDY_ARM_CELLS.update(
    {
        (_HAZARD_MTP_SLUG, "iterated_mean_difference", f"{fit}_{arm}", base): words
        for fit in ("levels", "gaussian_density")
        for arm in ("contrast", "risk")
        for base, words in _HAZARD_MTP_DIFFERENCE_CELLS.items()
    }
)

#: ``mtp-policy-variance`` (Fix-5): ``variance="policy_weighted"`` on ``LTMLE`` and ``SDR``, and
#: the tail-size twins of ``mtp-pricing`` and ``mtp-boundaries``.  The fit sets are those of
#: ``tests/studies/canonical_mtp_policy_variance.py`` and its properties module.
_PV_SLUG = "mtp-policy-variance"
IMPLEMENTATIONS["cleverly-mtp-policy-variance"] = (
    "`cleverly` LTMLE and SDR, default Wald interval and variance='policy_weighted'"
)
_PV_ESTIMATORS = {"ltmle": "LTMLE", "sdr": "SDR"}
_PV_LAW_P = "pricing law P with engagement feedback on the declared price support"
_PV_LAW_B = "two-node law B with a truncated-normal dose on a history-dependent support"
_PV_LAW_B_ATOM = "law B' (law B with a declared atom at the second dose)"
for _est, _name in _PV_ESTIMATORS.items():
    for _tau, _n in ((5, "72,800" if _est == "ltmle" else "73,600"), (3, "5,600")):
        STUDY_SCENARIOS[(_PV_SLUG, f"pricing_{_est}_tau{_tau}_tail")] = (
            f"{_tau}-node {_PV_LAW_P}, {_name}, exact ratio on the classifier route, n = {_n}: "
            "the coverage twin of the mtp-pricing price_down rows, default Wald interval"
        )
    STUDY_SCENARIOS[(_PV_SLUG, f"pricing_{_est}_tau3_tail_policy")] = (
        f"the same 3-node fits at n = 5,600, {_name}, read with variance='policy_weighted'"
    )
    STUDY_SCENARIOS[(_PV_SLUG, f"atom_{_est}_tail")] = (
        f"{_PV_LAW_B_ATOM}, {_name}, the mtp-boundaries primary learners, n = 6,400: the "
        "coverage twin of the p5 contrast rows, default Wald interval"
    )
    STUDY_SCENARIOS[(_PV_SLUG, f"atom_{_est}_tail_policy")] = (
        f"the same law B' fits at n = 6,400, {_name}, read with variance='policy_weighted'"
    )
    STUDY_SCENARIOS[(_PV_SLUG, f"p4_{_est}_tail")] = (
        f"{_PV_LAW_B}, {_name}, the mtp-boundaries primary learners, exact ratio on the "
        "classifier route, n = 104,400: the coverage twin of the p4 rows, default Wald interval"
    )
PROPERTIES.update(
    {
        "policy_variance": (
            "the interval with variance='policy_weighted' meets the coverage floor and reads "
            "calibrated or conservative where the default Wald interval falls short"
        ),
        "policy_calibration": (
            "the policy-weighted interval is calibrated or conservative at a correct outcome "
            "model and the oracle ratio, below the tail size"
        ),
        "reporting_calibration": (
            "a Wald calibration twin whose tail size is a lower bound only, reported"
        ),
        "sdr_default_pseudo": (
            "SDR with the pseudo-outcome learner it builds by default under heavy ratios, "
            "reported with its follow-up trigger"
        ),
        "tail_option": (
            "the policy-weighted interval on the large coverage twins, on 400 draws, reported"
        ),
    }
)
_PV_OPTION_REQUIRED = (
    "bias inside the margin, coverage lower bound at least 0.90 and the 99% SE-ratio lower "
    "bound between 0.93 and 1.25 (calibrated when the upper bound is at most 1.07, "
    "conservative above)"
)
_PV_NOMINAL_REQUIRED = _PV_OPTION_REQUIRED + ", and the 99% coverage upper bound reaches 0.95"
_PV_SETS = {
    **{
        f"pricing_{est}_tau{tau}": (
            f"{tau}-node {_PV_LAW_P}, price_down, {name}, exact ratio on the classifier route, "
            "n = 5,000"
        )
        for est, name in _PV_ESTIMATORS.items()
        for tau in (5, 2)
    },
    **{
        f"boundaries_{est}_p4": (
            f"{_PV_LAW_B}, p4, {name}, the mtp-boundaries primary learners and density ratio, "
            "n = 5,000"
        )
        for est, name in _PV_ESTIMATORS.items()
    },
    **{
        f"pricing_learned_{est}_tau5": (
            f"5-node {_PV_LAW_P}, price_down, {name}, the screened quadratic logistic "
            "classifier learns the ratio, n = 5,000"
        )
        for est, name in _PV_ESTIMATORS.items()
    },
}
_PV_QUANTITIES = {"ey": "the mean under price_down", "ate": "the contrast against natural"}
for _label, _words in _PV_SETS.items():
    _gated = not _label.startswith("pricing_learned")
    _tau5 = _label.endswith("tau5") and _gated
    for _q, _quantity in _PV_QUANTITIES.items():
        if _label.startswith("boundaries"):
            _quantity = _quantity.replace("price_down", "p4")
        CELLS[("policy_variance", f"{_label}__{_q}__option")] = (
            f"{_words}, {_quantity}: variance='policy_weighted'",
            (_PV_NOMINAL_REQUIRED if _tau5 else _PV_OPTION_REQUIRED)
            if _gated
            else _DIAGNOSTIC_REQUIRED,
        )
        CELLS[("policy_variance", f"{_label}__{_q}__wald")] = (
            f"{_words}, {_quantity}: the default Wald interval on the same fits",
            "the 99% coverage upper bound must fall below 0.95" if _tau5 else _DIAGNOSTIC_REQUIRED,
        )
        if _gated:
            CELLS[("policy_variance", f"{_label}__{_q}__coverage_floor_control")] = (
                f"{_words}, {_quantity}: the policy-weighted standard error times 0.60",
                "the 99% coverage upper bound must fall below 0.90",
            )
        if _tau5:
            CELLS[("policy_variance", f"{_label}__{_q}__inflated_se_control")] = (
                f"{_words}, {_quantity}: the policy-weighted standard error times 1.40",
                "the 99% SE-ratio lower bound must lie above 1.25",
            )
_PV_CALIBRATION = {
    "p4_ltmle": (
        f"{_PV_LAW_B}, p4 contrast, LTMLE with the correct outcome model and the oracle "
        "hazard, n = 4,000"
    ),
    "p4_sdr": (
        f"{_PV_LAW_B}, p4 contrast, SDR with the correct outcome model, the oracle hazard and "
        "a unit-range first-node pseudo learner, n = 4,000"
    ),
}
STUDY_ARMS[(_PV_SLUG, "p4_sdr")] = _PV_CALIBRATION["p4_sdr"]
for _label, _words in _PV_CALIBRATION.items():
    _cells = {
        "option": ("variance='policy_weighted'", _PV_OPTION_REQUIRED),
        "wald": ("the default Wald interval on the same fits", _DIAGNOSTIC_REQUIRED),
        "shrunken_se_control": (
            "the policy-weighted standard error times 0.70",
            "the 99% SE-ratio upper bound must fall below 0.93",
        ),
        "inflated_se_control": (
            "the policy-weighted standard error times 1.40",
            "the 99% SE-ratio lower bound must lie above 1.25",
        ),
        "noise_control": (
            "independent noise of one SD unit of the law (the noise SD of its source study) added to each option estimate",
            "the 99% SE-ratio upper bound must fall below 0.93",
        ),
        "coverage_floor_control": (
            "the policy-weighted standard error times 0.60",
            "the 99% coverage upper bound must fall below 0.90",
        ),
    }
    for _kind, (_tested, _required) in _cells.items():
        if _label == "p4_sdr":
            # ``p4_sdr`` is an arm of the shared descriptions, so the cell name is split there.
            STUDY_ARM_CELLS[(_PV_SLUG, "policy_calibration", "p4_sdr", _kind)] = (
                _tested,
                _required,
            )
        else:
            CELLS[("policy_calibration", f"{_label}__{_kind}")] = (
                f"{_words}: {_tested}",
                _required,
            )
_PV_TWINS = {
    "p4_twin": (
        f"{_PV_LAW_B}, p4 contrast, LTMLE with the correct outcome model and the exact ratio "
        "on the classifier route, n = 104,400"
    ),
    "p4_sdr_twin": (
        f"{_PV_LAW_B}, p4 contrast, SDR with the correct outcome model, the exact ratio on the "
        "classifier route and a unit-range pseudo learner, n = 104,400"
    ),
    "p5_twin": (
        f"{_PV_LAW_B_ATOM}, p5 contrast, LTMLE with the correct outcome model and the density "
        "ratio, n = 6,400"
    ),
    "p5_sdr_twin": (
        f"{_PV_LAW_B_ATOM}, p5 contrast, SDR with the correct outcome model, the density ratio "
        "and a unit-range pseudo learner, n = 6,400"
    ),
    "up_oracle_tau5_twin": (
        f"5-node {_PV_LAW_P}, the mean under price_up, LTMLE with the mtp-pricing exact-ratio "
        "calibration learners, n = 4,000"
    ),
}
for _twin, _words in _PV_TWINS.items():
    CELLS[("interval_calibration", f"{_twin}__correctly_specified")] = (
        f"{_words}: the default Wald interval at twice the tail size",
        "SE ratio and coverage intervals both inside their calibration bands",
    )
    CELLS[("interval_calibration", f"{_twin}__shrunken_se_control")] = (
        f"{_words}: the Wald standard error times 0.70",
        "the SE-ratio interval must fall below the calibration band",
    )
    CELLS[("interval_calibration", f"{_twin}__noise_control")] = (
        f"{_words}: independent noise of one SD unit of the law (the noise SD of its source study) added to each estimate",
        "the SE-ratio interval must fall below the calibration band",
    )
CELLS[("reporting_calibration", "up_learned_classifier_tau5_twin__wald")] = (
    f"5-node {_PV_LAW_P}, the mean under price_up, LTMLE with the mtp-pricing learned "
    "classifier, n = 4,000: the default Wald interval at twice a lower bound of the tail size",
    _DIAGNOSTIC_REQUIRED,
)
STUDY_ARM_CELLS.update(
    {
        (_PV_SLUG, "sdr_default_pseudo", "p4_sdr", f"superlearner__{_kind}"): (
            f"SDR with its default SuperLearner pseudo-outcome learner in place of the "
            f"unit-range one: {_tested}",
            _DIAGNOSTIC_REQUIRED,
        )
        for _kind, _tested in (
            ("wald", "the default Wald interval"),
            ("option", "variance='policy_weighted'"),
        )
    }
)
_PV_LARGE = {
    "pricing_ltmle_tau5_tail": "the 5-node law P twin, LTMLE, n = 72,800",
    "pricing_sdr_tau5_tail": "the 5-node law P twin, SDR, n = 73,600",
    "p4_ltmle_tail": "the law B p4 twin, LTMLE, n = 104,400",
    "p4_sdr_tail": "the law B p4 twin, SDR, n = 104,400",
}
for _twin, _words in _PV_LARGE.items():
    _plan = "p4" if _twin.startswith("p4") else "price_down"
    for _q, _quantity in (("ey", f"the mean under {_plan}"), ("ate", "the contrast")):
        for _kind, _tested in (
            ("option", "variance='policy_weighted'"),
            ("wald", "the default Wald interval on the same draws"),
        ):
            CELLS[("tail_option", f"{_twin}__{_q}__{_kind}")] = (
                f"{_words}, {_quantity}, 400 draws: {_tested}",
                _DIAGNOSTIC_REQUIRED,
            )

#: ``boundary-node-ltmle`` (X54 part (i)): the boundary-node supplement of ``LTMLE``, read in
#: three arms off one fit per draw. The cells are those of
#: ``tests/studies/boundary_node_ltmle.py`` and its properties module.
_BN_SLUG = "boundary-node-ltmle"
STUDY_SCENARIOS[(_BN_SLUG, "interior_n200")] = (
    "law A, three known treatment decisions before event nodes 1, 3 and 4 with every hazard "
    "near 0.08, in-sample iterated-mean LTMLE at n = 200: node 4 is flagged under always on "
    "about half the draws, and the shipped interval adds its variance at the exact one-sided "
    "bound of its hazard"
)
PROPERTIES["boundary_node"] = (
    "the supplemented interval covers where a flagged node fires, its point estimate is "
    "unbiased, and the flagged node's true variance is what the plug-in interval misses"
)
_BN_CELLS = {
    "interior_n100": "law A in sample at n = 100",
    "interior_n200": "law A in sample at n = 200",
    "interior_n400": "law A in sample at n = 400",
    "interior_n200_crossfit": "law A cross-fitted with five folds at n = 200",
    "clustered_j40": "law A with a cluster effect, 40 clusters of 10 rows",
    "zero_n200": "law A with a true node-4 hazard of 0 under always, n = 200",
    "held_n200": "law B, one held baseline decision, hazard path, n = 200",
    "held_zero_n200": "law B with a true node-4 hazard of 0 under always, hazard path, n = 200",
}
_BN_TARGETS = {
    "always": "risk under always at horizon 4",
    "never": "risk under never at horizon 4",
    "contrast": "always-minus-never risk difference at horizon 4",
}
_BN_ARMS = {
    "supplemented": "the shipped interval, the curve's variance plus the supplement",
    "plugin": "the same estimate at the curve's variance alone, the supplement removed",
    "oracle_node": (
        "the same estimate at the curve's variance plus the flagged nodes' variance at the "
        "true row hazards"
    ),
}


def _bn_required(cell: str, target: str, arm: str) -> str:
    from tests.studies import boundary_node_properties as _bn

    name = f"{cell}__{target}__{arm}"
    if name == _bn.CONTROL_CELL:
        return (
            "on the firing draws, the exact 99% McNemar lower end of supplemented minus plug-in "
            "coverage above 0, and the exact 99% lower end of oracle-node minus plug-in coverage "
            "at least 0.05"
        )
    if arm != "supplemented":
        return _DIAGNOSTIC_REQUIRED
    clauses = ["bias inside the margin"]
    if name in _bn.FIRING_CELLS:
        clauses.append("the exact 99% lower end of coverage on the firing draws at least 0.90")
    if name in _bn.ZERO_CELLS:
        clauses.append("the exact 99% lower end of all-draw coverage at least 0.92")
    return ", ".join(clauses[:-1]) + (" and " if len(clauses) > 1 else "") + clauses[-1]


for _bn_cell, _bn_words in _BN_CELLS.items():
    for _bn_target, _bn_quantity in _BN_TARGETS.items():
        for _bn_arm, _bn_interval in _BN_ARMS.items():
            CELLS[("boundary_node", f"{_bn_cell}__{_bn_target}__{_bn_arm}")] = (
                f"{_bn_words}, {_bn_quantity}: {_bn_interval}",
                _bn_required(_bn_cell, _bn_target, _bn_arm),
            )


#: ``known-mechanism-sample-weights`` (Fix-16): a declared treatment mechanism read in the
#: weighted sample (``mechanism_law="sample"``).  The laws and fits are those of
#: ``tests/studies/known_sample_weights_law.py``, which this module cannot import.
_KSW_SLUG = "known-mechanism-sample-weights"
STUDY_SCENARIOS[(_KSW_SLUG, "SW")] = (
    "a binary outcome, W1 normal and W2 binary, a declared randomization by W2 and a weight "
    "that reads the arm and W1; mechanism_law='sample' with a correct logistic outcome "
    "regression and a correct main-terms tilt classifier, five folds"
)
_KSW_BIAS = "99% interval of the standardized bias inside the margin"
_KSW_BEYOND = "99% interval of the standardized bias wholly outside the margin"
_KSW_SW_WRONG_Q = "the main-terms outcome regression on (A, W1, W2)"
_KSW_LW_WRONG_Q = "an intercept-only regression at node one"
PROPERTIES.update(
    {
        "sample_bias": (
            "with every nuisance correct, mechanism_law='sample' estimates the weight-tilted "
            "parameter without bias"
        ),
        "target_reading_control": (
            "reading the declaration as the tilted law's mechanism ('target') when the weights "
            "tilt it, with a wrong outcome regression, is biased"
        ),
        "sample_misspecified": (
            "with the outcome regression wrong and the tilt classifier correct, "
            "mechanism_law='sample' stays unbiased"
        ),
        "tilt_misspecified": (
            "with the tilt classifier wrong and the outcome regression correct, "
            "mechanism_law='sample' stays unbiased"
        ),
        "both_misspecified": (
            "with both the outcome regression and the tilt classifier wrong, "
            "mechanism_law='sample' is biased"
        ),
    }
)
CELLS.update(
    {
        **{
            ("sample_bias", label): (
                f"{words}, mechanism_law='sample' with every nuisance correct",
                _KSW_BIAS,
            )
            for label, words in _KSW_LABELS.items()
        },
        **{
            ("target_reading_control", label): (
                f"{words}, mechanism_law='target' (dividing by the declaration) with "
                f"{_KSW_LW_WRONG_Q if label.startswith('lw') else _KSW_SW_WRONG_Q}",
                _KSW_BEYOND,
            )
            for label, words in _KSW_LABELS.items()
        },
        **{
            ("sample_misspecified", label): (
                f"{words}, mechanism_law='sample' with "
                f"{_KSW_LW_WRONG_Q if label.startswith('lw') else _KSW_SW_WRONG_Q} and the "
                "correct tilt classifier",
                _KSW_BIAS,
            )
            for label, words in _KSW_LABELS.items()
        },
        ("tilt_misspecified", "sw_n4000"): (
            "law SW at n = 4,000, the ATE, mechanism_law='sample' with the correct outcome "
            "regression and a tilt classifier on W2 alone",
            _KSW_BIAS,
        ),
        ("both_misspecified", "sw_n4000"): (
            f"law SW at n = 4,000, the ATE, mechanism_law='sample' with {_KSW_SW_WRONG_Q} and "
            "a tilt classifier on W2 alone",
            _KSW_BEYOND,
        ),
    }
)
#: ``hazard-time-varying``: static and modified plans on the hazard path with a binary
#: time-varying covariate after baseline, one backward pass per plan.  The laws and fits are those
#: of ``tests/studies/hazard_time_varying_law.py`` and
#: ``tests/studies/canonical_hazard_time_varying.py``, which this module cannot import.
_HAZARD_TIME_VARYING_SLUG = "hazard-time-varying"
_HAZARD_TIME_VARYING_LAW = (
    "two baseline covariates, a binary covariate at every later visit that the previous "
    "treatment lowers, logistic visit dropout that depends on the covariate"
)
STUDY_SCENARIOS.update(
    {
        (_HAZARD_TIME_VARYING_SLUG, "one_cause"): (
            f"five visits, one cause, a binary treatment at every visit, {_HAZARD_TIME_VARYING_LAW}"
        ),
        (_HAZARD_TIME_VARYING_SLUG, "competing"): (
            "four visits, relapse and death as competing causes, a binary treatment at every "
            f"visit, {_HAZARD_TIME_VARYING_LAW}"
        ),
        (_HAZARD_TIME_VARYING_SLUG, "three_arm"): (
            "five visits, one cause, a treatment on three levels at every visit, "
            f"{_HAZARD_TIME_VARYING_LAW}; the policy raises each visit's level by one, capped at "
            "the top level"
        ),
    }
)
STUDY_ESTIMANDS.update(
    {
        **{
            (_HAZARD_TIME_VARYING_SLUG, f"risk_regimen[{label} @ t={t}]"): (
                f"the risk of the event by visit {t} under {words}"
            )
            for label, words in (
                ("always", "treatment at every visit"),
                ("never", "no treatment at any visit"),
                ("up", "the policy"),
                ("natural", "the natural course"),
            )
            for t in range(1, 6)
        },
        **{
            (_HAZARD_TIME_VARYING_SLUG, f"ate_regimen[{plans} @ t={t}]"): (
                f"the risk by visit {t} under {first} minus the risk under {second}"
            )
            for plans, first, second in (
                ("always vs never", "treatment at every visit", "no treatment"),
                ("up vs natural", "the policy", "the natural course"),
            )
            for t in range(1, 6)
        },
        **{
            (_HAZARD_TIME_VARYING_SLUG, f"cif_regimen[{label}, {cause} @ t={t}]"): (
                f"the cumulative incidence of {cause} by visit {t} under {words}"
            )
            for label, words in (
                ("always", "treatment at every visit"),
                ("never", "no treatment at any visit"),
            )
            for cause in ("relapse", "death")
            for t in range(1, 5)
        },
        **{
            (_HAZARD_TIME_VARYING_SLUG, f"ate_regimen[always vs never, {cause} @ t={t}]"): (
                f"the cumulative incidence of {cause} by visit {t} under treatment at every "
                "visit minus that under no treatment"
            )
            for cause in ("relapse", "death")
            for t in range(1, 5)
        },
    }
)
_HAZARD_TIME_VARYING_DIFFERENCE_CELLS = {
    **_HAZARD_MTP_DIFFERENCE_CELLS,
    "mechanism_correct_difference": (
        "the hazard estimate minus the iterated-mean estimate of the same plans on the same "
        "draw, with every outcome regression omitting the time-varying covariate and the "
        "treatment and censoring models correct",
        "no verdict; the SD of the difference over the efficiency-bound standard error is reported",
    ),
    "isotonic_difference": CELLS["iterated_mean_difference", "isotonic_difference"],
}
_HAZARD_TIME_VARYING_EXCESS = {
    "hazard_excess": "the hazard fit",
    "iterated_excess": "the iterated-mean fit",
    "isotonic_excess": "the isotonic iterated-mean fit",
}
STUDY_ARM_CELLS.update(
    {
        **{
            (_HAZARD_TIME_VARYING_SLUG, "iterated_mean_difference", f"{fit}_{arm}", base): words
            for fit in ("one_cause", "competing")
            for arm in ("contrast", "risk")
            for base, words in _HAZARD_TIME_VARYING_DIFFERENCE_CELLS.items()
        },
        **{
            (_HAZARD_TIME_VARYING_SLUG, "iterated_mean_difference", "competing", base): (
                f"the largest sum of the two cumulative incidences minus one under {words}, over "
                "both plans and every visit",
                "no verdict; reported beside the other fits' largest sums",
            )
            for base, words in _HAZARD_TIME_VARYING_EXCESS.items()
        },
    }
)
STUDY_ARM_CELLS.update(
    {
        (_HAZARD_TIME_VARYING_SLUG, "targeting_necessity", "one_cause_contrast", "targeted"): (
            "the estimator with node hazards and continuations that omit the time-varying "
            "covariate and correct treatment and censoring models, so targeting does all the "
            "adjusting",
            "bias interval inside the equivalence margin",
        ),
        (_HAZARD_TIME_VARYING_SLUG, "targeting_necessity", "one_cause_contrast", "untargeted"): (
            "the same fit's backward plug-in with every targeting step removed",
            "bias interval must fall entirely outside the margin",
        ),
    }
)
_HAZARD_TIME_VARYING_ROBUSTNESS = {
    "mechanism_correct": (
        "node hazards and continuations that omit the time-varying covariate, with correct "
        "treatment and censoring models; it witnesses the hazard fluctuation, whose weights "
        "read the covariate"
    ),
    "continuation_wrong": (
        "correct node hazards and censoring model with continuations that omit the "
        "time-varying covariate; it witnesses the covariate term of the walk alone"
    ),
    "outcome_correct": (
        "correct node hazards and continuations with a censoring model that omits the "
        "time-varying covariate"
    ),
}
STUDY_ARM_CELLS.update(
    {
        (_HAZARD_TIME_VARYING_SLUG, "double_robustness", f"{fit}_contrast", base): (
            words,
            "bias interval inside the equivalence margin, with the reported standard error on "
            "the scale of the empirical spread",
        )
        for fit, base in (
            ("one_cause", "mechanism_correct"),
            ("one_cause", "continuation_wrong"),
            ("one_cause", "outcome_correct"),
            ("competing", "mechanism_correct"),
            ("three_arm", "mechanism_correct"),
        )
        for words in (_HAZARD_TIME_VARYING_ROBUSTNESS[base],)
    }
)
STUDY_ARM_CELLS[
    (_HAZARD_TIME_VARYING_SLUG, "double_robustness", "one_cause_contrast", "both_wrong")
] = (
    "every outcome and censoring learner omits the time-varying covariate; it reads the same "
    "bias as the untargeted necessity control",
    "bias interval must fall entirely outside the margin, with the reported standard error "
    "still on the scale of the empirical spread",
)


#: ``hazard-time-varying-multinode`` (X70 part (b2)): a binary treatment at each of three nodes
#: and a binary covariate after baseline, one backward pass per regimen.  The law and fits are
#: those of ``tests/studies/hazard_time_varying_multinode_law.py`` and
#: ``tests/studies/canonical_hazard_time_varying_multinode.py``, which this module cannot import.
_HAZARD_TV_MULTINODE_SLUG = "hazard-time-varying-multinode"
_HAZARD_TV_MULTINODE_REGIMENS = {
    "always": "treatment at every node",
    "never": "no treatment at any node",
    "rule": "the known rule that treats at node 1 when W1 = 1 and later when the covariate is high",
    "policy": (
        "the known policy that treats at node 1 with probability 0.3 + 0.4 W1 and later with "
        "probability 0.05 + 0.3 [high covariate] + 0.6 A(k-1)"
    ),
}
STUDY_ARMS.update(
    {
        (_HAZARD_TV_MULTINODE_SLUG, label): words
        for label, words in _HAZARD_TV_MULTINODE_CROSSFIT.items()
    }
)
STUDY_SCENARIOS[(_HAZARD_TV_MULTINODE_SLUG, "multinode")] = (
    "three nodes, one cause, two baseline covariates, a binary covariate before the treatment at "
    "nodes 2 and 3 that reads the previous covariate and treatment, a binary treatment at every "
    "node logistic in W1, the previous arm and the covariate, logistic dropout and event hazard "
    "that read the covariate and the last two arms"
)
STUDY_ESTIMANDS.update(
    {
        **{
            (_HAZARD_TV_MULTINODE_SLUG, f"risk_regimen[{label} @ t={t}]"): (
                f"the risk of the event by node {t} under {words}"
            )
            for label, words in _HAZARD_TV_MULTINODE_REGIMENS.items()
            for t in range(1, 4)
        },
        **{
            (_HAZARD_TV_MULTINODE_SLUG, f"ate_regimen[{label} vs never @ t={t}]"): (
                f"the risk by node {t} under {words} minus the risk under no treatment"
            )
            for label, words in _HAZARD_TV_MULTINODE_REGIMENS.items()
            if label != "never"
            for t in range(1, 4)
        },
    }
)
_HAZARD_TV_MULTINODE_ROBUSTNESS = {
    "both_correct": (
        "correct logistic hazard, treatment and censoring learners and the correct cell-mean "
        "continuation"
    ),
    "outcome_correct": (
        "a correct hazard and continuation with treatment and censoring learners that omit the "
        "covariate"
    ),
    "mechanism_correct": (
        "a hazard and continuation that omit the covariate, with correct treatment and "
        "censoring learners"
    ),
    "continuation_wrong": (
        "a correct hazard, treatment and censoring learners with a continuation that omits the "
        "earlier covariates; it witnesses the covariate term of the panel"
    ),
}
_HAZARD_TV_MULTINODE_KEEPS = (
    "bias interval inside the equivalence margin, with the reported standard error on the scale "
    "of the empirical spread"
)
STUDY_ARM_CELLS.update(
    {
        **{
            (_HAZARD_TV_MULTINODE_SLUG, "iterated_mean_difference", f"multinode_{arm}", base): words
            for arm in ("contrast", "policy")
            for base, words in _HAZARD_MTP_DIFFERENCE_CELLS.items()
        },
        **{
            (
                _HAZARD_TV_MULTINODE_SLUG,
                "iterated_mean_difference",
                f"multinode_{arm}",
                "isotonic_difference",
            ): CELLS["iterated_mean_difference", "isotonic_difference"]
            for arm in ("contrast", "policy")
        },
        **{
            (_HAZARD_TV_MULTINODE_SLUG, "double_robustness", f"multinode_{arm}", base): (
                _HAZARD_TV_MULTINODE_ROBUSTNESS[base],
                _HAZARD_TV_MULTINODE_KEEPS,
            )
            for arm, bases in (
                ("contrast", _HAZARD_TV_MULTINODE_ROBUSTNESS),
                ("rule", ("both_correct", "outcome_correct")),
                ("policy", _HAZARD_TV_MULTINODE_ROBUSTNESS),
            )
            for base in bases
        },
        (_HAZARD_TV_MULTINODE_SLUG, "double_robustness", "multinode_contrast", "both_wrong"): (
            "hazard, continuation, treatment and censoring learners that all omit the covariate",
            "bias interval must fall entirely outside the margin, with the reported standard "
            "error still on the scale of the empirical spread",
        ),
        **{
            (
                _HAZARD_TV_MULTINODE_SLUG,
                "double_robustness",
                f"multinode_{arm}",
                "outcome_correct_untargeted",
            ): (
                "the backward plug-in, with every targeting step removed, of a correct hazard and "
                "continuation with treatment and censoring learners that omit the covariate, on "
                "draws of 8,000 rows in place of 2,000; it carries the regimen's slots, which "
                "targeting would repair",
                "bias interval inside the equivalence margin",
            )
            for arm in ("rule", "policy")
        },
        (_HAZARD_TV_MULTINODE_SLUG, "targeting_necessity", "multinode_contrast", "targeted"): (
            "the estimator with a hazard and continuation that omit the covariate and correct "
            "treatment and censoring learners, so targeting does all the adjusting",
            "bias interval inside the equivalence margin",
        ),
        (_HAZARD_TV_MULTINODE_SLUG, "targeting_necessity", "multinode_contrast", "untargeted"): (
            "the same fit's backward plug-in with every targeting step removed",
            "bias interval must fall entirely outside the margin",
        ),
        **{
            (_HAZARD_TV_MULTINODE_SLUG, "root_n_and_efficiency", label, "n_1000"): (
                "bias, coverage and SE calibration at n = 1,000, a rate rung that carries no claim",
                "coverage interval lies below nominal or clears the declared floor",
            )
            for label in ("multinode_contrast", "multinode_policy")
        },
    }
)

#: ``hazard-multinode`` (X70 part (a)): a binary treatment decided at every node on the hazard
#: path, its treatment paths enumerated as slots.  The laws and fits are those of
#: ``tests/studies/hazard_multinode_law.py`` and ``tests/studies/canonical_hazard_multinode.py``,
#: which this module cannot import.
_HAZARD_MULTINODE_SLUG = "hazard-multinode"
_HAZARD_MULTINODE_LAW = (
    "two baseline covariates, a binary treatment at every node logistic in W and the previous "
    "arm, logistic dropout and event hazard in W and the last two arms, one cause"
)
_HAZARD_MULTINODE_REGIMENS = {
    "always": "treatment at every node",
    "never": "no treatment at any node",
    "rule": "the known rule that treats at every node when W2 is at least 2",
    "policy": "the known policy that treats with probability 0.3 + 0.4 A(k-1) + 0.1 W1",
    "stay": "a draw at node 1 with probability 0.3 + 0.2 W1, then the previous arm kept",
}
STUDY_SCENARIOS.update(
    {
        (_HAZARD_MULTINODE_SLUG, "base"): (
            f"three nodes, {_HAZARD_MULTINODE_LAW}; five regimens against never treating"
        ),
        (_HAZARD_MULTINODE_SLUG, "four"): (
            f"four nodes, {_HAZARD_MULTINODE_LAW}; always and a known policy against never treating"
        ),
        (_HAZARD_MULTINODE_SLUG, "msm"): (
            f"three nodes, {_HAZARD_MULTINODE_LAW}; the logit working model (1, d, t, d W1) over "
            "the eight static paths, d the cumulative dose through t"
        ),
    }
)
STUDY_ESTIMANDS.update(
    {
        **{
            (_HAZARD_MULTINODE_SLUG, f"risk_regimen[{label} @ t={t}]"): (
                f"the risk of the event by node {t} under {words}"
            )
            for label, words in _HAZARD_MULTINODE_REGIMENS.items()
            for t in range(1, 5)
        },
        **{
            (_HAZARD_MULTINODE_SLUG, f"ate_regimen[{label} vs never @ t={t}]"): (
                f"the risk by node {t} under {words} minus the risk under no treatment"
            )
            for label, words in _HAZARD_MULTINODE_REGIMENS.items()
            if label != "never"
            for t in range(1, 5)
        },
        **{
            (_HAZARD_MULTINODE_SLUG, f"msm_regimen[{term}]"): (
                f"the {words} of the logit working model (1, d, t, d W1) over the risk of each "
                "static path by each node"
            )
            for term, words in (
                ("(intercept)", "intercept"),
                ("dose", "cumulative-dose coefficient"),
                ("t", "node coefficient"),
                ("dose_W1", "cumulative-dose by W1 coefficient"),
            )
        },
    }
)
PROPERTIES["one_step_walk"] = (
    "reported, not judged: how the one-step walk over regimen curves calibrates on a law with a "
    "treatment at several nodes, and how far it sits from the per-horizon fit of the same "
    "regimens on the same draw"
)
CELLS.update(
    {
        ("one_step_walk", "one_step_fit"): (
            "the one-step fit of the regimens, against the exact value",
            "no verdict; coverage and SE ratio are reported",
        ),
        ("one_step_walk", "paired_difference"): (
            "the one-step estimate minus the per-horizon estimate of the same regimens on the "
            "same draw",
            "no verdict; the SD of the difference over the efficiency-bound standard error is "
            "reported",
        ),
    }
)
_HAZARD_MULTINODE_DIFFERENCE_CELLS = {
    **_HAZARD_MTP_DIFFERENCE_CELLS,
    "mechanism_correct_difference": (
        "the hazard estimate minus the iterated-mean estimate of the same regimens on the same "
        "draw, with the hazard learner reading the node's own arm alone and the treatment and "
        "censoring models correct",
        "no verdict; the SD of the difference over the efficiency-bound standard error is reported",
    ),
    "isotonic_difference": CELLS["iterated_mean_difference", "isotonic_difference"],
}
_HAZARD_MULTINODE_ROBUSTNESS = {
    "both_correct": (
        "correct logistic hazard, treatment and censoring learners",
        "bias interval inside the equivalence margin, with the reported standard error on the "
        "scale of the empirical spread",
    ),
    "outcome_correct": (
        "a correct hazard learner with treatment and censoring learners that predict each "
        "node's prior share",
        "bias interval inside the equivalence margin, with the reported standard error on the "
        "scale of the empirical spread",
    ),
    "mechanism_correct": (
        "a hazard learner that reads the node's own arm alone, with correct treatment and "
        "censoring learners",
        "bias interval inside the equivalence margin, with the reported standard error on the "
        "scale of the empirical spread",
    ),
    "both_wrong": (
        "a hazard learner that reads the node's own arm alone and treatment and censoring "
        "learners that predict each node's prior share",
        "bias interval must fall entirely outside the margin, with the reported standard error "
        "still on the scale of the empirical spread",
    ),
}
STUDY_ARM_CELLS.update(
    {
        **{
            (_HAZARD_MULTINODE_SLUG, "iterated_mean_difference", f"{fit}_{arm}", base): words
            for fit, fit_arms in (
                ("base", ("contrast", "rule", "policy", "stay")),
                ("four", ("contrast", "policy")),
            )
            for arm in fit_arms
            for base, words in _HAZARD_MULTINODE_DIFFERENCE_CELLS.items()
        },
        **{
            (_HAZARD_MULTINODE_SLUG, "double_robustness", "base_contrast", base): words
            for base, words in _HAZARD_MULTINODE_ROBUSTNESS.items()
        },
        **{
            (_HAZARD_MULTINODE_SLUG, "double_robustness", label, "mechanism_correct"): (
                _HAZARD_MULTINODE_ROBUSTNESS["mechanism_correct"]
            )
            for label in (
                "base_rule",
                "base_policy",
                "base_stay",
                "four_contrast",
                "four_policy",
                "msm_dose",
                "msm_dose_W1",
            )
        },
        (_HAZARD_MULTINODE_SLUG, "double_robustness", "four_contrast", "node_hazard"): (
            "a hazard learner that predicts each node's prior share of the event, with no arm "
            "and no W, and correct treatment and censoring learners; its plug-in contrast is "
            "zero in every sample, so the targeting alone moves the estimate",
            "bias interval inside the equivalence margin, with the reported standard error on "
            "the scale of the empirical spread",
        ),
        (_HAZARD_MULTINODE_SLUG, "targeting_necessity", "base_contrast", "targeted"): (
            "the estimator with a hazard learner that reads the node's own arm alone and correct "
            "treatment and censoring learners, so targeting does all the adjusting",
            "bias interval inside the equivalence margin",
        ),
        (_HAZARD_MULTINODE_SLUG, "targeting_necessity", "base_contrast", "untargeted"): (
            "the same fit's plug-in of the initial hazards, with every targeting step removed",
            "bias interval must fall entirely outside the margin",
        ),
        **{
            (_HAZARD_MULTINODE_SLUG, "root_n_and_efficiency", label, "n_1600"): (
                "bias, coverage and SE calibration at n = 1,600, a rate rung that carries no claim",
                "coverage interval lies below nominal or clears the declared floor",
            )
            for label in ("base_contrast", "base_policy")
        },
    }
)


#: ``few-cluster-fold-variance`` (X54 part (e)): the centred fold cluster variance of a
#: fold-evaluated ``TMLE`` with ``id=``, on t with J - V degrees of freedom, at 2 to 24 training
#: clusters. The cells and arms are those of ``tests/studies/few_cluster_fold_variance.py``.
_FCFV_SLUG = "few-cluster-fold-variance"
STUDY_SCENARIOS[(_FCFV_SLUG, "equal10__v5_j20")] = (
    "20 clusters of 10 rows with a cluster latent in the outcome and an informative "
    "propensity, a fold-evaluated TMLE with five grouped folds and unpenalized logistic "
    "learners, the shipped report"
)
PROPERTIES["fold_variance_calibration"] = (
    "the fold-evaluated cluster variance covers at its nominal rate, keeps the mean squared SE "
    "near the spread of the estimates, and its controls see a variance that is too small and "
    "a cluster effect"
)
_FCFV_LAWS = {
    "equal10": "equal clusters of 10 rows, cluster latent in the outcome, the ATE",
    "cluster_covariate": "a cluster-level covariate in the outcome, the arm-1 mean",
}
_FCFV_ARMS = {
    "t_reference": "the shipped interval, propensity estimated",
    "known_propensity": "the shipped interval, propensity declared known",
    "deflated_control": "the estimated-propensity variance times 0.64",
    "known_deflated_control": "the known-propensity variance times 0.64",
    "iid_t_control": "the paired variance with no clustering, against the cluster SE",
    "pooled_centered": "the fold curves re-centred at the pooled point",
    "t_j_minus_2_reference": "the shipped variance on t with J - 2 degrees of freedom",
    "normal_reference": "the shipped variance on the normal reference",
}
_FCFV_POSITIVE = (
    "the exact 99% interval of shown coverage inside [0.92, 0.98], the exact 99% lower end of "
    "all-draw coverage at least 0.90, and the 99% bootstrap lower end of the variance ratio at "
    "least 0.8649"
)
_FCFV_REQUIRED = {
    "t_reference": _FCFV_POSITIVE,
    "known_propensity": _FCFV_POSITIVE,
    "deflated_control": "the positive rule must fail",
    "known_deflated_control": "the positive rule must fail",
    "iid_t_control": (
        "the exact 99% upper end of the median paired IID/cluster SE ratio below 0.95"
    ),
}
for _fcfv_law, _fcfv_law_words in _FCFV_LAWS.items():
    for _fcfv_v, _fcfv_j in ((2, 4), (2, 8), (2, 12), (5, 10), (5, 20), (5, 30)):
        _fcfv_training = _fcfv_j - _fcfv_j // _fcfv_v
        for _fcfv_arm, _fcfv_arm_words in _FCFV_ARMS.items():
            CELLS[
                ("fold_variance_calibration", f"{_fcfv_law}__v{_fcfv_v}_j{_fcfv_j}__{_fcfv_arm}")
            ] = (
                f"{_fcfv_law_words}, V = {_fcfv_v} and J = {_fcfv_j} ({_fcfv_training} training "
                f"clusters): {_fcfv_arm_words}",
                _FCFV_REQUIRED.get(_fcfv_arm, _DIAGNOSTIC_REQUIRED),
            )

#: ``mtp-density-tails`` (Fix-9): the point MTP density and classifier routes on laws G, T, C,
#: S, B and U, and the longitudinal default route on ``longitudinal-mtp``'s continuous law.  The
#: laws are those of ``tests/mtp_density_tails_law.py``, and the cells those of
#: ``tests.studies.canonical_mtp_density_tails``, which this module cannot import.
_MDT_SLUG = "mtp-density-tails"
_MDT_LAWS = {
    "G": "a Gaussian dose, N(c(W), 1.5^2) given W, under a shift of one; the ratio is unbounded",
    "T": (
        "the Gaussian dose truncated to [-2, 4.5] under a shift of one capped at 4.5; the ratio "
        "is bounded"
    ),
    "C": "the Gaussian dose with a 0.15% far component near 20, beyond a gap, under a shift of one",
    "S": "the dose c(W) + 1.5 t_5, heavy tailed, under a shift of one",
    "B": (
        "a truncated normal dose on [0, u(W)] with u = 6 + 2 W2, declared as Support(0, u(W)); "
        "the policy adds one below u - 1 and holds the dose above it"
    ),
    "U": (
        "a truncated normal dose on [0, u(W)] with u = 7 + 0.8 W1, declared as Support(0, u(W)); "
        "the policy adds one below u - 1 and holds the dose above it"
    ),
}
STUDY_SCENARIOS.update(
    {
        (_MDT_SLUG, law): f"{words}; outcome Q0(A, W) + N(0, 1), n = 2,000"
        for law, words in _MDT_LAWS.items()
    }
)
STUDY_ESTIMANDS[(_MDT_SLUG, "policy_mean")] = "the mean outcome under the law's policy"
PROPERTIES.update(
    {
        "ic_gap": (
            "the density fit's influence curve against the exact efficient influence curve, "
            "SD(IC - D0) / SD(D0) with the oracle hazard"
        ),
        "cluster_warning": (
            "the isolated-dose-cluster warning, isolated_dose_clusters(A, min_rows=3), on the "
            "ic_gap draws' doses"
        ),
    }
)
_MDT_GAP_SMALL = {"G": 0.10, "C": 0.10, "T": 0.05, "B": 0.04, "U": 0.04}
_MDT_GAP_LARGE = {"G": 0.10, "C": 0.10, "T": 0.04, "B": 0.03, "U": 0.03}
_MDT_CALIBRATION = "SE ratio and coverage intervals both inside their calibration bands"
_MDT_SE_CONTROL = "the SE-ratio interval must fall below the calibration band"
_MDT_COVERAGE_CONTROL = "the coverage interval must fall below the calibration band"
_MDT_REPORTED = (
    "none. The row is reported with its SE ratio and coverage; one outside the band is "
    "diagnosed on the page"
)
_MDT_ROUTES = {
    "": "the density route, oracle hazard on the default grid, correct outcome regression, in "
    "sample",
    "_classifier": "the classifier route ratio=None resolves to: the default stack, five outer "
    "folds, the policy's step columns, correct outcome regression",
}
_mdt_cells: dict[tuple[str, str, str], tuple[str, str]] = {}
for _law in ("G", "T", "C"):
    _mdt_cells[("interval_calibration", f"{_law}__correctly_specified")] = (
        f"law {_law}, {_MDT_ROUTES['']}, n = 2,000",
        _MDT_CALIBRATION,
    )
for _law in ("S", "B", "U"):
    _mdt_cells[("interval_calibration", f"{_law}__reported")] = (
        f"law {_law}, {_MDT_ROUTES['']}, n = 2,000",
        _MDT_REPORTED,
    )
for _law in ("G", "T"):
    _mdt_cells[("interval_calibration", f"{_law}_classifier__correctly_specified")] = (
        f"law {_law}, {_MDT_ROUTES['_classifier']}, n = 2,000",
        _MDT_CALIBRATION,
    )
    _mdt_cells[("interval_calibration", f"{_law}_dr__wrong_outcome")] = (
        f"law {_law}, the oracle density and the wrong outcome regression (OLS on "
        "[1, A, W1, W2]), n = 8,000",
        _MDT_CALIBRATION,
    )
    _mdt_cells[("interval_calibration", f"{_law}_dr__both_wrong_control")] = (
        f"law {_law}, the wrong outcome regression and a density that ignores W1, n = 8,000",
        _MDT_COVERAGE_CONTROL,
    )
    _mdt_cells[("interval_calibration", f"{_law}_classifier_dr__reported")] = (
        f"law {_law}, the classifier route with the wrong outcome regression (OLS on "
        "[1, A, W1, W2]), n = 2,000",
        "none. Bias, coverage and the mean remainder proxy are reported against the declared "
        "reading",
    )
_mdt_cells[("interval_calibration", "S_classifier__reported")] = (
    f"law S, {_MDT_ROUTES['_classifier']}, n = 2,000; S's influence curve has an infinite "
    "fourth moment",
    _MDT_REPORTED,
)
_mdt_cells[("interval_calibration", "G_classifier_dr_both_wrong__reported")] = (
    "law G, the wrong outcome regression and a classifier that omits W1, n = 2,000",
    "none. Bias, coverage and the mean remainder proxy are reported",
)
_mdt_cells[("interval_calibration", "G_dr__pre_fix_control")] = (
    "law G, the pre-fix one-step reading with the wrong outcome regression, n = 8,000",
    _MDT_COVERAGE_CONTROL,
)
for _arm, _route in (("G", ""), ("G_classifier", "_classifier")):
    _mdt_cells[("interval_calibration", f"{_arm}__shrunken_se_control")] = (
        f"law G, {_MDT_ROUTES[_route]}, on its own 1,000 draws: each SE multiplied by 0.70",
        _MDT_SE_CONTROL,
    )
    _mdt_cells[("interval_calibration", f"{_arm}__noise_control")] = (
        f"law G, {_MDT_ROUTES[_route]}, on its own 1,000 draws: a declared scale of "
        "independent noise added to each estimate",
        _MDT_SE_CONTROL,
    )
_MDT_LONGITUDINAL = (
    "longitudinal-mtp's continuous law, {estimator} on the default route at both continuous "
    "nodes (the classifier, default stack, five outer folds, per-node steps), n = 2,000: {target}"
)
_MDT_TARGETS = {
    "ate_up_vs_natural": f"{REGIMENS['up']}, minus the natural course",
    "ate_scale_at_2_vs_natural": f"{REGIMENS['scale at 2']}, minus the natural course",
    "ate_up_then_history_vs_natural": f"{REGIMENS['up then history']}, minus the natural course",
    "ey_natural": "the mean under the natural course",
    "ey_up": f"the mean under {REGIMENS['up']}",
    "ey_scale_at_2": f"the mean under {REGIMENS['scale at 2']}",
    "ey_up_then_history": f"the mean under {REGIMENS['up then history']}",
}
for _estimator in ("LTMLE", "SDR"):
    for _target, _target_words in _MDT_TARGETS.items():
        _words = _MDT_LONGITUDINAL.format(estimator=_estimator, target=_target_words)
        if _target == "ate_up_vs_natural":
            _mdt_cells[("interval_calibration", f"{_estimator}_{_target}__correctly_specified")] = (
                _words,
                _MDT_CALIBRATION,
            )
        else:
            _mdt_cells[("interval_calibration", f"{_estimator}_{_target}__reported")] = (
                _words,
                _MDT_REPORTED,
            )
for _kind in ("shrunken_se_control", "noise_control"):
    _mdt_cells[("interval_calibration", f"LTMLE_ate_up_vs_natural__{_kind}")] = (
        _MDT_LONGITUDINAL.format(estimator="LTMLE", target=_MDT_TARGETS["ate_up_vs_natural"])
        + (
            ", on its own 1,000 draws: each SE multiplied by 0.70"
            if _kind == "shrunken_se_control"
            else ", on its own 1,000 draws: a declared scale of independent noise "
            "added to each estimate"
        ),
        _MDT_SE_CONTROL,
    )
for _law in ("G", "T", "C", "B", "U"):
    _small, _large = _MDT_GAP_SMALL[_law], _MDT_GAP_LARGE[_law]
    _mdt_cells[("ic_gap", f"{_law}__n_2000")] = (
        f"law {_law}, the shipped density reading, 80 draws at n = 2,000",
        f"median gap at most {_small}",
    )
    _mdt_cells[("ic_gap", f"{_law}__n_20000")] = (
        f"law {_law}, the shipped density reading, 30 draws at n = 20,000",
        f"every gap at most {_large}, and the median at most 0.6 times the 2,000 median",
    )
    _mdt_cells[("ic_gap", f"{_law}__pre_fix_n_2000")] = (
        f"law {_law}, the pre-fix reading (equal-mass grid read as a histogram), n = 2,000",
        f"must fail the 2,000 bound: median gap above {_small}",
    )
_mdt_cells[("ic_gap", "G__pre_fix_n_20000")] = (
    "law G, the pre-fix reading, n = 20,000",
    "must fail the fall clause: median above 0.6 times the 2,000 median",
)
_mdt_cells[("ic_gap", "T__pre_fix_n_20000")] = (
    "law T, the pre-fix reading, n = 20,000",
    "none. The row is reported; T's pre-fix control is read at n = 2,000 only",
)
for _law in ("C", "B", "U"):
    _mdt_cells[("ic_gap", f"{_law}__pre_fix_n_20000")] = (
        f"law {_law}, the pre-fix reading, n = 20,000",
        f"must fail the 20,000 clause: some gap above {_MDT_GAP_LARGE[_law]}",
    )
for _law in ("B", "U"):
    _mdt_cells[("ic_gap", f"{_law}__support_ignored_n_2000")] = (
        f"law {_law}, the shipped reading with the declared support ignored, n = 2,000",
        "none. The row is reported",
    )
    _mdt_cells[("ic_gap", f"{_law}__support_ignored_n_20000")] = (
        f"law {_law}, the shipped reading with the declared support ignored, n = 20,000",
        f"must fail the 20,000 clause: some gap above {_MDT_GAP_LARGE[_law]}",
    )
    _mdt_cells[("ic_gap", f"{_law}__no_row_break_n_2000")] = (
        f"law {_law}, the reading with no row-wise break at the support edge, n = 2,000",
        f"must fail the 2,000 bound: median gap above {_MDT_GAP_SMALL[_law]}",
    )
for _law, _words in (("S", "law S"), ("Gscale", "law G under Scale(1.25)")):
    for _n, _draws in ((2000, 80), (20000, 30)):
        _mdt_cells[("ic_gap", f"{_law}__n_{_n}")] = (
            f"{_words}, the shipped density reading, {_draws} draws at n = {_n:,}",
            "none. The row is reported",
        )
_mdt_cells[("cluster_warning", "C__n_20000")] = (
    "law C at n = 20,000, the doses of the 30 ic_gap draws",
    "the helper warns on at least 26 of the 30 draws",
)
_mdt_cells[("cluster_warning", "GT__pooled")] = (
    "laws G and T at n = 2,000 and 20,000, the doses of the 220 ic_gap draws",
    "the helper warns on at most 6 of the 220 draws",
)
_mdt_cells[("cluster_warning", "C__gap_disabled_control")] = (
    "law C at n = 20,000, the helper with its gap rule disabled (every bin read as occupied)",
    "must fail the C clause: fewer than 26 of the 30 draws warn",
)
_mdt_cells[("cluster_warning", "GT__eager_control")] = (
    "laws G and T, an eager helper (an absolute gap test with min_rows = 1)",
    "must fail the G and T clause: more than 6 of the 220 draws warn",
)
STUDY_CELLS.update({(_MDT_SLUG, family, key): words for (family, key), words in _mdt_cells.items()})

#: ``variable-importance`` (X125): the step-down max-T adjustment of
#: ``rank_exposures`` on six laws of ten binary candidates and a three-level ``Z``, in sample
#: and with five folds. Mirrored from ``tests/studies/variable_importance.py`` and its law module,
#: which this module cannot import; ``tests/unit/test_variable_importance_design.py`` checks that
#: every declared scenario, estimand, family and cell has an entry here.
_VI_SLUG = "variable-importance"
_VI_LAWS = {
    "independent_null": "no candidate has an effect, and the candidates are independent given W",
    "independent_mixed": (
        "X1 to X3 raise the outcome log-odds by 0.6, X4 lowers it by 0.6 and Z raises it by 0.35 "
        "a level; the candidates are independent given W"
    ),
    "negative_pairs_null": (
        "no candidate has an effect; five candidate pairs are tied, giving test correlations "
        "near -0.51"
    ),
    "nulls_beside_signals": (
        "X1 to X3 raise the log-odds by 0.6 and X4 lowers it by 0.6; null pairs are tied, each "
        "signal is tied to a null, and Z to X1"
    ),
    "dobriban_like": (
        "X1 and X2 raise the log-odds by 0.36 and X3 and X4 by 0.65; the nulls are tied to each "
        "other negatively and to each signal positively (the Dobriban sign pattern)"
    ),
    "collinear_pair": (
        "X1 raises the log-odds by 0.6 and is tied to the null X2 (correlation near 0.9), a "
        "positivity stress; reported"
    ),
}
_VI_CONFIGURATIONS = {
    "in_sample": "TMLE with unpenalized logistic outcome and treatment models, in sample",
    "cross_fitted": "TMLE with unpenalized logistic outcome and treatment models, five folds",
}
_VI_ALPHAS = {"alpha05": 0.05, "alpha10": 0.10}
_VI_GATED = (
    "independent_null",
    "independent_mixed",
    "negative_pairs_null",
    "nulls_beside_signals",
    "dobriban_like",
)
_VI_COMPLETE_NULLS = ("independent_null", "negative_pairs_null")
_VI_ROWS = (*(f"X{j}" for j in range(1, 11)), "Z1", "Z2")
_VI_POWER = {
    "independent_mixed": ("X1", "X2", "X3", "X4", "Z2"),
    "nulls_beside_signals": ("X1", "X2", "X3", "X4"),
    "dobriban_like": ("X3", "X4"),
}
_VI_MODERATE = {
    "independent_mixed": ("Z1",),
    "dobriban_like": ("X1", "X2"),
    "collinear_pair": ("X1",),
}
_VI_PROCEDURES = {
    "bh": "Benjamini-Hochberg",
    "by": "Benjamini-Yekutieli",
    "max_t": "the step-down max-T",
}
_VI_REPORTED = "none. The row is reported"


def _vi_row_words(row: str) -> str:
    if row.startswith("Z"):
        return f"the ATE of Z at level {row[1]} against 0"
    return f"the ATE of {row}"


IMPLEMENTATIONS["cleverly-variable-importance"] = (
    "`cleverly` `rank_exposures` with the step-down max-T adjustment: one TMLE per "
    "candidate, LogisticRegression for both learners"
)
for _law, _law_words in _VI_LAWS.items():
    for _configuration, _configuration_words in _VI_CONFIGURATIONS.items():
        STUDY_SCENARIOS[(_VI_SLUG, f"{_law}__{_configuration}")] = (
            f"{_law_words}; {_configuration_words}, eleven candidates adjusted for W and each "
            "other, n = 4,000"
        )
for _row in _VI_ROWS:
    STUDY_ESTIMANDS[(_VI_SLUG, _row if not _row.startswith("Z") else f"Z:{_row[1]}")] = (
        f"{_vi_row_words(_row)}, adjusted for W and the other candidates"
    )
PROPERTIES.update(
    {
        "fwer_calibration": (
            "under a complete null, the step-down max-T's family-wise error rate reaches its level: "
            "the chance of any adjusted p-value at or below alpha"
        ),
        "family_wise_error": (
            "the step-down max-T keeps the family-wise error rate, the chance of any false "
            "rejection among the exact nulls, at or below its level"
        ),
        "false_discovery": (
            "the false discovery proportion of the Benjamini-Hochberg, Benjamini-Yekutieli and "
            "max-T rejections, reported only"
        ),
        "correlation_error": (
            "the distance between the estimated correlation of the rows and the exact one, "
            "reported only"
        ),
        "adjustment_witness": (
            "the rows of the run without adjustment for the other candidates, read against that "
            "run's own truths, reported only"
        ),
    }
)
_vi_cells: dict[tuple[str, str], tuple[str, str]] = {}
for _configuration, _configuration_words in _VI_CONFIGURATIONS.items():
    for _law, _law_words in _VI_LAWS.items():
        _where = f"law {_law}, {_configuration_words}, n = 4,000"
        for _label, _alpha in _VI_ALPHAS.items():
            _stem = f"{_law}__{_configuration}__{_label}"
            _band = f"{_alpha * 0.5:g} to {_alpha * 1.5:g}"
            if _law in _VI_COMPLETE_NULLS:
                _vi_cells[("fwer_calibration", _stem)] = (
                    f"{_where}: any max-T adjusted p-value at or below {_alpha:g}",
                    f"the 99% Clopper-Pearson interval inside {_band}",
                )
                _vi_cells[("family_wise_error", f"{_stem}__unadjusted")] = (
                    f"{_where}: any raw p-value at or below {_alpha:g}",
                    f"must fail: the lower 99% limit above {_alpha * 1.5:g}",
                )
                _vi_cells[("family_wise_error", f"{_stem}__shrunken_se")] = (
                    f"{_where}: each statistic divided by 0.8, then the step-down on the fit's own "
                    "draws",
                    f"must fail: the lower 99% limit above {_alpha * 1.5:g}",
                )
            elif _law in _VI_GATED:
                _vi_cells[("family_wise_error", _stem)] = (
                    f"{_where}: any max-T adjusted p-value of an exact null at or below {_alpha:g}",
                    f"the upper 99% limit at or below {_alpha * 1.5:g}",
                )
            else:
                _vi_cells[("family_wise_error", _stem)] = (
                    f"{_where}: any max-T adjusted p-value of an exact null at or below {_alpha:g}",
                    _VI_REPORTED,
                )
        for _row in _VI_POWER.get(_law, ()):
            _gated = not (_configuration == "cross_fitted" and _row.startswith("Z"))
            _vi_cells[("power", f"{_law}__{_configuration}__{_row}")] = (
                f"{_where}: {_vi_row_words(_row)} rejected by its max-T adjusted p-value at 0.05",
                "the lower 99% limit at or above 0.80"
                if _gated
                else "none. The three-level rows of a cross-fitted run have no support row, so "
                "the row is reported",
            )
        for _row in _VI_MODERATE.get(_law, ()):
            _vi_cells[("power", f"{_law}__{_configuration}__{_row}")] = (
                f"{_where}: {_vi_row_words(_row)} rejected by its max-T adjusted p-value at 0.05",
                _VI_REPORTED,
            )
        if _law in ("independent_mixed", "nulls_beside_signals"):
            _vi_cells[("power", f"{_law}__{_configuration}__X4__one_sided")] = (
                f"{_where}: the upper one-tail p-value of X4's statistic, whose effect is "
                "negative, then the step-down",
                "must fail: the upper 99% limit below 0.80",
            )
        for _procedure, _procedure_words in _VI_PROCEDURES.items():
            for _q in ("q05", "q10"):
                _vi_cells[("false_discovery", f"{_law}__{_configuration}__{_procedure}__{_q}")] = (
                    f"{_where}: the false discovery proportion of {_procedure_words} at "
                    f"q = {int(_q[1:]) / 100:g}",
                    _VI_REPORTED,
                )
        _vi_cells[("correlation_error", f"{_law}__{_configuration}")] = (
            f"{_where}: the Frobenius distance between the estimated and the exact correlation",
            _VI_REPORTED,
        )
    for _row in ("X1", "X5"):
        _label = f"{_row}_{_configuration}"
        _where = (
            f"law nulls_beside_signals, {_configuration_words}, n = 4,000: {_vi_row_words(_row)}"
        )
        _vi_cells[("interval_calibration", f"{_label}__correctly_specified")] = (
            _where,
            "SE ratio and coverage intervals both inside their calibration bands",
        )
        _vi_cells[("interval_calibration", f"{_label}__shrunken_se_control")] = (
            f"{_where}, each SE multiplied by 0.8",
            "the SE-ratio interval must fall below the calibration band",
        )
        _vi_cells[("interval_calibration", f"{_label}__noise_control")] = (
            f"{_where}, one exact-SD unit of independent noise added to each estimate",
            "the SE-ratio interval must fall below the calibration band",
        )
    for _row in _VI_ROWS:
        _vi_cells[("adjustment_witness", f"{_configuration}__{_row}")] = (
            f"law nulls_beside_signals, {_configuration_words}, adjusted for W only: "
            f"{_vi_row_words(_row)}, against that run's own truth",
            _VI_REPORTED,
        )
STUDY_CELLS.update({(_VI_SLUG, family, key): words for (family, key), words in _vi_cells.items()})

#: ``few-cluster-floor-tmle`` and ``few-cluster-floor-cross-fitted-ltmle`` (X54 parts (a) to
#: (c)): the interval floor of each fit family and the part (c) comparison of two small-sample
#: constructions with the shipped interval. Mirrored from ``tests/studies/few_cluster_floor_tmle.py``
#: and ``few_cluster_floor_ltmle.py``; a superset of their grids, so a cell either study publishes
#: has an entry, and a key ``clustered-few-cluster-tmle`` already describes keeps its text.
_FLOOR_TMLE_SLUG = "few-cluster-floor-tmle"
_FLOOR_LTMLE_SLUG = "few-cluster-floor-cross-fitted-ltmle"
STUDY_SCENARIOS[(_FLOOR_TMLE_SLUG, "floor_unequal_informative_j10")] = (
    "10 clusters of size uniform on 2 to 18 with the size in the outcome, an in-sample LTMLE on "
    "one node with parametric learners, the shipped report"
)
STUDY_SCENARIOS[(_FLOOR_LTMLE_SLUG, "floor_equal40_j10")] = (
    "10 clusters of 40 units on the end-of-study longitudinal law, an LTMLE with five "
    "whole-cluster folds capped at the cluster count and parametric learners, the shipped report"
)
PROPERTIES["few_cluster_candidate"] = (
    "a small-sample construction, Wang et al.'s inflation or the delete-one-cluster jackknife, "
    "is not worse than the shipped interval on the same draws, read from 2,000 draws per cell"
)
PROPERTIES["few_cluster_candidate_pooled"] = (
    "the same comparison pooled over every cell of one configuration from the count where the "
    "candidate could be admitted"
)
_FLOOR_FITS = {
    "tmle_in_sample_known": "in-sample TMLE, propensity declared known",
    "tmle_in_sample_estimated": "in-sample TMLE, propensity a main-terms GLM",
    "tmle_stacked_known": "stacked TMLE with min(5, J) folds, propensity declared known",
    "tmle_stacked_estimated": "stacked TMLE with min(5, J) folds, propensity a main-terms GLM",
    "tmle_stacked_d5_known": (
        "stacked TMLE with three pure-noise covariates added, propensity declared known"
    ),
    "tmle_stacked_d5_estimated": (
        "stacked TMLE with three pure-noise covariates added, propensity a main-terms GLM"
    ),
    "tmle_fold_evaluated_known": (
        "fold-evaluated TMLE with min(5, J // 2) folds, propensity declared known"
    ),
    "tmle_fold_evaluated_estimated": (
        "fold-evaluated TMLE with min(5, J // 2) folds, propensity a main-terms GLM"
    ),
    "drtmle_known": "cross-fitted DR-TMLE with foldwise reduced regressions, mechanism known",
    "ltmle_in_sample": "in-sample LTMLE on one node",
    "ltmle_cross_fitted": "LTMLE with five whole-cluster folds capped at J",
}
_FLOOR_SIZES = {
    "equal10": "clusters of 10 rows",
    "unequal_informative": "clusters of size uniform on 2 to 18, the size in the outcome",
    "equal40": "clusters of 40 units",
    "unequal40": "clusters of size uniform on 10 to 70",
}
_FLOOR_POSITIVE = (
    "the exact 99% lower end of all-draw coverage, withheld and lost draws counted as misses, "
    "at least 0.90, and bias inside the margin"
)
_FLOOR_ARMS = {
    "t_reference": ("the shipped interval, t with J - 2 degrees of freedom", _FLOOR_POSITIVE),
    "iid_t_control": (
        "the same point and t quantile with the IID row standard error",
        "on the shown draws, the 99% upper end of the paired ratio of mean IID SE to mean "
        "cluster SE below 0.80, and the positive arm's shown-only SE-ratio upper end at most 1.20",
    ),
    "normal_reference": (
        "the cluster standard error on the normal reference",
        _DIAGNOSTIC_REQUIRED,
    ),
    "t_j_minus_1_reference": (
        "the cluster standard error on t with J - 1 degrees of freedom",
        _DIAGNOSTIC_REQUIRED,
    ),
    "t_j_minus_2_reference": (
        "the fold-evaluated standard error on t with J - 2 degrees of freedom",
        _DIAGNOSTIC_REQUIRED,
    ),
    "wang_inflated": (
        "Wang et al.'s inflation J / (J - p) of the cluster variance on t with J - p degrees of "
        "freedom, every draw",
        _DIAGNOSTIC_REQUIRED,
    ),
}
_FLOOR_CANDIDATE_ARMS = {
    "wang_inflated": (
        "Wang et al.'s inflated interval on the first 2,000 draws",
        "the 99% lower end of the paired all-draw coverage gain over the shipped interval at "
        "least -0.03",
    ),
    "reference_for_wang_inflated": (
        "the shipped interval on the same 2,000 draws, the pair's reference",
        "read with its candidate: the pair's gain lower end at least -0.03",
    ),
    "cluster_jackknife": (
        "the delete-one-cluster jackknife interval on the first 2,000 draws",
        "the 99% lower end of the paired all-draw coverage gain over the shipped interval at "
        "least -0.03",
    ),
    "reference_for_cluster_jackknife": (
        "the shipped interval on the same 2,000 draws, the pair's reference",
        "read with its candidate: the pair's gain lower end at least -0.03",
    ),
}
for _floor_fit, _floor_fit_words in _FLOOR_FITS.items():
    for _floor_size, _floor_size_words in _FLOOR_SIZES.items():
        for _floor_j in (*range(3, 21), 30, 39):
            _floor_where = f"{_floor_fit_words}, {_floor_j} {_floor_size_words}"
            for _floor_arm, (_floor_words, _floor_required) in _FLOOR_ARMS.items():
                CELLS.setdefault(
                    (
                        "few_cluster_reference",
                        f"{_floor_fit}__{_floor_size}__j{_floor_j}__{_floor_arm}",
                    ),
                    (f"{_floor_where}: {_floor_words}", _floor_required),
                )
            for _floor_arm, (_floor_words, _floor_required) in _FLOOR_CANDIDATE_ARMS.items():
                CELLS[
                    (
                        "few_cluster_candidate",
                        f"{_floor_fit}__{_floor_size}__j{_floor_j}__{_floor_arm}",
                    )
                ] = (f"{_floor_where}: {_floor_words}", _floor_required)
    for _floor_candidate in ("wang_inflated", "cluster_jackknife"):
        CELLS[("few_cluster_candidate_pooled", f"{_floor_fit}__{_floor_candidate}")] = (
            f"{_floor_fit_words}: {_FLOOR_CANDIDATE_ARMS[_floor_candidate][0]}, pooled over every "
            "law and count from the candidate's admissibility count",
            "the 99% lower end of the pooled paired coverage gain at least -0.01",
        )

#: ``few-cluster-floor-stacked`` (X54 part (j)): the stacked family redeclared at the shipped
#: truncation bounds, with a fixed-bounds arm and the jackknife (C). Mirrored from
#: ``tests/studies/few_cluster_floor_stacked.py``.
_FLOOR_STACKED_SLUG = "few-cluster-floor-stacked"
STUDY_SCENARIOS[(_FLOOR_STACKED_SLUG, "floor_stacked_d5_estimated_unequal_informative_j10")] = (
    "10 clusters of size uniform on 2 to 18 with the size in the outcome, a stacked TMLE with "
    "five whole-cluster folds, three pure-noise covariates added and a main-terms GLM propensity "
    'truncated at g_bounds="auto", the shipped report'
)
_FLOOR_STACKED_FITS = {
    "stacked_known": "stacked TMLE with min(5, J) folds, propensity declared known",
    "stacked_estimated": (
        'stacked TMLE with min(5, J) folds, propensity a main-terms GLM at g_bounds="auto"'
    ),
    "stacked_d5_known": (
        "stacked TMLE with three pure-noise covariates added, propensity declared known"
    ),
    "stacked_d5_estimated": (
        "stacked TMLE with three pure-noise covariates added, propensity a main-terms GLM at "
        'g_bounds="auto"'
    ),
    "stacked_estimated_fixed_bounds": (
        "stacked TMLE with min(5, J) folds, propensity a main-terms GLM truncated at (0.01, 0.99)"
    ),
    "stacked_d5_estimated_fixed_bounds": (
        "stacked TMLE with three pure-noise covariates added, propensity a main-terms GLM "
        "truncated at (0.01, 0.99)"
    ),
}
for _stacked_fit, _stacked_fit_words in _FLOOR_STACKED_FITS.items():
    for _stacked_size in ("equal10", "unequal_informative"):
        for _stacked_j in (*range(4, 11), 15, 20, 30, 39):
            _stacked_where = f"{_stacked_fit_words}, {_stacked_j} {_FLOOR_SIZES[_stacked_size]}"
            for _stacked_arm, (_stacked_words, _stacked_required) in _FLOOR_ARMS.items():
                CELLS.setdefault(
                    (
                        "few_cluster_reference",
                        f"{_stacked_fit}__{_stacked_size}__j{_stacked_j}__{_stacked_arm}",
                    ),
                    (f"{_stacked_where}: {_stacked_words}", _stacked_required),
                )
            for _stacked_arm in ("cluster_jackknife", "reference_for_cluster_jackknife"):
                _stacked_words, _stacked_required = _FLOOR_CANDIDATE_ARMS[_stacked_arm]
                CELLS[
                    (
                        "few_cluster_candidate",
                        f"{_stacked_fit}__{_stacked_size}__j{_stacked_j}__{_stacked_arm}",
                    )
                ] = (f"{_stacked_where}: {_stacked_words}", _stacked_required)
    CELLS[("few_cluster_candidate_pooled", f"{_stacked_fit}__cluster_jackknife")] = (
        f"{_stacked_fit_words}: {_FLOOR_CANDIDATE_ARMS['cluster_jackknife'][0]}, pooled over "
        "every law and count from 10 clusters",
        "the 99% lower end of the pooled paired coverage gain at least -0.01",
    )

#: ``clustered-site-composition`` (X238): the reported interval when a tenth, half or all of the
#: clusters respond to treatment. Mirrored from ``tests/studies/clustered_site_composition.py``.
_SITES_SLUG = "clustered-site-composition"
STUDY_SCENARIOS[(_SITES_SLUG, "common_unequal_j52")] = (
    "52 clusters of 30 to 140 rows, half of which respond to treatment, an in-sample TMLE with "
    "logistic regressions, the reported interval"
)
_SITES_FITS = {"in_sample": "in-sample TMLE", "stacked": "stacked cross-fitted TMLE"}
_SITES_TARGETS = {
    "ate": "the ATE",
    "ey1": "the treated-arm mean",
    "ey0": "the untreated-arm mean",
}
_SITES_LAWS = {
    "rare": "a tenth of which respond to treatment",
    "common": "half of which respond to treatment",
    "constant": "all of which respond to treatment alike",
}
_SITES_SIZES = {"equal": "42 rows", "unequal": "30 to 140 rows"}
_SITES_POSITIVE = (
    "the exact 99% lower end of coverage at least 0.90 and bias inside 0.25 empirical SD"
)
_SITES_BAND = (
    ", the 99% SE-ratio interval inside 0.93 to 1.07 and the exact 99% coverage interval inside "
    "0.92 to 0.98"
)
for _site_fit, _site_fit_words in _SITES_FITS.items():
    for _site_target, _site_target_words in _SITES_TARGETS.items():
        for _site_law, _site_law_words in _SITES_LAWS.items():
            for _site_size, _site_size_words in _SITES_SIZES.items():
                for _site_j in (26, 52, 104) if _site_fit == "in_sample" else (26,):
                    _site_where = (
                        f"{_site_fit_words}, {_site_target_words}, {_site_j} clusters of "
                        f"{_site_size_words}, {_site_law_words}"
                    )
                    _site_cell = f"{_site_fit}-{_site_target}__{_site_law}_{_site_size}__j{_site_j}"
                    _site_band = _SITES_BAND if (_site_size, _site_j) == ("equal", 104) else ""
                    CELLS[("few_cluster_reference", f"{_site_cell}__reported_interval")] = (
                        f"{_site_where}: the reported interval",
                        _SITES_POSITIVE + _site_band,
                    )
                    if _site_target != "ey0" and _site_law != "constant":
                        CELLS[("few_cluster_reference", f"{_site_cell}__iid_control")] = (
                            f"{_site_where}: the same point and degrees of freedom with the IID "
                            "row standard error",
                            "the 99% upper end of the paired ratio of mean IID SE to mean cluster "
                            "SE below 0.80, and the positive arm's SE-ratio upper end at most 1.20",
                        )

#: ``few-cluster-arm-means`` and ``few-cluster-arm-means-cross-fitted-ltmle`` (X54 part (k)): the
#: two arm means of each floor family at every count, the contrast beside them. Mirrored from
#: ``tests/studies/few_cluster_arm_means.py`` and ``few_cluster_arm_means_ltmle.py``: a cell is
#: ``{fit}-{tag}__{law}__j{J}__{arm}``.
_ARM_MEANS_SLUG = "few-cluster-arm-means"
_ARM_MEANS_LTMLE_SLUG = "few-cluster-arm-means-cross-fitted-ltmle"
STUDY_SCENARIOS[(_ARM_MEANS_SLUG, "arm_means_equal10_arms_j20")] = (
    "20 clusters of 10 rows on the arm-mean law, where both arms carry the cluster latent, an "
    "in-sample TMLE with the propensity declared known and a main-terms GLM outcome, the shipped "
    "report"
)
STUDY_SCENARIOS[(_ARM_MEANS_LTMLE_SLUG, "arm_means_equal40_j10")] = (
    "10 clusters of 40 units on the end-of-study longitudinal law, an LTMLE with five "
    "whole-cluster folds capped at the cluster count and parametric learners, the shipped report"
)
_ARM_MEANS_SIZES = {
    **_FLOOR_SIZES,
    "equal10_arms": "clusters of 10 rows, both arms carrying the cluster latent",
    "unequal_arms": (
        "clusters of size uniform on 2 to 18, the size in the outcome, both arms carrying the "
        "cluster latent"
    ),
}
_ARM_MEANS_TAGS = {
    "ey1": "the treated-arm mean",
    "ey0": "the untreated-arm mean",
    "ate": "the ATE",
    "always": "the always-treat mean",
    "never": "the never-treat mean",
    "contrast": "the always-versus-never contrast",
}
_ARM_MEANS_ARMS = {
    **_FLOOR_ARMS,
    "t_j_minus_2_reference": (
        "the fold-evaluated standard error on t with J - 2 degrees of freedom",
        _DIAGNOSTIC_REQUIRED,
    ),
}
_ARM_MEANS_FITS = {
    **{name: words for name, words in _FLOOR_FITS.items() if name not in ("ltmle_cross_fitted",)},
    "ltmle_cross_fitted": "LTMLE with five whole-cluster folds capped at J",
}
for _am_fit, _am_fit_words in _ARM_MEANS_FITS.items():
    for _am_tag, _am_tag_words in _ARM_MEANS_TAGS.items():
        for _am_size, _am_size_words in _ARM_MEANS_SIZES.items():
            for _am_j in (*range(4, 21), 30, 39):
                _am_where = f"{_am_fit_words}, {_am_tag_words}, {_am_j} {_am_size_words}"
                for _am_arm, (_am_words, _am_required) in _ARM_MEANS_ARMS.items():
                    CELLS.setdefault(
                        (
                            "few_cluster_reference",
                            f"{_am_fit}-{_am_tag}__{_am_size}__j{_am_j}__{_am_arm}",
                        ),
                        (f"{_am_where}: {_am_words}", _am_required),
                    )

#: ``few-cluster-point-estimands`` (X54 part (l)): the primary of S-l1. Its property record holds
#: cell moments, and the evidence page lists its floor keys, not cells.
STUDY_SCENARIOS[("few-cluster-point-estimands", "point_estimands_unequal_share_j10")] = (
    "10 clusters of size uniform on 2 to 18, the size in the outcome, on the share law, whose "
    "cluster latent moves the treated arm's outcome against the untreated arm's, a stacked TMLE "
    "with the propensity estimated and grouped folds, the shipped report (a withheld interval "
    "counts as a miss)"
)

#: ``few-cluster-longitudinal-designs`` (X54 part (l)): the primary of S-l2, whose record holds
#: floor keys as S-l1's does.
_LONGITUDINAL_DESIGNS_SLUG = "few-cluster-longitudinal-designs"
STUDY_SCENARIOS[(_LONGITUDINAL_DESIGNS_SLUG, "longitudinal_designs_k2_l2_censored_end_j10")] = (
    "10 clusters of 40, two binary treatment nodes with censoring and an end-of-study outcome, "
    "whose cluster latent moves the outcome of the units treated first against the others, a "
    "cross-fitted LTMLE with the treatment and censoring mechanisms declared, the shipped report "
    "(a withheld interval counts as a miss)"
)
STUDY_ESTIMANDS[(_LONGITUDINAL_DESIGNS_SLUG, "ate_regimen[rule vs never]")] = (
    'difference in mean outcome between a plan that follows the covariates and "never treat"'
)

#: ``few-cluster-longitudinal-msm`` (X54 part (l)): the primary of S-l3, likewise.
_LONGITUDINAL_MSM_SLUG = "few-cluster-longitudinal-msm"
STUDY_SCENARIOS[(_LONGITUDINAL_MSM_SLUG, "longitudinal_msm_k2_l2_censored_end_j10")] = (
    "10 clusters of 40, two binary treatment nodes with censoring and an end-of-study outcome, "
    "whose cluster latent moves the outcome of the units treated first against the others, a "
    "cross-fitted LTMLE of a five-term identity-link working model over five treatment plans, with "
    "learners that return the true treatment and censoring probabilities, the shipped report (a "
    "withheld interval counts as a miss)"
)
STUDY_ESTIMANDS[(_LONGITUDINAL_MSM_SLUG, "msm_regimen[s]")] = (
    "slope of the mean outcome in the share of nodes a fixed plan treats, at a covariate of zero"
)

#: The one-node in-sample ``LTMLE`` primaries of ``clustered-few-cluster-tmle`` and
#: ``few-cluster-floor-tmle`` assign one treatment, so their plans read as one decision, not
#: as "both times" and "neither time" of the two-node panels (X54 implementation review m3).
for _one_node_slug in ("clustered-few-cluster-tmle", _FLOOR_TMLE_SLUG):
    STUDY_ESTIMANDS.update(
        {
            (_one_node_slug, "ey_regimen[always]"): "mean outcome under the plan treat",
            (_one_node_slug, "ey_regimen[never]"): "mean outcome under the plan do not treat",
            (_one_node_slug, "ate_regimen[always vs never]"): (
                'difference in mean outcome between the plans "treat" against "do not treat"'
            ),
        }
    )

#: ``few-cluster-adaptive-learners`` (X54 part (h)): the clustered interval on t with J - 2
#: degrees of freedom when every nuisance is fitted by the default learner library, at 10, 20
#: and 40 clusters. The cells and arms are those of
#: ``tests/studies/few_cluster_adaptive_learners.py``. The family name ``adaptive_learners`` is
#: shared with ``sequential-baselines``, so the cells are scoped to this study.
_FCAL_SLUG = "few-cluster-adaptive-learners"
STUDY_SCENARIOS[(_FCAL_SLUG, "equal10_j20_stacked")] = (
    "20 clusters of 10 rows with a cluster latent in the outcome, a stacked TMLE with five "
    "grouped folds and the default learner library for both nuisances, the shipped report"
)
_FCAL_LAWS = {
    "equal10": "clusters of 10 rows, a cluster latent in the outcome (L1)",
    "nonlinear10": "clusters of 10 rows, both nuisances nonlinear in W (L2)",
    "equal40": "clusters of 40 units on the end-of-study longitudinal law (L3)",
}
_FCAL_FITS = {
    "tmle_in_sample": "in-sample TMLE, the default learner library",
    "tmle_stacked": "stacked TMLE with five grouped folds, the default learner library",
    "glm_in_sample": "in-sample TMLE, main-terms logistic outcome and propensity",
    "glm_stacked": "stacked TMLE with five grouped folds, main-terms logistic nuisances",
    "interpolating_control": "in-sample TMLE, an unpruned tree outcome and a logistic propensity",
    "stacked_control": (
        "stacked TMLE whose out-of-fold outcome predictions come from an unpruned random forest "
        "fitted on the full sample"
    ),
    "ltmle_crossfit": "cross-fitted LTMLE with five folds, the default library for every node",
    "ltmle_glm": "cross-fitted LTMLE with five folds, a quasibinomial GLM for every node",
}
_FCAL_POSITIVE = (
    "the exact 99% lower end of all-draw coverage at least 0.90, bias inside 0.25 empirical SD, "
    "the 99% bootstrap lower end of the variance ratio at least 0.8649, and the exact 99% lower "
    "end of shown coverage at least 0.92"
)
_FCAL_ARMS = {
    "t_reference": "the shipped interval, t with J - 2 degrees of freedom",
    "iid_t_control": "the same point and t quantile with the IID row standard error",
    "wang_inflated": (
        "Wang et al.'s inflation J / (J - 2) of the cluster variance on t with J - 2 degrees of "
        "freedom"
    ),
    "glm_reference": "the shipped interval of the GLM fit on the same draws",
    "interpolating_control": "the shipped interval of the interpolating outcome fit",
    "stacked_control": "the shipped interval of the overfit out-of-fold outcome",
}
_FCAL_IID_REQUIRED = (
    "on the shown draws, the 99% upper end of the paired ratio of mean IID SE to mean cluster SE "
    "below 0.80, and the positive arm's shown-only SE-ratio upper end at most 1.20"
)
for _fcal_law, _fcal_counts in (("equal10", (10, 20, 40)), ("nonlinear10", (10, 20, 40))):
    for _fcal_fit in (
        "tmle_in_sample",
        "tmle_stacked",
        "glm_in_sample",
        "glm_stacked",
        "interpolating_control",
        "stacked_control",
    ):
        for _fcal_j in _fcal_counts:
            for _fcal_arm in _FCAL_ARMS:
                _fcal_gated = _fcal_fit == "tmle_stacked" and _fcal_arm in {
                    "t_reference",
                    "iid_t_control",
                }
                if _fcal_fit == "stacked_control" and _fcal_arm == "stacked_control":
                    _fcal_required = "the exact 99% upper end of all-draw coverage below 0.90"
                elif _fcal_gated and _fcal_arm == "t_reference":
                    _fcal_required = _FCAL_POSITIVE + (
                        ", and the exact 99% lower end of the paired all-draw coverage "
                        "difference to the GLM arm above -0.02"
                        if _fcal_law == "equal10"
                        else ""
                    )
                elif _fcal_gated:
                    _fcal_required = _FCAL_IID_REQUIRED
                else:
                    _fcal_required = _DIAGNOSTIC_REQUIRED
                STUDY_CELLS[
                    (
                        _FCAL_SLUG,
                        "adaptive_learners",
                        f"{_fcal_fit}__{_fcal_law}__j{_fcal_j}__{_fcal_arm}",
                    )
                ] = (
                    f"{_FCAL_FITS[_fcal_fit]}, {_fcal_j} {_FCAL_LAWS[_fcal_law]}: "
                    f"{_FCAL_ARMS[_fcal_arm]}",
                    _fcal_required,
                )
for _fcal_fit in ("ltmle_crossfit", "ltmle_glm"):
    for _fcal_arm in _FCAL_ARMS:
        if _fcal_fit == "ltmle_crossfit" and _fcal_arm == "t_reference":
            _fcal_required = _FCAL_POSITIVE
        elif _fcal_fit == "ltmle_crossfit" and _fcal_arm == "iid_t_control":
            _fcal_required = _FCAL_IID_REQUIRED
        else:
            _fcal_required = _DIAGNOSTIC_REQUIRED
        STUDY_CELLS[
            (_FCAL_SLUG, "adaptive_learners", f"{_fcal_fit}__equal40__j20__{_fcal_arm}")
        ] = (
            f"{_FCAL_FITS[_fcal_fit]}, 20 {_FCAL_LAWS['equal40']}: {_FCAL_ARMS[_fcal_arm]}",
            _fcal_required,
        )


#: ``point-shift-learned-density`` (X121 part b2): a point additive shift of a continuous dose
#: whose conditional density is learned on the binned density route, in sample and cross-fitted,
#: beside the exact density on the fit's grid. The law, arms and labels are those of
#: ``tests/studies/_point_shift_learned_density_law.py``.
_PSLD_SLUG = "point-shift-learned-density"
IMPLEMENTATIONS["cleverly-point-shift-learned-density"] = (
    "`cleverly` TMLE of a point additive shift on the density route, with the outcome learner "
    "degree-2 least squares and the arm the estimand names fitting the dose density"
)
STUDY_SCENARIOS[_PSLD_SLUG, "shift_law"] = (
    "the shift law of `make_shift_dose` (`shift_dgp()` at its defaults): three normal "
    "covariates, a normal dose whose mean depends on them, and a quadratic outcome, at n = 3,000"
)
_PSLD_ARMS = {
    "in_sample_learned": (
        "in sample, the density a regularized HistGradientBoostingClassifier on 40 core bins"
    ),
    "crossfit_learned": (
        "cross-fitted on three folds, the same learned density, and the outcome range declared "
        "from the law"
    ),
    "in_sample_oracle": "in sample, the exact density of the law on the fit's own grid",
}
_PSLD_PARAMETERS = {
    "ate_policy[+0.5 capped at 5 vs current practice]": (
        "mean outcome with each dose raised by 0.5 and capped at 5, minus the natural course"
    ),
    "ate_policy[+0.5 uncapped vs current practice]": (
        "mean outcome with each dose raised by 0.5, minus the natural course"
    ),
    "ate_policy[+1.0 uncapped vs current practice]": (
        "mean outcome with each dose raised by 1.0, minus the natural course"
    ),
    "ey_policy[current practice]": "mean outcome under the natural course",
    "ey_policy[+0.5 capped at 5]": "mean outcome with each dose raised by 0.5 and capped at 5",
    "ey_policy[+0.5 uncapped]": "mean outcome with each dose raised by 0.5",
    "ey_policy[+1.0 uncapped]": "mean outcome with each dose raised by 1.0",
}
STUDY_ESTIMANDS.update(
    {
        (_PSLD_SLUG, f"{arm}: {parameter}"): f"{words}; {_PSLD_ARMS[arm]}"
        for arm in _PSLD_ARMS
        for parameter, words in _PSLD_PARAMETERS.items()
    }
)
_PSLD_CONTRASTS = {
    "capped": "the +0.5 shift capped at 5",
    "uncapped": "the +0.5 shift",
    "one": "the +1.0 shift",
}
STUDY_CELLS.update(
    {
        **{
            (_PSLD_SLUG, "interval_calibration", f"crossfit_learned_{tag}__declared"): (
                f"the contrast of {words} against the natural course, cross-fitted with the "
                "learned density, on the shift law at n = 3,000",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for tag, words in _PSLD_CONTRASTS.items()
        },
        **{
            (_PSLD_SLUG, "interval_calibration", f"crossfit_learned_{tag}__shrunken_se_control"): (
                f"the same cross-fitted fit of {words}, its reported standard errors multiplied "
                "by 0.70",
                "the SE-ratio interval must fall below the calibration band",
            )
            for tag, words in _PSLD_CONTRASTS.items()
        },
        **{
            (_PSLD_SLUG, "interval_calibration", f"crossfit_learned_{tag}__noise_control"): (
                f"the same cross-fitted fit of {words}, with independent normal noise added to "
                "each estimate at a declared scale, the law's influence-curve SD over the square "
                "root of n",
                "the SE-ratio interval must fall below the calibration band",
            )
            for tag, words in _PSLD_CONTRASTS.items()
        },
    }
)


#: ``two-phase-tmle`` and its reporting record at n = 1,000 (X7 study S1): the augmented
#: two-phase TMLE on a shift family and a case-cohort family, with the sampling probability
#: declared, fitted by the correct logistic model or fitted by a shallow booster, beside the
#: reweighted and complete-case arms. Mirrored from ``tests/studies/two_phase_tmle.py`` and its
#: law module; ``tests/unit/test_two_phase_tmle_design.py`` checks that every declared
#: scenario, estimand, family and cell has an entry here.
_TP_SLUGS = {"two-phase-tmle": 4_000, "two-phase-tmle-small": 1_000}
_TP_FAMILIES = {
    "shift": (
        "the shift family: Hejazi et al. 2021's covariates, a normal dose and a logistic outcome, "
        "cases oversampled to a phase-two share of 0.30, the dose recorded on phase two only"
    ),
    "case_cohort": (
        "the case-cohort family: prevalence 0.15, every case sampled and controls sampled on W1 "
        "at a mean rate of 0.25, a confounder and the treatment recorded on phase two only"
    ),
}
_TP_TARGETS = {
    "shift": ("ey_policy[+0.5]", "mean outcome with each dose raised by 0.5"),
    "case_cohort": ("ate", "average treatment effect"),
}
_TP_ARMS = {
    "augmented_declared": "the augmented two-phase TMLE, the sampling probability declared",
    "augmented_parametric": (
        "the augmented two-phase TMLE, the sampling probability fitted by the correct logistic "
        "model"
    ),
    "augmented_booster": (
        "the augmented two-phase TMLE, the sampling probability fitted by a shallow regularized "
        "HistGradientBoostingClassifier"
    ),
    "reweighted_declared": (
        "the reweighted TMLE on the phase-two rows at fixed weights 1/pi, the probability declared"
    ),
    "reweighted_parametric": (
        "the reweighted TMLE at fixed weights from the correct logistic sampling fit"
    ),
    "reweighted_booster": "the reweighted TMLE at fixed weights from the booster's sampling fit",
    "complete_case": "the unweighted TMLE on the phase-two rows alone",
}
_TP_BAND = "SE ratio and coverage intervals both inside their calibration bands"
_TP_BELOW = "the SE-ratio interval must fall below the calibration band"
IMPLEMENTATIONS["cleverly-two-phase-tmle"] = (
    "`cleverly` TMLE with `TwoPhase` sampling: logistic outcome model, the known dose density "
    "or a logistic treatment model, and a degree-2 least-squares phase-one regression"
)
IMPLEMENTATIONS["txshift"] = (
    "R `txshift` 0.4.0 IPCW-augmented TMLE, given the arm's sampling probability and the law's "
    "dose density, with a logistic outcome model and the same degree-2 phase-one basis"
)
for _tp_slug, _tp_n in _TP_SLUGS.items():
    for _tp_family, _tp_family_words in _TP_FAMILIES.items():
        STUDY_SCENARIOS[(_tp_slug, _tp_family)] = f"{_tp_family_words}, a cohort of n = {_tp_n:,}"
        _tp_target, _tp_target_words = _TP_TARGETS[_tp_family]
        for _tp_arm in ("augmented_declared", "augmented_parametric", "augmented_booster"):
            STUDY_ESTIMANDS[(_tp_slug, f"{_tp_arm}: {_tp_target}")] = (
                f"{_tp_target_words}; {_TP_ARMS[_tp_arm]}"
            )
        STUDY_ESTIMANDS[(_tp_slug, f"reweighted_declared: {_tp_target}")] = (
            f"{_tp_target_words}; {_TP_ARMS['reweighted_declared']}"
        )
PROPERTIES["design_bias"] = (
    "an arm that ignores or misreads the sampling design is biased for the full-data target: "
    "its standardized-bias interval lies wholly outside the margin"
)
_tp_cells: dict[tuple[str, str], tuple[str, str]] = {}
for _tp_family, _tp_family_words in _TP_FAMILIES.items():
    _tp_target_words = _TP_TARGETS[_tp_family][1]
    _tp_where = f"the {_tp_target_words} on the {_tp_family.replace('_', '-')} family, n = 4,000"
    for _tp_arm in (
        "augmented_declared",
        "augmented_parametric",
        "augmented_booster",
        "reweighted_declared",
    ):
        _tp_stem = f"{_tp_arm}_{_tp_family}"
        _tp_cells[("interval_calibration", f"{_tp_stem}__gated")] = (
            f"{_tp_where}: {_TP_ARMS[_tp_arm]}",
            _TP_BAND,
        )
        _tp_cells[("interval_calibration", f"{_tp_stem}__shrunken_se_control")] = (
            f"{_tp_where}: {_TP_ARMS[_tp_arm]}, each SE multiplied by 0.70",
            _TP_BELOW,
        )
        _tp_cells[("interval_calibration", f"{_tp_stem}__noise_control")] = (
            f"{_tp_where}: {_TP_ARMS[_tp_arm]}, independent noise at the SD of the law's "
            "influence curve added to each estimate",
            _TP_BELOW,
        )
    _tp_cells[("design_bias", f"complete_case_{_tp_family}__control")] = (
        f"{_tp_where}: {_TP_ARMS['complete_case']}, read against the full-data truth",
        "must fail: the standardized-bias interval wholly outside the margin",
    )
_tp_cells[("interval_calibration", "reweighted_parametric_shift__inflated_se_control")] = (
    "the mean outcome with each dose raised by 0.5 on the shift family, n = 4,000: "
    f"{_TP_ARMS['reweighted_parametric']}, which omits the projection on the sampling scores "
    "(exact SE ratio 1.528)",
    "the SE-ratio interval must fall above the calibration band",
)
_tp_cells[("interval_calibration", "reweighted_parametric_case_cohort__reported")] = (
    "the average treatment effect on the case-cohort family, n = 4,000: "
    f"{_TP_ARMS['reweighted_parametric']} (exact SE ratio 1.018)",
    "none. The row is reported",
)
_tp_cells[("design_bias", "reweighted_booster_shift__control")] = (
    "the mean outcome with each dose raised by 0.5 on the shift family, n = 4,000: "
    f"{_TP_ARMS['reweighted_booster']}, read against the full-data truth",
    "must fail: the standardized-bias interval wholly outside the margin",
)
_tp_cells[("interval_calibration", "reweighted_booster_case_cohort__reported")] = (
    "the average treatment effect on the case-cohort family, n = 4,000: "
    f"{_TP_ARMS['reweighted_booster']}",
    "none. The row is reported",
)
STUDY_CELLS.update(
    {("two-phase-tmle", family, key): words for (family, key), words in _tp_cells.items()}
)

#: ``case-control-known-prevalence`` and its reporting record at 500 cases (X7 study S2): the
#: case-control TMLE with a known prevalence in design I (independent case and control
#: samples) and design II (controls matched to each case on a band of W1), beside the
#: i.i.d.-row, unweighted and misweighted arms. Mirrored from
#: ``tests/studies/case_control_known_prevalence.py`` and its law module;
#: ``tests/unit/test_case_control_known_prevalence_design.py`` checks that every declared
#: scenario, estimand, family and cell has an entry here.
_CC_SLUGS = {"case-control-known-prevalence": 2_000, "case-control-known-prevalence-small": 500}
_CC_DESIGNS = {
    "design_i_j1": "design I: independent samples of cases and of one control per case",
    "design_i_j3": "design I: independent samples of cases and of three controls per case",
    "design_ii_j2": "design II: two controls matched to each case on M, a band of W1",
}
_CC_TARGETS = {
    "ey1": "mean outcome under treatment",
    "ey0": "mean outcome under no treatment",
    "ate": "average treatment effect",
    "rr": "risk ratio, on the log scale",
}
_CC_PRIMARY = {
    "I": "the case-control TMLE at the known prevalence 0.10, the stratified variance",
    "II": "the case-control TMLE at the known prevalence given M, the matched set as the unit",
}
_CC_POPULATION = (
    "a logistic population with prevalence 0.10, a binary treatment, two covariates and M, a "
    "three-level band of W1"
)
IMPLEMENTATIONS["cleverly-case-control"] = (
    "`cleverly` TMLE with `CaseControl` sampling at a declared prevalence: logistic outcome and "
    "treatment models on W1, W2 and the band's indicators"
)
for _cc_slug, _cc_n in _CC_SLUGS.items():
    for _cc_design, _cc_design_words in _CC_DESIGNS.items():
        STUDY_SCENARIOS[(_cc_slug, _cc_design)] = (
            f"{_CC_POPULATION}; {_cc_design_words}, {_cc_n:,} cases"
        )
    for _cc_target, _cc_target_words in _CC_TARGETS.items():
        STUDY_ESTIMANDS[(_cc_slug, f"case_control: {_cc_target}")] = (
            f"{_cc_target_words}; the case-control TMLE at the known prevalence"
        )
_cc_cells: dict[tuple[str, str], tuple[str, str]] = {}
for _cc_design, _cc_design_words in _CC_DESIGNS.items():
    _cc_kind = "II" if _cc_design.startswith("design_ii") else "I"
    for _cc_target, _cc_target_words in _CC_TARGETS.items():
        _cc_where = f"the {_cc_target_words} in {_cc_design_words}, 2,000 cases"
        _cc_stem = f"case_control_{_cc_design}_{_cc_target}"
        _cc_cells[("interval_calibration", f"{_cc_stem}__gated")] = (
            f"{_cc_where}: {_CC_PRIMARY[_cc_kind]}",
            _TP_BAND,
        )
        _cc_cells[("interval_calibration", f"{_cc_stem}__shrunken_se_control")] = (
            f"{_cc_where}: the primary fit, each SE multiplied by 0.70",
            _TP_BELOW,
        )
        _cc_cells[("interval_calibration", f"{_cc_stem}__noise_control")] = (
            f"{_cc_where}: the primary fit, one SD of the set curve of independent noise added "
            "to each estimate",
            _TP_BELOW,
        )
        if _cc_kind == "I":
            _cc_iid = (
                f"{_cc_where}: the same fit at the same weights held as fixed probability "
                "weights, with the i.i.d.-row variance"
            )
            if _cc_target in ("ey1", "ey0"):
                _cc_cells[
                    (
                        "interval_calibration",
                        f"iid_rows_{_cc_design}_{_cc_target}__inflated_se_control",
                    )
                ] = (
                    _cc_iid,
                    "the SE-ratio interval must fall above the calibration band",
                )
            else:
                _cc_cells[
                    ("interval_calibration", f"iid_rows_{_cc_design}_{_cc_target}__reported")
                ] = (
                    _cc_iid,
                    "none. The row is reported",
                )
            _cc_cells[("design_bias", f"unweighted_{_cc_design}_{_cc_target}__control")] = (
                f"{_cc_where}: the unweighted TMLE, which ignores the design, read against the "
                "population truth",
                "must fail: the standardized-bias interval wholly outside the margin",
            )
        else:
            _cc_cells[
                ("interval_calibration", f"own_weights_iid_{_cc_design}_{_cc_target}__reported")
            ] = (
                f"{_cc_where}: the primary's fit at its own weights held as fixed probability "
                "weights, reading the rows of a matched set as independent",
                "none. The row is reported",
            )
            _cc_cells[("design_bias", f"design_i_weights_{_cc_design}_{_cc_target}__control")] = (
                f"{_cc_where}: the matched sample weighted as a design-I sample, read against "
                "the population truth",
                "must fail: the standardized-bias interval wholly outside the margin",
            )
STUDY_CELLS.update(
    {
        ("case-control-known-prevalence", family, key): words
        for (family, key), words in _cc_cells.items()
    }
)
#: ``mediation-static`` (X5): the static interventional and natural mediation effects of
#: ``MediationTMLE``, cross-fitted on ten folds at n = 2,000.  The laws, the wrong nuisance
#: versions and the cells are those of ``tests/studies/mediation_static.py`` and
#: ``tests/studies/_mediation_static_law.py``, which this module does not import.
_MED_SLUG = "mediation-static"
IMPLEMENTATIONS["cleverly-mediation-static"] = (
    "`cleverly` `MediationTMLE`, cross-fitted on ten folds, with every nuisance correctly specified"
)
_MED_LAWS = {
    "S": (
        "law S: three baseline covariates, a binary treatment, a binary mediator-outcome "
        "confounder Z, a binary and a normal mediator and a binary outcome"
    ),
    "Sv": "law S with Z removed from the normal mediator's mean",
    "S0": "law S with every Z term removed, so the natural effects are identified",
    "S_cont": "law S with a beta outcome of the same mean, a bounded continuous outcome",
    "null": "law S with the treatment removed from Z and both mediators, so iie is zero",
}
STUDY_SCENARIOS.update(
    {
        (_MED_SLUG, "S"): _MED_LAWS["S"] + ", at n = 2,000",
        (_MED_SLUG, "S0"): _MED_LAWS["S0"] + ", at n = 2,000",
    }
)
_MED_PARAMETERS = {
    "theta11": "mean outcome with treatment set to 1 and the mediators drawn as under treatment 1",
    "theta10": (
        "mean outcome with treatment set to 1 and the mediators drawn as under treatment 0"
    ),
    "theta00": "mean outcome with treatment set to 0 and the mediators drawn as under treatment 0",
    "ide": "interventional direct effect, theta(1,0) minus theta(0,0)",
    "iie": "interventional indirect effect, theta(1,1) minus theta(1,0)",
    "ite": "interventional total effect, theta(1,1) minus theta(0,0)",
    "nde": "natural direct effect, theta(1,0) minus theta(0,0)",
    "nie": "natural indirect effect, theta(1,1) minus theta(1,0)",
    "nte": "natural total effect, theta(1,1) minus theta(0,0)",
    "ide_rr": "log of theta(1,0) over theta(0,0), the interventional direct effect as a ratio",
    "iie_rr": "log of theta(1,1) over theta(1,0), the interventional indirect effect as a ratio",
    "ite_rr": "log of theta(1,1) over theta(0,0), the interventional total effect as a ratio",
}
STUDY_ESTIMANDS.update(
    {(_MED_SLUG, key): words for key, words in _MED_PARAMETERS.items() if not key.endswith("_rr")}
)
PROPERTIES.update(
    {
        "mediation_robustness": (
            "the mediation TMLE stays consistent when a declared nuisance is wrong in a way the "
            "multiple robustness of the efficient influence function allows, and is biased in "
            "the predicted direction when two nuisances are wrong together and theory says it "
            "fails"
        ),
        "mediation_robustness_reading": (
            "robustness cells and effects read against their predicted large-n limit, with no "
            "verdict"
        ),
        "submodel_witness": (
            "the weighted per-block targeting submodel calibrates the indirect-effect interval, "
            "and the pooled multi-column submodel it replaced does not, on the same draws"
        ),
        "calibration_reading": (
            "interval calibration of law S at n = 8,000, read against its prediction with no "
            "verdict"
        ),
    }
)
#: The declared wrong version of each nuisance (plan X5 5.3).  g is P(A | W), q is P(Z | A, W),
#: h is P(A | M, W), r is P(Z | A, M, W), b is E[Y | A, Z, M, W], and p names the two
#: pseudo-regressions u and v that the pseudo-learner slot fits.
_MED_VERSIONS = {
    "g1": "g perturbed to logit g - 2 W1 W2",
    "g2": "g a logistic GLM without W1",
    "q1": "q perturbed to logit q - 1.5 (2A - 1)",
    "q2": "q perturbed to logit q + 2 (2A - 1)",
    "q3": "q perturbed to logit q - 3 (2A - 1) W1",
    "h1": "h a logistic GLM of A on W only",
    "h2": "h a logistic GLM without M1",
    "r1": "r perturbed to logit r + 1.5 (2 M1 - 1)",
    "b1": "b perturbed to logit b + 2 (Z - 0.5) W1",
    "b2": "b a logistic GLM on A, Z and W only",
    "b3": "b a logistic GLM without M2 and A M2",
    "b4": "b perturbed to logit b + (M2 - 0.7) W1",
    "p1": "intercept-only pseudo-regressions",
    "p2": "main-effects pseudo-regressions, linear in A, W1, W2 and W3",
    "L1u": "u fitted by the supplement's Lemma-1 regression",
}
#: The large-n limit of each must-fail and reading cell, (direct, indirect, total) in efficient
#: SD at n = 2,000, mirrored from ``mediation_static.LIMITS``; a cell not listed has limit 0.
_MED_LIMITS = {
    "S": {
        "g2+b1": (0.33, -0.44, 0.08),
        "g2+p1": (0.01, 1.82, 1.48),
        "q1+b1": (-2.17, 0.18, -2.68),
        "h1+b2": (3.64, -5.90, -0.00),
        "r1+b2": (-0.55, 1.59, 0.56),
        "g1+q3": (0.20, -0.09, 0.18),
        "h2+b3": (-0.21, 0.35, -0.00),
        "q3+L1u": (-0.02, 0.03, -0.00),
        "g1+b1": (-0.13, 0.14, -0.06),
        "q3+p1": (0.12, 0.09, 0.22),
    },
    "S0": {
        "g2+b4": (-0.05, 1.22, 0.64),
        "g2+p1": (-0.07, 2.52, 1.36),
        "h1+b2": (4.40, -8.33, -0.00),
        "h2+b3": (-0.34, 0.65, 0.00),
        "g1+b4": (-0.01, 0.28, 0.15),
    },
}
_MED_EFFECTS = {"S": ("ide", "iie", "ite"), "S0": ("nde", "nie", "nte")}
#: The cells of each robustness family, as published by the declared run.
_MED_ROBUSTNESS = {
    "S": (
        "g1", "g2", "q1", "q2", "q3", "h1", "h2", "r1", "b1", "b2", "b3", "p1", "p2",
        "g1+h1", "g1+r1", "q1+h1", "q1+r1", "q3+h1", "q3+r1", "h1+r1", "h1+p1", "r1+p1",
        "b1+p1", "b2+p2", "g2+b1", "g2+p1", "q1+b1", "h1+b2", "r1+b2", "g1+q3", "h2+b3",
        "q3+L1u", "g1+b1", "q3+p1",
    ),
    "S0": (
        "g1", "g2", "h1", "h2", "b2", "b3", "b4", "p1", "p2", "g1+h1", "h1+p1", "b2+p2",
        "b4+p1", "g2+b4", "g2+p1", "h1+b2", "h2+b3", "g1+b4",
    ),
}  # fmt: skip
_MED_LABELS = {
    "S": ("theta11", "theta10", "theta00", "ide", "iie", "ite", "ide_rr", "iie_rr", "ite_rr"),
    "Sv": ("theta11", "theta10", "theta00", "ide", "iie", "ite"),
    "S0": ("theta11", "theta10", "theta00", "nde", "nie", "nte"),
    "S_cont": ("theta11", "theta10", "theta00", "ide", "iie", "ite"),
}
_MED_CORRECT = "every nuisance correctly specified"
_MED_SHORT = {name: f"law {name.replace('_', '-')}" for name in _MED_LAWS}


def _med_versions(cell: str) -> str:
    return " and ".join(_MED_VERSIONS[part] for part in cell.split("+"))


def _med_robustness(name: str, cell: str, effect: str, role: str) -> tuple[str, str]:
    effects = _MED_EFFECTS[name]
    limit = _MED_LIMITS[name].get(cell, (0.0, 0.0, 0.0))[effects.index(effect)]
    tested = (
        f"{_MED_PARAMETERS[effect]} on {_MED_SHORT[name]}, with {_med_versions(cell)}; "
        f"large-n limit {limit:+.2f} efficient SD"
    )
    if role == "positive":
        return tested, "bias interval inside the equivalence margin of 0.25 own SD"
    if role == "control":
        side = "above" if limit > 0 else "below"
        return tested, f"bias interval must fall entirely outside the margin, {side} zero"
    return tested, "none. The row is read against its prediction and states no verdict"


STUDY_CELLS.update(
    {
        **{
            (_MED_SLUG, "interval_calibration", f"{name}_{label}__correctly_specified"): (
                f"{_MED_PARAMETERS[label]} on {_MED_SHORT[name]}, at n = 2,000, with {_MED_CORRECT}",
                CELLS["interval_calibration", "correctly_specified"][1],
            )
            for name, labels in _MED_LABELS.items()
            for label in labels
        },
        **{
            (_MED_SLUG, "interval_calibration", f"{name}_{label}__shrunken_se_control"): (
                f"the same fit of {_MED_PARAMETERS[label]} on {_MED_SHORT[name]}, its reported "
                "standard errors multiplied by 0.70",
                CELLS["interval_calibration", "shrunken_se_control"][1],
            )
            for name, labels in _MED_LABELS.items()
            for label in labels
        },
        **{
            (_MED_SLUG, "interval_calibration", f"{name}_{label}__noise_control"): (
                f"the same fit of {_MED_PARAMETERS[label]} on {_MED_SHORT[name]}, with independent "
                "normal noise of one efficient SD added to each estimate",
                "the SE-ratio interval must fall below the calibration band",
            )
            for name, labels in _MED_LABELS.items()
            for label in labels
        },
        **{
            (_MED_SLUG, "calibration_reading", f"S_{label}__n_8000"): (
                f"{_MED_PARAMETERS[label]} on law S, at n = 8,000, with {_MED_CORRECT}",
                "none. The row is read against its prediction and states no verdict",
            )
            for label in _MED_LABELS["S"]
        },
        **{
            (_MED_SLUG, "root_n_and_efficiency", f"S_{effect}__n_{size}"): (
                f"{_MED_PARAMETERS[effect]} on law S: bias, coverage and SE calibration at "
                f"n = {size:,}",
                cell(
                    "root_n_and_efficiency",
                    f"n_{size}",
                    role="control" if size == 500 else "positive",
                )[1],
            )
            for effect in _MED_EFFECTS["S"]
            for size in (500, 2000, 8000)
        },
        **{
            (_MED_SLUG, "root_n_rate", f"S_{effect}__{kind}"): (
                f"{_MED_PARAMETERS[effect]} on law S: {CELLS['root_n_rate', kind][0]}",
                CELLS["root_n_rate", kind][1],
            )
            for effect in _MED_EFFECTS["S"]
            for kind in ("empirical_sd", "reported_se")
        },
        **{
            (_MED_SLUG, "type_i_error", f"{law}_{effect}__sharp_null"): (
                f"{_MED_PARAMETERS[effect]} on {words}, which is zero",
                CELLS["type_i_error", "sharp_null"][1],
            )
            for law, effect, words in (
                ("null_iie", "iie", _MED_LAWS["null"]),
                (
                    "null_ide",
                    "ide",
                    "law S with the treatment removed from Z and from the outcome, so ide is zero",
                ),
            )
        },
        **{
            (_MED_SLUG, "power", f"{name}_{effect}__alternative"): (
                f"{_MED_PARAMETERS[effect]} on {_MED_SHORT[name]}, which is not zero",
                CELLS["power", "alternative"][1],
            )
            for name, effects in (("S", ("ide", "iie")), ("S0", ("nde", "nie")))
            for effect in effects
        },
        **{
            (_MED_SLUG, "targeting_necessity", f"{name}_{effect}__{arm}"): (
                f"{_MED_PARAMETERS[effect]} on {_MED_SHORT[name]} with {_MED_VERSIONS['b3']}: "
                + (
                    "the targeted estimate"
                    if arm == "targeted"
                    else "the untargeted plug-in on the same folds and initial fits"
                ),
                CELLS["targeting_necessity", arm][1],
            )
            for name, effects in (("S", ("ide", "iie")), ("S0", ("nde", "nie")))
            for effect in effects
            for arm in ("targeted", "untargeted")
        },
        (_MED_SLUG, "submodel_witness", "S_iie__shipped"): (
            "interventional indirect effect on law S with oracle h and r, targeted with the "
            "shipped weighted per-block submodel",
            "coverage interval inside the calibration band",
        ),
        (_MED_SLUG, "submodel_witness", "S_iie__pooled"): (
            "the same fits re-targeted with the pooled multi-column submodel",
            "coverage interval not inside the calibration band, with coverage below the shipped "
            "arm's",
        ),
    }
)
#: The gated must-fail controls, ``(law, cell, effect)``, mirrored from
#: ``mediation_static.MUST_FAIL`` less the cells the engine pilot demoted to readings.
_MED_CONTROLS = frozenset(
    {
        ("S", "g2+p1", "iie"),
        ("S", "q1+b1", "ide"),
        ("S", "h1+b2", "ide"),
        ("S", "r1+b2", "iie"),
        ("S0", "g2+b4", "nie"),
        ("S0", "g2+p1", "nie"),
        ("S0", "h1+b2", "nde"),
        ("S0", "h2+b3", "nie"),
    }
)
for _med_name, _med_cells in _MED_ROBUSTNESS.items():
    for _med_cell in _med_cells:
        for _med_effect in _MED_EFFECTS[_med_name]:
            _med_key = f"{_med_name}_{_med_cell}__{_med_effect}"
            _med_gated = (
                "control" if (_med_name, _med_cell, _med_effect) in _MED_CONTROLS else "positive"
            )
            STUDY_CELLS[_MED_SLUG, "mediation_robustness", _med_key] = _med_robustness(
                _med_name, _med_cell, _med_effect, _med_gated
            )
            STUDY_CELLS[_MED_SLUG, "mediation_robustness_reading", _med_key] = _med_robustness(
                _med_name, _med_cell, _med_effect, "diagnostic"
            )


#: ``mediation-incremental`` (X5): the incremental (IPSI) mediation effects of ``MediationTMLE``
#: at the treatment-odds multipliers 0.5 and 2 in one fit, cross-fitted on ten folds at
#: n = 2,000, on laws S and S0, with the wrong nuisance versions of ``mediation-static``.  The
#: cells, limits and roles are those of ``tests/studies/mediation_incremental.py``, which this
#: module does not import.  ``mediation-incremental-slow-g`` publishes the same estimator on law
#: S under a slowly learned treatment model (``tests/studies/mediation_incremental_slow_g.py``).
def _mediation_incremental_text() -> None:
    slug = "mediation-incremental"
    slow = "mediation-incremental-slow-g"
    IMPLEMENTATIONS["cleverly-mediation-incremental"] = (
        "`cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, "
        "with every nuisance correctly specified"
    )
    IMPLEMENTATIONS["cleverly-mediation-incremental-slow-g"] = (
        "`cleverly` `MediationTMLE` with `functional='incremental'`, cross-fitted on ten folds, "
        "with the treatment model learned slowly along a declared direction and every other "
        "nuisance correctly specified"
    )
    laws = {"S": _MED_LAWS["S"], "S0": _MED_LAWS["S0"]}
    STUDY_SCENARIOS.update({(slug, name): words + ", at n = 2,000" for name, words in laws.items()})
    STUDY_SCENARIOS[(slow, "S")] = (
        _MED_LAWS["S"] + ", at n = 2,000, with the treatment model at "
        "expit(logit g - t 2 W1 W2), t = 0.84 (n / 500)^(-1/3)"
    )
    parameters: dict[str, str] = {
        "theta_nat": "mean outcome under the observed treatment mechanism, theta(1,0)",
    }
    for delta in ("0.5", "2"):
        shift = f"the treatment odds multiplied by {delta}"
        parameters.update(
            {
                f"theta_x{delta}": (
                    f"mean outcome with {shift} and the mediators drawn under the shifted "
                    f"treatment, theta(1,{delta})"
                ),
                f"theta_x{delta}_natm": (
                    f"mean outcome with {shift} and the mediators drawn as under the observed "
                    f"treatment mechanism, theta(2,{delta})"
                ),
                f"de_x{delta}": (
                    f"incremental direct effect of {shift}, theta(2,{delta}) minus theta(1,0)"
                ),
                f"ie_x{delta}": (
                    f"incremental indirect effect of {shift}, theta(1,{delta}) minus "
                    f"theta(2,{delta})"
                ),
                f"te_x{delta}": (
                    f"incremental total effect of {shift}, theta(1,{delta}) minus theta(1,0)"
                ),
            }
        )
    STUDY_ESTIMANDS.update({(slug, key): words for key, words in parameters.items()})
    STUDY_ESTIMANDS.update(
        {(slow, key): words for key, words in parameters.items() if not key.startswith("theta")}
    )
    PROPERTIES.update(
        {
            "g_targeting_necessity": (
                "the treatment-model tilt of the incremental TMLE is needed: with a wrong "
                "treatment model, the same fits re-targeted without it are biased on the side "
                "of their large-n limit"
            ),
            "g_targeting_necessity_reading": (
                "the incremental TMLE with a wrong treatment model, with and without its "
                "treatment-model tilt, and the paired displacement between them, read with no "
                "verdict"
            ),
            "slow_g_coverage": (
                "interval coverage of the incremental effects when the treatment model is "
                "learned slowly along a declared direction, at n = 500, 2,000 and 8,000"
            ),
        }
    )
    shorts = tuple(parameters)
    effects = ("de_x0.5", "ie_x0.5", "te_x0.5", "de_x2", "ie_x2", "te_x2")
    reading = "none. The row is read against its prediction and states no verdict"
    correct = _MED_CORRECT
    # The large-n limit of each must-fail and reading cell, in efficient SD at n = 2,000 on
    # ``effects``, mirrored from ``mediation_incremental.LIMITS``; a cell not listed has limit 0.
    limits = {
        "S": {
            "q1+b1": (1.45, 0.19, 2.84, -1.65, 0.23, -2.93),
            "r1+b1": (0.35, -0.21, 0.29, 0.05, -0.31, -0.43),
            "g1+p1": (-0.11, -0.91, -1.60, 0.17, 0.79, 1.67),
            "h1+b2": (-1.77, 2.01, 0.00, 2.78, -3.32, -0.00),
            "q1+p1": (-0.98, 0.95, -0.25, -0.91, 0.80, -0.47),
            "g2+b3": (-0.14, 0.02, -0.21, 0.01, 0.14, 0.26),
            "g1+b1": (-0.10, -0.03, -0.23, 0.05, 0.10, 0.28),
            "g1+q1": (-0.01, -0.01, -0.04, 0.01, 0.01, 0.03),
            "g1": (-0.03, -0.02, -0.08, 0.03, 0.02, 0.08),
            "g1+h1": (-0.03, -0.02, -0.08, 0.03, 0.02, 0.08),
            "g1+r1": (-0.03, -0.02, -0.08, 0.03, 0.02, 0.08),
            "g2": (-0.01, -0.01, -0.04, 0.01, 0.01, 0.03),
        },
        "S0": {
            "g1+p1": (-0.26, -0.94, -1.41, 0.02, 1.34, 1.55),
            "h1+b2": (-1.47, 1.94, -0.00, 4.26, -5.38, -0.00),
            "g1+b4": (-0.07, -0.10, -0.20, 0.06, 0.12, 0.23),
            "g2+b3": (-0.11, 0.05, -0.11, -0.01, 0.18, 0.19),
            "g1": (-0.03, -0.03, -0.08, 0.03, 0.03, 0.08),
            "g1+h1": (-0.03, -0.03, -0.08, 0.03, 0.03, 0.08),
        },
    }
    # The gated must-fail controls, ``(law, cell, effect)``, mirrored from
    # ``mediation_incremental.MUST_FAIL``; the one consistent row the pilot reads, mirrored from
    # ``mediation_incremental.PILOT_READINGS``.
    controls = {
        ("S", "q1+b1", "te_x2"),
        ("S", "g1+p1", "te_x2"),
        ("S", "h1+b2", "de_x2"),
        ("S", "q1+p1", "de_x2"),
        ("S0", "g1+p1", "te_x2"),
        ("S0", "h1+b2", "de_x2"),
    }
    read_consistent = {("S", "q2", "te_x0.5")}
    consistent = {
        "S": (
            "q1", "q2", "h1", "h2", "r1", "b1", "b2", "b3", "p1", "p2", "q1+h1", "q1+r1",
            "h1+r1", "h1+p1", "r1+p1", "b1+p1", "b2+p2",
        ),
        "S0": ("h1", "h2", "b2", "b3", "b4", "p1", "p2", "h1+p1", "b2+p2", "b4+p1"),
    }  # fmt: skip
    cells = {name: (*consistent[name], *limits[name]) for name in ("S", "S0")}

    def robustness(name: str, cell_name: str, effect: str, role: str) -> tuple[str, str]:
        limit = limits[name].get(cell_name, (0.0,) * 6)[effects.index(effect)]
        tested = (
            f"{parameters[effect]} on {_MED_SHORT[name]}, with {_med_versions(cell_name)}; "
            f"large-n limit {limit:+.2f} efficient SD"
        )
        if role == "positive":
            return tested, "bias interval inside the equivalence margin of 0.25 own SD"
        if role == "control":
            side = "above" if limit > 0 else "below"
            return tested, f"bias interval must fall entirely outside the margin, {side} zero"
        return tested, reading

    for name, names in cells.items():
        for cell_name in names:
            for effect in effects:
                key = f"{name}_{cell_name}__{effect}"
                if (name, cell_name, effect) in controls:
                    role = "control"
                elif cell_name in consistent[name] and (name, cell_name, effect) not in (
                    read_consistent
                ):
                    role = "positive"
                else:
                    role = "diagnostic"
                STUDY_CELLS[slug, "mediation_robustness", key] = robustness(
                    name, cell_name, effect, role
                )
                STUDY_CELLS[slug, "mediation_robustness_reading", key] = robustness(
                    name, cell_name, effect, "diagnostic"
                )
    for name in ("S", "S0"):
        for short in shorts:
            words = f"{parameters[short]} on {_MED_SHORT[name]}"
            STUDY_CELLS[slug, "interval_calibration", f"{name}_{short}__correctly_specified"] = (
                f"{words}, at n = 2,000, with {correct}",
                CELLS["interval_calibration", "correctly_specified"][1],
            )
            STUDY_CELLS[slug, "interval_calibration", f"{name}_{short}__shrunken_se_control"] = (
                f"the same fit of {words}, its reported standard errors multiplied by 0.70",
                CELLS["interval_calibration", "shrunken_se_control"][1],
            )
            STUDY_CELLS[slug, "interval_calibration", f"{name}_{short}__noise_control"] = (
                f"the same fit of {words}, with independent normal noise of one efficient SD "
                "added to each estimate",
                "the SE-ratio interval must fall below the calibration band",
            )
        for effect in effects:
            words = f"{parameters[effect]} on {_MED_SHORT[name]} with {_MED_VERSIONS['g1']}"
            for arm in ("tilted", "untilted"):
                key = f"{name}_{effect}__{arm}"
                tested = words + (
                    ": the shipped fit"
                    if arm == "tilted"
                    else ": the same fits re-targeted without the treatment-model tilt"
                )
                STUDY_CELLS[slug, "g_targeting_necessity_reading", key] = (tested, reading)
                if arm == "untilted" and effect == "te_x0.5":
                    STUDY_CELLS[slug, "g_targeting_necessity", key] = (
                        tested + "; large-n limit above zero",
                        "bias interval must fall entirely outside the margin, above zero",
                    )
        STUDY_CELLS[slug, "g_targeting_necessity_reading", f"{name}_te_x0.5__displacement"] = (
            f"{parameters['te_x0.5']} on {_MED_SHORT[name]} with {_MED_VERSIONS['g1']}: the "
            "untilted estimate minus the tilted one on the same fits; its coverage and SE ratio "
            "read the tilted fit's SE and mean nothing",
            reading,
        )
        for effect in ("de_x0.5", "ie_x0.5", "de_x2", "ie_x2"):
            for arm in ("targeted", "untargeted"):
                STUDY_CELLS[slug, "targeting_necessity", f"{name}_{effect}__{arm}"] = (
                    f"{parameters[effect]} on {_MED_SHORT[name]} with {_MED_VERSIONS['b3']}: "
                    + (
                        "the targeted estimate"
                        if arm == "targeted"
                        else "the untargeted plug-in on the same folds and initial fits"
                    ),
                    CELLS["targeting_necessity", arm][1],
                )
        for effect in ("de_x0.5", "ie_x2"):
            STUDY_CELLS[slug, "power", f"{name}_{effect}__alternative"] = (
                f"{parameters[effect]} on {_MED_SHORT[name]}, which is not zero",
                CELLS["power", "alternative"][1],
            )
    for short in shorts:
        STUDY_CELLS[slug, "calibration_reading", f"S_{short}__n_8000"] = (
            f"{parameters[short]} on law S, at n = 8,000, with {correct}",
            reading,
        )
    for null, effect, words in (
        ("null_iie", "ie_x0.5", _MED_LAWS["null"].replace("iie", "every indirect effect")),
        ("null_iie", "ie_x2", _MED_LAWS["null"].replace("iie", "every indirect effect")),
        (
            "null_ide",
            "de_x0.5",
            "law S with the treatment removed from Z and from the outcome, so every direct "
            "effect is zero",
        ),
        (
            "null_ide",
            "de_x2",
            "law S with the treatment removed from Z and from the outcome, so every direct "
            "effect is zero",
        ),
    ):
        STUDY_CELLS[slug, "type_i_error", f"{null}_{effect}__sharp_null"] = (
            f"{parameters[effect]} on {words}",
            CELLS["type_i_error", "sharp_null"][1],
        )
    # The slow-g rungs: r = 1/3 at n = 500, 2,000 and 8,000 is gated on coverage; r = 1/5 at
    # n = 2,000 and 8,000 is read.  The cell names the rung's t and n.
    for n, t, rate, gated in (
        (500, "0.840", "1/3", True),
        (2_000, "0.529", "1/3", True),
        (8_000, "0.333", "1/3", True),
        (2_000, "0.637", "1/5", False),
        (8_000, "0.482", "1/5", False),
    ):
        for effect in effects:
            STUDY_CELLS[slow, "slow_g_coverage", f"S_{effect}__gt{t}_n{n}"] = (
                f"{parameters[effect]} on law S at n = {n:,}, with the treatment model at "
                f"expit(logit g - {t} 2 W1 W2), the n^(-{rate}) rung",
                "lower end of the 99% coverage interval at or above 0.90" if gated else reading,
            )


_mediation_incremental_text()


#: ``adaptive-iptw-regime-missing-crossfit`` (X81 (b)): the rule ``1{W != 0}`` and the tilt
#: ``(0.2, 0.8, 0.8)`` of the gate's composite laws, cross-fitted on ten folds with every
#: response and recording factor estimated. The laws are those of
#: ``tests/studies/canonical_adaptive_iptw.py``.
def _adaptive_iptw_regime_missing_crossfit_text() -> None:
    slug = "adaptive-iptw-regime-missing-crossfit"
    rule = "the rule 1{W != 0}"
    tilt = "the tilt (0.2, 0.8, 0.8)"
    STUDY_SCENARIOS[(slug, "regime_missing_crossfit")] = (
        "the binary composite law C l1 with a missing outcome at n = 3,000; the cross-fitted "
        f"targeted fit of {rule} and {tilt} on ten folds with saturated cell-frequency treatment "
        "and response factors"
    )
    STUDY_ESTIMANDS.update(
        {
            (slug, "ey_regime[d]"): f"mean under {rule}",
            (slug, "ey_regime[s]"): f"mean under {tilt}",
            (slug, "ate_regime[s vs d]"): f"difference in means, {tilt} versus {rule}",
        }
    )
    positive = "bias interval inside the equivalence margin"
    for config, words in (
        (
            "regime_missing_crossfit",
            "the regime fit with a missing outcome on law C l1, cross-fitted on ten folds with "
            "saturated treatment and response factors, at n = 3,000",
        ),
        (
            "regime_missing_treatment_crossfit",
            "the rule fit with a missing treatment and a missing outcome on law MA, cross-fitted "
            "on ten folds with saturated factors, at n = 7,000",
        ),
    ):
        if ("bias", config) in CELLS:
            raise ValueError(f"{('bias', config)} is already described")
        CELLS[("bias", config)] = (words, positive)
    STUDY_ARM_CELLS[(slug, "targeting_necessity", "rm_cf_d", "targeted")] = (
        f"the targeted mean under {rule} on law C l1 with a missing outcome, cross-fitted on ten "
        "folds, with the treatment factor's logit moved by 2 n^(-1/3) (2 d(W) - 1)",
        positive,
    )
    STUDY_ARM_CELLS[(slug, "targeting_necessity", "rm_cf_d", "untargeted")] = (
        "the Horvitz-Thompson mean of the same cross-fitted fit at the estimated composite "
        "mechanism, before the targeting step, on the same draws",
        "the displacement from the targeted estimate must reach one standard deviation of the "
        "targeted estimate, and the bias interval must fall entirely outside the margin",
    )


_adaptive_iptw_regime_missing_crossfit_text()


#: ``adaptive-iptw-repeats`` (X81 (a)): the gate's configurations of laws PD, P and VL1 at
#: ``repeats=5``, the median of five cross-fitting draws with the within-plus-between variance.
#: The laws are those of ``tests/studies/canonical_adaptive_iptw.py``.
def _adaptive_iptw_repeats_text() -> None:
    slug = "adaptive-iptw-repeats"
    median = "the median of five cross-fitting draws"
    STUDY_SCENARIOS[(slug, "known_arms_repeated")] = (
        "effect-modified two-arm law with a continuous and a binary covariate; the cross-fitted "
        f"targeted fit of the arm means and the ATE with the treatment mechanism declared known, "
        f"reported as {median}"
    )
    band = "SE-ratio and coverage intervals both inside their calibration bands"
    positive = "bias interval inside the equivalence margin"
    control = "bias interval must fall entirely outside the margin"
    table: dict[tuple[str, str], tuple[str, str]] = {}
    for fit, words in (
        ("known_arms_repeated", "arm fit"),
        ("known_regimes_repeated", "regime fit"),
    ):
        for form, form_words in (("", "targeted"), ("one_step_", "one-step")):
            table[("interval_calibration", f"{form}{fit}__correctly_specified")] = (
                f"the {form_words} {words} with the declared mechanism of the effect-modified "
                f"two-arm law, reported as {median}, so the validity term is zero and the "
                "interval is published",
                band,
            )
    table[("bias", "correct_repeated")] = (
        "the correct logistic mechanism, cross-fitted, on the law with a correct reduced "
        f"regression, reported as {median}",
        positive,
    )
    table[("bias", "level_set_breaking_repeated")] = (
        "a mechanism whose error moves across the level sets of the true mechanism (it adds "
        "n^(-1/3) W2 to the logit), on a law where the reduced regression is not exact, "
        f"reported as {median}",
        control,
    )
    table[("spread", "parametric_q_ne_qr_repeated")] = (
        "the plug-in standard error over the empirical spread of the estimates, for the correct "
        "logistic mechanism on a law where the reduced regression is not exact, reported as "
        f"{median}",
        "reported only: the ratio and its interval, with no verdict",
    )
    for key, value in table.items():
        if key in CELLS:
            raise ValueError(f"{key} is already described")
        CELLS[key] = value
    for arm, words in (
        ("five_draws", f"{median} on one fixed sample of law PD, across 400 fold seeds"),
        (
            "one_draw",
            "the first of those draws alone, on the same sample and seeds; the base of the "
            "spread ratio",
        ),
    ):
        for label in ("ate", "ey1"):
            STUDY_CELLS[(slug, "repeat_stability", f"{label}__{arm}")] = (
                words,
                "reported only: the spread ratio and its paired bootstrap interval, with no "
                "verdict",
            )


_adaptive_iptw_repeats_text()


#: ``learned-rule-ovb-limits`` (X11 (n2)): the one-sided limits of the omitted-variable bound of
#: a learned-rule value, of its strata, levels and contrasts, and of the value of the optimal
#: rule. The laws and fits are those of ``tests/studies/_learned_rule_ovb_limits_law.py``; the
#: cells are those of ``tests/studies/learned_rule_ovb_limits_properties.py``, which this module
#: cannot import. ``tests/unit/test_method_evidence.py`` pins that every published key resolves.
_LR_OVB_SLUG = "learned-rule-ovb-limits"
_LR_OVB_RM30 = (
    "the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome learner "
    "and an estimated logistic treatment mechanism, n = 2,000"
)
_LR_OVB_SCENARIOS = {
    "S1": f"{_LR_OVB_RM30}, the fold-evaluated report over ten folds",
    "S2": f"{_LR_OVB_RM30}, the stacked report over ten folds",
    "S3": f"{_LR_OVB_RM30}, the mean over five splits of ten folds",
    "S4": (
        "the learned-rule strata law with a bounded outcome and three strata of S, a "
        "quasi-binomial interaction outcome learner and an estimated logistic treatment "
        "mechanism, five folds, n = 2,000"
    ),
    "S5": (
        "the learned-rule law with a binary intermediate Z after A, correct interaction logistic "
        "learners and an estimated logistic treatment mechanism, ten folds, n = 2,000"
    ),
    "S6": f"{_LR_OVB_RM30}, beside Static(0) and the natural course, ten folds",
    "S7": (
        "the learned-rule law with the blip 0.1 + W1, a correct interaction logistic outcome "
        "learner and the known treatment mechanism, the value of the optimal rule, ten folds, "
        "n = 2,000"
    ),
    "S8": "the three-arm learned-rule law with logistic learners, ten folds, n = 2,000",
    "S9": f"{_LR_OVB_RM30}, the value of the optimal rule, ten folds",
    "S10": f"{_LR_OVB_RM30}, the value of the optimal rule, in-sample fit",
    "weak_blip": (
        "the learned-rule law with the weak blip 0.15 W1, S1's fit, a diagnostic law outside "
        "the gated cells"
    ),
    "exceptional": (
        "the learned-rule law with a zero blip, an exceptional law, S1's fit, a diagnostic law "
        "outside the gated cells"
    ),
}
_LR_OVB_STRENGTH = "at cf_y 0.3, cf_d 0.2, rho 1"
_LR_OVB_PARAMETERS = {
    "value": "the learned-rule value",
    "all": "the marginal learned-rule value of the stratified fit",
    **{f"s{code}": f"the learned-rule value in stratum S = {code}" for code in (0, 1, 2)},
    **{f"z{code}": f"the learned-rule value with Z held at {code}" for code in (0, 1)},
    "static0": "the contrast of the learned rule with always 0",
    "natural": "the contrast of the learned rule with the natural course",
    "optimal": "the value of the optimal rule",
}
_LR_OVB_CELLS = {
    "S1": ("value",),
    "S2": ("value",),
    "S3": ("value",),
    "S4": ("s0", "s1", "s2", "all"),
    "S5": ("z0", "z1"),
    "S6": ("value", "static0", "natural"),
    "S7": ("optimal",),
    "S8": ("value",),
    "S9": ("optimal",),
    "S10": ("optimal",),
}
_LR_OVB_REPORTING = ("S8", "S9", "S10")
_LR_OVB_CONTROLS = {
    "stratum_share": (
        "S4",
        "the marginal value's fold-norm scale used in the stratum, without 1{S = s}/p_s",
    ),
    "level_mask": ("S5", "the representer without 1{Z = z}/q_z"),
    "difference_known": ("S6", "the value's fold-norm scale used for the contrast with always 0"),
    "difference_natural_course": (
        "S6",
        "the value's fold-norm scale used for the contrast with the natural course",
    ),
    "upper_scale": (
        "S7",
        "the learned-rule fold-norm scale used on the optimal value's upper side",
    ),
}
#: The parameter labels each control pairs with.
_LR_OVB_CONTROL_LABELS = {
    "stratum_share": ("s0", "s1", "s2"),
    "level_mask": ("z0", "z1"),
    "difference_known": ("static0",),
    "difference_natural_course": ("natural",),
    "upper_scale": ("optimal",),
}
_LR_OVB_NO_VERDICT = "reported with no verdict: the estimate it bounds reads experimental"
_LR_OVB_EXACT = (
    "reported with no verdict; a row whose 99% lower bound is below 0.96 is diagnosed before it "
    "is narrated"
)


def _lr_ovb_end(label: str, end: str) -> str:
    return f"{end} omitted-variable bound on {_LR_OVB_PARAMETERS[label]}"


IMPLEMENTATIONS["cleverly-learned-rule-ovb-limits"] = (
    "`cleverly` learned-rule omitted-variable bound limits (X11 (n2))"
)
STUDY_SCENARIOS.update({(_LR_OVB_SLUG, key): words for key, words in _LR_OVB_SCENARIOS.items()})
STUDY_ESTIMANDS.update(
    {
        (_LR_OVB_SLUG, f"{label}_{end}"): f"{_lr_ovb_end(label, end)}, {_LR_OVB_STRENGTH}"
        for label in _LR_OVB_PARAMETERS
        for end in ("lower", "upper")
    }
)
PROPERTIES.update(
    {
        "rule_bound_necessity": (
            "each share, mask, comparator and upper scale of the learned-rule bound is what puts "
            "its limit at its target"
        ),
        "reporting_necessity": (
            "the optimal value's upper scale at a cell whose estimate reads experimental, "
            "reported with no verdict"
        ),
        "exact_endpoint_coverage": (
            "the one-sided coverage of each reported limit against the exact endpoint "
            "theta_n +/- S sigma_0 nu_n, reported with no verdict"
        ),
        "fold_norm_gap": (
            "the fold-norm gap nu_bar_n / nu_n - 1 and the limits' one-sided coverage on laws "
            "outside the gated cells, reported with no verdict"
        ),
    }
)


def _lr_ovb_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    """Every property cell of ``learned-rule-ovb-limits``, keyed as ``STUDY_CELLS`` is."""
    table: dict[tuple[str, str, str], tuple[str, str]] = {}
    for scenario, labels in _LR_OVB_CELLS.items():
        reporting = scenario in _LR_OVB_REPORTING
        for label in labels:
            for end in ("lower", "upper"):
                row = f"{scenario}_{label}_{end}"
                bound = f"{_lr_ovb_end(label, end)}, {_LR_OVB_STRENGTH}"
                table[(_LR_OVB_SLUG, "interval_calibration", f"{row}__declared")] = (
                    f"{bound}: the declared fit, and the row reads its reported limit",
                    _LR_OVB_NO_VERDICT
                    if reporting
                    else (
                        "SE ratio and coverage intervals both inside their calibration bands, "
                        "and the standardized bias inside +/- 0.25 SDs"
                    ),
                )
                table[(_LR_OVB_SLUG, "interval_calibration", f"{row}__inflated_se_control")] = (
                    f"{bound}: the reported standard error is multiplied by 1.5",
                    _LR_OVB_NO_VERDICT
                    if reporting
                    else "the SE-ratio interval must fall above the calibration band",
                )
                table[(_LR_OVB_SLUG, "exact_endpoint_coverage", f"{row}__exact")] = (
                    f"{bound}: the reported one-sided limit against the exact endpoint",
                    _LR_OVB_EXACT,
                )
    for control, (scenario, words) in _LR_OVB_CONTROLS.items():
        for label in _LR_OVB_CONTROL_LABELS[control]:
            ends = ("upper",) if control == "upper_scale" else ("lower", "upper")
            for end in ends:
                for cell, family in ((scenario, "rule_bound_necessity"), ("S9", None)):
                    if family is None and control != "upper_scale":
                        continue
                    family = family or "reporting_necessity"
                    row = f"{cell}_{label}_{end}_{control}"
                    bound = f"{_lr_ovb_end(label, end)}, at cf_y 0.5, cf_d 0.5, rho 1"
                    gated = family == "rule_bound_necessity"
                    table[(_LR_OVB_SLUG, family, f"{row}__declared")] = (
                        f"{bound}: the package's scale",
                        "bias interval inside the equivalence margin"
                        if gated
                        else _LR_OVB_NO_VERDICT,
                    )
                    table[(_LR_OVB_SLUG, family, f"{row}__control")] = (
                        f"{bound}: {words}",
                        (
                            "bias interval must fall entirely outside the margin, and the least "
                            "displacement over the pairs must reach 0.25 positive-arm SDs"
                        )
                        if gated
                        else _LR_OVB_NO_VERDICT,
                    )
    for law in ("weak_blip", "exceptional"):
        for end in ("lower", "upper"):
            row = f"{law}_value_{end}"
            bound = f"{_lr_ovb_end('value', end)}, {_LR_OVB_STRENGTH}, on {_LR_OVB_SCENARIOS[law]}"
            table[(_LR_OVB_SLUG, "fold_norm_gap", f"{row}__fold_norm")] = (
                f"{bound}: the reported one-sided limit against its fold-norm target",
                "reported with no verdict, with the gap nu_bar_n / nu_n - 1",
            )
            table[(_LR_OVB_SLUG, "fold_norm_gap", f"{row}__exact")] = (
                f"{bound}: the reported one-sided limit against the exact endpoint",
                "reported with no verdict, with the gap nu_bar_n / nu_n - 1",
            )
    return table


STUDY_CELLS.update(_lr_ovb_cells())


# --------------------------------------------- omitted-variable limits at the default level
#: ``ovb-limit-default-level``: the one-sided limits of ``ovb-limit-coverage`` and of the gated
#: cells of ``learned-rule-ovb-limits``, at the level the package reports by default, at the
#: default strengths and at the strengths of those two studies. Mirrored from
#: ``tests.studies.ovb_limit_default_level``, which this module cannot import.
_DL_SLUG = "ovb-limit-default-level"
_DL_STRENGTHS = {
    "default": "at the default strengths, cf_y 0.03, cf_d 0.03, rho 1",
    "measured": _LR_OVB_STRENGTH,
}
_DL_DIAGNOSTIC = "cde_z1"
#: Each bound end, ``<cell>_<parameter>_<end>``, to its words without a strength.
_DL_ENDS = {
    **{
        f"{cell}_{row}": words.removesuffix(f", {_SG_STRENGTH}")
        for row, (cell, words) in _SG_OVB_ROWS.items()
    },
    **{
        f"{cell}_{label}_{end}": _lr_ovb_end(label, end)
        for cell, labels in _LR_OVB_CELLS.items()
        if cell not in _LR_OVB_REPORTING
        for label in labels
        for end in ("lower", "upper")
    },
}
_DL_NO_VERDICT = (
    "reported with no verdict: the package marks this estimate's interval experimental on almost "
    "every draw"
)
IMPLEMENTATIONS["cleverly-ovb-limit-default-level"] = (
    "`cleverly` omitted-variable bound limits at the default strengths"
)
STUDY_SCENARIOS.update(
    {(_DL_SLUG, cell): STUDY_SCENARIOS[_SG_OVB, cell] for cell in ("O1", "O2", "O3", "O4", "O5")}
    | {
        (_DL_SLUG, cell): words
        for cell, words in _LR_OVB_SCENARIOS.items()
        if cell in _LR_OVB_CELLS and cell not in _LR_OVB_REPORTING and cell != "S5"
    }
)
STUDY_ESTIMANDS.update(
    {
        (_DL_SLUG, end.split("_", 1)[1]): f"{words}, {_DL_STRENGTHS['default']}"
        for end, words in _DL_ENDS.items()
        if not end.startswith("S5_") and _DL_DIAGNOSTIC not in end
    }
)
PROPERTIES.update(
    {
        "default_level_coverage": (
            "the one-sided 95% limits, the level the package reports by default, cover their target"
        ),
        "upper_level_coverage": "the one-sided 97.5% limits cover their target",
        "level_control": "the coverage gates fail a limit whose level is too low",
        "wide_level_control": "the coverage band fails a limit whose level is too high",
    }
)


def _dl_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    """Every property cell of ``ovb-limit-default-level``, keyed as ``STUDY_CELLS`` is."""
    positive = {
        "default_level_coverage": (
            "the reported 95% limit",
            "one-sided coverage interval inside 0.92 to 0.98, the refusal rate's upper end below "
            "0.12 in S5 and 0.015 elsewhere, at least 0.90 of the draws in the scope of the "
            "registry row, and a 97.5% limit that covers more often on the same draws",
        ),
        "upper_level_coverage": (
            "the reported 97.5% limit",
            "one-sided coverage interval with its lower end at or above 0.955",
        ),
    }
    control = {
        "level_control": (
            "the limit read at the level 0.85",
            "one-sided coverage interval must fall below 0.92",
        ),
        "wide_level_control": (
            "the limit read at the level 0.995",
            "one-sided coverage interval must fall above 0.98",
        ),
    }
    table = {}
    for end, words in _DL_ENDS.items():
        diagnostic = _DL_DIAGNOSTIC in end
        for family, (read, rule) in positive.items():
            for strength, at in _DL_STRENGTHS.items():
                table[(_DL_SLUG, family, f"{end}__{strength}")] = (
                    f"{words}, {at}: {read}",
                    _DL_NO_VERDICT if diagnostic else rule,
                )
        for family, (read, rule) in control.items():
            if not diagnostic:
                table[(_DL_SLUG, family, f"{end}__measured")] = (
                    f"{words}, {_DL_STRENGTHS['measured']}: {read}",
                    rule,
                )
    return table


STUDY_CELLS.update(_dl_cells())


# ------------------------------------------------- omitted-variable limits of a plain fit
#: ``ovb-limit-plain`` (X326): the same limits, on a fit with no feature. Mirrored from
#: ``tests.studies.ovb_limit_plain``, which this module cannot import.
_PL_SLUG = "ovb-limit-plain"
_PL_STRENGTHS = {
    **_DL_STRENGTHS,
    "strong": "at cf_y 0.5, cf_d 0.5, rho 1",
}
_PL_WEAK = ("default", "measured")
#: Each cell to its words, its strengths, and the strength of its two level controls.
_PL_CELLS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "C5": (
        "a continuous outcome, linear and logistic nuisances, 10 covariates, five folds, n = 2,000",
        _PL_WEAK,
        "measured",
    ),
    "C10": (
        "a continuous outcome, linear and logistic nuisances, 10 covariates, ten folds, n = 2,000",
        _PL_WEAK,
        "measured",
    ),
    "B5": (
        "a binary outcome, logistic nuisances, 10 covariates, five folds, n = 2,000",
        _PL_WEAK,
        "measured",
    ),
    "B10": (
        "a binary outcome, logistic nuisances, 10 covariates, ten folds, n = 2,000",
        _PL_WEAK,
        "measured",
    ),
    "B0": (
        "a binary outcome, logistic nuisances, 10 covariates, in sample, n = 2,000",
        (*_PL_WEAK, "strong"),
        "measured",
    ),
    "LC10": (
        "a continuous outcome, linear and logistic nuisances, 20 covariates, ten folds, n = 8,000",
        _PL_WEAK,
        "measured",
    ),
    "LB10": (
        "a binary outcome, logistic nuisances, 20 covariates, ten folds, n = 8,000",
        _PL_WEAK,
        "measured",
    ),
    "LB0": (
        "a binary outcome, logistic nuisances, 20 covariates, in sample, n = 8,000",
        ("default", "strong"),
        "strong",
    ),
    "AC10": (
        "a continuous outcome on a nonlinear law, cross-validated spline nuisances, 3 covariates, "
        "ten folds, n = 2,000",
        _PL_WEAK,
        "measured",
    ),
    "AB10": (
        "a binary outcome on a nonlinear law, cross-validated spline nuisances, 3 covariates, ten "
        "folds, n = 2,000",
        _PL_WEAK,
        "measured",
    ),
}
_PL_ENDS = {
    f"{estimand}_{end}": f"{end} omitted-variable bound on {words}"
    for estimand, words in (
        ("ate", "the ATE"),
        ("att", "the ATT"),
        ("atc", "the ATC"),
        ("ey1", "the arm-1 mean"),
        ("ey0", "the arm-0 mean"),
    )
    for end in ("lower", "upper")
}
#: The cells and the end that the rule before X326 is read on.
_PL_OLD_RULE = ("B5_ey1_lower", "B10_ey1_lower")
IMPLEMENTATIONS["cleverly-ovb-limit-plain"] = (
    "`cleverly` omitted-variable bound limits of a plain fit"
)
STUDY_SCENARIOS.update({(_PL_SLUG, cell): words for cell, (words, *_) in _PL_CELLS.items()})
STUDY_ESTIMANDS.update(
    {(_PL_SLUG, end): f"{words}, {_PL_STRENGTHS['default']}" for end, words in _PL_ENDS.items()}
)
PROPERTIES["moved_logit_control"] = (
    "the coverage band fails the logit interval at the moved end, the rule before X326"
)


def _pl_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    """Every property cell of ``ovb-limit-plain``, keyed as ``STUDY_CELLS`` is."""
    rules = {
        "default_level_coverage": (
            "the reported 95% limit",
            "one-sided coverage interval inside 0.92 to 0.98, the refusal rate's upper end below "
            "0.015, at least 0.90 of the draws in the scope of the registry row, and a 97.5% "
            "limit that covers more often on the same draws",
        ),
        "upper_level_coverage": (
            "the reported 97.5% limit",
            "one-sided coverage interval with its lower end at or above 0.955",
        ),
        "level_control": (
            "the limit read at the level 0.85",
            "one-sided coverage interval must fall below 0.92",
        ),
        "wide_level_control": (
            "the limit read at the level 0.995",
            "one-sided coverage interval must fall above 0.98",
        ),
    }
    coverage = ("default_level_coverage", "upper_level_coverage")
    table = {}
    for cell, (_, strengths, control) in _PL_CELLS.items():
        for end, words in _PL_ENDS.items():
            for family, (read, rule) in rules.items():
                for strength in strengths if family in coverage else (control,):
                    table[(_PL_SLUG, family, f"{cell}_{end}__{strength}")] = (
                        f"{words}, {_PL_STRENGTHS[strength]}: {read}",
                        rule,
                    )
    for end in _PL_OLD_RULE:
        words = f"{_PL_ENDS[end.split('_', 1)[1]]}, {_PL_STRENGTHS['strong']}"
        for family in coverage:
            table[(_PL_SLUG, family, f"{end}__strong")] = (
                f"{words}: {rules[family][0]}",
                "reported with no verdict: no registry row covers a cross-fitted bound at this "
                "strength",
            )
        table[(_PL_SLUG, "moved_logit_control", f"{end}__strong")] = (
            f"{words}: the 95% limit of the rule before X326",
            "one-sided coverage interval must fall below 0.92",
        )
    return table


STUDY_CELLS.update(_pl_cells())


# ------------------------------------------------------------------ R1: riesz_tmle studies
#: ``riesz-point``, ``riesz-regimen`` and ``riesz-weak-overlap`` (R1 plan 5.2, 5.4, 5.5).
#: Mirrored from the study modules' ``ARMS``, ladders and estimands, which this module cannot
#: import (descriptions stay out of every study's hashed module list).
_RZ_POINT = "riesz-point"
_RZ_REGIMEN = "riesz-regimen"
_RZ_OVERLAP = "riesz-weak-overlap"
_RZ_NO_VERDICT = "reported with no verdict"
_RZ_BIAS = "standardized-bias interval inside +/- 0.25 SDs"
_RZ_BIAS_CONTROL = "standardized-bias interval must fall wholly outside +/- 0.25 SDs"
_RZ_CALIBRATION = (
    "control-variate SE-ratio interval inside 0.93 to 1.07 and coverage interval inside "
    "0.92 to 0.98"
)
_RZ_CALIBRATION_CONTROL = "control-variate SE-ratio interval must fall wholly below 0.93"
_RZ_ORACLE = (
    "the pooled variance of the oracle term over the variance of the influence curve at the "
    "truth within 0.005 of 1, and its mean within 4 SEs of 0"
)
_RZ_FLOOR = "exact 99% lower bound of coverage at least 0.90"
_RZ_POINT_ARMS = {
    "A-both": "correct outcome GLM, analytic representer from the correct propensity GLM",
    "A-Qwrong": "main-terms outcome GLM, analytic representer from the correct propensity GLM",
    "A-gwrong": "correct outcome GLM, analytic representer from a main-terms propensity GLM",
    "D-both": "correct outcome GLM, direct representer on the default cosine dictionary",
    "D-Qwrong": "main-terms outcome GLM, direct representer on the default cosine dictionary",
    "D-alphawrong": "correct outcome GLM, direct representer on a fixed main-terms dictionary",
    "C-additive": "main-terms outcome GLM, direct representer on the fixed additive dictionary",
    "C-bothwrong-A": "main-terms outcome GLM, analytic representer from a main-terms propensity GLM",
    "C-bothwrong-D": "main-terms outcome GLM, direct representer on a fixed main-terms dictionary",
    "C-invalid": "the A-both fit read with the plug-in-only standard error",
}
_RZ_POINT_ESTIMANDS = {
    "ey1": "arm-1 mean",
    "ey0": "arm-0 mean",
    "ate": "average treatment effect",
    "rr": "marginal risk ratio, on the log scale",
    "or": "marginal odds ratio, on the log scale",
}
_RZ_REGIMEN_ARMS = {
    "A-both": "correct node-2 outcome GLM, analytic representer from the correct mechanisms",
    "A-Qwrong": "node-2 outcome GLM without L1, analytic representer from the correct mechanisms",
    "D-both": "correct node-2 outcome GLM, direct representer on the default cosine dictionary",
    "D-Qwrong": "node-2 outcome GLM without L1, direct representer on the default dictionary",
    "C-bothwrong": "node-2 outcome GLM without L1, analytic representer from intercept-only mechanisms",
    "C-invalid": "the A-both fit read with the plug-in-only standard error",
}
_RZ_REGIMEN_ESTIMANDS = {
    "s11": "mean under the static regimen (1, 1)",
    "s00": "mean under the static regimen (0, 0)",
    "d": "mean under the dynamic regimen (1{W > 0}, L1)",
    "contrast": "the (1, 1) mean minus the (0, 0) mean",
}
_RZ_OVERLAP_ARMS = {
    "analytic": "correct outcome GLM, analytic representer from the correct propensity GLM",
    "direct": "correct outcome GLM, direct representer on the default cosine dictionary",
}
_RZ_OVERLAP_RUNGS = {
    "moderate": "overlap scale 1 (smallest true propensity 0.109)",
    "weak": "overlap scale 1.8 (smallest true propensity 0.022)",
    "severe": "overlap scale 2.6 (smallest true propensity 0.0042)",
}

IMPLEMENTATIONS.update(
    {
        "cleverly-riesz-point": (
            '`cleverly` `RieszTMLE` (`method="riesz_tmle"`), analytic representer, ten folds'
        ),
        "cleverly-riesz-regimen": (
            '`cleverly` `RieszLTMLE` (`method="riesz_tmle"`), analytic representer, ten folds'
        ),
        "cleverly-riesz-weak-overlap": (
            '`cleverly` `RieszTMLE` (`method="riesz_tmle"`), analytic representer, ten folds'
        ),
    }
)
STUDY_SCENARIOS.update(
    {
        (_RZ_POINT, "na_n2000"): (
            "law NA at n = 2,000: W1, W2 ~ U(-1, 1), W3 ~ Bern(0.5), a binary treatment whose "
            "inverse propensity is not additive, and a binary outcome; correct outcome and "
            "propensity GLMs"
        ),
        (_RZ_REGIMEN, "rl_n2000"): (
            "law RL at n = 2,000: two treatment nodes, a binary L1 between them, censoring at "
            "node 2 and a binary outcome; correct node-2 outcome and mechanism GLMs, and a "
            "fixed sieve for the node-1 pseudo-outcome"
        ),
        (_RZ_OVERLAP, "wo_moderate_n2000"): (
            "law WO at overlap scale 1 (moderate, smallest true propensity 0.109), n = 2,000; "
            "correct outcome and propensity GLMs with the shipped propensity bounds"
        ),
    }
)
STUDY_ESTIMANDS.update(
    {
        **{(_RZ_POINT, key): words for key, words in _RZ_POINT_ESTIMANDS.items()},
        **{(_RZ_REGIMEN, key): words for key, words in _RZ_REGIMEN_ESTIMANDS.items()},
        (_RZ_OVERLAP, "ate"): "average treatment effect",
    }
)
PROPERTIES.update(
    {
        "union_bias": (
            "the estimate is unbiased when either the outcome regression or the representer is "
            "right, and biased when both are wrong"
        ),
        "regimen_bias": (
            "each regimen mean and the contrast are unbiased when either the outcome "
            "regressions or the node representers are right, and biased when both are wrong"
        ),
        "coverage_floor": (
            "the Wald interval keeps at least 90% coverage when only the representer is right"
        ),
        "oracle_condition": (
            "the oracle term of the control-variate calibration reading has the variance of the "
            "influence curve at the truth and mean zero on the run's own draws"
        ),
        "paired_separation": (
            "a direct fit with a wrong outcome regression stays well below the bias of the "
            "additive dictionary that misses the representer, on the same draws"
        ),
        "c1_edges": (
            "the share of the direct learner's penalty selections at the edges of its grid, "
            "reported with no verdict"
        ),
        "direct_analytic_se": (
            "the direct fit's mean standard error over the analytic fit's on the same draws, "
            "reported with no verdict"
        ),
        "unsolved_fits": "the share of fits whose stage score was not solved, reported with no verdict",
        "diagnostic_response": (
            "the shipped extreme-representer flag fires under severe overlap and stays quiet "
            "under moderate overlap"
        ),
    }
)


def _rz_ladder_cell(arms: dict[str, str], estimands: dict[str, str], cell: str) -> str:
    """``<arm>_<estimand>_n<n>`` in words."""
    arm, rest = cell.split("_", 1)
    estimand, size = rest.rsplit("_n", 1)
    return f"{estimands[estimand]}: {arms[arm]}, at n = {int(size):,}"


def _rz_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    """Every property cell of the three registered R1 studies, keyed as ``STUDY_CELLS`` is."""
    table: dict[tuple[str, str, str], tuple[str, str]] = {}
    point = (_RZ_POINT, _RZ_POINT_ARMS, _RZ_POINT_ESTIMANDS, (500, 1_000, 2_000, 4_000), "na")
    regimen = (_RZ_REGIMEN, _RZ_REGIMEN_ARMS, _RZ_REGIMEN_ESTIMANDS, (1_000, 2_000, 4_000), "rl")
    for slug, arms, estimands, ladder, law in (point, regimen):
        for arm in arms:
            for estimand in estimands:
                for n in ladder:
                    key = f"{arm}_{estimand}_n{n}"
                    words = _rz_ladder_cell(arms, estimands, key)
                    bias_family = "union_bias" if slug == _RZ_POINT else "regimen_bias"
                    control = arm.startswith("C-")
                    table[(slug, bias_family, key)] = (
                        words,
                        _RZ_BIAS_CONTROL if control else _RZ_BIAS,
                    )
                    table[(slug, "coverage_floor", key)] = (words, _RZ_FLOOR)
                    table[(slug, "reported", key)] = (words, _RZ_NO_VERDICT)
                    table[(slug, "c1_edges", key)] = (
                        f"{words}: share of c1 selections at the grid's low and high edges",
                        _RZ_NO_VERDICT,
                    )
                    table[(slug, "unsolved_fits", key)] = (
                        f"{words}: share of fits with an unsolved stage score",
                        _RZ_NO_VERDICT,
                    )
                    table[(slug, "paired_separation", key)] = (
                        words,
                        (
                            "99% lower bound of the absolute bias above half its exact limit "
                            "(the detection check)"
                            if arm == "C-additive"
                            else "99% upper bound of the absolute bias below half the smaller of "
                            "C-additive's lower bound and its exact limit"
                        ),
                    )
                    if n == 2_000:
                        declared = f"{key}__declared"
                        table[(slug, "interval_calibration", declared)] = (
                            f"{words}, the declared calibration cell",
                            _RZ_CALIBRATION,
                        )
                        table[(slug, "oracle_condition", declared)] = (
                            f"{words}, the declared calibration cell",
                            _RZ_ORACLE,
                        )
                        for family in ("c1_edges", "unsolved_fits"):
                            tested, required = table[(slug, family, key)]
                            table[(slug, family, declared)] = (
                                f"{tested}, the declared calibration cell",
                                required,
                            )
                        control_key = f"{key}__plugin_only_control"
                        table[(slug, "interval_calibration", control_key)] = (
                            f"{words}, read with the plug-in-only standard error",
                            _RZ_CALIBRATION_CONTROL,
                        )
                        table[(slug, "oracle_condition", control_key)] = (
                            f"{words}, read with the plug-in-only standard error",
                            _RZ_ORACLE,
                        )
                        table[(slug, "unsolved_fits", control_key)] = (
                            f"{words}, read with the plug-in-only standard error: share of fits "
                            "with an unsolved stage score",
                            _RZ_NO_VERDICT,
                        )
            for estimand in estimands:
                for n in ladder:
                    key = f"{law}__D-both_over_A-both_{estimand}_n{n}"
                    table[(slug, "direct_analytic_se", key)] = (
                        f"{estimands[estimand]}: mean SE of the direct fit (D-both) over the "
                        f"analytic fit (A-both) on the same draws, at n = {n:,}",
                        _RZ_NO_VERDICT,
                    )
    for arm, arm_words in _RZ_OVERLAP_ARMS.items():
        for rung, rung_words in _RZ_OVERLAP_RUNGS.items():
            key = f"{arm}_{rung}"
            words = f"average treatment effect on law WO at {rung_words}, n = 2,000: {arm_words}"
            table[(_RZ_OVERLAP, "coverage_floor", key)] = (words, _RZ_FLOOR)
            table[(_RZ_OVERLAP, "reported", key)] = (words, _RZ_NO_VERDICT)
            table[(_RZ_OVERLAP, "oracle_condition", key)] = (words, _RZ_ORACLE)
            table[(_RZ_OVERLAP, "diagnostic_response", key)] = (
                f"{words}: the share of draws on which Tails.extreme fires on any stage",
                (
                    "exact 99% lower bound of the firing rate at least 0.80"
                    if rung == "severe"
                    else "exact 99% upper bound of the firing rate at most 0.10"
                ),
            )
    return table


STUDY_CELLS.update(_rz_cells())


# ------------------------------------------------------------------ R1: riesz-direct
#: ``riesz-direct`` (R1 plan 5.3). Mirrored from :mod:`tests.studies.riesz_direct`'s ``ARMS``,
#: ``LAW_ARMS`` and ladder, which this module cannot import.
_RZ_DIRECT = "riesz-direct"
_RZ_DIRECT_LAWS = {
    "dl_point": "law DL-point (a kinked outcome term outside FLEX's span)",
    "dl_mar": "law DL-mar (DL-point with the outcome missing at random)",
    "dl_mtp": "law DL-mtp (a continuous dose with a bounded density ratio)",
    "dl_na": "law NA",
}
_RZ_DIRECT_ARMS = {
    "D-sieve": "FLEX outcome fit, direct representer on the default cosine dictionary and tuning",
    "R-additive": "FLEX outcome fit, direct representer on the fixed rev-1 additive dictionary",
    "C-fixed": "FLEX outcome fit, direct representer on a fixed main-terms dictionary",
    "D-appendix": "FLEX outcome fit, direct representer on the default dictionary with "
    'tuning="appendix"',
    "C-invalid": "the D-sieve fit read with the plug-in-only standard error",
}
_RZ_DIRECT_ESTIMANDS = {
    "ate": "average treatment effect",
    "smooth": "mean under the smooth policy P-smooth, d(a) = a + 0.5 a (1 - a)",
    "cap": "mean under the capped policy P-cap, Shift(0.2, cap=1.0)",
}
_RZ_DIRECT_MEMBERS = {
    "1": "the arm-1 representer",
    "0": "the arm-0 representer",
    "smooth": "the P-smooth representer",
    "cap": "the P-cap representer",
}
_RZ_DIRECT_LEVEL = "99% upper bound of the mean relative representer error below 0.20"
_RZ_DIRECT_LEVEL_CONTROL = "99% upper bound of the mean relative representer error at or above 0.20"
_RZ_ROOT_N_SLOPE = "slope interval inside the root-n band and excluding -1/4"

IMPLEMENTATIONS.update(
    {
        "cleverly-riesz-direct": (
            '`cleverly` `RieszTMLE` (`method="riesz_tmle"`), direct representer on the default '
            "dictionary, ten folds"
        ),
    }
)
STUDY_SCENARIOS.update(
    {
        (_RZ_DIRECT, "dl_point_n4000"): (
            "law DL-point at n = 4,000: W1, W2 ~ U(-1, 1), W3 ~ Bern(0.5), a binary treatment and "
            "a binary outcome with a kink at W1 = 0.2; the FLEX sieve outcome fit and the direct "
            "representer on the default dictionary"
        ),
    }
)
STUDY_ESTIMANDS.update({(_RZ_DIRECT, key): words for key, words in _RZ_DIRECT_ESTIMANDS.items()})
PROPERTIES.update(
    {
        "ladder_bias": "the estimate is unbiased at every rung of the sample-size ladder",
        "outcome_limit": (
            "the mean distance of the outcome fit from FLEX's declared population limit, "
            "reported with no verdict"
        ),
        "representer_level": (
            "the learned representer's relative error is small on a law whose representer the "
            "default dictionary can approximate, and a dictionary that misses it fails the bound"
        ),
        "representer_rate": (
            "the slope of the representer's log mean relative error on log n, reported with no "
            "verdict"
        ),
    }
)


def _rz_direct_cell(law: str, arm: str, estimand: str, n: int) -> str:
    """One ``riesz-direct`` cell in words."""
    return (
        f"{_RZ_DIRECT_ESTIMANDS[estimand]} on {_RZ_DIRECT_LAWS[law]} at n = {n:,}: "
        f"{_RZ_DIRECT_ARMS[arm]}"
    )


def _rz_direct_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    """Every property cell of ``riesz-direct``, keyed as ``STUDY_CELLS`` is."""
    table: dict[tuple[str, str, str], tuple[str, str]] = {}
    ladder = (1_000, 2_000, 4_000)
    gated = {"dl_point": "ate", "dl_mar": "ate", "dl_mtp": "smooth", "dl_na": "ate"}
    law_arms = {
        "dl_point": ("D-sieve", "C-fixed", "D-appendix"),
        "dl_mar": ("D-sieve",),
        "dl_mtp": ("D-sieve",),
        "dl_na": ("D-sieve", "R-additive"),
    }

    def edges(key: str, words: str) -> None:
        table[(_RZ_DIRECT, "c1_edges", key)] = (
            f"{words}: share of c1 selections at the grid's low and high edges",
            _RZ_NO_VERDICT,
        )

    for law, estimand in gated.items():
        for n in ladder:
            key = f"{law}__D-sieve_{estimand}_n{n}"
            words = _rz_direct_cell(law, "D-sieve", estimand, n)
            family = "ladder_bias" if law == "dl_mtp" else "root_n_and_efficiency"
            table[(_RZ_DIRECT, family, key)] = (words, _RZ_BIAS)
            edges(key, words)
            table[(_RZ_DIRECT, "outcome_limit", f"{law}__D-sieve_n{n}")] = (
                f"{_RZ_DIRECT_LAWS[law]} at n = {n:,}: the mean outcome-limit statistic of the "
                f"FLEX fit on the {_RZ_DIRECT_ESTIMANDS[estimand]}, in SD units",
                _RZ_NO_VERDICT,
            )
            if n == 4_000:
                declared = f"{key}__declared"
                table[(_RZ_DIRECT, "interval_calibration", declared)] = (
                    f"{words}, the declared calibration cell",
                    _RZ_CALIBRATION,
                )
                table[(_RZ_DIRECT, "oracle_condition", declared)] = (
                    f"{words}, the declared calibration cell",
                    _RZ_ORACLE,
                )
                edges(declared, f"{words}, the declared calibration cell")
            for arm in law_arms[law][1:]:
                other = f"{law}__{arm}_ate_n{n}"
                other_words = _rz_direct_cell(law, arm, "ate", n)
                table[(_RZ_DIRECT, "reported", other)] = (other_words, _RZ_NO_VERDICT)
                edges(other, other_words)
        if law == "dl_mtp":
            for n in ladder:
                key = f"{law}__D-sieve_cap_n{n}"
                words = _rz_direct_cell(law, "D-sieve", "cap", n)
                table[(_RZ_DIRECT, "reported", key)] = (words, _RZ_NO_VERDICT)
                edges(key, words)
        members = ("smooth", "cap") if law == "dl_mtp" else ("1", "0")
        for member in members:
            table[(_RZ_DIRECT, "representer_rate", f"{law}__D-sieve_{member}")] = (
                f"{_RZ_DIRECT_LAWS[law]}, D-sieve: slope of the log mean relative error of "
                f"{_RZ_DIRECT_MEMBERS[member]} on log n over n = 1,000, 2,000 and 4,000",
                _RZ_NO_VERDICT,
            )
        if law != "dl_mtp":
            table[(_RZ_DIRECT, "root_n_rate", f"{law}__empirical_sd")] = (
                f"{_RZ_DIRECT_LAWS[law]}, D-sieve: log empirical spread of the ATE estimates "
                "regressed on log n across three sizes",
                _RZ_ROOT_N_SLOPE,
            )
            table[(_RZ_DIRECT, "root_n_rate", f"{law}__reported_se")] = (
                f"{_RZ_DIRECT_LAWS[law]}, D-sieve: the same regression applied to the mean "
                "reported standard error",
                _RZ_ROOT_N_SLOPE,
            )
    for arm in ("D-sieve", "R-additive"):
        for member in ("1", "0"):
            table[(_RZ_DIRECT, "representer_level", f"dl_na__{arm}_arm{member}_n4000")] = (
                f"law NA at n = 4,000: {_RZ_DIRECT_ARMS[arm]}: mean relative error of "
                f"{_RZ_DIRECT_MEMBERS[member]}",
                _RZ_DIRECT_LEVEL if arm == "D-sieve" else _RZ_DIRECT_LEVEL_CONTROL,
            )
    control = "dl_point__C-invalid_ate_n4000__plugin_only_control"
    control_words = (
        f"{_rz_direct_cell('dl_point', 'C-invalid', 'ate', 4_000)}, read with the plug-in-only "
        "standard error"
    )
    table[(_RZ_DIRECT, "interval_calibration", control)] = (control_words, _RZ_CALIBRATION_CONTROL)
    table[(_RZ_DIRECT, "oracle_condition", control)] = (control_words, _RZ_ORACLE)
    edges(control, control_words)
    return table


STUDY_CELLS.update(_rz_direct_cells())
#: ``point-mtp-tuning`` (X75 S2): ``Shift(1.0, cap=DoseQuantile(q))`` fitted by point ``TMLE``
#: on the point law of ``tests/law_q_point_tuning.py``, with the X75 compositions.  The labels,
#: fit sets and controls are those of ``tests/studies/canonical_point_mtp_tuning.py``.
_PMT_SLUG = "point-mtp-tuning"
IMPLEMENTATIONS["cleverly-point-mtp-tuning"] = (
    "`cleverly` point TMLE under a shift with a tuned cap, and under a fitted policy"
)
STUDY_SCENARIOS[_PMT_SLUG, "population_quantile_tmle"] = (
    "point law Q with a dose-quantile cap at q = 0.5, TMLE in sample, the oracle density"
)
STUDY_ESTIMANDS[_PMT_SLUG, "ey_policy[tuned]"] = (
    "mean outcome under the plan add 1 to the dose where the result stays below the tuned cap"
)
_PMT_ARMS = {
    "population_quantile_tau2": "the population target of the dose-quantile cap, in sample",
    "population_quantile_stratum0_tau2": (
        "the stratum S = 0 row of the dose-quantile cap tuned within each baseline stratum"
    ),
    "population_quantile_stratum1_tau2": (
        "the stratum S = 1 row of the dose-quantile cap tuned within each baseline stratum"
    ),
    "population_quantile_stratum2_tau2": (
        "the stratum S = 2 row of the dose-quantile cap tuned within each baseline stratum"
    ),
    "population_quantile_strata_marginal_tau2": (
        "the marginal row of the dose-quantile cap tuned within each baseline stratum, at n = 6,000"
    ),
    "population_quantile_missing_tau2": (
        "the population target of the dose-quantile cap, the outcome missing at random given "
        "the dose"
    ),
    "population_quantile_level0_tau2": (
        "the population target of the dose-quantile cap with the binary intermediate set to 0"
    ),
    "population_quantile_level1_tau2": (
        "the population target of the dose-quantile cap with the binary intermediate set to 1"
    ),
    "population_quantile_atoms_tau2": (
        "the population target of the dose-quantile cap at q = 0.8 on a dose with a declared atom"
    ),
    "fold_average_fitted_tau2": (
        "the fold-average target of a fitted policy, five cross-fitted folds"
    ),
}
_PMT_CONTROLS = {
    "shrunken_se_control": (
        "the reported standard errors are multiplied by a declared factor below one",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "noise_control": (
        "a declared scale of independent noise is added to each estimate",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "term_dropped_control": (
        "the reported standard error omits the tuning term of the curve",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "pooled_tuner_truth_control": (
        "the stratum row is scored on its mean under a cap at the pooled dose quantile",
        "the coverage interval must fall below the calibration band",
    ),
    "respondent_truth_control": (
        "the rows are scored on the mean under a cap at the respondents' dose quantile",
        "the coverage interval must fall below the calibration band",
    ),
}
STUDY_CELLS.update(
    {
        **{
            (_PMT_SLUG, "interval_calibration", f"{label}__correctly_specified"): (
                f"{words}: both nuisances are correctly specified",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for label, words in _PMT_ARMS.items()
        },
        **{
            (_PMT_SLUG, "interval_calibration", f"{label}__{control}"): (
                f"{_PMT_ARMS[label]}: {tested}",
                required,
            )
            for label in _PMT_ARMS
            for control, (tested, required) in _PMT_CONTROLS.items()
        },
    }
)


#: ``mtp-tuning-extensions`` (X75 S1): tuned caps at a dose with declared atoms, a fitted policy,
#: a declared stopping rule and repeated splits, on the two-node laws Q, QA and Q2A of
#: ``tests/law_q_tuned.py`` and ``tests/law_q_tuned_atoms.py``.  The labels and controls are those
#: of ``tests/studies/canonical_mtp_tuning_extensions.py``.
_MTE_SLUG = "mtp-tuning-extensions"
IMPLEMENTATIONS["cleverly-mtp-tuning-extensions"] = (
    "`cleverly` LTMLE and SDR under tuned caps at a dose with atoms, fitted policies, stopping "
    "rules and repeated splits"
)
STUDY_SCENARIOS.update(
    {
        (_MTE_SLUG, f"population_quantile_atoms_{estimator}"): (
            "two-node law QA (atom 0 of mass 0.5 at node 2) with dose-quantile caps, "
            f"{estimator.upper()}"
        )
        for estimator in ("ltmle", "sdr")
    }
)
_MTE_ARMS = {
    "population_quantile_atoms": (
        "law QA, one fold, the population target of a dose-quantile cap at 0.75 that holds the atom"
    ),
    "population_quantile_in_jump": (
        "law QA, one fold, the population target of a dose-quantile cap at 0.45, on the atom"
    ),
    "population_regression_atoms": (
        "law Q2A (atoms 0 and 1), one fold, the population target of a linear quantile "
        "regression cap on W"
    ),
    "fold_average_quantile_atoms": (
        "law QA, five folds, the fold-average target of the dose-quantile cap at 0.75"
    ),
    "fold_average_fitted": (
        "law Q, five folds, the fold-average target of a fitted policy at node 2"
    ),
    "fold_average_stopping": (
        "law Q, five folds, the fold-average target under stopping='sample_size' with a "
        "step bound of 0.1"
    ),
    "population_quantile_repeats": (
        "law Q, five folds on the classifier route repeated three times, the population target"
    ),
}
_MTE_CONTROLS = {
    "shrunken_se_control": (
        "the reported standard errors are multiplied by a declared factor below one",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "noise_control": (
        "a declared scale of independent noise is added to each estimate",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "term_dropped_control": (
        "the reported standard error omits the tuning term of the curve",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "atom_normalisation_control": (
        "node 2's tuning term divides the continuous sub-density by the weight off the atom",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "atom_term_dropped_control": (
        "the reported standard error omits the atom term of node 2's cap derivative",
        "the SE-ratio interval must fall below the calibration band",
    ),
    "continuity_form_control": (
        "the curve adds the continuity form of node 2's tuner influence at a quantile on the atom",
        "the SE-ratio interval must fall above the calibration band",
    ),
    "population_truth_control": (
        "the fold-average rows are scored on the population target",
        "the SE-ratio interval must fall below the calibration band",
    ),
}
STUDY_CELLS.update(
    {
        **{
            (_MTE_SLUG, "interval_calibration", f"{label}__correctly_specified"): (
                f"{words}: both nuisances are correctly specified",
                "SE ratio and coverage intervals both inside their calibration bands",
            )
            for label, words in _MTE_ARMS.items()
        },
        **{
            (_MTE_SLUG, "interval_calibration", f"{label}__{control}"): (
                f"{_MTE_ARMS[label]}: {tested}",
                required,
            )
            for label in _MTE_ARMS
            for control, (tested, required) in _MTE_CONTROLS.items()
        },
    }
)


# ------------------------------------------------------------------ blip-projection (X99)
#: The scenes of ``blip-projection`` and its ladder, mirrored from
#: ``tests.studies.blip_projection.SCENES``, which this module cannot import.
_BP_SCENES = {
    "p_cf": "law P (three binary nodes, censoring at or after each declared node), the "
    "saturated outcome and main-terms GLM mechanisms, ten folds, n = 4,000",
    "p_is": "law P with the same learners fitted in sample (one fold), n = 4,000",
    "q_cf": "law Q (censoring before nodes 2 and 3, so the pre-node stage B), the saturated "
    "fits, ten folds, n = 16,000",
    "k_cf": "law K (node 2 of three levels), the saturated fits, ten folds, n = 4,000",
    "s_cf": "law S (three nodes, complete data, the blip in the span of its features), the "
    "saturated fits, ten folds, n = 4,000",
    "snm_s": "StructuralNestedMean on the draws of law S",
    "v_cf": "law V (survival, the risk at node 3), the saturated fits, ten folds, n = 16,000",
    "n_sl": "law N (continuous covariates), the study Super Learner with a CatBoost member for "
    "every nuisance, five folds, n = 4,000",
    "d_q": "law P with intercept-only outcome regressions and correct mechanisms",
    "d_g": "law P with the correct outcome and an intercept-only treatment mechanism",
    "d_pi": "law Q, nodes 2 and 3, with an intercept-only node-1 retention",
    "d_r": "law Q, nodes 2 and 3, with intercept-only stage-B regressions",
    "c_pre": "law Q, node 2, with stage B on complete cases (the mutation M9)",
    "c_v": "law P, node 2, with stage A fitted on the features alone (the mutation M3)",
    "c_untargeted": "law P, node 2, D-Q's learners with no fluctuation at any node",
    "p0_paired": "law P0 (the blip outside the span of its features), the paired "
    "BlipProjection fit",
    "l_2000": "law N, N-sl's fit at n = 2,000",
}
_BP_FEATURES = {
    "intercept": "intercept",
    "w": "coefficient of W",
    "w2": "coefficient of W2",
    "a1": "coefficient of A1",
    "l2": "coefficient of L2",
    "l3": "coefficient of L3",
}
_BP_LABEL = re.compile(r"^a(?P<node>\d)_(?P<level>\d)_(?P<feature>[a-z0-9]+?)(?P<t3>_t3)?$")


def _bp_coefficient(label: str) -> str:
    match = _BP_LABEL.match(label)
    if match is None:
        raise Undescribed(f"no blip-projection coefficient {label!r}")
    words = (
        f"node-{match.group('node')} blip projection at level {match.group('level')}, "
        f"{_BP_FEATURES[match.group('feature')]}"
    )
    return words + (", risk at node 3" if match.group("t3") else "")


_BP_CALIBRATION = "SE-ratio interval inside 0.93-1.07 and exact coverage interval inside 0.92-0.98"
_BP_REPORTED = "reported only"
_BP_CELLS: dict[tuple[str, str], tuple[str, str]] = {}
for _slug, _family, _cell in (
    ("blip-projection", "bias", "a1_1_intercept__d_g"),
    ("blip-projection", "bias", "a1_1_intercept__d_q"),
    ("blip-projection", "bias", "a1_1_w__d_g"),
    ("blip-projection", "bias", "a1_1_w__d_q"),
    ("blip-projection", "bias", "a2_1_a1__c_pre"),
    ("blip-projection", "bias", "a2_1_a1__c_untargeted"),
    ("blip-projection", "bias", "a2_1_a1__d_g"),
    ("blip-projection", "bias", "a2_1_a1__d_q"),
    ("blip-projection", "bias", "a2_1_a1__p0_paired"),
    ("blip-projection", "bias", "a2_1_intercept__c_pre"),
    ("blip-projection", "bias", "a2_1_intercept__c_untargeted"),
    ("blip-projection", "bias", "a2_1_intercept__c_v"),
    ("blip-projection", "bias", "a2_1_intercept__p0_paired"),
    ("blip-projection", "bias", "a2_1_l2__c_untargeted"),
    ("blip-projection", "bias", "a2_1_l2__d_g"),
    ("blip-projection", "bias", "a2_1_l2__d_pi"),
    ("blip-projection", "bias", "a2_1_l2__d_q"),
    ("blip-projection", "bias", "a2_1_l2__d_r"),
    ("blip-projection", "bias", "a2_1_l2__p0_paired"),
    ("blip-projection", "bias", "a3_1_intercept__d_pi"),
    ("blip-projection", "bias", "a3_1_intercept__d_r"),
    ("blip-projection", "bias", "a3_1_l3__d_pi"),
    ("blip-projection", "bias", "a3_1_l3__d_r"),
):
    _label, _scene = _cell.split("__")
    _control = _scene.startswith("c_")
    _BP_CELLS[_family, _cell] = (
        f"{_bp_coefficient(_label)}: {_BP_SCENES[_scene]}",
        "99% bias interval lies outside 0.10 SD"
        if _control
        else "99% bias interval inside 0.10 SD",
    )
for _cell in (
    "a2_1_a1__d_pi",
    "a2_1_a1__d_r",
    "a2_1_intercept__d_g",
    "a2_1_intercept__d_pi",
    "a2_1_intercept__d_q",
    "a2_1_intercept__d_r",
):
    _label, _scene = _cell.split("__")
    _BP_CELLS["double_robustness", _cell] = (
        f"{_bp_coefficient(_label)}: {_BP_SCENES[_scene]}",
        "99% bias interval inside 0.10 SD, SE ratio between 0.1 and 10",
    )
for _scene, _labels in (
    ("p_cf", ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2")),
    ("p_is", ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2")),
    ("k_cf", ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2", "a2_2_a1")),
    ("k_cf", ("a2_2_intercept", "a2_2_l2")),
    (
        "s_cf",
        ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2", "a3_1_intercept"),
    ),
    ("s_cf", ("a3_1_l3",)),
    (
        "snm_s",
        ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2", "a3_1_intercept"),
    ),
    ("snm_s", ("a3_1_l3",)),
    (
        "q_cf",
        ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2", "a3_1_intercept"),
    ),
    ("q_cf", ("a3_1_l3",)),
    ("v_cf", ("a1_1_intercept_t3", "a1_1_w_t3", "a2_1_a1_t3", "a2_1_intercept_t3")),
    ("v_cf", ("a2_1_l2_t3",)),
    ("n_sl", ("a1_1_intercept", "a1_1_w2", "a2_1_a1", "a2_1_intercept", "a2_1_l2")),
):
    _reported = _scene in {"p_is", "snm_s"}
    for _label in _labels:
        _BP_CELLS["interval_calibration", f"{_label}__{_scene}"] = (
            f"{_bp_coefficient(_label)}: {_BP_SCENES[_scene]}",
            _BP_REPORTED if _reported else _BP_CALIBRATION,
        )
for _label in ("a2_1_a1", "a2_1_intercept", "a2_1_l2"):
    _BP_CELLS["interval_calibration", f"{_label}__c_later__term_dropped_control"] = (
        f"{_bp_coefficient(_label)}: law P with the influence curve missing its later-node "
        "terms (the mutation M4)",
        "the SE-ratio interval must fall below the calibration band",
    )
for _scene in ("p_cf", "p_is", "q_cf", "k_cf", "s_cf", "v_cf", "n_sl"):
    _BP_CELLS["simultaneous_coverage", f"{_scene}__joint_wald"] = (
        f"the joint Wald test of every coefficient of {_BP_SCENES[_scene]}",
        _BP_REPORTED if _scene == "p_is" else "exact joint coverage interval inside 0.92-0.98",
    )
for _label in ("a1_1_intercept", "a1_1_w", "a2_1_a1", "a2_1_intercept", "a2_1_l2"):
    _BP_CELLS["structural_comparison", f"{_label}__snm_s_paired"] = (
        f"{_bp_coefficient(_label)}: StructuralNestedMean minus BlipProjection on the same "
        "draws of law S",
        _BP_REPORTED,
    )
for _label in ("a3_1_intercept", "a3_1_l3"):
    _BP_CELLS["structural_comparison", f"{_label}__snm_s_paired"] = (
        f"{_bp_coefficient(_label)}: StructuralNestedMean minus BlipProjection on the same "
        "draws of law S",
        _BP_REPORTED,
    )
for _label in ("a2_1_a1", "a2_1_intercept", "a2_1_l2"):
    _BP_CELLS["structural_comparison", f"{_label}__snm_p0"] = (
        f"{_bp_coefficient(_label)}: StructuralNestedMean on law P0, where the blip is outside "
        "the span of its features, against the projection's truth",
        _BP_REPORTED,
    )
for (_family, _cell), _words in _BP_CELLS.items():
    STUDY_CELLS["blip-projection", _family, _cell] = _words
for _label in ("a1_1_intercept", "a1_1_w2", "a2_1_a1", "a2_1_intercept", "a2_1_l2"):
    STUDY_CELLS["blip-projection-ladder", "interval_calibration", f"{_label}__l_2000"] = (
        f"{_bp_coefficient(_label)}: {_BP_SCENES['l_2000']}",
        _BP_REPORTED,
    )
PROPERTIES["structural_comparison"] = (
    "StructuralNestedMean beside the blip projection: the same coefficients where the blip is "
    "in the span of the features, and where it is not"
)
STUDY_SCENARIOS["blip-projection", "p_crossfit"] = _BP_SCENES["p_cf"]
STUDY_SCENARIOS["blip-projection-ladder", "l_1000"] = "law N, N-sl's fit at n = 1,000"
for _slug, _estimands in (
    ("blip-projection", (("A1", "intercept"), ("A1", "W"), ("A2", "intercept"), ("A2", "L2"))),
    ("blip-projection", (("A2", "A1"),)),
    (
        "blip-projection-ladder",
        (("A1", "intercept"), ("A1", "W2"), ("A2", "intercept"), ("A2", "L2"), ("A2", "A1")),
    ),
):
    for _node, _feature in _estimands:
        _words = _BP_FEATURES[_feature.lower()]
        STUDY_ESTIMANDS[_slug, f"blip_projection[{_node}:1.0:{_feature}]"] = (
            f"node-{_node[1]} blip projection at level 1, {_words}"
        )
#: ``replicate-weight-tmle`` (X2 S1): survey replicate-weight variances of the point TMLE on a
#: two-stage survey law.  The cells and arms are those of ``tests/studies/replicate_weight_tmle.py``,
#: which this module cannot import.
_RWT_SLUG = "replicate-weight-tmle"
_RWT_LAW = (
    "a two-stage survey law, PSUs of 20 rows sampled with probability rising in W1, a "
    "continuous outcome and a binary treatment"
)
STUDY_SCENARIOS[(_RWT_SLUG, "a31_linearized_brr")] = (
    f"{_RWT_LAW}, 31 strata of two PSUs; in-sample TMLE with a linear outcome regression per arm "
    "and a logistic propensity, the linearized BRR variance on t with the design df"
)
PROPERTIES["replicate_variance"] = (
    "the replicate-weight variance of the TMLE (point or longitudinal), linearized (L) or "
    "refitted (R), gives a calibrated interval on t with the design df"
)
_RWT_CELLS = {
    "A15": "in sample with correctly specified GLMs, 15 strata of two PSUs",
    "A31": "in sample with correctly specified GLMs, 31 strata of two PSUs",
    "A63": "in sample with correctly specified GLMs, 63 strata of two PSUs",
    "A31m": "in sample with an outcome regression that omits W1, 31 strata of two PSUs",
    "B15": "five-fold cross-fitted with a fixed two-learner ensemble, 15 strata of two PSUs",
    "B31": "five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs",
    "B63": "five-fold cross-fitted with a fixed two-learner ensemble, 63 strata of two PSUs",
    "S3": "five-fold cross-fitted with a fixed two-learner ensemble, 10 strata of three PSUs",
    "U": "five-fold cross-fitted with a fixed two-learner ensemble, 31 PSUs without strata",
    "P": (
        "five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs, "
        "post-stratified weights with every replicate recalibrated"
    ),
    "R0": (
        "five-fold cross-fitted with a fixed two-learner ensemble, 31 strata of two PSUs, the "
        "replicates declared without strata"
    ),
    "UW": "in sample with correctly specified GLMs, 31 strata of two PSUs, no weights",
}
_RWT_TYPES = {
    "brr": "BRR",
    "fay": "Fay (rho 0.5)",
    "jkn": "JKn",
    "jk1": "JK1",
    "bootstrap": "the Rao-Wu bootstrap (200 replicates)",
}
_RWT_POSITIVE = (
    "G0: the 99% bootstrap interval of the shown-draw SE ratio inside [0.93, 1.07]; G1: the "
    "exact 99% lower end of all-draw coverage on t at least 0.90, a withheld refit a miss; G2: "
    "the bias inside 0.25 empirical SD"
)
_RWT_CONTROLS = {
    "iid_control": (
        "the influence variance with no clustering, paired with (L) BRR",
        "the 99% upper end of the paired SE ratio below 0.80",
    ),
    "cluster_ic_witness": (
        "the PSU-clustered influence variance with no strata, paired with (L) BRR",
        "the 99% lower end of the paired SE ratio at least 1.05",
    ),
    "fay_with_brr_constants": (
        "the Fay replicates read with BRR's constants, paired with (L) Fay",
        "the 99% upper end of the paired SE ratio below 0.80",
    ),
    "fay_with_one_minus_rho": (
        "the Fay replicates scaled by 1/(r(1 - rho)), paired with (L) Fay",
        "the 99% upper end of the paired SE ratio below 0.80",
    ),
    "jkn_with_jk1_constants": (
        "the JKn replicates read with JK1's constants, paired with (L) JKn",
        "the 99% lower end of the paired SE ratio above 1.20",
    ),
    "p_not_recalibrated": (
        "the post-stratified BRR replicates without recalibration, paired with (L) BRR",
        "the 99% lower end of the paired SE ratio above 1.20",
    ),
    "linearized_under_misspecification": (
        "the linearized BRR variance under the misspecified outcome regression, paired with "
        "(R) BRR, the refit-path witness",
        "the 99% lower end of the paired SE ratio above 1.20",
    ),
    "unweighted_bias_control": (
        "the unweighted fit of the weighted estimand",
        "the 99% interval of the bias wholly beyond twice the bias margin, 0.5 empirical SD",
    ),
}


def _rwt_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    out: dict[tuple[str, str, str], tuple[str, str]] = {}
    positives = {
        "A15": ("linearized", "refit"),
        "A31": ("linearized", "refit"),
        "A63": ("linearized", "refit"),
        "A31m": ("refit",),
        "B15": ("linearized",),
        "B31": ("linearized",),
        "B63": ("linearized",),
    }
    for cell, routes in positives.items():
        for route in routes:
            kinds = ("brr", "fay", "jkn") + (("bootstrap",) if route == "linearized" else ())
            for kind in kinds:
                label = "(L)" if route == "linearized" else "(R)"
                out[_RWT_SLUG, "replicate_variance", f"{cell}__{route}_{kind}"] = (
                    f"{_RWT_CELLS[cell]}: {label} on {_RWT_TYPES[kind]}",
                    _RWT_POSITIVE,
                )
    for cell, kinds in {
        "S3": ("jkn", "bootstrap"),
        "U": ("jk1", "bootstrap"),
        "P": ("brr",),
    }.items():
        for kind in kinds:
            out[_RWT_SLUG, "replicate_variance", f"{cell}__linearized_{kind}"] = (
                f"{_RWT_CELLS[cell]}: (L) on {_RWT_TYPES[kind]}",
                _RWT_POSITIVE,
            )
    for kind in ("brr", "jkn"):
        out[_RWT_SLUG, "replicate_variance", f"R0__linearized_{kind}"] = (
            f"{_RWT_CELLS['R0']}: (L) on {_RWT_TYPES[kind]}",
            "none. The row is a diagnostic and states no verdict",
        )
    for cell in ("A31", "B31"):
        for arm in (
            "iid_control",
            "cluster_ic_witness",
            "fay_with_brr_constants",
            "fay_with_one_minus_rho",
            "jkn_with_jk1_constants",
        ):
            tested, required = _RWT_CONTROLS[arm]
            out[_RWT_SLUG, "replicate_variance", f"{cell}__{arm}"] = (
                f"{_RWT_CELLS[cell]}: {tested}",
                required,
            )
    for cell, arm in (
        ("P", "p_not_recalibrated"),
        ("A31m", "linearized_under_misspecification"),
        ("UW", "unweighted_bias_control"),
    ):
        tested, required = _RWT_CONTROLS[arm]
        out[_RWT_SLUG, "replicate_variance", f"{cell}__{arm}"] = (
            f"{_RWT_CELLS[cell]}: {tested}",
            required,
        )
    return out


STUDY_CELLS.update(_rwt_cells())


#: ``replicate-weight-ltmle`` (X2 S2): survey replicate-weight variances of LTMLE on a
#: two-node survey law.  The cell and arms are those of ``tests/studies/replicate_weight_ltmle.py``,
#: which this module cannot import.
_RWL_SLUG = "replicate-weight-ltmle"
_RWL_CELL = (
    "a two-stage survey law with two binary treatment nodes, a binary time-varying covariate and "
    "a binary end-of-study outcome, 31 strata of two PSUs of 40 rows (n = 2,480); in-sample LTMLE "
    "with correctly specified logistic node regressions and mechanisms"
)
STUDY_SCENARIOS[(_RWL_SLUG, "l31_linearized_brr")] = (
    f"{_RWL_CELL}, the linearized BRR variance on t with the design df"
)
_RWL_POSITIVE = _RWT_POSITIVE
_RWL_CONTROLS = {
    "iid_control": (
        "the influence variance with no clustering, paired with (L) BRR",
        "the 99% upper end of the paired SE ratio below 0.80",
    ),
    "cluster_ic_witness": (
        "the PSU-clustered influence variance with no strata, paired with (L) BRR",
        "the 99% lower end of the paired SE ratio at least 1.10",
    ),
    "jkn_with_jk1_constants": _RWT_CONTROLS["jkn_with_jk1_constants"],
}
STUDY_CELLS.update(
    {
        **{
            (_RWL_SLUG, "replicate_variance", f"L31__{route}_{kind}"): (
                f"{_RWL_CELL}: {label} on {_RWT_TYPES[kind]}",
                _RWL_POSITIVE,
            )
            for route, label in (("linearized", "(L)"), ("refit", "(R)"))
            for kind in ("brr", "jkn")
        },
        **{
            (_RWL_SLUG, "replicate_variance", f"L31__{arm}"): (f"{_RWL_CELL}: {tested}", required)
            for arm, (tested, required) in _RWL_CONTROLS.items()
        },
    }
)


#: ``learner-assessment-point`` (X130 Part A): the subsample ladder of ``refute`` and the
#: training-size drift of ``diagnostics.learners()``, read on pipelines of known status.  The law,
#: the pipelines and the cells are those of ``tests/studies/learner_assessment_point.py`` and
#: ``tests/studies/_learner_assessment_laws.py``, which this module does not import.
_LAP_SLUG = "learner-assessment-point"
IMPLEMENTATIONS["cleverly-learner-assessment"] = (
    "`cleverly` cross-fitted `TMLE` of pipeline P-ok (a degree-2 polynomial GLM and extremely "
    "randomized trees in the outcome Super Learner, a pairwise-interaction logistic propensity), "
    "the primary phase of the learner-assessment study: a sanity row on the law"
)
STUDY_SCENARIOS[(_LAP_SLUG, "L1")] = (
    "law L1: four normal covariates and two fair coins, a nonlinear outcome with an effect that "
    "varies with W1 and B2 and heteroscedastic noise, n = 1,000"
)
STUDY_ESTIMANDS[(_LAP_SLUG, "ate")] = "the average treatment effect, exactly 1.25 under L1"
PROPERTIES.update(
    {
        "learner_ladder": (
            "the subsample ladder of `refute` rejects on an in-sample pipeline whose SE falls "
            "short of its spread, more often than on a pipeline known to work, and its reading "
            "moves exactly with a rescaled SE"
        ),
        "learner_drift": (
            "the training-size drift of `diagnostics.learners()` on pipelines of known status, "
            "reported as a reading with no verdict"
        ),
        "learner_drift_tuning": (
            "the drift check's Delta(1/2) agrees, data set by data set, with the study code's own "
            "Delta(1/2) from refits on half the rows"
        ),
        "learner_slow_status": (
            "the direct simulation of the slow pipeline P-slow at n = 1,000 and 4,000, reported "
            "with no verdict"
        ),
    }
)
_LAP_REPORTED = "reported with no verdict"
_LAP_PIPELINES = {
    "P-ok": "P-ok, a cross-fitted TMLE known to work at n = 1,000",
    "P-ins": "P-ins, an in-sample TMLE with a random-forest outcome, whose SE falls short",
    "P-par": "P-par, a cross-fitted TMLE with the true outcome basis",
    "P-mis": "P-mis, main-terms GLMs, biased",
    "P-slow": "P-slow, a cross-fitted nearest-neighbour TMLE, consistent but slow",
}
STUDY_CELLS.update(
    {
        **{
            (_LAP_SLUG, "learner_ladder", f"{pipeline}__{rung}"): (
                f"{_LAP_PIPELINES[pipeline]}: the rejection rate of the subset test at the "
                f"{fraction} rung (120 refits)",
                _LAP_REPORTED,
            )
            for pipeline in ("P-ok", "P-ins", "P-par")
            for rung, fraction in (("top", "0.7"), ("small", "0.2"))
            if (pipeline, rung) != ("P-ins", "top")
        },
        (_LAP_SLUG, "learner_ladder", "P-ins__top"): (
            f"{_LAP_PIPELINES['P-ins']}: the rejection rate of the subset test at the 0.7 rung "
            "(120 refits)",
            "rate at least 0.80, and its 95% Clopper-Pearson interval lies above P-ok's",
        ),
        (_LAP_SLUG, "learner_ladder", "P-ok__scaled_top"): (
            f"{_LAP_PIPELINES['P-ok']}: the 0.7 rung's rho read again with the stored SE scaled "
            "by 0.8",
            "every rho moves by exactly 1.25 (relative tolerance 1e-9)",
        ),
        **{
            (_LAP_SLUG, "learner_drift", f"{pipeline}__delta_half"): (
                f"{_LAP_PIPELINES[pipeline]}: the drift check's Delta(1/2) in SE, and whether "
                "its interval lies beyond 0.1",
                _LAP_REPORTED,
            )
            for pipeline in ("P-slow", "P-ok", "P-mis")
        },
        **{
            (_LAP_SLUG, "learner_drift", f"{pipeline}__base"): (
                f"{_LAP_PIPELINES[pipeline]}: the base fit's ATE beside the drift reading",
                _LAP_REPORTED,
            )
            for pipeline in ("P-slow", "P-ok")
        },
        (_LAP_SLUG, "learner_drift", "P-mis__blind_spot"): (
            f"{_LAP_PIPELINES['P-mis']}: whether the drift record states that a model that "
            "settles on the wrong answer does not drift",
            _LAP_REPORTED,
        ),
        **{
            (_LAP_SLUG, "learner_drift_tuning", f"{pipeline}__tool"): (
                f"{_LAP_PIPELINES[pipeline]}: the drift check's Delta(1/2) on a tuning data set",
                "the within-pipeline least-squares slope of the tool's Delta on the study code's "
                "has a 95% HC1 interval above 0, and at most 10% of 200 within-pipeline "
                "permutations pass the same rule",
            )
            for pipeline in ("P-slow", "P-ok")
        },
        **{
            (_LAP_SLUG, "learner_drift_tuning", f"{pipeline}__study"): (
                f"{_LAP_PIPELINES[pipeline]}: the study code's own Delta(1/2), the mean of 20 "
                "half-share refits through the public fitting path",
                _LAP_REPORTED,
            )
            for pipeline in ("P-slow", "P-ok")
        },
        **{
            (_LAP_SLUG, "learner_slow_status", f"P-slow__n{n}"): (
                f"{_LAP_PIPELINES['P-slow']}: its ATE and SE on 2,000 direct draws at n = {n:,}",
                _LAP_REPORTED,
            )
            for n in (1000, 4000)
        },
    }
)


#: ``learner-assessment-dose`` (X130 Part B): the coverage test of the dose density, the ratio
#: balance check, and the subsample ladder and drift on a dose, read on pipelines of known
#: status. Registered with the artifacts of its declared run at ``b7003652``. The laws,
#: pipelines and cells are those of ``tests/studies/learner_assessment_dose.py`` and
#: ``tests/studies/_learner_assessment_dose_laws.py``, which this module does not import.
_LAD_SLUG = "learner-assessment-dose"
IMPLEMENTATIONS["cleverly-learner-assessment-dose"] = (
    "`cleverly` cross-fitted `TMLE` of pipeline Q-ok (a degree-2 polynomial GLM and extremely "
    "randomized trees in the outcome Super Learner, a pairwise-W logistic hazard density), the "
    "primary phase of the dose learner-assessment study: a sanity row on the law"
)
STUDY_SCENARIOS[(_LAD_SLUG, "D1")] = (
    "law D1: four normal covariates and a fair coin, a Gaussian dose whose mean has a W3 B1 "
    "interaction, a nonlinear heteroscedastic outcome, n = 1,000"
)
STUDY_ESTIMANDS[(_LAD_SLUG, "shift")] = (
    "the mean outcome under Shift(0.5, cap=None), exactly 1.60025 under D1"
)
PROPERTIES.update(
    {
        "dose_coverage": (
            "the coverage test of `diagnostics.learners()` flags a density fitted without W2 "
            "more often than a density on every covariate, and neither the intercept basis nor "
            "the basis on the declared covariates does"
        ),
        "dose_balance": (
            "the ratio balance check flags a classifier-route ratio fitted without W2, and not "
            "when its moments read the declared covariates alone"
        ),
        "dose_oracle": (
            "the coverage and balance tests hold their level on the true density and ratio, "
            "and fail it when the null is broken on purpose"
        ),
        "dose_ladder": (
            "the subsample ladder of `refute` rejects upward on an in-sample pipeline more often "
            "than on a cross-fitted one, on a dose, and its reading moves exactly with a "
            "rescaled SE"
        ),
        "dose_drift": "the training-size drift on a dose, reported as a reading with no verdict",
        "dose_status": "the direct simulation of every pipeline, reported with no verdict",
    }
)
_LAD_REPORTED = "reported with no verdict"
_LAD_LEVEL = "at least 33 and at most 69 of 1,000 data sets rejected"
_LAD_ONE_SIDED = "at most 69 of 1,000 data sets flagged"
_LAD_EXCEEDS = "more than 69 of 1,000 data sets rejected (a control that must fail)"
_LAD_DETECTS = (
    "at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the "
    "valid pipeline's"
)
_LAD_NOT_DETECTS = "fails the detection rule (a control: the mutation cannot see the defect)"
_LAD_SEPARATES = (
    "its rate of upward rejections at the 0.7 rung has a 95% Clopper-Pearson interval above the "
    "valid pipeline's"
)
_LAD_PIPELINES = {
    "Q-ok": "Q-ok, a cross-fitted density-route TMLE with a valid estimate and an inexact hazard density",
    "Q-drop": "Q-drop, Q-ok with the density fitted without W2",
    "Q-ratio-ok": "Q-ratio-ok, a classifier-route TMLE with the interaction term",
    "Q-ratio-mis": "Q-ratio-mis, the classifier route fitted without W2",
    "Q-ratio-int": "Q-ratio-int, the classifier route without the W3 B1 interaction",
    "Q-ins": "Q-ins, an in-sample TMLE with a random-forest outcome, whose SE falls short",
    "Q-slow": "Q-slow, a cross-fitted nearest-neighbour outcome, consistent but slow",
    "Q-ok-M": "Q-ok-M, an in-sample TMLE with a degree-2 polynomial outcome on D1-M, outcomes missing at random",
    "Q-ins-M": "Q-ins-M, the in-sample random-forest pipeline on D1-M",
    "Q-ok-C": "Q-ok-C, Q-ok on D1-C, 200 clusters of 5",
    "Q-ins-C": "Q-ins-C, the in-sample random-forest pipeline on D1-C",
}
STUDY_CELLS.update(
    {
        (_LAD_SLUG, "dose_coverage", "Q-ok__coverage"): (
            f"{_LAD_PIPELINES['Q-ok']}: whether the coverage test's global p-value is at most 0.05",
            "read by G2's detection rule; the verdict is G2's, not one on this pipeline's density",
        ),
        (_LAD_SLUG, "dose_coverage", "Q-drop__coverage"): (
            f"{_LAD_PIPELINES['Q-drop']}: whether the coverage test's global p-value is at "
            "most 0.05",
            _LAD_DETECTS,
        ),
        (_LAD_SLUG, "dose_coverage", "Q-drop__intercept"): (
            f"{_LAD_PIPELINES['Q-drop']}: the coverage test on the intercept basis, a PIT "
            "uniformity test (C1)",
            _LAD_NOT_DETECTS,
        ),
        (_LAD_SLUG, "dose_coverage", "Q-drop__restricted"): (
            f"{_LAD_PIPELINES['Q-drop']}: the coverage test on the default basis of the "
            "declared covariates alone (C2)",
            _LAD_NOT_DETECTS,
        ),
        **{
            (_LAD_SLUG, "dose_coverage", f"{pipeline}__balance"): (
                f"{_LAD_PIPELINES[pipeline]}: whether the balance check flags its density-route "
                "ratio",
                _LAD_REPORTED,
            )
            for pipeline in ("Q-ok", "Q-drop")
        },
        (_LAD_SLUG, "dose_balance", "Q-ratio-ok__balance"): (
            f"{_LAD_PIPELINES['Q-ratio-ok']}: whether the balance check flags",
            "read by G4's detection rule; the verdict is G4's, not one on this pipeline's ratio",
        ),
        (_LAD_SLUG, "dose_balance", "Q-ratio-mis__balance"): (
            f"{_LAD_PIPELINES['Q-ratio-mis']}: whether the balance check flags",
            _LAD_DETECTS,
        ),
        (_LAD_SLUG, "dose_balance", "Q-ratio-mis__narrow"): (
            f"{_LAD_PIPELINES['Q-ratio-mis']}: the balance check with its functions on the "
            "declared covariates alone (C4)",
            _LAD_NOT_DETECTS,
        ),
        (_LAD_SLUG, "dose_balance", "Q-ratio-int__balance"): (
            f"{_LAD_PIPELINES['Q-ratio-int']}: whether the balance check flags",
            _LAD_REPORTED,
        ),
        (_LAD_SLUG, "dose_oracle", "D1__coverage"): (
            "the coverage test on D1's true density (G1)",
            _LAD_LEVEL,
        ),
        (_LAD_SLUG, "dose_oracle", "D1__balance"): (
            "the balance check on D1's true shift ratio (G3)",
            _LAD_ONE_SIDED,
        ),
        (_LAD_SLUG, "dose_oracle", "D1__balance_right_at_a"): (
            "the balance check with the right side read at the observed dose (C3)",
            _LAD_EXCEEDS,
        ),
        (_LAD_SLUG, "dose_oracle", "D1-C__coverage"): (
            "the coverage test on D1-C's true density, one row per cluster (G7)",
            _LAD_LEVEL,
        ),
        (_LAD_SLUG, "dose_oracle", "D1-C__coverage_all_rows"): (
            "the coverage test on D1-C reading every row (C5)",
            _LAD_EXCEEDS,
        ),
        (_LAD_SLUG, "dose_oracle", "D1-C__balance"): (
            "the balance check on D1-C's true ratio with the cluster sandwich (G8)",
            _LAD_ONE_SIDED,
        ),
        (_LAD_SLUG, "dose_oracle", "D1-C__balance_rows"): (
            "the balance check on D1-C with the row sandwich (C6)",
            _LAD_EXCEEDS,
        ),
        **{
            (_LAD_SLUG, "dose_ladder", f"{pipeline}__{rung}"): (
                f"{_LAD_PIPELINES[pipeline]}: rho at the {fraction} rung (120 refits) and its "
                "two-sided 5% test",
                _LAD_REPORTED,
            )
            for pipeline, rung, fraction in (
                ("Q-ok", "small", "0.2005"),
                ("Q-ins", "small", "0.2005"),
                ("Q-ok-M", "small", "0.2005"),
                ("Q-ins-M", "small", "0.2005"),
            )
        },
        **{
            (_LAD_SLUG, "dose_ladder", f"{valid}__top"): (
                f"{_LAD_PIPELINES[valid]}: rho at the 0.7 rung (120 refits) and its two-sided 5% "
                "test",
                f"read by {rule}'s separation rule; the verdict is {rule}'s, not one on this "
                "pipeline's SE",
            )
            for rule, valid in (("G5", "Q-ok"), ("G6", "Q-ok-C"), ("G9", "Q-ok-M"))
        },
        **{
            (_LAD_SLUG, "dose_ladder", f"{failing}__top"): (
                f"{_LAD_PIPELINES[failing]}: rho at the 0.7 rung (120 refits) and its two-sided "
                f"5% test, against {valid} ({rule})",
                _LAD_SEPARATES,
            )
            for rule, valid, failing in (
                ("G5", "Q-ok", "Q-ins"),
                ("G6", "Q-ok-C", "Q-ins-C"),
                ("G9", "Q-ok-M", "Q-ins-M"),
            )
        },
        (_LAD_SLUG, "dose_ladder", "Q-ok__scaled_top"): (
            f"{_LAD_PIPELINES['Q-ok']}: the 0.7 rung's rho read again with the stored SE scaled "
            "by 0.8 (G5')",
            "every rho moves by exactly 1.25 (relative tolerance 1e-9)",
        ),
        (_LAD_SLUG, "dose_ladder", "Q-ok-M__drift"): (
            f"{_LAD_PIPELINES['Q-ok-M']}: the drift check's Delta(1/2) on its ladder data sets",
            _LAD_REPORTED,
        ),
        (_LAD_SLUG, "dose_ladder", "Q-ok-M__overfit_refused"): (
            f"{_LAD_PIPELINES['Q-ok-M']}: whether the overfit gap reports the estimator's refusal",
            _LAD_REPORTED,
        ),
        **{
            (_LAD_SLUG, "dose_drift", f"{pipeline}__{cell}"): (
                f"{_LAD_PIPELINES[pipeline]}: {words}",
                _LAD_REPORTED,
            )
            for pipeline in ("Q-ok", "Q-slow")
            for cell, words in (
                ("delta_half", "the drift check's Delta(1/2) in SE and its interval"),
                ("base", "the base fit's shift estimate beside the drift reading"),
            )
        },
        **{
            (_LAD_SLUG, "dose_status", f"{pipeline}__n{n}"): (
                f"{_LAD_PIPELINES[pipeline]}: its estimate and SE on 2,000 direct draws at "
                f"n = {n:,}",
                _LAD_REPORTED,
            )
            for pipeline, n in (
                *((name, 1000) for name in _LAD_PIPELINES if name != "Q-ratio-int"),
                ("Q-slow", 4000),
            )
        },
    }
)


#: ``learner-assessment-families`` (X130 Part D): the history test of the mediation mechanisms,
#: the continuous-survival propensity and a point fit's propensity, and the subsample ladder and
#: drift on mediation and continuous survival, read on pipelines of known status. Registered with
#: the artifacts of its declared run at ``f203d7a3``. The laws, pipelines and cells are those of
#: ``tests/studies/learner_assessment_families.py`` and
#: ``tests/studies/_learner_assessment_families_laws.py``, which this module does not import.
_LAF_SLUG = "learner-assessment-families"
IMPLEMENTATIONS["cleverly-learner-assessment-families"] = (
    "`cleverly` `MediationTMLE` of pipeline P-ok-M (the registered `mediation-static` correctly "
    "specified nuisances, ten folds), the primary phase of the families learner-assessment "
    "study: a sanity row on law S"
)
STUDY_SCENARIOS[(_LAF_SLUG, "S")] = (
    "law S of `mediation-static`: three baseline covariates, a binary treatment, a binary "
    "mediator-outcome confounder Z, a binary and a normal mediator and a binary outcome, "
    "n = 2,000"
)
STUDY_ESTIMANDS[(_LAF_SLUG, "ide")] = (
    "the interventional direct effect, theta(1,0) minus theta(0,0), by quadrature under law S"
)
PROPERTIES.update(
    {
        "families_history": (
            "the history test of `diagnostics.learners()` flags a mechanism fitted without a "
            "variable it depends on (h without M1 on law S, a propensity without X3 and X4 on "
            "law CS, a propensity without W1 on law L1) more often than a valid pipeline, while "
            "its own-input and intercept-only bases do not, and an adaptive mechanism stays "
            "under its pilot cap"
        ),
        "families_history_small": (
            "the history test's detection of h without M1 at n = 1,000, reported with no verdict"
        ),
        "families_oracle": (
            "the history test holds its level when the true mechanisms are fitted as learners "
            "and read through `diagnostics.learners()`"
        ),
        "families_ladder": (
            "the subsample ladder of `refute` rejects upward on an in-sample mediation pipeline "
            "more often than on a cross-fitted one, and its reading moves exactly with a "
            "rescaled SE; the continuous-survival ladder is reported only"
        ),
        "families_drift": (
            "the training-size drift on mediation and continuous survival, reported as a reading "
            "with no verdict"
        ),
        "families_direct": (
            "the direct simulation of every pipeline with its measured nuisance error against "
            "the closed-form truth, reported with no verdict"
        ),
    }
)
_LAF_REPORTED = "reported with no verdict"
_LAF_LEVEL = "at least 31 and at most 71 of 1,000 data sets rejected at the unadjusted 5% level"
_LAF_DETECTS = (
    "at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the "
    "comparison pipeline's (the adaptive pipeline when M2 labels it valid adaptive, else the "
    "correctly specified one)"
)
_LAF_NOT_DETECTS = "fails the detection rule (a control that must fail)"
_LAF_PIPELINES = {
    "P-ok-M": "P-ok-M, the registered `mediation-static` correctly specified pipeline on law S",
    "P-hdrop": "P-hdrop, P-ok-M with h a GLM without M1 (a reduced h; the estimate stays "
    "consistent through b)",
    "P-hSL": "P-hSL, P-ok-M with h a Super Learner on (M, W)",
    "P-bSL": "P-bSL, P-ok-M with a cross-fitted Super Learner outcome regression b",
    "P-ins-M": "P-ins-M, P-ok-M with b an in-sample 50-tree random forest",
    "P-bslow": "P-bslow, P-ok-M with b a k-NN classifier, k = round(n^0.3)",
    "oracle-M": "oracle-M, the true g, h, q and r of law S fitted as learners",
    "P-ok-CS": "P-ok-CS, interaction Cox hazards and a main-terms logistic propensity on law CS",
    "P-gdrop-CS": "P-gdrop-CS, P-ok-CS with the propensity on X1 and X2 only",
    "P-gSL-CS": "P-gSL-CS, P-ok-CS with a Super Learner propensity on X1 to X4",
    "oracle-CS": "oracle-CS, the true propensity of law CS fitted as the treatment learner",
    "P-ok-L1": "P-ok-L1, Part A's P-ok on law L1 (a pairwise-interaction logistic propensity)",
    "P-gdrop-L1": "P-gdrop-L1, P-ok-L1 with the propensity fitted without W1",
    "P-gSL-L1": "P-gSL-L1, P-ok-L1 with a Super Learner propensity on W",
    "oracle-L1": "oracle-L1, the true propensity of law L1 fitted as the treatment learner",
}
_LAF_TARGET = {"S": "h", "CS": "the propensity", "L1": "the propensity"}
_LAF_LAW = {
    **dict.fromkeys(("P-ok-M", "P-hdrop", "P-hSL", "P-bSL", "P-ins-M", "P-bslow"), "S"),
    **dict.fromkeys(("P-ok-CS", "P-gdrop-CS", "P-gSL-CS"), "CS"),
    **dict.fromkeys(("P-ok-L1", "P-gdrop-L1", "P-gSL-L1"), "L1"),
}
_LAF_N = {"S": 2000, "CS": 1000, "L1": 1000}
_LAF_ROLES = {
    "b": "the outcome regression b",
    "g": "the propensity g",
    "h": "the mediated treatment mechanism h",
    "propensity": "the propensity",
}
#: Each history pipeline's rows: whether the target is gated (G2, G6, G10 on the reduced
#: pipeline), whether its family count is a guard (G3a, G7a, G11a), its error roles and its
#: controls with their gate.
_LAF_HISTORY = {
    "P-ok-M": ("comparison", None, ("b", "g", "h"), ()),
    "P-hSL": ("reading", ("G3a", 40), ("h",), ()),
    "P-hdrop": (
        "G2",
        None,
        ("h",),
        (("K1", "the own-input basis (M2, W)"), ("K2", "the intercept-only basis")),
    ),
    "P-ok-CS": ("comparison", None, ("propensity",), ()),
    "P-gSL-CS": ("comparison", ("G7a", 27), ("propensity",), ()),
    "P-gdrop-CS": (
        "G6",
        None,
        ("propensity",),
        (("K3", "the own-input basis (X1, X2)"), ("K4", "the intercept-only basis")),
    ),
    "P-ok-L1": ("comparison", None, ("propensity",), ()),
    "P-gSL-L1": ("comparison", ("G11a", 27), ("propensity",), ()),
    "P-gdrop-L1": (
        "G10",
        None,
        ("propensity",),
        (
            ("K5", "the own-input window (W without W1)"),
            ("K5'", "the own-input window on the reduced propensity's own design, printed"),
            ("K6", "the intercept-only basis"),
        ),
    ),
}


#: The comparison each detection rule read on the declared run, by M2's labels: P-hSL's h error
#: is more than twice P-ok-M's, so G2 reads P-ok-M; both adaptive propensities are labelled valid.
_LAF_COMPARISONS = ("P-ok-M", "P-gSL-CS", "P-gSL-L1")


def _laf_history_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    out: dict[tuple[str, str, str], tuple[str, str]] = {}
    for pipeline, (target, guard, roles, controls) in _LAF_HISTORY.items():
        law = _LAF_LAW[pipeline]
        words = _LAF_PIPELINES[pipeline]
        mechanism = _LAF_TARGET[law]
        out[(_LAF_SLUG, "families_history", f"{pipeline}__history")] = (
            f"{words}: whether the history test flags {mechanism} (Bonferroni over the "
            f"mechanisms tested), n = {_LAF_N[law]:,}",
            _LAF_DETECTS
            if target.startswith("G")
            else (
                "read by a detection rule as its comparison; the verdict is the rule's"
                if pipeline in _LAF_COMPARISONS
                else _LAF_REPORTED
            ),
        )
        out[(_LAF_SLUG, "families_history", f"{pipeline}__family")] = (
            f"{words}: whether the history test flags any mechanism it tests",
            f"at most {guard[1]} of 200 data sets flagged ({guard[0]}, a reproducibility guard "
            "at the 0.999 predictive quantile of the pilot)"
            if guard
            else _LAF_REPORTED,
        )
        out[(_LAF_SLUG, "families_history", f"{pipeline}__slope")] = (
            f"{words}: whether the calibration check's slope flags {mechanism}",
            _LAF_REPORTED,
        )
        for name, basis in controls:
            out[(_LAF_SLUG, "families_history", f"{pipeline}__{name}")] = (
                f"{words}: the history test of {mechanism} on {basis} ({name})",
                _LAF_REPORTED if name == "K5'" else _LAF_NOT_DETECTS,
            )
        for role in roles:
            out[(_LAF_SLUG, "families_history", f"{pipeline}__error[{role}]")] = (
                f"{words}: the out-of-fold L2 error of {_LAF_ROLES[role]} against its "
                "closed-form truth",
                _LAF_REPORTED,
            )
            out[(_LAF_SLUG, "families_history", f"{pipeline}__calslope[{role}]")] = (
                f"{words}: the calibration slope of {_LAF_ROLES[role]} against its "
                "closed-form truth",
                _LAF_REPORTED,
            )
    return out


def _laf_direct_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    out: dict[tuple[str, str, str], tuple[str, str]] = {}
    for pipeline, roles in (
        ("P-hdrop", ("h",)),
        ("P-hSL", ("h",)),
        ("P-bSL", ("b",)),
        ("P-ins-M", ("b",)),
        ("P-bslow", ("b",)),
        ("P-ok-CS", ("propensity",)),
        ("P-gdrop-CS", ("propensity",)),
        ("P-gSL-CS", ("propensity",)),
        ("P-ok-L1", ("propensity",)),
        ("P-gdrop-L1", ("propensity",)),
        ("P-gSL-L1", ("propensity",)),
    ):
        n = _LAF_N[_LAF_LAW[pipeline]]
        words = _LAF_PIPELINES[pipeline]
        out[(_LAF_SLUG, "families_direct", f"{pipeline}__n{n}")] = (
            f"{words}: its estimate and SE on 1,000 direct draws at n = {n:,}",
            _LAF_REPORTED,
        )
        for role in roles:
            out[(_LAF_SLUG, "families_direct", f"{pipeline}__error[{role}]")] = (
                f"{words}: the out-of-fold L2 error of {_LAF_ROLES[role]} on its direct draws",
                _LAF_REPORTED,
            )
            out[(_LAF_SLUG, "families_direct", f"{pipeline}__calslope[{role}]")] = (
                f"{words}: the calibration slope of {_LAF_ROLES[role]} on its direct draws",
                _LAF_REPORTED,
            )
    return out


STUDY_CELLS.update(
    {
        **_laf_history_cells(),
        **_laf_direct_cells(),
        (_LAF_SLUG, "families_history_small", "P-hdrop__history_n1000"): (
            f"{_LAF_PIPELINES['P-hdrop']}: whether the history test flags h at n = 1,000",
            _LAF_REPORTED,
        ),
        **{
            (_LAF_SLUG, "families_oracle", f"{oracle}__target"): (
                f"{_LAF_PIPELINES[oracle]}: whether the history test rejects {_LAF_TARGET[law]} "
                f"at the unadjusted 5% level ({gate})",
                _LAF_LEVEL,
            )
            for oracle, law, gate in (
                ("oracle-M", "S", "G1"),
                ("oracle-CS", "CS", "G5"),
                ("oracle-L1", "L1", "G8"),
            )
        },
        **{
            (_LAF_SLUG, "families_oracle", f"{oracle}__family"): (
                f"{_LAF_PIPELINES[oracle]}: whether the history test flags any mechanism it "
                "tests, against the exact family rate",
                _LAF_REPORTED,
            )
            for oracle in ("oracle-M", "oracle-CS", "oracle-L1")
        },
        **{
            (_LAF_SLUG, "families_ladder", f"{pipeline}__{side}"): (
                f"{_LAF_PIPELINES[pipeline]}: whether the 0.7 rung (120 refits) rejects at 5% "
                f"with rho {'above' if side == 'upward' else 'below'} 1",
                _LAF_REPORTED,
            )
            for pipeline in ("P-ok-M", "P-bSL", "P-ins-M", "P-ok-CS")
            for side in ("upward", "downward")
            if (pipeline, side) not in {("P-ins-M", "upward"), ("P-ok-M", "upward")}
        },
        (_LAF_SLUG, "families_ladder", "P-ok-M__upward"): (
            f"{_LAF_PIPELINES['P-ok-M']}: whether the 0.7 rung (120 refits) rejects at 5% with "
            "rho above 1",
            "read by G4's separation rule; the verdict is G4's, not one on this pipeline's SE",
        ),
        (_LAF_SLUG, "families_ladder", "P-ins-M__upward"): (
            f"{_LAF_PIPELINES['P-ins-M']}: whether the 0.7 rung (120 refits) rejects at 5% with "
            "rho above 1 (G4)",
            "its rate of upward rejections has a 95% Clopper-Pearson interval above P-ok-M's",
        ),
        **{
            (_LAF_SLUG, "families_ladder", f"{pipeline}__scaled"): (
                f"{_LAF_PIPELINES[pipeline]}: whether the 0.7 rung's rho, read again with the "
                "fit's SE scaled by 0.8, fails to move by exactly 1.25",
                "on every pipeline of the cell every rho moves by exactly 1.25 (relative "
                "tolerance 1e-9) (G4')"
                if pipeline == "P-ins-M"
                else _LAF_REPORTED,
            )
            for pipeline in ("P-ok-M", "P-bSL", "P-ins-M", "P-ok-CS")
        },
        **{
            (_LAF_SLUG, "families_drift", f"{pipeline}__delta_half"): (
                f"{_LAF_PIPELINES[pipeline]}: the drift check's Delta(1/2) in SE and whether its "
                "interval lies beyond 0.1",
                _LAF_REPORTED,
            )
            for pipeline in ("P-ok-M", "P-bslow", "P-ok-CS")
        },
    }
)


#: ``survival-calibration-continuous`` (X131 Part A): the censored PIT of a continuous-time
#: survival fit's survival and censoring curves.  The laws and cells are those of
#: ``tests/studies/survival_calibration_continuous.py`` and
#: ``tests/studies/_survival_calibration_laws.py``, which this module does not import.
_SCC_SLUG = "survival-calibration-continuous"
IMPLEMENTATIONS["cleverly-censored-pit"] = (
    "`cleverly` `ContinuousSurvivalTMLE`, ten-fold cross-fitted with main-terms Cox hazard and "
    "censoring models, the primary phase of the censored PIT study: a sanity row on the law "
    "that no verdict reads"
)
STUDY_SCENARIOS[(_SCC_SLUG, "C")] = (
    "law C: Weibull-type event and censoring hazards with log hazards linear in L1, L2, L3 and "
    "the treatment, n = 2,000"
)
STUDY_ESTIMANDS[(_SCC_SLUG, "ate_regimen[1 vs 0 @ t=1.29545]")] = (
    "the risk difference at t80 = 1.29545 between treatment and no treatment, exactly -0.125039"
)
PROPERTIES["censored_pit"] = (
    "the censored PIT's Wald test of a fitted survival or censoring curve holds its size when "
    "the curve's model is correct and rejects a curve whose covariate effect changes sign over "
    "time"
)
_SCC_LAWS = {
    "F1": "law C (one cause, about 36% censored before t80), fitted",
    "F2": "law Cc (two causes), fitted",
    "F3": "law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted",
    "O1": "law C, read on the true curves (no fit)",
    "O2": "law Cc, read on the true curves (no fit)",
    "O3": "law Ch, read on the true curves (no fit)",
    "D1": "law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted "
    "with a proportional-hazards event model",
    "D2": "law INT (an L1 L2 interaction in the event hazard), fitted with main terms",
    "D3": "law CW (the censoring coefficient of L2 changes sign at a knot inside the window), "
    "fitted with a proportional-hazards censoring model",
    "D4": "law NPHc, NPH with a competing cause",
    "D5": "law INTc, INT with a competing cause",
    "D6": "law CWc, CW with a competing cause",
    "M1": "law C, read by the test with the censored rows' spreading dropped (a mutation)",
}
_SCC_ROLES = {
    "F1": ("size", "size"),
    "F2": ("size", "size"),
    "F3": ("size", "size"),
    "O1": ("size", "size"),
    "O2": ("size", "size"),
    "O3": ("size", "size"),
    "D1": ("power", "reading"),
    "D2": ("reading", "reading"),
    "D3": ("reading", "power"),
    "D4": ("power", "reading"),
    "D5": ("reading", "reading"),
    "D6": ("reading", "power"),
    "M1": ("mutation", "mutation"),
}
_SCC_RULES = {
    "size": "95% Wilson upper limit of the rejection rate at most 0.075",
    "power": "95% Wilson lower limit of the rejection rate at least 0.75",
    "mutation": "95% Wilson lower limit of the rejection rate at least 0.90",
    "reading": "reported with no verdict",
}


def _scc_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    cells: dict[tuple[str, str, str], tuple[str, str]] = {}
    for cell, law in _SCC_LAWS.items():
        for run, role in zip(("survival", "censoring"), _SCC_ROLES[cell], strict=True):
            curve = "all-cause survival curve" if run == "survival" else "censoring curve"
            cells[(_SCC_SLUG, "censored_pit", f"{cell}__{run}")] = (
                f"{law}: the rejection rate at 5% of the test of the {curve}",
                _SCC_RULES[role],
            )
        cells[(_SCC_SLUG, "censored_pit", f"{cell}__either")] = (
            f"{law}: the share of fits in which either run rejects",
            _SCC_RULES["reading"],
        )
    return cells


STUDY_CELLS.update(_scc_cells())


#: ``survival-calibration-local`` (X131 Part B): the local calibration test of a continuous-time
#: survival fit's survival and censoring curves. The laws and cells are those of
#: ``tests/studies/survival_calibration_local.py`` and
#: ``tests/studies/_survival_calibration_laws.py``, which this module does not import.
_SCL_SLUG = "survival-calibration-local"
IMPLEMENTATIONS["cleverly-censored-pit-local"] = (
    "`cleverly` `ContinuousSurvivalTMLE`, ten-fold cross-fitted with main-terms Cox hazard and "
    "censoring models, the primary phase of the local calibration study: a sanity row on the "
    "law that no verdict reads"
)
STUDY_SCENARIOS[(_SCL_SLUG, "C")] = STUDY_SCENARIOS[(_SCC_SLUG, "C")]
STUDY_ESTIMANDS[(_SCL_SLUG, "ate_regimen[1 vs 0 @ t=1.29545]")] = STUDY_ESTIMANDS[
    (_SCC_SLUG, "ate_regimen[1 vs 0 @ t=1.29545]")
]
PROPERTIES["censored_pit_local"] = (
    "the local calibration test of a fitted survival or censoring curve, a split regression of "
    "each row's censored PIT bin masses on its arm and baseline covariates, holds its size when "
    "the curve's model is correct and rejects a curve that omits an interaction between "
    "covariates"
)
_SCL_LAWS = {
    "F1": "law C (one cause, about 36% censored before t80), fitted",
    "F2": "law Cc (two causes), fitted",
    "F3": "law Ch (one cause, heavy censoring: about 20% of rows have an event before t80), fitted",
    "O1": "law C, read on the true curves (no fit)",
    "O2": "law Cc, read on the true curves (no fit)",
    "O3": "law Ch, read on the true curves (no fit)",
    "D1": "law INT55 (an L1 L2 interaction of size 0.55 in the event hazard), fitted with main "
    "terms",
    "D2": "law INT55c, INT55 with a competing cause and an interaction of size 0.7",
    "D3": "law CINT (an L1 L2 interaction of size 0.55 in the censoring hazard), fitted with main "
    "terms",
    "D4": "law CINTc, CINT with a competing cause",
    "D5": "law INT (an L1 L2 interaction of size 1 in the event hazard), fitted with main terms",
    "D5c": "law INTc, INT with a competing cause",
    "D6": "law NPH (the event coefficient of L1 changes sign at a knot inside the window), fitted "
    "with a proportional-hazards event model",
    "D7": "law CW (the censoring coefficient of L2 changes sign at a knot inside the window), "
    "fitted with a proportional-hazards censoring model",
    "M1": "law C, read on the true curves by the test with the regression fitted and evaluated "
    "on the same half (a mutation)",
    "M2": "law INT55, D1's fits, read with the rows of the covariates permuted (a control)",
    "L1": "law C at n = 8,000, fitted",
}
_SCL_ROLES = {
    "F1": ("size", "size"),
    "F2": ("size", "size"),
    "F3": ("size", "size"),
    "O1": ("size", "size"),
    "O2": ("size", "size"),
    "O3": ("size", "size"),
    "D1": ("power", "reading"),
    "D2": ("power", "reading"),
    "D3": ("reading", "power"),
    "D4": ("reading", "power"),
    "D5": ("reading", "reading"),
    "D5c": ("reading", "reading"),
    "D6": ("reading", "reading"),
    "D7": ("reading", "reading"),
    "M1": ("mutation", "mutation"),
    "M2": ("control", None),
    "L1": ("reading", "reading"),
}
_SCL_RULES = {
    **_SCC_RULES,
    "control": "95% Wilson upper limit of the rejection rate at most 0.20",
}


def _scl_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    cells: dict[tuple[str, str, str], tuple[str, str]] = {}
    for cell, law in _SCL_LAWS.items():
        roles = _SCL_ROLES[cell]
        for run, role in zip(("survival", "censoring"), roles, strict=True):
            if role is None:
                continue
            curve = "all-cause survival curve" if run == "survival" else "censoring curve"
            cells[(_SCL_SLUG, "censored_pit_local", f"{cell}__{run}")] = (
                f"{law}: the rejection rate at 5% of the local test of the {curve}",
                _SCL_RULES[role],
            )
        if None not in roles and "mutation" not in roles:
            cells[(_SCL_SLUG, "censored_pit_local", f"{cell}__either")] = (
                f"{law}: the share of fits in which either run rejects",
                _SCL_RULES["reading"],
            )
    return cells


STUDY_CELLS.update(_scl_cells())

#: ``longitudinal-calibration`` (X131 Part C): the path calibration readings of a longitudinal or
#: continuous-time longitudinal fit's event, censoring and visit hazards. The laws and cells are
#: those of ``tests/studies/longitudinal_calibration.py`` and
#: ``tests/studies/_longitudinal_calibration_laws.py``, which this module does not import.
_LCAL_SLUG = "longitudinal-calibration"
IMPLEMENTATIONS["cleverly-path-calibration"] = (
    "`cleverly` `LTMLE` with a hazard model, one-step targeting and ten folds, main-terms "
    "logistic learners, the primary phase of the path calibration study: a sanity row on law LD "
    "that no verdict reads"
)
STUDY_SCENARIOS[(_LCAL_SLUG, "LD")] = (
    "law LD: six nodes, a binary treatment held over them, a covariate measured at every node "
    "that drives the event and the censoring, n = 2,000"
)
STUDY_ESTIMANDS[(_LCAL_SLUG, "risk_regimen[always @ t=6]")] = (
    "the risk of the event by node six under the regimen that always treats"
)
PROPERTIES["path_calibration"] = (
    "the global and per-step path calibration readings of a fitted event, censoring or visit "
    "hazard hold their size when the hazard's model is correct and reject a hazard that omits a "
    "covariate measured after baseline, a quadratic term or a change of a covariate's effect "
    "over time"
)
_LCAL_LAWS = {
    "LF1": "law LD, fitted by LTMLE with a hazard model",
    "LF2": "law LD-h (the event hazard's coefficient of L is 0.4), its event hazard fitted "
    "without L",
    "LF3": "law LD-c (the retention's coefficient of L is -0.5), its retention fitted without L",
    "LF4h": "law LDq-h (a quadratic term of 0.6 in L in the event hazard), fitted linear in L",
    "LF4c": "law LDq-c (a quadratic term of -0.4 in L in the retention), fitted linear in L",
    "LF5": "law LT (a TimeToEvent grid with two causes), fitted by LTMLE with a hazard model",
    "LF6": "law LT1 (law LT with one cause), fitted by SurvivalCTMLE",
    "LF7": "law LDe (law LD with an end-of-study outcome), fitted by iterated-mean LTMLE",
    "LO1": "law LD, read on the true hazards and retention (no fit)",
    "CF1": "law CT, fitted by ContinuousLongitudinalTMLE with main-terms Cox intensities",
    "CF2": "law CT-d (the causes' coefficients of L doubled), its death intensity fitted without L",
    "CF3": "law CT-c (the censoring intensity's coefficient of L is 1), fitted without L",
    "CF4": "law CT-v (the visit intensity's coefficient of L is 0.4), fitted without L",
    "CF5d": "law CTn-d (the causes' coefficient of L moves by 0.7 at day 10), fitted with "
    "proportional intensities at n = 4,000",
    "CF5c": "law CTn-c (the censoring coefficient of L moves by 1.5 at day 10), fitted with "
    "proportional intensities at n = 8,000",
    "CO1": "law CT, read on the true compensators at each unit's own times (no fit)",
    "CO2": "law CT, read through the shipped clock pass with the true intensities as learners",
    "M1": "LF1's fits, the event clock read at a regime's level of the hazards (a mutation)",
    "M2": "CF1's fits, the visit clock read with its gaps not reset (a mutation)",
    "M3L": "LF1's fits, the per-step regression fitted and tested on the same half (a mutation)",
    "M3C": "CF1's fits, the per-step regression fitted and tested on the same half (a mutation)",
    "M4-LF2": "LF2's fits, the per-step regressor given baseline history only, and with its rows "
    "permuted (a control)",
    "M4-LF3": "LF3's fits, as M4-LF2",
    "M4-CF2": "CF2's fits, as M4-LF2",
    "M4-CF3": "CF3's fits, as M4-LF2",
    "M4-CF4": "CF4's fits, as M4-LF2",
    "LC": "law LC (law LD with a frailty of 1 shared by clusters of 10), read on the hazard "
    "given each unit's own history with cluster sums, and unit sums beside it",
    "L1LD": "law LD at n = 8,000, fitted as LF1",
    "L1CT": "law CT at n = 8,000, fitted as CF1",
}
_LCAL_SIZE = ("survival_global", "survival_step", "censoring_global", "censoring_step")
#: The gated readings of each cell; every other reading of the cell is reported with no verdict.
_LCAL_GATED: dict[str, dict[str, str]] = {
    "LF1": dict.fromkeys(_LCAL_SIZE, "size"),
    "LF2": {"survival_step": "power"},
    "LF3": {"censoring_step": "power"},
    "LF4h": {"survival_global": "power"},
    "LF4c": {"censoring_global": "power"},
    "LF5": dict.fromkeys(_LCAL_SIZE, "size"),
    "LF6": dict.fromkeys(_LCAL_SIZE[:2], "size"),
    "LF7": dict.fromkeys(_LCAL_SIZE[2:], "size"),
    "LO1": dict.fromkeys(_LCAL_SIZE, "size"),
    "CF1": dict.fromkeys((*_LCAL_SIZE, "visit_global", "visit_step"), "size"),
    "CF2": {"survival_step": "power"},
    "CF3": {"censoring_step": "power"},
    "CF4": {"visit_step": "power"},
    "CF5d": {"survival_global": "power"},
    "CF5c": {"censoring_global": "power"},
    "CO1": dict.fromkeys((*_LCAL_SIZE, "visit_global", "visit_step"), "size"),
    "CO2": dict.fromkeys((*_LCAL_SIZE, "visit_global", "visit_step"), "size"),
    "M1": {"m1_p": "mutation"},
    "M2": {"m2_p": "mutation"},
    "M3L": {"m3_survival_p": "mutation", "m3_censoring_p": "mutation"},
    "M3C": {"m3_survival_p": "mutation", "m3_censoring_p": "mutation", "m3_visit_p": "mutation"},
    **{
        f"M4-{source}": {"m4_baseline_p": "control", "m4_permuted_p": "control"}
        for source in ("LF2", "LF3", "CF2", "CF3", "CF4")
    },
    "LC": {"survival_global": "size", "survival_step": "size"},
}
#: The readings each cell records.
_LCAL_READINGS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(("LF1", "LF2", "LF3", "LF4h", "LF4c", "LF5", "LF6", "LO1"), _LCAL_SIZE),
    "LF7": _LCAL_SIZE[2:],
    "L1LD": _LCAL_SIZE,
    **dict.fromkeys(
        ("CF1", "CF2", "CF3", "CF4", "CF5d", "CF5c", "CO1", "CO2", "L1CT"),
        (*_LCAL_SIZE, "visit_global", "visit_step"),
    ),
    "LC": (*_LCAL_SIZE, "survival_global_unit", "survival_step_unit"),
}
_LCAL_RULES = {
    **_SCC_RULES,
    "control": "95% Wilson upper limit of the rejection rate at most 0.20",
}
_LCAL_CLOCK = {"survival": "event", "censoring": "censoring", "visit": "visit"}


def _lcal_reading(reading: str) -> str:
    """A reading's words: the clock, then the global or per-step form."""
    if reading.startswith("m"):
        return {
            "m1_p": "the global reading of the event clock",
            "m2_p": "the global reading of the visit clock",
            "m3_survival_p": "the per-step reading of the event clock",
            "m3_censoring_p": "the per-step reading of the censoring clock",
            "m3_visit_p": "the per-step reading of the visit clock",
            "m4_baseline_p": "the per-step reading at baseline history",
            "m4_permuted_p": "the per-step reading with the history's rows permuted",
        }[reading]
    clock, form, *unit = reading.split("_")
    words = "global" if form == "global" else "per-step"
    sums = " with unit sums" if unit else ""
    return f"the {words} reading of the {_LCAL_CLOCK[clock]} clock{sums}"


def _lcal_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    cells: dict[tuple[str, str, str], tuple[str, str]] = {}
    for cell, law in _LCAL_LAWS.items():
        gated = _LCAL_GATED.get(cell, {})
        for reading in (*_LCAL_READINGS.get(cell, ()), *(r for r in gated if r.startswith("m"))):
            role = gated.get(reading, "reading")
            cells[(_LCAL_SLUG, "path_calibration", f"{cell}__{reading}")] = (
                f"{law}: the rejection rate at 5% of {_lcal_reading(reading)}",
                _LCAL_RULES[role],
            )
    return cells


STUDY_CELLS.update(_lcal_cells())

#: ``calibration-columns`` (X344): the two global calibration tests of continuous-time hazards under
#: models with many columns. The laws, cells and gates are those of
#: ``tests/studies/calibration_columns.py``, which this module does not import.
_CCOL_SLUG = "calibration-columns"
IMPLEMENTATIONS["cleverly-calibration-columns"] = (
    "`cleverly` `ContinuousSurvivalTMLE`, ten-fold cross-fitted with the default Cox library and "
    "eight covariates, the primary phase of the study of models with many columns: a sanity row on "
    "the law that no verdict reads"
)
STUDY_SCENARIOS[(_CCOL_SLUG, "C")] = (
    "law C with five added covariates that enter no hazard: Weibull-type event and censoring "
    "hazards with log hazards linear in L1, L2, L3 and the treatment, n = 2,000"
)
STUDY_ESTIMANDS[(_CCOL_SLUG, "ate_regimen[1 vs 0 @ t=1.29545]")] = STUDY_ESTIMANDS[
    (_SCC_SLUG, "ate_regimen[1 vs 0 @ t=1.29545]")
]
PROPERTIES["calibration_columns"] = (
    "the global calibration tests of continuous-time survival, censoring and visit models hold "
    "their size when correct models have as many columns as the registry's caps allow, detect an "
    "effect that changes over time at that width, and reject correct models with far more columns"
)
_CCOL_PRODUCTS = "every Cox model with the products of the treatment"
_CCOL_LAWS = {
    "S1": f"law C, 8 covariates, {_CCOL_PRODUCTS} (16 columns)",
    "S2": f"law Cc (two causes), 8 covariates, {_CCOL_PRODUCTS} (16 columns)",
    "S3": f"law Ch (heavy censoring), 8 covariates, {_CCOL_PRODUCTS} (16 columns)",
    "S4": "law C, 3 covariates and 13 bounded functions of them, main-terms Cox models "
    "(16 columns)",
    "S5": f"law C at n = 8,000, 16 covariates, {_CCOL_PRODUCTS} (32 columns)",
    "D1": "law C, 8 covariates, the default library",
    "D2": "law Cc (two causes), 8 covariates, the default library",
    "D3": "law Ch (heavy censoring), 8 covariates, the default library",
    "P1": "law NPH (the event effect of L1 changes sign, size 0.8), 8 covariates, "
    f"{_CCOL_PRODUCTS} (16 columns)",
    "P2": f"law NPHc (NPH with a competing cause, size 1.2), 8 covariates, {_CCOL_PRODUCTS} "
    "(16 columns)",
    "P3": "law CW (the censoring effect of L2 changes sign) at the raised size 1.3, 8 covariates, "
    f"{_CCOL_PRODUCTS} (16 columns)",
    "P4": "law CWc (CW with a competing cause) at the raised size 1.5, 8 covariates, "
    f"{_CCOL_PRODUCTS} (16 columns)",
    "R1": "law NPH at its registered size 0.8, 8 covariates, the default library",
    "R2": "law NPHc at its registered size 1.2, 8 covariates, the default library",
    "R3": "law CW at its registered size 1.1, 8 covariates, the default library",
    "R4": "law CWc at its registered size 1.2, 8 covariates, the default library",
    "R5": "law NPH at P1's size 0.8, 8 covariates, the default library",
    "R6": "law NPHc at P2's size 1.2, 8 covariates, the default library",
    "R7": "law CW at P3's size 1.3, 8 covariates, the default library",
    "R8": "law CWc at P4's size 1.5, 8 covariates, the default library",
    "K1": "law C, 3 covariates and 42 bounded functions of them, main-terms Cox models "
    "(45 columns)",
    "T1": f"law CT, 3 covariates, {_CCOL_PRODUCTS} (14 columns)",
    "T2": "law CTn-d (the death effect of L moves by 0.7 at day 10) at n = 4,000, 3 covariates, "
    f"{_CCOL_PRODUCTS} (14 columns)",
    "T3": "law CTn-c (the censoring effect of L moves by 1.5 at day 10) at n = 8,000, 3 covariates, "
    f"{_CCOL_PRODUCTS} (14 columns)",
    "T4": "law CT, 3 covariates, the default library",
    "K2": "law CT, 41 covariates, main-terms Cox models (45 columns)",
}
#: The gated runs of each cell; every other run is reported with no verdict.
_CCOL_GATED: dict[str, dict[str, str]] = {
    **{
        cell: dict.fromkeys(("survival", "censoring"), "size")
        for cell in ("S1", "S2", "S3", "S4", "S5", "D1", "D2", "D3", "T1", "T4")
    },
    **{cell: {"survival": "power"} for cell in ("P1", "P2", "T2")},
    **{cell: {"censoring": "power"} for cell in ("P3", "P4", "T3")},
    **{cell: dict.fromkeys(("survival", "censoring"), "control") for cell in ("K1", "K2")},
}
#: The ungated runs of a model that is wrong by design, and the visit run beside a control. Every
#: other ungated run reads a correct model, so it is a defect suspect when it rejects too often.
_CCOL_UNREAD = {
    *((f"R{index}", "survival") for index in (1, 2, 5, 6)),
    *((f"R{index}", "censoring") for index in (3, 4, 7, 8)),
    ("K2", "visit"),
}
_CCOL_RULES = {
    **_SCC_RULES,
    "control": "control: 95% Wilson lower limit of the rejection rate above 0.075",
    "suspect": "no gate: a defect suspect when the 95% Wilson lower limit is above 0.075",
}


def _ccol_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    cells: dict[tuple[str, str, str], tuple[str, str]] = {}
    for cell, law in _CCOL_LAWS.items():
        paths = cell[0] == "T" or cell == "K2"
        for run in ("survival", "censoring", *(("visit",) if paths else ())):
            ungated = "reading" if (cell, run) in _CCOL_UNREAD else "suspect"
            role = _CCOL_GATED.get(cell, {}).get(run, ungated)
            cells[(_CCOL_SLUG, "calibration_columns", f"{cell}__{run}")] = (
                f"{law}: the rejection rate at 5% of the global test of the {run} models",
                _CCOL_RULES[role],
            )
    return cells


STUDY_CELLS.update(_ccol_cells())

#: ``learner-assessment-reassignment`` (X130 A3): the fail-only readings of the ``reassignment``
#: refutation, read on pipelines of known status. Its property rows map the committed rows of the
#: declared run at ``59462249``. The arms, rules and entries are those of
#: ``tests/studies/learner_assessment_reassignment.py``, which this module does not import, so
#: they are restated here; ``tests/unit/test_method_evidence.py`` checks that every published
#: cell has a description.
_LAR_SLUG = "learner-assessment-reassignment"
IMPLEMENTATIONS["cleverly-learner-assessment-reassignment"] = (
    "`cleverly` cross-fitted `TMLE` of the reassignment study's centre pipeline (P-ok2 on L1: a "
    "Super Learner outcome of a degree-2 GLM and extremely randomized trees, a depth-2 gradient "
    "boosting propensity; P-ok3 on L2: the same library with L1's outcome basis added), the "
    "primary phase of the reassignment study: a sanity row on the law"
)
STUDY_SCENARIOS[(_LAR_SLUG, "L1")] = (
    "law L1: four normal covariates and two fair coins, a propensity with a W3 B2 interaction, "
    "a nonlinear heteroscedastic continuous outcome, n = 1,000"
)
STUDY_SCENARIOS[(_LAR_SLUG, "L2")] = (
    "law L2: L1's covariates and propensity with a binary outcome whose logit is 0.5 times L1's "
    "outcome mean plus the intercept that sets P(Y = 1) = 0.4, n = 4,000"
)
STUDY_ESTIMANDS[(_LAR_SLUG, "ate")] = (
    "the average treatment effect, exactly 1.25 under L1 and a Gauss-Hermite sum under L2"
)
PROPERTIES.update(
    {
        "reassignment_rules": (
            "the `reassignment` refutation gives no more than its cap of confident fails on valid "
            "pipelines, detects a misspecified outcome model, reads an understated SE, and its "
            "two controls fail as declared"
        ),
        "reassignment_readings": (
            "the per-sample bias, SE-ratio and coverage readings of the `reassignment` "
            "refutation, reported with no verdict"
        ),
        "reassignment_entries": (
            "the direct simulation of a pipeline on the real law, reported with no verdict; the "
            "false-alarm rules read its status"
        ),
    }
)
_LAR_REPORTED = "reported with no verdict"
_LAR_PIPELINES = {
    "P-ok2": "P-ok2, a cross-fitted Super Learner outcome with a gradient-boosting propensity",
    "P-ok3": "P-ok3, P-ok2 with the law's outcome basis in the Super Learner",
    "P-ok4": "P-ok4, P-ok2 with an early-stopped gradient-boosting propensity",
    "P-qg": "P-qg, the law's outcome basis with a main-terms logistic propensity",
    "P-mis": "P-mis, a main-terms outcome and propensity, whose estimate is biased",
    "P-ins": "P-ins, an in-sample random-forest outcome, whose SE falls short",
}
#: Each arm as ``(law, n, pipeline, samples, mode)``.
_LAR_ARMS = (
    ("L1", 1000, "P-mis", 30, ""),
    ("L1", 1000, "P-qg", 120, ""),
    ("L1", 1000, "P-ok2", 80, ""),
    ("L1", 4000, "P-mis", 30, ""),
    ("L1", 4000, "P-qg", 120, ""),
    ("L1", 4000, "P-ok2", 80, ""),
    ("L1", 4000, "P-ok4", 80, ""),
    ("L2", 4000, "P-mis", 30, ""),
    ("L2", 4000, "P-qg", 120, ""),
    ("L2", 4000, "P-ok3", 80, ""),
    ("L2", 4000, "P-ok4", 80, ""),
    ("L2", 1000, "P-mis", 30, ""),
    ("L2", 1000, "P-qg", 120, ""),
    ("L2", 2000, "P-mis", 30, ""),
    ("L2", 2000, "P-qg", 30, ""),
    ("L1", 1000, "P-ins", 30, ""),
    ("L1", 1000, "P-mis", 30, "main"),
    ("L1", 4000, "P-mis", 30, "main"),
    ("L2", 4000, "P-mis", 30, "main"),
)
#: Each rule's arm, the suffix of its cell and its declared rule in words.
_LAR_RULES = {
    "L1-1000-P-mis__detect": "G1: at least 21 of 30 samples a confident fail in P-mis's direction",
    "L1-1000-P-ok2__false_alarm": "G2: at most 5 of 80 samples a user-visible fail",
    "L1-1000-P-qg__false_alarm": "G3: at most 7 of 120 samples a user-visible fail",
    "L1-1000-P-mis__keep": "G4: the mean bias's lower 95% limit at least a third of P-mis's true bias",
    "L1-1000-P-mis-main__c1": (
        "c1: with the propensity forced to main terms, fails both G1's and G4's rules "
        "(a control that must fail)"
    ),
    "L1-1000-P-qg__plain_fail": (
        "c2: without the withheld variance and the jitter, more than 7 of 120 confident fails "
        "(a control that must fail)"
    ),
    "L1-4000-P-mis__detect": "G1: at least 21 of 30 samples a confident fail in P-mis's direction",
    "L1-4000-P-ok2__false_alarm": "G2: at most 5 of 80 samples a user-visible fail",
    "L1-4000-P-ok4__false_alarm": "G2: at most 5 of 80 samples a user-visible fail",
    "L1-4000-P-qg__false_alarm": "G3: at most 7 of 120 samples a user-visible fail",
    "L1-4000-P-mis__keep": "G4: the mean bias's lower 95% limit at least a third of P-mis's true bias",
    "L1-4000-P-mis-main__c1": (
        "c1: with the propensity forced to main terms, fails both G1's and G4's rules "
        "(a control that must fail)"
    ),
    "L1-4000-P-qg__plain_fail": (
        "c2: without the withheld variance and the jitter, more than 7 of 120 confident fails "
        "(a control that must fail)"
    ),
    "L2-4000-P-mis__detect": "B1: at least 21 of 30 samples a confident fail in P-mis's direction",
    "L2-4000-P-ok3__false_alarm": "B2: at most 5 of 80 samples a user-visible fail",
    "L2-4000-P-ok4__false_alarm": "B2: at most 5 of 80 samples a user-visible fail",
    "L2-4000-P-qg__false_alarm": "B3: at most 7 of 120 samples a user-visible fail",
    "L2-4000-P-mis__keep": "B4: the mean bias's lower 95% limit at least a third of P-mis's true bias",
    "L2-1000-P-qg__false_alarm": "B5: at most 7 of 120 samples a user-visible fail",
    "L2-4000-P-mis-main__c1": (
        "c1: with the propensity forced to main terms, fails both B1's and B4's rules "
        "(a control that must fail)"
    ),
    "L1-1000-P-ins__below": "S6: at least 21 of 30 samples an SE ratio wholly below its band",
}
_LAR_WHAT = {
    "false_alarm": "whether the sample is a user-visible fail: a reading wholly outside its band",
    "detect": "whether the sample is a confident fail in P-mis's direction, and its bias",
    "keep": "the sample's bias reading in SD units",
    "c1": "whether the sample is a confident fail in P-mis's direction or withheld",
    "plain_fail": "whether the plain readings give a confident fail",
    "below": "whether the sample's SE ratio lies wholly below its band, and the ratio",
}
_LAR_READINGS = {
    "bias": "the bias reading in SD units and whether its interval lies wholly outside its band",
    "se_ratio": "the SE-ratio reading and whether its interval lies wholly outside its band",
    "coverage": "the coverage reading and whether its interval lies wholly outside its band",
    "failed_refits": "the refits that failed, and whether the tool withheld its verdict",
    "plain_bias": "the plain bias reading, without the withheld variance",
    "plain_coverage": "the plain coverage reading, without the jitter",
}


def _lar_arm(law: str, n: int, pipeline: str, mode: str) -> tuple[str, str]:
    name = f"{law}-{n}-{pipeline}" + (f"-{mode}" if mode else "")
    forced = ", its propensity forced to main terms" if mode else ""
    return name, f"{_LAR_PIPELINES[pipeline]}{forced}, on {law} at n = {n:,}"


for _lar_law, _lar_n, _lar_pipeline, _lar_count, _lar_mode in _LAR_ARMS:
    _lar_name, _lar_words = _lar_arm(_lar_law, _lar_n, _lar_pipeline, _lar_mode)
    for _lar_cell, _lar_rule in _LAR_RULES.items():
        if _lar_cell.rsplit("__", 1)[0] == _lar_name:
            STUDY_CELLS[_LAR_SLUG, "reassignment_rules", _lar_cell] = (
                f"{_lar_words}, {_lar_count} samples: {_LAR_WHAT[_lar_cell.rsplit('__', 1)[1]]}",
                _lar_rule,
            )
    for _lar_reading, _lar_meaning in _LAR_READINGS.items():
        if _lar_reading.startswith("plain_") and not (
            _lar_pipeline == "P-qg" and _lar_law == "L1" and _lar_n in (1000, 4000)
        ):
            continue
        STUDY_CELLS[_LAR_SLUG, "reassignment_readings", f"{_lar_name}__{_lar_reading}"] = (
            f"{_lar_words}: {_lar_meaning}",
            _LAR_REPORTED,
        )
for _lar_law, _lar_n, _lar_pipeline in (
    ("L1", 4000, "P-ok2"),
    ("L1", 4000, "P-ok4"),
    ("L1", 4000, "P-qg"),
    ("L1", 4000, "P-mis"),
    ("L2", 2000, "P-mis"),
):
    STUDY_CELLS[
        _LAR_SLUG, "reassignment_entries", f"{_lar_law}-{_lar_n}-{_lar_pipeline}__direct"
    ] = (
        f"{_LAR_PIPELINES[_lar_pipeline]}: its estimate and SE on 2,000 direct draws of {_lar_law} "
        f"at n = {_lar_n:,}",
        _LAR_REPORTED,
    )

#: ``inverse-weight-calibration`` (X132 Part A): the inverse-weight calibration test of
#: ``diagnostics.nuisance_models()`` and the null bands of ``covariate_balance``. The laws, groups
#: and cells are those of ``tests/studies/inverse_weight_calibration.py`` and
#: ``tests/studies/_inverse_weight_laws.py``, which this module does not import, so they are
#: restated here; ``tests/unit/test_method_evidence.py`` checks that every published cell has a
#: description.
_IWC_SLUG = "inverse-weight-calibration"
IMPLEMENTATIONS["cleverly-inverse-weight-calibration"] = (
    "`cleverly` ten-fold cross-fitted `TMLE` whose treatment learner returns L0's propensity and "
    "whose outcome learner returns the known regression, the primary phase of the inverse-weight "
    "calibration study: a sanity row on the law"
)
STUDY_SCENARIOS[(_IWC_SLUG, "L0")] = (
    "law L0: two standard normal covariates, logit pi0 = -1 + 0.8 W1 + 0.8 W2, "
    "Y ~ Bernoulli(expit(0.5 A + 0.5 W1 - 0.25)), n = 2,000"
)
STUDY_ESTIMANDS[(_IWC_SLUG, "ate")] = "the average treatment effect, by Gauss-Hermite quadrature"
PROPERTIES.update(
    {
        "inverse_weight": (
            "the inverse-weight calibration test (point fits, and the per-node and cumulative "
            "members of longitudinal fits) holds its level on oracle scores, gives few findings "
            "on a correct learner, detects miscalibrated weights, and its controls fail as "
            "declared"
        ),
        "balance": (
            "the null bands of the weighted SMDs (point fits, and each node's rows over time) "
            "hold their level on oracle and learned scores, detect a misspecified treatment "
            "model, the point bands' printed scale matches the SMD's spread, and their control "
            "fails as declared"
        ),
    }
)
_IWC_CEILING = "rejection upper bound at or below {bound}"
_IWC_FLOOR = "rejection lower bound at or above {bound}"
_IWC_READING = "reported with no verdict"
_IWC_GROUPS = {
    "L0_oracle": "L0, the oracle treatment learner, 16,000 fits",
    "LC_oracle": (
        "LC, L0 with a cluster intercept of SD 2 in 200 clusters of 10, the oracle learner fitted "
        "with clusters, 40,000 fits"
    ),
    "LW_oracle": "LW, L0 with weights 1 + 1{W1 > 0}, the oracle learner, 3,200 fits",
    "L0_logit": "L0, a main-terms logistic treatment learner (correct), 2,000 fits",
    "L1_logit": (
        "L1, L0 with a 0.8 W1 W2 interaction, a main-terms logistic learner (misspecified, slope "
        "near 1), 1,000 fits"
    ),
    "L2_logit": (
        "L2, logit pi0 = 0.3 W1 + 0.3 W2 + 0.18 W1 W2, a main-terms logistic learner, 1,000 fits"
    ),
    "LH_logit": "LH, L0 with 16 null covariates, a main-terms logistic on all 18, 1,000 fits",
    "L0_flex": "L0, the package default learner library, 300 fits",
    "large": (
        "L0 at n = 100,000, a cross-fitted fit whose treatment learner returns the propensity, "
        "above the balance work cap, 5,000 fits"
    ),
    "L1_large": "L1's oracle score at n = 100,000, the statistic alone, 40,000 draws",
}
_IWC_CELLS = {
    "S1": (
        "L0_oracle",
        "`propensity[1]` rejects at 0.05 under the redraw reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "S2": (
        "L0_oracle",
        "any inverse-weight finding under the shipped rule, four members",
        _IWC_CEILING.format(bound="0.05"),
    ),
    "S3": (
        "LC_oracle",
        "`propensity[1]` rejects at 0.05 under the clustered chi-square reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "S3c": (
        "LC_oracle",
        "control: the same statistic with the within-cluster cross term dropped rejects at 0.05",
        "rejection lower bound above 0.075",
    ),
    "S4": (
        "LW_oracle",
        "`propensity[1]` rejects at 0.05 under the weighted redraw reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "F1": (
        "L0_logit",
        "any inverse-weight finding under the shipped rule, four members",
        _IWC_CEILING.format(bound="0.05"),
    ),
    "M1": (
        "L0_logit",
        "control: the observed statistic weighs arm 1 by 1/(1 - s) while the redraw reference "
        "stays shipped; any finding of the mutated statistic",
        _IWC_FLOOR.format(bound="0.80"),
    ),
    "D1": (
        "L1_logit",
        "any inverse-weight finding under the shipped rule, four members",
        _IWC_FLOOR.format(bound="0.80"),
    ),
    "B1": (
        "L0_oracle",
        "the ratio of the mean null-form SE of W1's weighted SMD to the SD of that SMD",
        "99% bootstrap interval inside 0.93 to 1.07",
    ),
    "B2": (
        "L0_oracle",
        "any balance finding on W1 and W2 under the redraw reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "B2C__m2": (
        "LC_oracle",
        "any balance finding on W1 and W2 under the clustered normal reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "B2C__m4": (
        "LC_oracle",
        "any balance finding on W1, W2, W1*W2 and W1^2 under the clustered normal reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "B2N__m4": (
        "large",
        "any balance finding on W1, W2, W1*W2 and W1^2 under the large-call normal reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "B2N__m20": (
        "large",
        "any balance finding on 20 rows (16 null covariates added) under the large-call normal "
        "reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "B2N__bound": (
        "large",
        "any balance finding on four rows with a fixed bound of 0.05, centred at the plug-in",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "B2N__control": (
        "large",
        "control: the bound-0.05 statistic centred at 0 instead of the plug-in",
        _IWC_FLOOR.format(bound="0.50"),
    ),
    "B2L": (
        "L0_logit",
        "any balance finding on W1, W2, W1*W2 and W1^2 under the redraw reference",
        _IWC_CEILING.format(bound="0.075"),
    ),
    "B3": (
        "L2_logit",
        "the declared W1*W2 row is a balance finding, three rows",
        _IWC_FLOOR.format(bound="0.80"),
    ),
    "C1": ("L1_logit", "the calibration-slope rule's propensity finding", _IWC_READING),
    "C2": (
        "L1_logit",
        "the unweighted residual D - s on the same groups at 0.05/4",
        _IWC_READING,
    ),
    "C3__member": ("LH_logit", "`propensity[1]` rejects at 0.05", _IWC_READING),
    "C3__rule": (
        "LH_logit",
        "any inverse-weight finding under the shipped rule",
        _IWC_READING,
    ),
    "C3__slope": ("LH_logit", "any calibration-slope finding", _IWC_READING),
    "C3b": (
        "LH_logit",
        "any balance finding on the 18 covariates and W1*W2 and W1^2",
        _IWC_READING,
    ),
    "C5__rule": (
        "L0_flex",
        "any inverse-weight finding under the shipped rule, information only",
        _IWC_READING,
    ),
    "C5__balance2": (
        "L0_flex",
        "any balance finding on W1 and W2, information only",
        _IWC_READING,
    ),
    "C5__balance4": (
        "L0_flex",
        "any balance finding on W1, W2, W1*W2 and W1^2, information only",
        _IWC_READING,
    ),
    "C4": ("L0_oracle", "`propensity[1]` rejects at the member level 0.05/4", _IWC_READING),
    "C4__cluster": (
        "LC_oracle",
        "`propensity[1]` rejects at 0.05/4 under the clustered chi-square reference",
        _IWC_READING,
    ),
    "C4__learned": (
        "L0_logit",
        "`propensity[1]` rejects at 0.05/4 under the redraw reference on a learned score",
        _IWC_READING,
    ),
    "S1N": (
        "L1_large",
        "`propensity[1]` rejects at the member level 0.0125 under the large-call chi-square "
        "fallback",
        _IWC_CEILING.format(bound="0.01875"),
    ),
}
_IWC_BALANCE = {"B1", "B2", "B2C__m2", "B2C__m4", "B2N__m4", "B2N__m20", "B2N__bound"}
_IWC_BALANCE |= {"B2N__control", "B2L", "B3", "C3b", "C5__balance2", "C5__balance4"}
for _iwc_cell, (_iwc_group, _iwc_what, _iwc_rule) in _IWC_CELLS.items():
    STUDY_CELLS[
        _IWC_SLUG, "balance" if _iwc_cell in _IWC_BALANCE else "inverse_weight", _iwc_cell
    ] = (f"{_IWC_GROUPS[_iwc_group]}: {_iwc_what}", _iwc_rule)

#: ``inverse-weight-calibration-longitudinal`` (X132 Part B): the per-node and cumulative members
#: of ``diagnostics.nuisance_models().weight_calibration`` on longitudinal fits, and the
#: over-time null bands of ``covariate_balance``. The laws, groups and cells are those of
#: ``tests/studies/inverse_weight_calibration_longitudinal.py`` and
#: ``tests/studies/_inverse_weight_longitudinal_laws.py``, restated here;
#: ``tests/unit/test_method_evidence.py`` checks that every published cell has a description.
_IWL_SLUG = "inverse-weight-calibration-longitudinal"
IMPLEMENTATIONS["cleverly-inverse-weight-calibration-longitudinal"] = (
    "`cleverly` `LTMLE` with LB0's true treatment and retention factors declared, one fold, the "
    "primary phase of the longitudinal inverse-weight calibration study: a sanity row on the law"
)
STUDY_SCENARIOS[(_IWL_SLUG, "LB0")] = (
    "law LB0: three nodes, L_1 ~ N(0, 1), L_{t+1} = 0.5 L_t + 0.7 A_t + e, "
    "A_t ~ Bernoulli(expit(-0.3 + 1.2 L_t + 0.6 A_{t-1})), retention "
    "expit(2 - 0.5 L_t + 0.5 A_t), Y = 0.5 L_4 + A_3 + 0.3 W + e, n = 2,000"
)
STUDY_ESTIMANDS[(_IWL_SLUG, "ate_regimen[always vs never]")] = (
    "the always-treat against never-treat contrast, exactly 1.6125"
)
_IWL_LAWS = {
    "LB0": "LB0",
    "LB1": "LB1, LB0 whose node-2 treatment adds -2 L_2 A_1",
    "LB3": "LB3, LB0 with intercept -1.5 (heavy weights)",
    "LB3s": "LB3s, LB0 with slope 2.5 (steep scores)",
    "LB4": "LB4, LB0 whose node-2 treatment adds -2 L_1",
    "LB5": "LB5, LB0 whose retention reads A_t at -1.5",
    "LB5c": "LB5c, LB0 with an event and an eliminated competing cause after each retention",
    "LB6": "LB6, LB0 with a stochastic policy at node 2",
    "LBC": (
        "LBC, LB0 in 200 clusters of 10 with a N(0, 1) cluster intercept in every treatment logit"
    ),
}
_IWL_GROUPS = {
    "O-LB0": ("LB0", "the true factors declared, 3,600 fits"),
    "O-LB3": ("LB3", "the true factors declared, 3,600 fits"),
    "O-LB5": ("LB5", "the true factors declared, 7,200 fits"),
    "O-LB6": ("LB6", "the true factors declared, 3,600 fits"),
    "O-LB3s": ("LB3s", "the true factors declared, 1,000 fits"),
    "O-LBC": ("LBC", "the marginal factors declared, fitted with clusters, 14,400 fits"),
    "O-LB5c": (
        "LB5c",
        "treatment and retention declared and the members read the true competing factor, "
        "3,600 fits",
    ),
    "O-IPSI": ("LB0", "an IPSI fit (odds x1, x2) with the true factors declared, 7,200 fits"),
    "T-LB0": ("LB0", "the true factors declared, 34,000 fits"),
    "T-LB3": ("LB3", "the true factors declared, 30,000 fits"),
    "F-LB0": ("LB0", "a five-fold cross-fitted main-terms logistic (correct), 1,000 fits"),
    "D-LB1": ("LB1", "a cross-fitted main-terms logistic (misspecified), 1,000 fits"),
    "D-LB1-4000": ("LB1", "a cross-fitted main-terms logistic at n = 4,000, 1,000 fits"),
    "D-LB4": ("LB4", "node 2's learner blind to L_1, 1,000 fits"),
    "D-LB5": ("LB5", "a censoring learner without A_t, 1,000 fits"),
    "F-LB5c": (
        "LB5c",
        "a correct cross-fitted fit, the competing learner in L_t and A_t, 1,000 fits",
    ),
    "F-IPSI": ("LB0", "a cross-fitted IPSI fit with logistic learners (correct), 1,000 fits"),
    "D-IPSI": ("LB1", "a cross-fitted IPSI fit at n = 4,000 (misspecified), 2,400 fits"),
    "B-LB0": ("LB0", "the true factors declared, `covariate_balance`, 2,000 fits"),
    "B-LB3": ("LB3", "the true factors declared, `covariate_balance`, 2,000 fits"),
    "B-F-LB0": ("LB0", "a cross-fitted main-terms logistic, `covariate_balance`, 1,000 fits"),
    "B-LB1": ("LB1", "a cross-fitted main-terms logistic, `covariate_balance`, 1,000 fits"),
    "B-LBC": ("LBC", "the marginal factors declared with clusters, `covariate_balance`, 400 fits"),
}
_IWL_CEILING = "rejection upper bound at or below {bound}"
_IWL_FLOOR = "rejection lower bound at or above {bound}"
_IWL_READING = "reported with no verdict"
_IWL_MEMBERS = {
    "ltmle": (
        *tuple(
            name
            for t in (1, 2, 3)
            for name in (
                f"treatment[{t}] arm 1 (always)",
                f"treatment[{t}] arm 0 (never)",
                f"censoring[{t}] retention",
            )
        ),
        "cumulative (always)",
        "cumulative (never)",
    ),
    "competing": (
        *tuple(
            name
            for t in (1, 2, 3)
            for name in (
                f"treatment[{t}] arm 1 (always)",
                f"treatment[{t}] arm 0 (never)",
                f"censoring[{t}] retention",
                f"competing[{t}] retention",
            )
        ),
        "cumulative (always)",
        "cumulative (never)",
    ),
    "policy": (
        "treatment[1] arm 1 (always, half)",
        "treatment[1] arm 0 (never)",
        "censoring[1] retention",
        "treatment[2] arm 1 (always)",
        "treatment[2] arm 0 (never)",
        "treatment[2] arm 0 (half)",
        "treatment[2] arm 1 (half)",
        "censoring[2] retention",
        "treatment[3] arm 1 (always)",
        "treatment[3] arm 1 (half)",
        "treatment[3] arm 0 (never)",
        "censoring[3] retention",
        "cumulative (always)",
        "cumulative (never)",
        "cumulative (half)",
    ),
    "ipsi": (
        *tuple(
            name
            for t in (1, 2, 3)
            for name in (f"treatment[{t}] tilt (odds x2)", f"censoring[{t}] retention")
        ),
        "cumulative (natural course)",
        "cumulative (odds x2)",
    ),
}


def _iwl_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


_IWL_CELLS: dict[str, tuple[str, str, str]] = {}
for _iwl_group, _iwl_prefix, _iwl_kind, _iwl_gated in (
    ("O-LB0", "S-LB0", "ltmle", True),
    ("O-LB3", "S-LB3", "ltmle", True),
    ("O-LB5", "S-LB5", "ltmle", True),
    ("O-LB6", "S-LB6", "policy", True),
    ("O-LBC", "S-LBC", "ltmle", True),
    ("O-LB5c", "S-LB5c", "competing", True),
    ("O-IPSI", "S-IPSI", "ipsi", True),
    ("O-LB3s", "R-LB3s", "ltmle", False),
):
    _iwl_rule = _IWL_CEILING.format(bound="0.075") if _iwl_gated else _IWL_READING
    _IWL_CELLS[f"{_iwl_prefix}__any"] = (
        _iwl_group,
        "any member's finding under the shipped Bonferroni rule (the fit's whole family)",
        _iwl_rule,
    )
    for _iwl_member in _IWL_MEMBERS[_iwl_kind]:
        _IWL_CELLS[f"{_iwl_prefix}__{_iwl_slug(_iwl_member)}"] = (
            _iwl_group,
            f"`{_iwl_member}` rejects at 0.05",
            _iwl_rule,
        )
for _iwl_law in ("LB0", "LB3"):
    for _iwl_label in ("always", "never"):
        _IWL_CELLS[f"T-{_iwl_law}__{_iwl_label}"] = (
            f"T-{_iwl_law}",
            f"`cumulative ({_iwl_label})` built as in the learned family of 23 rejects at 0.05/23",
            _IWL_CEILING.format(bound="1.5 x 0.05/23"),
        )
_IWL_CELLS.update(
    {
        "R-LBC__nocross": (
            "O-LBC",
            "`treatment[1] arm 1 (always)` with the within-cluster cross term dropped rejects at "
            "0.05",
            _IWL_READING,
        ),
        "F-LB0__any": (
            "F-LB0",
            "any finding under the shipped rule",
            _IWL_CEILING.format(bound="0.05"),
        ),
        "F-LB0__per_node": ("F-LB0", "any per-node treatment finding", _IWL_READING),
        "M-swap": (
            "F-LB0",
            "control: `treatment[2] arm 1 (always)`'s observed moment divides by 1 - s while the "
            "reference stays shipped; that member's finding",
            _IWL_FLOOR.format(bound="0.80"),
        ),
        "M-post": (
            "F-LB0",
            "control: the cumulative member groups by the post-label weight; any cumulative finding",
            _IWL_FLOOR.format(bound="0.80"),
        ),
        "M-swap__unmutated": (
            "F-LB0",
            "the same member unmutated, at the same level",
            _IWL_READING,
        ),
        "D-LB1__per_node": (
            "D-LB1",
            "any per-node treatment finding",
            _IWL_FLOOR.format(bound="0.80"),
        ),
        "D-LB1__cumulative": ("D-LB1", "any cumulative finding", _IWL_READING),
        "C-LB1__slope": (
            "D-LB1",
            "node 2's calibration slope inside its family interval",
            _IWL_READING,
        ),
        "D-LB1-4000__cumulative": (
            "D-LB1-4000",
            "any cumulative finding",
            _IWL_FLOOR.format(bound="0.80"),
        ),
        "D-LB1-4000__per_node": ("D-LB1-4000", "any per-node treatment finding", _IWL_READING),
        "D-LB4__cumulative": ("D-LB4", "any cumulative finding", _IWL_FLOOR.format(bound="0.80")),
        "D-LB4__per_node": ("D-LB4", "any per-node treatment finding", _IWL_READING),
        "U-LB4": (
            "D-LB4",
            "the cumulative member built with unit weights, statistic and reference; any finding",
            _IWL_READING,
        ),
        "C-LB4__slope": (
            "D-LB4",
            "node 2's calibration slope inside its family interval",
            _IWL_READING,
        ),
        "D-LB5__cumulative": ("D-LB5", "any cumulative finding", _IWL_FLOOR.format(bound="0.80")),
        "D-LB5__censoring": ("D-LB5", "any censoring finding", _IWL_READING),
        "F-LB5c__any": (
            "F-LB5c",
            "any finding under the shipped rule",
            _IWL_CEILING.format(bound="0.05"),
        ),
        "F-LB5c__competing": (
            "F-LB5c",
            "any competing finding under the shipped rule",
            _IWL_READING,
        ),
        **{
            f"F-LB5c__competing_{_t}_retention": (
                "F-LB5c",
                f"`competing[{_t}] retention` rejects at 0.05",
                _IWL_READING,
            )
            for _t in (1, 2, 3)
        },
        "F-IPSI__any": (
            "F-IPSI",
            "any finding under the shipped rule",
            _IWL_CEILING.format(bound="0.05"),
        ),
        "D-IPSI__any": (
            "D-IPSI",
            "any finding of the IPSI fit's family",
            _IWL_FLOOR.format(bound="0.80"),
        ),
        "D-IPSI__tilt": ("D-IPSI", "any tilt member's finding", _IWL_READING),
        "B-LB0": ("B-LB0", "any balance finding over time", _IWL_CEILING.format(bound="0.075")),
        "B-LB3": ("B-LB3", "any balance finding over time", _IWL_CEILING.format(bound="0.075")),
        "B-F-LB0": ("B-F-LB0", "any balance finding over time", _IWL_CEILING.format(bound="0.075")),
        "B-LB1": ("B-LB1", "any confounding row's finding", _IWL_FLOOR.format(bound="0.80")),
        "B-LBC__normal": (
            "B-LBC",
            "any finding of the clustered normal bands the shipped form withholds",
            _IWL_READING,
        ),
    }
)
for _iwl_cell, (_iwl_group, _iwl_what, _iwl_rule) in _IWL_CELLS.items():
    _iwl_law, _iwl_fit = _IWL_GROUPS[_iwl_group]
    STUDY_CELLS[
        _IWL_SLUG, "balance" if _iwl_cell.startswith("B-") else "inverse_weight", _iwl_cell
    ] = (
        f"{_IWL_LAWS[_iwl_law]}, {_iwl_fit}: {_iwl_what}",
        _iwl_rule,
    )

#: ``inverse-weight-calibration-families`` (X132 Part C): the inverse-weight calibration members
#: of mediation, continuous-time survival, continuous-time longitudinal, adaptive TMLE and EP
#: fits, and the confounding bands of a continuous-time survival fit's ``covariate_balance``. The
#: laws, groups and cells are those of ``tests/studies/inverse_weight_calibration_families.py``,
#: restated here; ``tests/unit/test_method_evidence.py`` checks that every published cell has a
#: description.
_IWF_SLUG = "inverse-weight-calibration-families"
IMPLEMENTATIONS["cleverly-inverse-weight-calibration-families"] = (
    "`cleverly` `MediationTMLE` with law S's true mechanisms declared (O-S's fit), the primary "
    "phase of the families' inverse-weight calibration study: a sanity row on the law"
)
STUDY_SCENARIOS[(_IWF_SLUG, "S")] = (
    "law S of the static mediation study: W1, W2 ~ U(-1, 1), W3 ~ Bern(0.5), a binary "
    "treatment, a binary mediator-outcome confounder Z, mediators M1 (binary) and M2 (normal) "
    "and a binary outcome, n = 2,000"
)
STUDY_ESTIMANDS[(_IWF_SLUG, "ide")] = (
    "the interventional direct effect, its truth by the law's quadrature"
)
_IWF_LAWS = {
    "S": "S (static mediation)",
    "ties": "survival law `ties` (two causes, censoring reading X3 and A, cells of 0.02)",
    "coarse": "survival law `coarse` (cells of 0.29, doubled censoring), n = 12,000",
    "ct_day": "CT-day (continuous-time longitudinal, daily visits), n = 1,000",
    "a5": "adaptive-TMLE law a5 (outcomes missing at random)",
    "a4": "adaptive-TMLE law a4 (controls-only external data)",
    "L0": "point law L0",
}
_IWF_GROUPS = {
    "O-S": ("S", "static mediation with every mechanism the law's truth, 2,800 fits"),
    "F-S": ("S", "GLMs on the law's terms, 1,000 fits"),
    "D-S-h": ("S", "`h` overconfident (logit x2), 1,000 fits"),
    "D-S-r": ("S", "`r` overconfident (logit x2), 1,000 fits"),
    "D-S-g": ("S", "`g` overconfident (logit x2), 1,000 fits"),
    "D-S-c": ("S", "`h` without W1, which moves `g`, n = 4,000, 1,000 fits"),
    "R-S-g": ("S", "`g` without W1, 400 fits"),
    "O-SI": ("S", "incremental mediation (odds x0.5, x2) at the truth, 2,800 fits"),
    "F-SI": ("S", "incremental mediation with GLMs on the law's terms, 1,000 fits"),
    "O-CS": ("ties", "the true propensity and censoring retention, 7,200 fits"),
    "T-CS": ("coarse", "the true propensity and censoring retention, 1,000 fits"),
    "F-CS": (
        "ties",
        "cross-fitted Cox hazards, main-terms Cox censoring, GLM propensity, 1,000 fits",
    ),
    "D-CS": ("ties", "F-CS with the censoring Cox predictor x2, 1,000 fits"),
    "B-CS": ("ties", "`covariate_balance` at the truth, 2,400 fits"),
    "B-F-CS": ("ties", "`covariate_balance` on F-CS's fit, 1,000 fits"),
    "B-D-CS": ("ties", "`covariate_balance` with the propensity fitted without X3, 1,000 fits"),
    "R-CL": ("ct_day", "the default learners, 400 fits"),
    "F-CL": (
        "ct_day",
        "treatment on the law's visit terms, main-terms Cox censoring, 2,000 fits",
    ),
    "D-CL-a": ("ct_day", "the treatment model on the visit terms without L, 1,000 fits"),
    "D-CL-c": ("ct_day", "the censoring Cox predictor x6, 1,000 fits"),
    "F-AT": ("a5", "adaptive TMLE `cv` form, GLM missingness, spline treatment, 3,200 fits"),
    "F-AT-pooled": ("a5", "the `pooled` form, 2,400 fits"),
    "F-AT-c": ("a4", "controls only, GLMs on the law's terms, 2,400 fits"),
    "D-AT-g": ("a5", "the treatment learner overconfident, 1,000 fits"),
    "D-AT-m": ("a5", "the missingness learner overconfident, 1,000 fits"),
    "R-AT": ("a5", "the spline learners, 400 fits"),
    "R-AT-c": ("a4", "the spline learners, 400 fits"),
    "F-EP": ("L0", "an EP curve's routed nuisance fit, GLM learners, 1,200 fits"),
}
_IWF_CEILING = "rejection upper bound at or below {bound}"
_IWF_FLOOR = "rejection lower bound at or above 0.80"
_IWF_READING = "reported with no verdict"
_IWF_ANY = "any member's finding under the shipped Bonferroni rule (the fit's whole family)"
_IWF_MEMBERS = {
    "O-S": (
        "S-S",
        (
            "treatment[0]",
            "treatment[1]",
            "mediated_treatment[1]",
            "mediated_intermediate[0, 0]",
            "mediated_intermediate[0, 1]",
            "mediated_intermediate[1, 0]",
            "mediated_intermediate[1, 1]",
            "compatibility[0]",
        ),
    ),
    "O-SI": (
        "S-SI",
        (
            "treatment tilt (delta 0.5)",
            "mediated_treatment[0] (delta 0.5)",
            "mediated_treatment[1] (delta 0.5)",
            "treatment tilt (delta 2)",
            "mediated_treatment[0] (delta 2)",
            "mediated_treatment[1] (delta 2)",
            "mediated_intermediate[0, 0]",
            "mediated_intermediate[0, 1]",
            "mediated_intermediate[1, 0]",
            "mediated_intermediate[1, 1]",
        ),
    ),
    "O-CS": (
        "S-CS",
        (
            "propensity[control]",
            "propensity[treated]",
            "cumulative[control]",
            "cumulative[treated]",
        ),
    ),
}
_IWF_CELLS: dict[str, tuple[str, str, str]] = {}
for _iwf_group, (_iwf_prefix, _iwf_members) in _IWF_MEMBERS.items():
    _iwf_size = _IWF_CEILING.format(bound="0.075")
    _IWF_CELLS[f"{_iwf_prefix}__any"] = (_iwf_group, _IWF_ANY, _iwf_size)
    for _iwf_member in _iwf_members:
        _IWF_CELLS[f"{_iwf_prefix}__{_iwl_slug(_iwf_member)}"] = (
            _iwf_group,
            f"`{_iwf_member}` rejects at 0.05",
            _iwf_size,
        )
_IWF_CELLS.update(
    {
        "F-S__any": ("F-S", _IWF_ANY, _IWF_CEILING.format(bound="0.05")),
        "M-S": (
            "F-S",
            "control: `treatment[1]`'s observed moment divides by 1 - s while the reference stays "
            "shipped; that member's finding at the fit's level",
            _IWF_FLOOR,
        ),
        "D-S-h": ("D-S-h", "any `mediated_treatment` finding", _IWF_FLOOR),
        "D-S-h__any": ("D-S-h", _IWF_ANY, _IWF_READING),
        "D-S-r": ("D-S-r", "any `mediated_intermediate` finding", _IWF_FLOOR),
        "D-S-r__any": ("D-S-r", _IWF_ANY, _IWF_READING),
        "D-S-g": ("D-S-g", "any `treatment` finding", _IWF_FLOOR),
        "D-S-c": ("D-S-c", "a `compatibility` finding", _IWF_FLOOR),
        "D-S-c__treatment": ("D-S-c", "any `treatment` finding", _IWF_READING),
        "R-S-g": ("R-S-g", "any `treatment` finding of the omission", _IWF_READING),
        "F-SI__any": ("F-SI", _IWF_ANY, _IWF_CEILING.format(bound="0.05")),
        "M-CS-tie": (
            "T-CS",
            "control: the censoring steps rebuilt with event rows back in the risk set the tie "
            "rule leaves them out of; any cumulative finding",
            _IWF_FLOOR,
        ),
        "T-CS__any": ("T-CS", _IWF_ANY, _IWF_READING),
        "F-CS__any": ("F-CS", _IWF_ANY, _IWF_CEILING.format(bound="0.05")),
        "D-CS": ("D-CS", "any cumulative finding", _IWF_FLOOR),
        "D-CS__any": ("D-CS", _IWF_ANY, _IWF_READING),
        "F-CL__any": (
            "F-CL",
            f"{_IWF_ANY}; the family's only size cell, at the size ceiling",
            _IWF_CEILING.format(bound="0.075"),
        ),
        "F-CL__cumulative": ("F-CL", "any cumulative finding", _IWF_READING),
        "R-CL__any": ("R-CL", _IWF_ANY, _IWF_READING),
        "D-CL-a": ("D-CL-a", "any visit treatment finding", _IWF_FLOOR),
        "D-CL-c": ("D-CL-c", "any cumulative finding", _IWF_FLOOR),
        "F-AT__any": ("F-AT", _IWF_ANY, _IWF_CEILING.format(bound="0.05")),
        "F-AT-pooled__any": ("F-AT-pooled", _IWF_ANY, _IWF_CEILING.format(bound="0.05")),
        "F-AT-c__any": ("F-AT-c", _IWF_ANY, _IWF_CEILING.format(bound="0.05")),
        "D-AT-g": ("D-AT-g", "any propensity finding", _IWF_FLOOR),
        "D-AT-m": ("D-AT-m", "a missingness finding", _IWF_FLOOR),
        "R-AT__any": ("R-AT", _IWF_ANY, _IWF_READING),
        "R-AT__missingness": ("R-AT", "a missingness finding", _IWF_READING),
        "R-AT-c__any": ("R-AT-c", _IWF_ANY, _IWF_READING),
        "F-EP__any": ("F-EP", _IWF_ANY, _IWF_CEILING.format(bound="0.05")),
        "B-CS": ("B-CS", "any confounding row's finding", _IWF_CEILING.format(bound="0.075")),
        "B-F-CS": ("B-F-CS", "any confounding row's finding", _IWF_CEILING.format(bound="0.075")),
        "B-D-CS": ("B-D-CS", "any confounding row's finding", _IWF_FLOOR),
    }
)
for _iwf_cell, (_iwf_group, _iwf_what, _iwf_rule) in _IWF_CELLS.items():
    _iwf_law, _iwf_fit = _IWF_GROUPS[_iwf_group]
    STUDY_CELLS[
        _IWF_SLUG, "balance" if _iwf_cell.startswith("B-") else "inverse_weight", _iwf_cell
    ] = (
        f"{_IWF_LAWS[_iwf_law]}, {_iwf_fit}: {_iwf_what}",
        _iwf_rule,
    )

#: ``deep-ltmle-stack`` (X94 part D): the stacked Deep LTMLE initial,
#: ``LTMLE(joint_learner=TDTransformer.full_path_ensemble(), joint_initial="stack")``, on the
#: censored five-node survival law of ``tests/studies/deep_ltmle_crossfit.py``. The arms and cell
#: kinds are those of ``tests/studies/deep_ltmle_stack.py`` and
#: ``tests/studies/deep_ltmle_stack_properties.py``, restated here.
_DLS_SLUG = "deep-ltmle-stack"
IMPLEMENTATIONS["cleverly-deep-ltmle-stack"] = (
    "`cleverly` cross-fitted `LTMLE` with the stacked Deep LTMLE initial: the five-member "
    "full-path `TDTransformer` ensemble's sequential means blended at each node, on held-out "
    "risk, with a degree-2 quasibinomial recursion on (W, L_t), the mechanism from the network's "
    "heads, five outer folds"
)
STUDY_SCENARIOS[(_DLS_SLUG, "deep_ltmle_stack_survival")] = (
    "censored five-node survival law with three uniform baseline covariates, a normal "
    "time-varying covariate, a binary treatment that reads its last value, and an event at "
    "each node, n = 2,000"
)
STUDY_ESTIMANDS.update(
    {
        (_DLS_SLUG, f"risk_regimen[{_dls_regimen} @ t={_dls_horizon}]"): (
            f"the risk of the event by node {_dls_horizon} under {_dls_words}"
        )
        for _dls_horizon in (3, 5)
        for _dls_regimen, _dls_words in (
            ("always", "treatment at every node"),
            ("never", "no treatment at any node"),
        )
    }
)
STUDY_ESTIMANDS.update(
    {
        (_DLS_SLUG, f"ate_regimen[always vs never @ t={_dls_horizon}]"): (
            f"the difference of the always-treat and never-treat risks by node {_dls_horizon}"
        )
        for _dls_horizon in (3, 5)
    }
)
PROPERTIES["standardized_bias"] = (
    "the estimate's bias, in empirical standard deviations, lies inside the declared margin"
)
_DLS_TARGETS = {
    "risk_always_t3": "the always-treat risk by node 3",
    "risk_never_t3": "the never-treat risk by node 3",
    "ate_t3": "the risk difference by node 3",
    "risk_always_t5": "the always-treat risk by node 5",
    "risk_never_t5": "the never-treat risk by node 5",
    "ate_t5": "the risk difference by node 5",
}
_DLS_BAND = "SE ratio and coverage intervals both inside their calibration bands"
_DLS_READING = "reported with no verdict"
_DLS_KINDS = {
    "stacked_initial": (
        "the shipped stacked fit (JS): the full-path ensemble, the stack with the degree-2 "
        "recursion on (W, L_t), and the mechanism from the network's heads",
        _DLS_BAND,
    ),
    "stacked_declared": (
        "the stacked fit with the true treatment and retention probabilities declared (KS), so "
        "the remainder is zero whatever the initial",
        _DLS_BAND,
    ),
    "network_initial": ("the network's initial alone, with no stack (JI)", _DLS_READING),
    "recursion_only": (
        "the stack with the network's weight fixed at 0, the recursion alone with the network's "
        "mechanism (JS0)",
        _DLS_READING,
    ),
    "main_terms_library": (
        "the stack with a main-terms quasibinomial recursion on the whole history (JSm)",
        _DLS_READING,
    ),
    "previous_node_library": (
        "the stack with the degree-2 recursion on (W, L_t-1, L_t), outside the law's Markov set "
        "(JSn)",
        _DLS_READING,
    ),
}
_DLS_CONTROLS = {
    "shifted_read_control": "control: node t + 1's stacked initial read as node t's (XS1)",
    "worse_candidate_control": (
        "control: each node's weight forced to the candidate of larger held-out risk (XS2)"
    ),
    "one_step_target_control": (
        "control: each weight chosen against the network's own one-step target (XS3)"
    ),
}
for _dls_target, _dls_target_words in _DLS_TARGETS.items():
    for _dls_kind, (_dls_tested, _dls_rule) in _DLS_KINDS.items():
        STUDY_CELLS[_DLS_SLUG, "interval_calibration", f"{_dls_target}__{_dls_kind}"] = (
            f"{_dls_target_words}: {_dls_tested}",
            _dls_rule,
        )
    for _dls_kind, _dls_tested in _DLS_CONTROLS.items():
        STUDY_CELLS[_DLS_SLUG, "interval_calibration", f"{_dls_target}__{_dls_kind}"] = (
            f"{_dls_target_words}: {_dls_tested}",
            (
                "the coverage interval's upper end must lie below the calibration band"
                if _dls_kind == "shifted_read_control"
                else "reported with no verdict; the design test gates its paired shift"
            ),
        )
    for _dls_kind in ("stacked_initial", "stacked_declared"):
        STUDY_CELLS[_DLS_SLUG, "standardized_bias", f"{_dls_target}__{_dls_kind}"] = (
            f"{_dls_target_words}: {_DLS_KINDS[_dls_kind][0]}",
            "bias interval inside the equivalence margin of 0.25 empirical SDs",
        )

#: ``learner-assessment-longitudinal`` (X130 Part C): the history test of each binary node
#: mechanism, the sequential-regression slopes, the per-node coverage and balance checks of a
#: continuous node, and the subsample ladder and drift on fits over time, read on pipelines of
#: known status. Registered with the artifacts of its declared run at ``b31ed819``. The laws,
#: pipelines and cells are those of ``tests/studies/learner_assessment_longitudinal.py`` and
#: ``tests/studies/_learner_assessment_longitudinal_laws.py``, which this module does not import.
_LAL_SLUG = "learner-assessment-longitudinal"
IMPLEMENTATIONS["cleverly-learner-assessment-longitudinal"] = (
    "`cleverly` cross-fitted `LTMLE` of pipeline P-ok (correct GLM nuisances), the primary phase "
    "of the longitudinal learner-assessment study: a sanity row on law LC"
)
STUDY_SCENARIOS[(_LAL_SLUG, "LC")] = (
    "law LC: three time points, a binary treatment, monotone censoring and a linear-Gaussian "
    "time-varying covariate and outcome, n = 1,000"
)
STUDY_ESTIMANDS[(_LAL_SLUG, "always_vs_never")] = (
    "the mean outcome under always treated minus never treated, exactly 2.18 - 0.20 = 1.98 under LC"
)
PROPERTIES.update(
    {
        "longitudinal_history": (
            "the history test of `diagnostics.learners()` flags a treatment mechanism fitted "
            "without the current covariate more often than a Super Learner mechanism, while its "
            "own-input and intercept-only bases do not, and the Super Learner mechanism stays "
            "under its pilot cap"
        ),
        "longitudinal_history_oracle": (
            "the history test holds its level at a node when the true node mechanisms are read"
        ),
        "longitudinal_slope": (
            "the sequential-regression slopes flag 1-nearest-neighbour regressions more often "
            "than an adaptive valid regression, not after recalibration, and an SDR fit's slopes "
            "stay under the family cap"
        ),
        "longitudinal_density": (
            "the per-node coverage test flags a hazard density fitted without L2 more often than "
            "a valid one, and not on the basis of the reduced density's own inputs"
        ),
        "longitudinal_balance": (
            "the per-node ratio balance check flags a ratio classifier fitted without L2, and not "
            "when its moments read the reduced window alone"
        ),
        "longitudinal_coverage_oracle": (
            "the per-node coverage test holds its level on the true node densities"
        ),
        "longitudinal_balance_oracle": (
            "the per-node balance check stays under the family cap on the true ratios, and "
            "exceeds it when its right side is read at the observed treatment"
        ),
        "longitudinal_ladder": (
            "the subsample ladder of `refute` rejects upward on an in-sample longitudinal "
            "pipeline more often than on a cross-fitted one, and its reading moves exactly with "
            "a rescaled SE"
        ),
        "longitudinal_drift": (
            "the training-size drift on fits over time, reported as a reading with no verdict"
        ),
        "longitudinal_direct": "the direct simulation of every pipeline, reported with no verdict",
        "longitudinal_witness": (
            "the unit witnesses of the fast suite at their declared seed counts, reported with no "
            "verdict"
        ),
    }
)
_LAL_REPORTED = "reported with no verdict"
_LAL_LEVEL = "at least 33 and at most 69 of 1,000 data sets rejected at the unadjusted 5% level"
_LAL_CAP = "at most 243 of 4,000 data sets flagged"
_LAL_DETECTS = (
    "at least 172 of 200 data sets flagged, with its 95% Clopper-Pearson interval above the "
    "valid pipeline's"
)
_LAL_NOT_DETECTS = "fails the detection rule (a control that must fail)"
_LAL_PIPELINES = {
    "P-ok": "P-ok, LTMLE with correct GLM nuisances",
    "P-ok-SDR": "P-ok-SDR, SDR with correct GLM nuisances",
    "P-ok-SDR-SL": "P-ok-SDR-SL, SDR with a Super Learner outcome and pseudo-outcome regression",
    "P-ok-IPSI": "P-ok-IPSI, IPSI with the propensity correct and the regressions misspecified",
    "P-ok-SL": "P-ok-SL, LTMLE with an adaptive outcome regression whose reported SE falls short "
    "on most fits",
    "P-gSL": "P-gSL, LTMLE with Super Learner treatment and censoring mechanisms",
    "P-gdrop": "P-gdrop, LTMLE with a treatment mechanism without the current covariate",
    "P-gdrop-IPSI": "P-gdrop-IPSI, IPSI with a treatment mechanism without the current covariate",
    "P-overfit": "P-overfit, LTMLE with 1-nearest-neighbour outcome and pseudo-outcome regressions",
    "P-overfit-last": "P-overfit-last, LTMLE with a 1-nearest-neighbour outcome regression at the "
    "last node",
    "P-ins": "P-ins, LTMLE with in-sample random-forest regressions",
    "P-slow": "P-slow, LTMLE with nearest-neighbour regressions, consistent but slow",
    "P-dok": "P-dok, LTMLE under Shift(0.5) on law LM with a valid estimate and an inexact "
    "hazard density",
    "P-ddrop": "P-ddrop, P-dok with the hazard density fitted without L2",
    "P-rok": "P-rok, the classifier route on law LM with a correct ratio classifier",
    "P-rdrop": "P-rdrop, P-rok with the ratio classifier fitted without L2",
}
_LAL_WITNESSES = {
    "T4c": "T4(c): the mean slope SE is at least twice the slopes' SD",
    "T5a_bernoulli": "T5(a): the history test's 5% count on Bernoulli labels",
    "T5a_indicator_only": "T5(a): the history test's 5% count with an indicator-only history",
    "T5a_three_levels": "T5(a): the history test's 5% count on a three-level node",
    "T5c_default": "T5(c): the default basis flags a mechanism without a history column",
    "T5c_intercept": "T5(c): the intercept basis holds its level on that mechanism",
    "T5c_own_input": "T5(c): the own-input basis holds its level on that mechanism",
    "T5e": "T5(e): the fitted and the oracle S/S* ratios",
    "T5g": "T5(g): the full history flags a Markov restriction that fails; the window does not",
    "T5i_continuous": "T5(i): flags agree on every seed, continuous node",
    "T5i_indicator": "T5(i): flags agree on every seed, indicator node",
}
STUDY_CELLS.update(
    {
        (_LAL_SLUG, "longitudinal_history", "P-gdrop__history"): (
            f"{_LAL_PIPELINES['P-gdrop']}: whether the history test flags any node mechanism "
            "(G2, against P-gSL)",
            _LAL_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_history", "P-gSL__history"): (
            f"{_LAL_PIPELINES['P-gSL']}: whether the history test flags any node mechanism (G3a)",
            "at most 20 of 200 data sets flagged (the pilot's cap)",
        ),
        (_LAL_SLUG, "longitudinal_history", "P-gdrop__K1"): (
            f"{_LAL_PIPELINES['P-gdrop']}: the history test on the own-input basis (K1)",
            _LAL_NOT_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_history", "P-gdrop__K2"): (
            f"{_LAL_PIPELINES['P-gdrop']}: the history test on the intercept-only basis (K2)",
            _LAL_NOT_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_history", "P-ok__history"): (
            f"{_LAL_PIPELINES['P-ok']}: whether the history test flags any node mechanism",
            _LAL_REPORTED,
        ),
        **{
            (_LAL_SLUG, "longitudinal_history", f"{pipeline}__slope"): (
                f"{_LAL_PIPELINES[pipeline]}: whether a sequential-regression slope of the same "
                "fits flags",
                _LAL_REPORTED,
            )
            for pipeline in ("P-ok", "P-gSL", "P-gdrop")
        },
        (_LAL_SLUG, "longitudinal_history_oracle", "oracle__node"): (
            "the history test on the true mechanism at the declared node (G1)",
            _LAL_LEVEL,
        ),
        (_LAL_SLUG, "longitudinal_history_oracle", "oracle__family"): (
            "the history test's Bonferroni family over the six true node mechanisms",
            _LAL_REPORTED,
        ),
        (_LAL_SLUG, "longitudinal_slope", "P-ok-SL__slope"): (
            f"{_LAL_PIPELINES['P-ok-SL']}: whether any sequential-regression slope flags (G4a)",
            "at most 32 of 200 data sets flagged (the pilot's cap)",
        ),
        (_LAL_SLUG, "longitudinal_slope", "P-ok-SDR__slope"): (
            f"{_LAL_PIPELINES['P-ok-SDR']}: whether any sequential-regression slope flags (G4s)",
            _LAL_CAP,
        ),
        (_LAL_SLUG, "longitudinal_slope", "P-ok-SDR-SL__slope"): (
            f"{_LAL_PIPELINES['P-ok-SDR-SL']}: whether any sequential-regression slope flags",
            _LAL_REPORTED,
        ),
        (_LAL_SLUG, "longitudinal_slope", "P-overfit__slope"): (
            f"{_LAL_PIPELINES['P-overfit']}: whether any sequential-regression slope flags (G5, "
            "against P-ok-SL)",
            _LAL_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_slope", "P-overfit__K3"): (
            f"{_LAL_PIPELINES['P-overfit']}: the slopes after recalibration on an independent "
            "draw (K3)",
            _LAL_NOT_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_slope", "P-overfit-last__slope"): (
            f"{_LAL_PIPELINES['P-overfit-last']}: whether any sequential-regression slope flags",
            _LAL_REPORTED,
        ),
        (_LAL_SLUG, "longitudinal_density", "P-ddrop__density"): (
            f"{_LAL_PIPELINES['P-ddrop']}: whether the per-node coverage test flags (G7, against "
            "P-dok)",
            _LAL_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_density", "P-ddrop__K4"): (
            f"{_LAL_PIPELINES['P-ddrop']}: the coverage test on the reduced density's own inputs "
            "(K4)",
            _LAL_NOT_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_density", "P-dok__density"): (
            f"{_LAL_PIPELINES['P-dok']}: whether the per-node coverage test flags",
            "read by G7's detection rule; the verdict is G7's, not one on this pipeline's density",
        ),
        **{
            (_LAL_SLUG, "longitudinal_density", f"{pipeline}__balance"): (
                f"{_LAL_PIPELINES[pipeline]}: whether the balance check flags its density-route "
                "ratio",
                _LAL_REPORTED,
            )
            for pipeline in ("P-dok", "P-ddrop")
        },
        (_LAL_SLUG, "longitudinal_balance", "P-rdrop__balance"): (
            f"{_LAL_PIPELINES['P-rdrop']}: whether the per-node balance check flags (G9, against "
            "P-rok)",
            _LAL_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_balance", "P-rdrop__K5"): (
            f"{_LAL_PIPELINES['P-rdrop']}: the balance check on the reduced window (K5)",
            _LAL_NOT_DETECTS,
        ),
        (_LAL_SLUG, "longitudinal_balance", "P-rok__balance"): (
            f"{_LAL_PIPELINES['P-rok']}: whether the per-node balance check flags",
            "read by G9's detection rule; the verdict is G9's, not one on this pipeline's ratio",
        ),
        (_LAL_SLUG, "longitudinal_coverage_oracle", "oracle__node"): (
            "the coverage test on LM's true density at the declared node (G6)",
            _LAL_LEVEL,
        ),
        (_LAL_SLUG, "longitudinal_coverage_oracle", "oracle__family"): (
            "the coverage test's family over both true node densities",
            _LAL_REPORTED,
        ),
        (_LAL_SLUG, "longitudinal_balance_oracle", "oracle__balance"): (
            "the balance check on LM's true ratios at both nodes (G8)",
            _LAL_CAP,
        ),
        (_LAL_SLUG, "longitudinal_balance_oracle", "oracle__K6"): (
            "the balance check with its right side read at the observed treatment (K6)",
            "more than 243 of 4,000 data sets flagged (a control that must fail)",
        ),
        (_LAL_SLUG, "longitudinal_ladder", "P-ins__upward"): (
            f"{_LAL_PIPELINES['P-ins']}: an upward rejection at the 0.7 rung (120 refits), "
            "against P-ok-SL (G10)",
            "its rate of upward rejections has a 95% Clopper-Pearson interval above P-ok-SL's",
        ),
        (_LAL_SLUG, "longitudinal_ladder", "P-ins__scaled"): (
            f"{_LAL_PIPELINES['P-ins']}: whether rho fails to move by exactly 1.25 when the SE "
            "is rescaled (G10')",
            "none of 200 data sets, on P-ins and on P-ok-SL",
        ),
        **{
            (_LAL_SLUG, "longitudinal_ladder", f"{pipeline}__{reading}"): (
                f"{_LAL_PIPELINES[pipeline]}: "
                + {
                    "upward": "an upward rejection at the 0.7 rung (120 refits)",
                    "downward": "a downward rejection at the 0.7 rung (120 refits)",
                    "scaled": "whether rho fails to move by exactly 1.25 on a rescaled SE",
                }[reading],
                _LAL_REPORTED,
            )
            for pipeline in ("P-ok-SL", "P-ok-SDR", "P-ok")
            for reading in ("upward", "downward", "scaled")
        },
        (_LAL_SLUG, "longitudinal_ladder", "P-ins__downward"): (
            f"{_LAL_PIPELINES['P-ins']}: a downward rejection at the 0.7 rung (120 refits)",
            _LAL_REPORTED,
        ),
        **{
            (_LAL_SLUG, "longitudinal_drift", f"{pipeline}__delta_half"): (
                f"{_LAL_PIPELINES[pipeline]}: the training-size drift; drift has no flag, so the "
                "row records none and its readings are in printed.csv",
                _LAL_REPORTED,
            )
            for pipeline in ("P-ok", "P-slow")
        },
        **{
            (_LAL_SLUG, "longitudinal_direct", f"{pipeline}__n{n}"): (
                f"{_LAL_PIPELINES[pipeline]}: the direct simulation at n = {n:,}, 2,000 draws, "
                "against LC's mean under always treated (2.18), LM's psi (1.54) or the declared "
                "IPSI contrast",
                _LAL_REPORTED,
            )
            for pipeline, n in (
                *((name, 1000) for name in _LAL_PIPELINES),
                ("P-slow", 4000),
            )
        },
        **{
            (_LAL_SLUG, "longitudinal_witness", f"{name}__seed"): (
                _LAL_WITNESSES[name],
                _LAL_REPORTED,
            )
            for name in _LAL_WITNESSES
        },
    }
)

#: ``clustered-in-sample-tmle`` (X182-F8): the in-sample clustered TMLE on the normal reference
#: at 40 to 100 clusters. Mirrored from ``tests/studies/clustered_in_sample_tmle.py`` (a cell is
#: ``tmle_in_sample-{tag}__{law}__j{J}__{arm}``), which this module cannot import;
#: ``tests/unit/test_clustered_in_sample_design.py`` pins the two equal.
_CIS_SLUG = "clustered-in-sample-tmle"
_CIS_COUNTS = (40, 60, 100)
_CIS_BAND_COUNTS = (100,)
STUDY_SCENARIOS[(_CIS_SLUG, "unequal_informative_j40")] = (
    "40 clusters of size uniform on 2 to 18, the size in the outcome, an in-sample TMLE with a "
    "main-terms logistic outcome and an estimated GLM propensity, the shipped report on the "
    "normal reference"
)
_CIS_LAWS = {
    "equal10_arms": "clusters of 10 rows, both arms carrying the cluster latent",
    "unequal_informative": "clusters of size uniform on 2 to 18, the size in the outcome",
    "unequal_crt": (
        "clusters of size uniform on 2 to 18, the size in the outcome, each cluster treated whole "
        "with probability 1/2"
    ),
}
_CIS_TAGS = {
    "ate": "the ATE",
    "ey1": "the treated-arm mean",
    "ey0": "the untreated-arm mean",
    "log_rr": "the log risk ratio",
    "log_or": "the log odds ratio",
}
_CIS_POSITIVE = "exact coverage lower bound clears the floor, bias inside the margin"
_CIS_ARMS = {
    "normal_reference": (
        "the reported interval, the cluster-robust standard error on the normal reference"
    ),
    "iid_normal_control": "the same point and normal quantile with the IID row standard error",
    "t_reference": "the same point and standard error on t with J - 2 degrees of freedom",
}


def _cis_required(arm: str, clusters: int) -> str:
    if arm == "normal_reference":
        if clusters in _CIS_BAND_COUNTS:
            return (
                f"{_CIS_POSITIVE}, and the 99% SE-ratio interval inside 0.93 to 1.07 and the "
                "exact 99% coverage interval inside 0.92 to 0.98"
            )
        return f"{_CIS_POSITIVE}; the calibration band is reported only"
    if arm == "iid_normal_control":
        return (
            "the paired ratio of mean IID SE to mean cluster SE on the same fits has its upper "
            "endpoint below 0.80, and the paired normal_reference arm's SE-ratio upper endpoint "
            "is at most 1.20"
        )
    return _DIAGNOSTIC_REQUIRED


STUDY_CELLS.update(
    {
        (_CIS_SLUG, "few_cluster_reference", f"tmle_in_sample-{tag}__{law}__j{clusters}__{arm}"): (
            f"in-sample TMLE, {tag_words}, {clusters} {law_words}: {arm_words}",
            _cis_required(arm, clusters),
        )
        for tag, tag_words in _CIS_TAGS.items()
        for law, law_words in _CIS_LAWS.items()
        for clusters in _CIS_COUNTS
        for arm, arm_words in _CIS_ARMS.items()
    }
)

#: ``cumulative-bound-omission`` (X340): the bound ratio and the omission reach of ``LTMLE`` and
#: ``SDR``.  The cells and gates are those of ``tests/studies/cumulative_bound_omission.py``, restated
#: here; ``tests/unit/test_method_evidence.py`` checks that every published cell has a description.
_CBO_SLUG = "cumulative-bound-omission"
PROPERTIES["cumulative_bound_omission"] = (
    "`LTMLE` and `SDR` withhold an interval that is too narrow because the cumulative bound clips "
    "rows, and keep one that covers: the same draws with and without clipping, on laws where the "
    "clipping does harm, does none, or does some"
)
IMPLEMENTATIONS["cleverly-cumulative-bound-omission"] = (
    "`cleverly` `LTMLE` in sample with cell-mean learners and `g_bounds=(1e-6, 1)`, a sanity row that "
    "no verdict of the cumulative-bound-omission study reads"
)
_CBO_THIN = (
    "two visits, a binary stratum of a share {p} of the rows treated with probability {g} at each "
    "visit and the rest with 0.6"
)
_CBO_GRID = "two visits, a covariate on -1, 0 and 1, and a small stratum with a larger outcome"
_CBO_SQUARE = (
    "two visits, normal covariates and `GLM` learners that leave out a squared term of the outcome"
)
_CBO_NEAR = "the near-violation law of cumulative-bound-rate with five visits and dropout"
_CBO_THIN_K = _CBO_THIN.format(p="0.2", g="0.7")
_CBO_THIN_C = _CBO_THIN.format(p="0.2", g="0.1")
_CBO_THIN_R = _CBO_THIN.format(p="0.05", g="0.1")
STUDY_SCENARIOS[(_CBO_SLUG, "k1_open")] = f"{_CBO_THIN_K}, n = 12,000, with no row clipped"
#: Each cell's role, configuration and estimate.
_CBO_CELLS = {
    "c1": ("clipped", f"`LTMLE` in sample, {_CBO_THIN_C}, n = 96,000, bound 0.05, the always mean"),
    "c2": (
        "clipped",
        f"`LTMLE` with five folds, {_CBO_THIN_C}, n = 96,000, bound 0.05, the always mean",
    ),
    "c3": ("clipped", f"`SDR` in sample, {_CBO_THIN_C}, n = 96,000, bound 0.05, the always mean"),
    "c4": ("clipped", f"`LTMLE` in sample, {_CBO_GRID}, n = 4,000, bound 0.25, the contrast"),
    "c5": ("clipped", f"`LTMLE` in sample, {_CBO_SQUARE}, n = 16,000, bound 0.04, the never mean"),
    "c6": (
        "clipped",
        f"`LTMLE` with a hazard model, {_CBO_THIN_C}, n = 96,000, bound 0.05, the always risk at the "
        "second visit",
    ),
    "k1": ("kept", f"`LTMLE` in sample, {_CBO_THIN_K}, n = 12,000, bound 0.37, the always mean"),
    "k2": ("kept", f"`LTMLE` in sample, {_CBO_GRID}, n = 4,000, bound 0.08, the contrast"),
    "k3": (
        "kept",
        f"`LTMLE` with a hazard model, {_CBO_THIN_K}, n = 12,000, bound 0.37, the always risk at the "
        "second visit",
    ),
    "e1": ("edge", f"`LTMLE` in sample, {_CBO_GRID}, n = 4,000, bound 0.12, the never mean"),
    "e2": ("edge", f"`LTMLE` in sample, {_CBO_SQUARE}, n = 8,000, bound 0.10, the always mean"),
    "k4": (
        "few",
        "`LTMLE` with five folds, a design of few-cluster-longitudinal-designs with 30 clusters of 40 "
        'rows, two visits and dropout, `g_bounds="auto"`, the contrast',
    ),
    "s1": (
        "clipped",
        "`LTMLE` in sample with a constant outcome model, two visits, a stratum of 3.5% that starts "
        "treatment with probability 0.01 and then stays on it, n = 32,000, bound 0.2, the always mean",
    ),
    "p1": (
        "clipped",
        "`LTMLE` in sample, one visit, 2% of the rows treated and a fifth of those not lost, n = "
        "40,000, bound 0.018, the mean under a plan that treats with probability 0.2",
    ),
    "b1": (
        "price",
        "`LTMLE` in sample with a constant outcome model, one visit, two small groups with a treatment "
        "probability under the bound, n = 5,000, bound 0.4, the always mean",
    ),
    **{
        f"a1_{size}k_{tag}": (
            "auto",
            f'`LTMLE` in sample, {_CBO_NEAR}, n = {size},000, `g_bounds="auto"`, {words}',
        )
        for size in (8, 32)
        for tag, words in (("never", "the never mean"), ("contrast", "the contrast"))
    },
    "z1": (
        "clipped",
        "`LTMLE` with five folds and a deep treatment tree that predicts exactly 0 for some followers, "
        "one visit, 15% of the rows treated with probability 0.02, n = 4,000, bound 0.05, the always mean",
    ),
    "d1": (
        "derived",
        "`result.contrast` of the two means of one `LTMLE` fit, two visits, a covariate that drives "
        "both means, n = 16,000, bound 0.04",
    ),
    "r1": ("reported", f"`LTMLE` in sample, {_CBO_GRID}, n = 4,000, bound 0.15, the never mean"),
    "r2": (
        "reported",
        f"`LTMLE` in sample, {_CBO_THIN_R}, n = 16,000, bound 0.05, the always mean",
    ),
    "r4": (
        "reported",
        f"`LTMLE` with five folds, {_CBO_THIN_R}, n = 2,000, bound 0.01, the always mean",
    ),
    "r3": (
        "reported",
        "`LTMLE` in sample, two visits, normal covariates and `GLM` learners that hold the model, n = "
        "16,000, bound 0.04, the never mean",
    ),
}
_CBO_DECISION = (
    "every draw past both cuts of the rule is withheld, and under a fixed bound no other is, unless a "
    "contrast takes the status of a level"
)
_CBO_CONTROL = (
    "control: coverage under 0.90 (upper 99% limit) and at least 0.03 below the unclipped fit on the "
    "same draws; at least 0.99 of the intervals are withheld"
)
_CBO_SHOWN = (
    "the shown intervals cover at least 0.925 (lower 99% limit) and at most 0.015 less than the "
    "unclipped fit on the same draws"
)
_CBO_PRICE = (
    "the shown intervals, and those whose ratio is below 0.95 and whose reach is below 0.65 alone, "
    "cover at least 0.90 (lower 99% limit)"
)
_CBO_BAND = "between 0.15 and 0.85 of the intervals are shown"
_CBO_BOUNDED: dict[str, tuple[str, ...]] = {
    "clipped": (_CBO_CONTROL,),
    "kept": ("at least 0.95 of the intervals are shown", _CBO_SHOWN),
    "few": (
        "at least 0.95 of the intervals are shown",
        _CBO_PRICE,
        "the shown intervals cover at most 0.015 less than the unclipped fit on the same draws",
    ),
    "edge": (_CBO_BAND, _CBO_SHOWN),
    "price": (_CBO_BAND, _CBO_PRICE),
    "auto": ("at least 0.90 of the intervals are withheld, and as many ratios are below 0.95",),
    "derived": (
        "on the draws where both means have a ratio of 0.95 or more: coverage under 0.90 (upper 99% "
        "limit) and at least 0.03 below the unclipped fit, and at least 0.99 of the intervals are "
        "withheld",
    ),
}
_CBO_OLD_LINE = {
    **dict.fromkeys(
        ("c1", "c2", "c3", "c5", "s1", "p1", "z1"),
        "the former rule, more than 5% of the rows clipped, shows at least 0.99 of these intervals",
    ),
    "k1": "the former rule, more than 5% of the rows clipped, withholds at least 0.90 of these intervals",
}
_CBO_OPEN = {
    **dict.fromkeys(("clipped", "kept", "edge"), "coverage at least 0.925 (lower 99% limit)"),
    "few": "coverage at least 0.90 (lower 99% limit)",
}


def _cbo_required(cell: str, role: str) -> str:
    if role == "reported":
        return _DIAGNOSTIC_REQUIRED
    old = (_CBO_OLD_LINE[cell],) if cell in _CBO_OLD_LINE else ()
    return "; ".join((*_CBO_BOUNDED[role], *old, _CBO_DECISION))


for _cbo_cell, (_cbo_role, _cbo_words) in _CBO_CELLS.items():
    STUDY_CELLS[(_CBO_SLUG, "cumulative_bound_omission", f"{_cbo_cell}__bounded")] = (
        f"{_cbo_words}: the fit at that bound",
        _cbo_required(_cbo_cell, _cbo_role),
    )
    STUDY_CELLS[(_CBO_SLUG, "cumulative_bound_omission", f"{_cbo_cell}__open")] = (
        f"{_cbo_words}: the same draws at the bound 1e-6, which clips no row"
        + (", in sample with a tree of two leaves" if _cbo_cell == "z1" else "")
        + (", in sample" if _cbo_cell == "r4" else ""),
        _CBO_OPEN.get(_cbo_role, _DIAGNOSTIC_REQUIRED),
    )

#: ``cumulative-bound-rate`` (X164-F5): the rate-based cumulative bound ``g_bounds="auto"`` of
#: ``LTMLE`` and ``SDR`` against the former default ``(0.01, 1)`` and an unbounded reference
#: ``(1e-8, 1)`` on the same draws. The laws, groups, arms and gates are those of
#: ``tests/studies/cumulative_bound_rate.py`` and ``tests/studies/_cumulative_bound_rate_law.py``,
#: restated here; ``tests/unit/test_method_evidence.py`` checks that every published cell has a
#: description.
_CBR_SLUG = "cumulative-bound-rate"
PROPERTIES["cumulative_bound_rate"] = (
    "the rate-based cumulative bound min(0.01, 5 / (sqrt(n_eff) ln n_eff)) and its withheld "
    "status keep LTMLE and SDR intervals calibrated: absolute coverage and SE-ratio lines, "
    "paired non-inferiority against the unbounded reference and the former bound, declared "
    "controls, a near-violation floor, bit-for-bit identity with the former bound where it does "
    "not bind, and no unexplained withheld status"
)
IMPLEMENTATIONS["cleverly-cumulative-bound-rate"] = (
    "`cleverly` `LTMLE` in sample with logistic outcome, treatment and censoring regressions, a linear pseudo-outcome regression and `g_bounds=(1e-8, 1)`, the primary "
    "phase of the cumulative-bound-rate study: a sanity row on law5 at n = 32,000"
)
STUDY_SCENARIOS[(_CBR_SLUG, "law5_32k_ref_ltmle")] = (
    "law5, the X164 A1 law: five nodes of a repeated binary outcome, W ~ N(0, 1), binary L_t, "
    "treatment clipped to [0.1, 0.9], retention 1 - expit(-3 + 0.5 L_t), n = 32,000, in-sample "
    "LTMLE with the unbounded reference bound"
)
_CBR_CELLS = {
    "c1": "law5 at n = 32,000",
    "c2": "law5 at n = 128,000",
    "c4": "law5 at n = 8,000",
    "c5": "law5 at n = 2,000",
    "c6": "law5_nv (per-step floor 0.06) at n = 8,000",
    "c7": "law5_nv (per-step floor 0.06) at n = 32,000",
}
_CBR_FOLDS = {"is": "in sample", "cf": "5-fold cross-fitted"}
_CBR_ESTIMATORS = {"ltmle": "LTMLE", "sdr": "SDR"}
_CBR_TAGS = {
    "never5": "the never-treat mean at t = 5",
    "ate5": "the always against never contrast at t = 5",
}
_CBR_ARMS = {
    "auto": "`g_bounds='auto'`, the rate-based bound under study",
    "old": "`g_bounds=(0.01, 1)`, the former default",
    "ref": "`g_bounds=(1e-8, 1)`, the unbounded reference",
}
_CBR_CELL_ARMS = {
    "c1": ("auto", "old", "ref"),
    "c2": ("auto", "ref"),
    "c4": ("auto", "old", "ref"),
    "c5": ("auto", "ref"),
    "c6": ("auto", "old", "ref"),
    "c7": ("auto", "old", "ref"),
}
_CBR_ABSOLUTE = "coverage at least 0.935 and the SE ratio inside 0.955 to 1.07"
_CBR_IDENTITY = (
    "the same estimate and plug-in SE as the former bound, bit for bit, on every fit whose scored "
    "fitted cumulative probabilities are all at least 0.01, over at least 100 such fits"
)
_CBR_TRIGGER = (
    "no withheld status that the clipped share, the IC-Kish flag or a withheld level does not "
    "explain"
)
_CBR_FLOOR = (
    "among the fits that show an interval, coverage at least 0.925 and the SE ratio at least 0.90, "
    "or the status withholds the interval on at least 90% of the fits"
)


def _cbr_relative(comparator: str, metrics: str, multipliers: str) -> str:
    return (
        f"the paired difference against `{comparator}` on {metrics} at least "
        f"-max(m MCSE_pair, eta), eta 0.005 (coverage), 0.01 (SE ratio), 0.02 SD (bias), "
        f"{multipliers}"
    )


_CBR_REQUIRED: dict[tuple[str, str], tuple[str, ...]] = {
    ("c1_is", "auto"): (
        _CBR_ABSOLUTE,
        _cbr_relative("ref", "coverage, SE ratio and absolute standardized bias", "m = 2"),
        _CBR_IDENTITY,
        _CBR_TRIGGER,
    ),
    ("c1_is", "old"): (
        "control: the SE ratio falls below 0.955",
        _CBR_IDENTITY,
        _CBR_TRIGGER,
    ),
    ("c1_is", "ref"): (
        f"control: {_CBR_ABSOLUTE}",
        "the comparator of the subject's paired lines",
        _CBR_TRIGGER,
    ),
    ("c2_is", "auto"): (
        _CBR_ABSOLUTE,
        _cbr_relative("ref", "the absolute standardized bias", "m = 2"),
        _CBR_TRIGGER,
    ),
    ("c2_is", "ref"): ("the comparator of the subject's paired bias line", _CBR_TRIGGER),
    ("c4_is", "auto"): (
        _cbr_relative(
            "old", "coverage, SE ratio and absolute standardized bias", "m = 3 (coverage) or 2"
        ),
        _CBR_IDENTITY,
        _CBR_TRIGGER,
    ),
    ("c4_is", "old"): (
        "the comparator of the subject's paired lines",
        _CBR_IDENTITY,
        _CBR_TRIGGER,
    ),
    ("c4_is", "ref"): (_CBR_TRIGGER,),
    ("c6_is", "auto"): (_CBR_FLOOR, _CBR_IDENTITY, _CBR_TRIGGER),
    ("c6_is", "old"): (_CBR_IDENTITY, _CBR_TRIGGER),
    ("c6_is", "ref"): (_CBR_TRIGGER,),
    ("c7_is", "auto"): (_CBR_FLOOR, _CBR_IDENTITY, _CBR_TRIGGER),
    ("c7_is", "old"): (_CBR_IDENTITY, _CBR_TRIGGER),
    ("c7_is", "ref"): (_CBR_TRIGGER,),
    **{
        (f"{cell}_cf", arm): (_CBR_IDENTITY,)
        for cell in ("c1", "c4", "c6", "c7")
        for arm in ("auto", "old")
    },
}
STUDY_CELLS.update(
    {
        (_CBR_SLUG, "cumulative_bound_rate", f"{cell}_{folds}__{estimator}__{tag}__{arm}"): (
            f"{estimator_words} {folds_words}, {cell_words}, {tag_words}: {_CBR_ARMS[arm]}",
            "; ".join(_CBR_REQUIRED[f"{cell}_{folds}", arm])
            if (f"{cell}_{folds}", arm) in _CBR_REQUIRED
            else _DIAGNOSTIC_REQUIRED,
        )
        for cell, cell_words in _CBR_CELLS.items()
        for folds, folds_words in _CBR_FOLDS.items()
        for estimator, estimator_words in _CBR_ESTIMATORS.items()
        for tag, tag_words in _CBR_TAGS.items()
        for arm in _CBR_CELL_ARMS[cell]
    }
)


#: ``snmm-near-floor`` (X231): the intervals of ``StructuralNestedMean`` where a coefficient rests on
#: a few rows. The laws, cells and gates are those of ``tests/studies/snmm_near_floor.py``, restated
#: here; ``tests/unit/test_method_evidence.py`` checks that every published cell has a description.
_SNF_SLUG = "snmm-near-floor"
PROPERTIES["near_floor_calibration"] = (
    "the intervals of the structural nested mean model stay calibrated where a coefficient rests on "
    "a few rows: narrow coverage and SE-ratio bands, the same fits without the leverage correction as "
    "the control, and a dense law on which the correction changes nothing that matters"
)
IMPLEMENTATIONS["cleverly-snmm-near-floor"] = (
    "`cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split"
)
_SNF_LAWS = {
    "rare0": "two binary nodes, A2 = 0 rare where A1 = 1, drawn given six or more such rows, n = 2,000",
    "rare1": "two binary nodes, A2 = 1 rare where A1 = 1, drawn given six or more such rows, n = 2,000",
    "r04b": "normal W and logistic treatments, A2 = 0 rare where A1 = 1, drawn given six or more such "
    "rows, n = 2,000",
    "dense": "the law of `rare0` with A2 balanced everywhere, n = 2,000",
}
STUDY_SCENARIOS.update({(_SNF_SLUG, law): words for law, words in _SNF_LAWS.items()})
_SNF_CELLS = {
    **_SNF_LAWS,
    "weighted": "`rare0` with lognormal weights, n = 2,000",
    "clustered_equal": "`rare0` in 200 clusters of 10 with a shared outcome intercept, n = 2,000",
    "clustered_unequal": "`rare0` in 40 clusters of 30 and 160 of 5 with a shared outcome intercept, "
    "n = 2,000",
}
_SNF_BANDS = {
    "r04": "A2 = 1 rare where A1 = 1",
    "complement": "A2 = 0 rare where A1 = 0",
    "three_level": "a three-level A2 with a rare reference level",
    "product": "A2 = 1 rare where A1 V = 1",
    "additive": "additive blip features, A2 = 1 rare where V = 1",
    "balanced": "a small cell A1 V = 1 with both levels of A2 thin",
}
_SNF_ESTIMATES = {
    "first": "the blip of A1",
    "second": "the intercept of the blip of A2",
    "modifier": "the coefficient of A1 in the blip of A2",
    "contrast": "the always against never contrast",
    "level_n": "the mean under never treat",
    "level_a": "the mean under always treat",
}
_SNF_READINGS = {
    "corrected": "the reported interval",
    "uncorrected": "the same fits on the first-order curve, without the leverage correction",
}
_SNF_GATED = {
    "rare0": ("first", "modifier"),
    "rare1": ("modifier", "contrast"),
    "r04b": ("first", "modifier"),
    "dense": ("first", "second", "modifier", "contrast"),
}
_SNF_MUTATED = {
    **_SNF_GATED,
    "weighted": ("first", "modifier"),
    "clustered_equal": ("first", "modifier"),
    "clustered_unequal": ("first", "modifier"),
}
_SNF_RATIO = "the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07"
_SNF_REFUSED = "at most 1% of the attempts refused for a reason the study does not name"
_SNF_RARE = f"coverage inside 0.94 to 0.97; {_SNF_RATIO}; {_SNF_REFUSED}"
_SNF_DENSE = (
    f"coverage inside 0.935 to 0.965; {_SNF_RATIO}; {_SNF_REFUSED}; the interval on average less than "
    "0.5% wider than without the correction; no fit warns of a thin cell"
)
_SNF_BAND = f"coverage inside 0.92 to 0.98; {_SNF_RATIO}; {_SNF_REFUSED}"
_SNF_CONTROL = (
    "control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value "
    "below that of the reported interval"
)


def _snf_required(cell: str, estimate: str, reading: str) -> str:
    if estimate not in _SNF_GATED.get(cell, ()):
        return _DIAGNOSTIC_REQUIRED
    if reading == "corrected":
        return _SNF_DENSE if cell == "dense" else _SNF_RARE
    return _DIAGNOSTIC_REQUIRED if cell == "dense" else _SNF_CONTROL


STUDY_CELLS.update(
    {
        (_SNF_SLUG, "near_floor_calibration", f"{cell}__{estimate}__{reading}"): (
            f"{words}; {_SNF_ESTIMATES[estimate]}: {_SNF_READINGS[reading]}",
            _snf_required(cell, estimate, reading),
        )
        for cell, words in _SNF_CELLS.items()
        for reading in _SNF_READINGS
        for estimate in (_SNF_ESTIMATES if reading == "corrected" else _SNF_MUTATED[cell])
    }
)
STUDY_CELLS.update(
    {
        (_SNF_SLUG, "near_floor_calibration", f"band_{law}_n{n}_{learner}__target__{reading}"): (
            f"{words}, 5 to 10 rows' worth of information, n = {n:,}, {learner_words} learners; the "
            f"coefficient that rests on the cell: {_SNF_READINGS[reading]}",
            _SNF_BAND if (learner, reading) == ("glm", "corrected") else _DIAGNOSTIC_REQUIRED,
        )
        for law, words in _SNF_BANDS.items()
        for n in (500, 2_000)
        for learner, learner_words in (("glm", "`GLM`"), ("spline", "additive spline"))
        for reading in _SNF_READINGS
    }
)
STUDY_ESTIMANDS[_SNF_SLUG, "ate_regimen[a vs n]"] = (
    "difference in counterfactual means, treat at both nodes against treat at neither"
)


#: ``composite-tmle-targets`` (X239): every arm functional of the composite TMLE, and the pair
#: ``low`` and ``mid`` of the guarded DR-TMLE.  The cells are those of
#: ``tests/studies/composite_tmle_targets_properties.py``.
_CTT_SLUG = "composite-tmle-targets"
_CTT_LAWS = {"binary": "the two-arm law", "three_arm": "the three-arm law"}
_CTT_FITS = {
    "tables": "TMLE with the law's own nuisance tables",
    "drift": "TMLE with the outcome regression fixed at 0.5 and the true mechanisms",
    "saturated": "TMLE with saturated logistic regressions fitted on the sample",
    "guarded": "DR-TMLE guarded for both nuisances, with the law's own nuisance tables",
}
_CTT_SUFFIXES = {"drift": "outcome_drift"}
_CTT_STATISTICS = {
    "ate": "the difference",
    "rr": "the log risk ratio",
    "or": "the log odds ratio",
}
_CTT_TARGETS = {
    "binary": {
        "ey0": "the mean of arm 0",
        "ey1": "the mean of arm 1",
        **{stem: f"{words} of arms 1 and 0" for stem, words in _CTT_STATISTICS.items()},
    },
    "three_arm": {
        **{f"ey_{arm}": f"the mean of arm {arm}" for arm in ("high", "low", "mid")},
        **{
            f"{stem}_{first}_vs_{second}": f"{words} of arms {first} and {second}"
            for stem, words in _CTT_STATISTICS.items()
            for first, second in (("low", "high"), ("mid", "high"), ("low", "mid"))
        },
    },
}
_CTT_GUARDED = {
    f"{stem}_low_vs_mid": f"{words} of arms low and mid" for stem, words in _CTT_STATISTICS.items()
}
_CTT_WRONG = {
    "outcome_drift": ("the outcome regression is wrong", True),
    "mechanism_drift": (
        "the treatment and observation mechanisms are wrong, and most fits have an arm below the "
        "sparse-arm floor",
        True,
    ),
    "both_wrong": ("the outcome regression and the mechanisms are wrong", False),
}
STUDY_ESTIMANDS.update(
    {
        (_CTT_SLUG, f"guarded_{name}"): f"{words}, from the guarded DR-TMLE"
        for name, words in _CTT_GUARDED.items()
    }
)
PROPERTIES["target_bias"] = (
    "the bias of each estimate stays inside the equivalence margin, on the draws of the "
    "calibration cells"
)
PROPERTIES["common_error"] = (
    "one standard deviation added to both arm means leaves their difference unchanged and makes "
    "the intervals of the means undercover"
)


def _ctt_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    """The property cells of ``composite-tmle-targets``: what each configures and requires."""
    cells: dict[tuple[str, str], tuple[str, str]] = {}
    for fit, fit_words in _CTT_FITS.items():
        suffix = _CTT_SUFFIXES.get(fit, "correctly_specified")
        for law, law_words in _CTT_LAWS.items():
            targets = _CTT_TARGETS[law]
            if fit == "guarded":
                targets = _CTT_GUARDED if law == "three_arm" else {}
            for target, words in targets.items():
                name = f"{fit}__{law}__{target}"
                tested = f"{law_words}, {words}: {fit_words}"
                cells["interval_calibration", f"{name}__{suffix}"] = (tested, _LH_CALIBRATION)
                cells["target_bias", f"{name}__{suffix}"] = (tested, _LH_BIAS_POSITIVE)
    for law, targets in _CTT_TARGETS.items():
        for target, words in targets.items():
            plug_in = f"{_CTT_LAWS[law]}, {words}: the plug-in of the same fit without targeting"
            cells["interval_calibration", f"tables__{law}__{target}__untargeted_control"] = (
                f"{plug_in}, read with the targeted standard error",
                "the SE-ratio interval must lie above the calibration band",
            )
            cells["target_bias", f"drift__{law}__{target}__untargeted_control"] = (
                f"{plug_in}, read against the spread of the targeted estimate",
                _LH_BIAS_CONTROL,
            )
    for law, target in (
        ("binary", "ey1"),
        ("binary", "rr"),
        ("three_arm", "ey_mid"),
        ("three_arm", "or_low_vs_mid"),
    ):
        name = f"tables__{law}__{target}"
        fit_words = f"{_CTT_LAWS[law]}, {_CTT_TARGETS[law][target]}: {_CTT_FITS['tables']}"
        for control, change in (
            ("shrunken_se_control", "every standard error is multiplied by 0.70"),
            ("noise_control", "noise with the spread of the estimate is added to it"),
        ):
            cells["interval_calibration", f"{name}__{control}"] = (
                f"{fit_words}; {change}",
                "the SE-ratio interval must fall below the calibration band",
            )
    for target, words in _CTT_GUARDED.items():
        for wrong, (change, positive) in _CTT_WRONG.items():
            cells["corrected_mar_inference", f"guarded__three_arm__{target}__{wrong}"] = (
                f"the three-arm law, {words}: DR-TMLE guarded for both nuisances; {change}",
                "bias interval inside the equivalence margin, coverage lower bound at least 0.90 "
                "and SE ratio between 0.80 and 1.20"
                if positive
                else _LH_BIAS_CONTROL,
            )
    for target in ("ey0", "ey1", "ate"):
        cells["common_error", f"tables__binary__{target}__one_sd_shift"] = (
            f"the two-arm law, {_CTT_TARGETS['binary'][target]}: one standard deviation of the "
            "arm-1 mean is added to both means",
            _DIAGNOSTIC_REQUIRED,
        )
    return {(_CTT_SLUG, family, key): words for (family, key), words in cells.items()}


STUDY_CELLS.update(_ctt_cells())


#: ``dose-response-near-floor`` (X290): the shipped interval of a dose-response pair just above the
#: support floor.  The arms, pairs and gates are those of
#: ``tests/studies/dose_response_near_floor.py``, restated here;
#: ``tests/unit/test_method_evidence.py`` checks that every published cell has a description.
_DNF_SLUG = "dose-response-near-floor"
IMPLEMENTATIONS["cleverly-dose-response-near-floor"] = (
    "`cleverly` DoseResponseTMLE, with the skew-widened t interval of each pair"
)
PROPERTIES["near_floor_binary"] = (
    "a pair's interval keeps its coverage just above the support floor on a binary outcome, where "
    "the normal Wald interval of the same fits does not"
)
PROPERTIES["near_floor_gaussian"] = (
    "a pair's interval keeps its coverage just above the support floor on a Gaussian outcome"
)
PROPERTIES["near_floor_reported"] = (
    "the interval's coverage with learned nuisances, in a stratum, and on a law with a heavy-tailed "
    "inverse density, reported without a verdict"
)
_DNF_PAIRS = ((1.0, 0.1), (1.0, 4.9), (0.5, 0.25), (0.5, 4.75))
_DNF_ARMS = {
    "binary": (_DNF_PAIRS, "binary outcome, true nuisances, n = 2,000"),
    "gaussian": (_DNF_PAIRS, "Gaussian outcome, true nuisances, n = 2,000"),
    "sieve": (_DNF_PAIRS, "binary outcome, learned nuisances, n = 2,000"),
    "strata": (((1.0, 0.25),), "binary outcome, stratum V = 1, learned nuisances, n = 8,000"),
    "heavy": (
        ((0.8, 3.8), (1.2, 3.8)),
        "a law with a heavy-tailed inverse dose density, true nuisances, n = 2,000",
    ),
}
STUDY_SCENARIOS[_DNF_SLUG, "binary"] = (
    f"{_DOSE_LAW}, binary outcome, four (bandwidth, dose) pairs whose expected Kish size is 73 to 74 "
    "against the floor of 60, true nuisances, n = 2,000"
)
STUDY_ESTIMANDS.update(
    {
        (_DNF_SLUG, f"dose_response[h={h:.10g},a={a0:.10g}]"): _dose_words(h, a0)
        for h, a0 in _DNF_PAIRS
    }
)


def _dnf_cells() -> dict[tuple[str, str, str], tuple[str, str]]:
    out = {}
    for arm, (pairs, words) in _DNF_ARMS.items():
        gated = arm in ("binary", "gaussian")
        family = f"near_floor_{arm}" if gated else "near_floor_reported"
        for h, a0 in pairs:
            cell = f"{arm}__h{h:g}_a{a0:g}".replace(".", "_")
            where = f"bandwidth {h:g}, dose {a0:g}; {words}"
            out[_DNF_SLUG, family, cell] = (
                f"{where}: the shipped interval",
                "coverage interval's lower limit at least 0.940" if gated else _DIAGNOSTIC_REQUIRED,
            )
            if gated:
                out[_DNF_SLUG, family, f"{cell}__quarter_width_control"] = (
                    f"{where}: the shipped interval at a quarter of its width",
                    "control: coverage interval's upper limit below 0.945",
                )
            if arm == "binary" and h == 1.0:
                out[_DNF_SLUG, family, f"{cell}__wald_control"] = (
                    f"{where}: the normal Wald interval of the same fits",
                    "control: coverage interval's upper limit below 0.945",
                )
    return out


STUDY_CELLS.update(_dnf_cells())


#: ``snmm-clustered-thin`` (X318): the clustered intervals of ``StructuralNestedMean`` where a few
#: clusters decide an estimate. The laws, cells and gates are those of
#: ``tests/studies/snmm_clustered_thin.py``, restated here; ``tests/unit/test_method_evidence.py``
#: checks that every published cell has a description.
_SCT_SLUG = "snmm-clustered-thin"
PROPERTIES["clustered_thin_calibration"] = (
    "the clustered intervals of the structural nested mean model stay calibrated where a few clusters "
    "decide an estimate: narrow coverage and SE-ratio bands, the same fits at the reference of all the "
    "clusters as the control, and dense estimates that the rule leaves as wide as before"
)
IMPLEMENTATIONS["cleverly-snmm-clustered-thin"] = (
    "`cleverly` `StructuralNestedMean` with `id=`, `GLM` learners and one five-fold split"
)
_SCT_LAWS = {
    "spread0": "250 clusters of 8, A2 = 0 on six or more scattered rows where A1 = 1, n = 2,000",
    "spread1": "250 clusters of 8, A2 = 1 on six or more scattered rows where A1 = 1, n = 2,000",
    "sizes": "50 clusters of 24 and 100 of 8, A2 = 0 on six or more scattered rows where A1 = 1, "
    "n = 2,000",
    "packed": "200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on ten rows "
    "in four clusters, n = 2,000",
    "dense": "50 clusters of 24 and 100 of 8, A2 balanced everywhere, n = 2,000",
    "dense40": "40 clusters of 50, A2 balanced everywhere, n = 2,000",
}
STUDY_SCENARIOS.update({(_SCT_SLUG, law): words for law, words in _SCT_LAWS.items()})
_SCT_CELLS = {
    **_SCT_LAWS,
    "uneven": "200 clusters of 10 with a strong shared outcome term, A2 = 0 where A1 = 1 on 13 rows in "
    "five clusters, six of them in one, n = 2,000",
    "mid": "250 clusters of 8, A2 = 0 on 20 scattered rows where A1 = 1, n = 2,000",
    "few": "30 clusters of 40, A2 = 0 on ten scattered rows where A1 = 1, n = 1,200",
    "weighted": "`spread0` with lognormal weights",
    "skewed": "`spread0` with centred exponential noise",
}
_SCT_ESTIMATES = {
    "first": "the blip of A1",
    "second": "the intercept of the blip of A2",
    "modifier": "the coefficient of A1 in the blip of A2",
    "contrast": "the always against never contrast",
    "level_n": "the mean under never treat",
    "level_a": "the mean under always treat",
}
_SCT_READINGS = {
    "deciding": "the reported interval",
    "fit_wide": "the same fits at the reference of all the fit's clusters",
    "moment": "the same fits at a t with the moment-matched degrees of freedom of the cluster totals",
}
_SCT_TARGETS = ("first", "second", "modifier", "contrast")
#: The gated estimates of each cell, and those whose width is gated.
_SCT_GATED = {
    "spread0": ("first", "modifier"),
    "spread1": ("modifier", "contrast", "level_a"),
    "sizes": ("first", "modifier"),
    "packed": ("first", "modifier"),
    "dense": _SCT_TARGETS,
    "dense40": _SCT_TARGETS,
}
_SCT_WIDTHS = {
    "spread0": ("second", "contrast"),
    "spread1": ("first", "second"),
    "sizes": ("second", "contrast"),
    "packed": ("second", "contrast"),
    "dense": _SCT_TARGETS,
}
_SCT_WIDTH = (
    "the interval on average less than 0.5% wider than at the reference of all the clusters"
)
_SCT_CONTROL = (
    "control: coverage fails the band 0.94 to 0.97 from below, its upper limit below 0.95 and its value "
    "below that of the reported interval"
)


def _sct_required(cell: str, estimate: str, reading: str) -> str:
    dense = cell.startswith("dense")
    gated = estimate in _SCT_GATED.get(cell, ())
    if reading != "deciding":
        return _SCT_CONTROL if gated and not dense else _DIAGNOSTIC_REQUIRED
    rules = []
    if gated:
        band = "0.935 to 0.965" if dense else "0.94 to 0.97"
        rules += [
            f"coverage inside {band}",
            "the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07",
            "at most 1% of the attempts withheld or refused for a reason the study does not name",
        ]
    if estimate in _SCT_WIDTHS.get(cell, ()):
        rules.append(_SCT_WIDTH)
    return "; ".join(rules) or _DIAGNOSTIC_REQUIRED


def _sct_estimates(cell: str, reading: str) -> tuple[str, ...]:
    if reading == "deciding":
        return tuple(_SCT_ESTIMATES)
    gated = _SCT_GATED.get(cell, ())
    if reading == "fit_wide":
        return tuple(name for name in _SCT_ESTIMATES if name in {*_SCT_TARGETS, *gated})
    return gated if cell == "packed" else ()


STUDY_CELLS.update(
    {
        (_SCT_SLUG, "clustered_thin_calibration", f"{cell}__{estimate}__{reading}"): (
            f"{words}; {_SCT_ESTIMATES[estimate]}: {_SCT_READINGS[reading]}",
            _sct_required(cell, estimate, reading),
        )
        for cell, words in _SCT_CELLS.items()
        for reading in _SCT_READINGS
        for estimate in _sct_estimates(cell, reading)
    }
)
STUDY_ESTIMANDS[_SCT_SLUG, "ate_regimen[a vs n]"] = (
    "difference in counterfactual means, treat at both nodes against treat at neither"
)


#: ``snmm-few-rows`` (X327): the intervals of ``StructuralNestedMean`` that few rows, or rare events,
#: decide. The laws, cells and gates are those of ``tests/studies/snmm_few_rows.py``, restated here;
#: ``tests/unit/test_method_evidence.py`` checks that every published cell has a description.
_SFR_SLUG = "snmm-few-rows"
PROPERTIES["few_rows_calibration"] = (
    "the interval of a structural nested mean model stays calibrated where few rows decide an "
    "estimate, and the estimate is withheld where those rows hold one outcome value: coverage and "
    "SE-ratio bands, a count of the wrong decisions, and an earlier or uncorrected interval as the "
    "control on the same samples"
)
IMPLEMENTATIONS["cleverly-snmm-few-rows"] = (
    "`cleverly` `StructuralNestedMean` with `GLM` learners and one five-fold split"
)
_SFR_CELLS = {
    "rare0": "continuous outcome, A2 = 0 on six or more rows where A1 = 1",
    "rare1": "continuous outcome, A2 = 1 on six or more rows where A1 = 1",
    "r04b": "continuous outcome and a normal covariate, A2 = 0 on six or more rows where A1 = 1",
    "binary0": "binary outcome with risk 0.3 to 0.75, A2 = 0 on 22 rows where A1 = 1",
    "binary1": "binary outcome with risk 0.3 to 0.75, A2 = 1 on 22 rows where A1 = 1",
    "weighted34": "continuous outcome, lognormal weights with log SD 0.5, A2 = 0 on 34 rows where "
    "A1 = 1",
    "weighted12": "continuous outcome, lognormal weights with log SD 1, A2 = 0 on 12 rows where A1 = 1",
    "silent0": "binary outcome with risk 0.05 to 0.14, A2 = 0 on 12 rows where A1 = 1",
    "silent1": "binary outcome with risk 0.05 to 0.14, A2 = 1 on 12 rows where A1 = 1",
    "silent40": "binary outcome with risk 0.02 to 0.065, A2 = 1 on 40 rows where A1 = 1",
    "silent_continuous": "a cost that is positive with chance 0.1, A2 = 1 on 12 rows where A1 = 1",
    "silent_dose": "binary outcome with risk 0.05 + 0.05 dose, a dose of 0.9 to 1.1 on 12 rows and at "
    "most 0.02 on the others",
    "saturated": "binary outcome with risk 0.02 to 0.03, eight coefficients of three binary modifiers "
    "in the blip of A2",
    "weighted_binary": "`binary0` with 30 rows at A2 = 0 and lognormal weights with log SD 1",
    "weighted_events": "binary outcome with risk 0.1 to 0.235, lognormal weights with log SD 1, A2 = 1 "
    "on 20 rows where A1 = 1",
    "skewed": "centred exponential noise, A2 = 0 on 12 rows where A1 = 1",
}
STUDY_SCENARIOS.update(
    {
        (_SFR_SLUG, law): f"{_SFR_CELLS[law]}, n = 2,000"
        for law in ("rare0", "rare1", "r04b", "binary0", "binary1", "weighted34")
    }
)
_SFR_ESTIMATES = {
    "first": "the blip of A1",
    "modifier": "the coefficient of A1 in the blip of A2",
    "contrast": "the always against never contrast",
    "feature": "the coefficient of L2 in the blip of A2",
    "dose": "the blip of a dose of A2",
}
_SFR_READINGS = {
    "shipped": "the reported interval",
    "uncorrected": "the same fits without the leverage correction",
    "former": "the interval before the rule, on the first sample that a fit returned",
}
_SFR_EARLY, _SFR_LATE = ("first", "modifier"), ("modifier", "contrast")
#: The estimates each cell reads.
_SFR_READ = {
    **dict.fromkeys(("rare0", "r04b", "binary0", "weighted34", "weighted12"), _SFR_EARLY),
    **dict.fromkeys(("silent0", "weighted_binary", "skewed"), _SFR_EARLY),
    **dict.fromkeys(("rare1", "binary1", "silent1", "silent40", "weighted_events"), _SFR_LATE),
    "silent_continuous": ("modifier", "feature"),
    "silent_dose": ("dose",),
    "saturated": ("contrast",),
}
_SFR_NEAR = ("rare0", "rare1", "r04b")
_SFR_TWO_SIDED = (*_SFR_NEAR, "binary0", "binary1", "weighted34")
_SFR_SILENT = ("silent0", "silent1", "silent40", "silent_dose")
_SFR_CONTROL = (
    "control: the 99% upper limit of coverage below 0.95, and its value below that of the reported "
    "interval"
)


def _sfr_required(cell: str, estimate: str, reading: str) -> str:
    if reading != "shipped":
        controlled = (
            cell in (*_SFR_NEAR, *_SFR_SILENT) or (cell, estimate) == ("weighted12", "first")
        )  # fmt: skip
        return _SFR_CONTROL if controlled else _DIAGNOSTIC_REQUIRED
    rules = []
    if cell in _SFR_TWO_SIDED:
        rules.append("coverage inside 0.94 to 0.97")
    if cell in ("weighted12", *_SFR_SILENT):
        rules.append("the 99% lower limit of coverage at 0.94 or more")
    if cell in ("weighted12", *_SFR_TWO_SIDED):
        rules.append("the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07")
    if cell in _SFR_SILENT or (cell, estimate) == ("silent_continuous", "modifier"):
        rules.append(
            "over every returned sample, withheld exactly where the deciding rows hold one outcome "
            "value, with at least 5% of the samples of each kind"
        )
    if not rules:
        return _DIAGNOSTIC_REQUIRED
    rules.append("at most 1% of the attempts refused for a reason the study does not name")
    return "; ".join(rules)


STUDY_CELLS.update(
    {
        (_SFR_SLUG, "few_rows_calibration", f"{cell}__{estimate}__{reading}"): (
            f"{words}, n = 2,000; {_SFR_ESTIMATES[estimate]}: {_SFR_READINGS[reading]}",
            _sfr_required(cell, estimate, reading),
        )
        for cell, words in _SFR_CELLS.items()
        for reading in ("shipped", "uncorrected" if cell in _SFR_NEAR else "former")
        for estimate in _SFR_READ[cell]
    }
)
STUDY_ESTIMANDS[_SFR_SLUG, "ate_regimen[a vs n]"] = (
    "difference in counterfactual means, treat at both nodes against treat at neither"
)


#: ``clustered-arm-reference`` (X313): the clustered intervals of the inverse-propensity arms of a
#: ``TMLE``. The laws, cells and gates are those of ``tests/studies/clustered_arm_reference.py``,
#: restated here; ``tests/unit/test_method_evidence.py`` checks that every published cell has a
#: description.
_CAR_SLUG = "clustered-arm-reference"
PROPERTIES["clustered_arm_calibration"] = (
    "the clustered interval of a `TMLE` arm mean, difference or ATT stays calibrated where few clusters "
    "hold the weight of an arm: coverage and SE-ratio bands, coverage on both sides of the count floor, "
    "and the rules it replaced or could have been as controls on the same fits"
)
IMPLEMENTATIONS["cleverly-clustered-arm-reference"] = (
    "`cleverly` `TMLE` with `id=`, `GLM` learners and one five-fold split, unless the law says otherwise"
)
_CAR_LAWS = {
    "site": "80 clusters of 25 treated by cluster, steep propensity, n = 2,000",
    "siteu": "80 clusters of unequal size treated by cluster, steep propensity, a strong shared "
    "outcome term, mean n = 2,000",
    "site24": "24 clusters of 30 treated by cluster, n = 720",
    "within14": "14 clusters of 10 to 50 treated by row",
    "insample14": "14 clusters of 10 to 50 treated by row, fitted in sample",
    "fold15": "15 clusters of 30 treated by row, fold-evaluated, n = 450",
    "thin": "150 clusters of 12 treated by row, treatment probability 0.7 in 40 clusters and 0.03 in "
    "the others, n = 1,800",
    "weights": "60 clusters of 20 treated by row, one lognormal weight a cluster, n = 1,200",
    "drtmle14": "14 clusters of 10 to 50 treated by row, `DRTMLE` with declared treatment "
    "probabilities",
}
STUDY_SCENARIOS.update(
    {(_CAR_SLUG, law): words for law, words in _CAR_LAWS.items() if law != "drtmle14"}
)
_CAR_ESTIMATES = {
    "ate": "the ATE",
    "att": "the ATT",
    "ey1": "the treated mean",
    "ey0": "the control mean",
}
_CAR_SITES = ("site", "siteu", "site24")
#: What each reading is, and the gate a control must fail.
_CAR_READINGS = {
    "shipped": ("the reported interval", ""),
    "former": (
        "the rule the reported one replaced",
        "the SE ratio is too high, and the width jumps at the count floor",
    ),
    "plain": (
        "no factor, at the cluster reference and the row count",
        "the SE ratio and the coverage are too low",
    ),
    "reference": ("the factor, at the cluster reference and the row count", "coverage is too low"),
    "matched": (
        "the factor, without the degrees of freedom of the deciding clusters",
        "coverage is too low",
    ),
    "arms": ("the smallest degrees of freedom over the arms", "coverage is too high"),
    "half": ("half the reported degrees of freedom", "coverage is too high"),
    "whole": ("the factor on the whole variance", ""),
}
#: The readings beside the reported one, by law and estimate: ``True`` for a control.
_CAR_BESIDE: dict[tuple[str, str], dict[str, bool]] = {
    **{
        (law, name): {"former": True, "plain": law != "site24"}
        for law in _CAR_SITES
        for name in _CAR_ESTIMATES
    },
}
_CAR_BESIDE["site", "ate"] |= {"arms": True}
_CAR_BESIDE["site", "att"] |= {"reference": True, "arms": False}
_CAR_BESIDE["siteu", "ate"] |= {"arms": True, "half": True}
_CAR_BESIDE["siteu", "att"] |= {"reference": True, "matched": True, "arms": True}
_CAR_BESIDE["siteu", "ey1"] |= {"reference": True}
_CAR_BESIDE["site24", "ate"] |= {"arms": True, "half": True}
_CAR_BESIDE["site24", "att"] |= {"arms": True}
_CAR_BESIDE["site24", "ey1"] |= {"whole": False}
_CAR_BESIDE["site24", "ey0"] |= {"whole": False}
_CAR_GATED = (
    "coverage at least 0.935 over the attempts and at most 0.98 over the kept fits; the 99% interval of "
    "the root-mean-square SE ratio inside 0.93 to 1.07; the label exact in every fit; at most 1.5% of "
    "the attempts lost"
)
_CAR_FLOOR = "coverage at least 0.935 at cluster counts under 2 and in 2 to 3, and a width that does not jump at 2"


def _car_required(law: str, reading: str, control: bool) -> str:
    if reading != "shipped":
        return f"control: {_CAR_READINGS[reading][1]}" if control else _DIAGNOSTIC_REQUIRED
    if law == "drtmle14":
        return _DIAGNOSTIC_REQUIRED
    return f"{_CAR_GATED}; {_CAR_FLOOR}" if law in _CAR_SITES else _CAR_GATED


#: ``projection-thin-cells`` (X319): projection intervals that a few rows or clusters decide. The laws,
#: cells and gates are those of ``tests/studies/projection_thin_cells.py``, restated here;
#: ``tests/unit/test_method_evidence.py`` checks that every published cell has a description.
_PTC_SLUG = "projection-thin-cells"
PROPERTIES["thin_projection_calibration"] = (
    "the intervals and joint tests of projection coefficients stay calibrated where a few rows or "
    "clusters decide them: narrow coverage, SE-ratio and rejection bands, the same fits without the "
    "leverage correction as the control, and dense estimates that stay as wide as before"
)
IMPLEMENTATIONS["cleverly-projection-thin-cells"] = (
    "`cleverly` projections of `TMLE`, `LTMLE` and `BlipProjection`, one five-fold split (the hazard "
    "models in sample)"
)
_PTC_FAMILIES = {
    "difference": "difference projection",
    "msm": "working model of the arm means on A, V and A V",
    "ltmle": "`LTMLE(msm=)` on duration and V",
    "blip": "`BlipProjection`",
}
_PTC_FIVE = "200 clusters of 10, 44 thin rows in five clusters"
_PTC_EIGHT = "200 clusters of 10, eight thin clusters"
_PTC_LAWS = {
    "rows_binary": "difference projection of a binary outcome, 30 thin rows",
    "rows_difference": "difference projection, 30 thin rows",
    "rows_msm": f"{_PTC_FAMILIES['msm']}, 40 thin rows",
    "rows_ltmle": f"{_PTC_FAMILIES['ltmle']}, 60 thin rows",
    "rows_hazard": "hazard `LTMLE(msm=)`, 60 thin rows",
    "rows_competing": "hazard `LTMLE(msm=)` with two causes, 60 thin rows",
    "rows_blip": "`BlipProjection`, 40 thin rows for each feature",
    "blip_censored": "`BlipProjection` with 15% censored, 48 thin rows for each feature",
    "packed": f"difference projection, {_PTC_FIVE}",
    "packed_weighted": f"difference projection with lognormal weights, {_PTC_EIGHT}",
    "packed_ratio": "log-ratio projection of a binary outcome, 200 clusters of 10, six thin clusters",
    "packed_msm": f"{_PTC_FAMILIES['msm']}, {_PTC_FIVE}",
    "packed_ltmle": f"{_PTC_FAMILIES['ltmle']}, {_PTC_EIGHT}",
    "packed_blip": f"`BlipProjection`, {_PTC_FIVE} for each feature",
}
_PTC_LAWS = {name: f"{words}, n = 2,000" for name, words in _PTC_LAWS.items()}
STUDY_SCENARIOS.update({(_PTC_SLUG, law): words for law, words in _PTC_LAWS.items()})
_PTC_CELLS = {
    **_PTC_LAWS,
    "packed_joint": "difference projection on six features, 200 clusters of 10, 44 thin rows in five "
    "clusters for each of two features, n = 2,000",
    "dense_joint": "difference projection on six features, 60 clusters of 20, no thin feature, n = 1,200",
    **{
        f"{size}_{family}": f"{words}, {clusters}"
        for size, clusters in {
            "dense50": "50 clusters of 24, no thin feature, n = 1,200",
            "dense100": "100 clusters of 8, no thin feature, n = 800",
        }.items()
        for family, words in _PTC_FAMILIES.items()
    },
    "dense_hazard": "hazard `LTMLE(msm=)`, no thin feature, n = 2,000",
    "labelled_rows": "difference projection, 12 thin rows, n = 2,000",
    "labelled_clusters": "difference projection, 200 clusters of 10, 12 scattered thin rows, n = 2,000",
    **{
        f"in_sample_{family}_{count}": f"{_PTC_FAMILIES[family]}, nuisances fitted in sample, 200 "
        f"clusters of 10, {count} scattered thin rows, n = 2,000"
        for family in ("difference", "msm")
        for count in (24, 40, 80, 200)
    },
    **{
        f"estimated_g_{count}": f"difference projection with a `GLM` propensity, {count} thin rows, "
        "n = 2,000"
        for count in (24, 48)
    },
    **{
        f"rows_ratio_{count}": f"log-ratio projection of a binary outcome, {count} thin rows, n = 2,000"
        for count in (32, 60)
    },
    "rows_sdr": "`SDR(msm=)` on duration and V, 40 thin rows, n = 2,000",
    "rows_logit": "logit working model of a binary outcome on A, V and A V, 40 thin rows, n = 2,000",
    "regimen_gap": f"{_PTC_FAMILIES['ltmle']}, 12 thin rows, so a regimen can have no thin follower, "
    "n = 2,000",
}
_PTC_TERMS = {
    "one": "the intercept",
    "a": "the coefficient of A",
    "d": "the coefficient of duration",
    "t": "the coefficient of the visit",
    "X": "the coefficient of X",
    "V": "the coefficient of V",
    "a_V": "the coefficient of A V",
    "d_V": "the coefficient of duration times V",
    "curve": "the curve at V = 1 and X = 0.3",
    "joint": "the joint test of every coefficient but the intercept",
}
_PTC_CAUSES = {
    f"{term}_{cause}": f"{_PTC_TERMS[term]} for cause {cause}"
    for cause in (1, 2)
    for term in ("one", "V", "a_V")
}
_PTC_BLIPS = {
    "one_1": "the intercept of the first blip",
    "V_1": "the coefficient of V in the first blip",
    "one_2": "the intercept of the second blip",
    "R_2": "the coefficient of R in the second blip",
}
_PTC_READINGS = {
    "corrected": "the reported interval",
    "first_order": "the same fits without the leverage correction, at the reference of the whole fit",
}
_PTC_DENSE = {
    "difference": ("one", "V", "X"),
    "msm": ("one", "a", "V", "a_V"),
    "ltmle": ("one", "d", "V", "d_V"),
    "blip": ("one_1", "V_1", "one_2", "R_2"),
}
#: The gated estimates of each cell.
_PTC_GATED: dict[str, tuple[str, ...]] = {
    "rows_binary": ("V",),
    "rows_difference": ("V", "curve"),
    "rows_msm": ("V", "a_V"),
    "rows_ltmle": ("V", "d_V"),
    "rows_hazard": ("V", "a_V"),
    "rows_competing": ("V_1", "a_V_1", "V_2", "a_V_2"),
    "rows_blip": ("V_1", "R_2"),
    "blip_censored": ("V_1", "R_2"),
    "packed": ("V", "curve"),
    "packed_joint": (),
    "packed_weighted": ("V",),
    "packed_ratio": ("V",),
    "packed_msm": ("V", "a_V"),
    "packed_ltmle": ("V", "d_V"),
    "packed_blip": ("V_1", "R_2"),
    "dense_joint": (),
    **{
        f"{size}_{name}": own
        for size in ("dense50", "dense100")
        for name, own in _PTC_DENSE.items()
    },
    "dense_hazard": ("one", "a", "t", "V", "a_V"),
}
_PTC_JOINT = ("rows_difference", "packed", "packed_joint", "dense_joint")
_PTC_TWO = ("rows_competing", "rows_blip", "blip_censored", "packed_blip")
_PTC_WIDTH = "the interval on average less than 0.5% wider than without the correction"
_PTC_WITHHELD = (
    "at most 1% of the attempts withheld or refused for a reason the study does not name"
)


def _ptc_widths(cell: str) -> tuple[str, ...]:
    if cell not in _PTC_GATED or cell == "dense_joint":
        return ()
    if cell.startswith("dense"):
        return _PTC_GATED[cell]
    return ("one_1", "one_2") if cell in _PTC_TWO else ("one",)


def _ptc_estimates(cell: str) -> tuple[str, ...]:
    if cell in _PTC_GATED:
        joint = ("joint",) if cell in _PTC_JOINT else ()
        return tuple(dict.fromkeys((*_PTC_GATED[cell], *_ptc_widths(cell), *joint)))
    if "msm" in cell or cell == "rows_logit":
        return ("V", "a_V")
    return ("V", "d_V") if cell in ("rows_sdr", "regimen_gap") else ("V",)


def _ptc_words(cell: str, estimate: str) -> str:
    if cell == "rows_competing":
        return _PTC_CAUSES[estimate]
    return _PTC_BLIPS[estimate] if "blip" in cell else _PTC_TERMS[estimate]


def _ptc_band(cell: str) -> str:
    if cell == "packed_ratio":
        return "at least 0.94"
    return "inside 0.935 to 0.965" if cell.startswith("dense") else "inside 0.94 to 0.97"


def _ptc_required(cell: str, estimate: str, reading: str) -> str:
    gated, packed = estimate in _PTC_GATED.get(cell, ()), cell.startswith("packed")
    if reading == "first_order":
        if estimate == "joint" and cell != "rows_difference":
            return "control: the rejection rate fails the band 0.03 to 0.06, its lower limit above 0.05"
        if gated and packed:
            return f"control: coverage not {_ptc_band(cell)}, its upper limit below 0.95"
        return _DIAGNOSTIC_REQUIRED
    rules = []
    if estimate == "joint":
        rules = ["the rejection rate of the true coefficients inside 0.03 to 0.06", _PTC_WITHHELD]
    elif gated:
        rules = [
            f"coverage {_ptc_band(cell)}",
            "the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07",
            _PTC_WITHHELD,
        ]
    if estimate in _ptc_widths(cell):
        rules.append(_PTC_WIDTH)
    return "; ".join(rules) or _DIAGNOSTIC_REQUIRED


#: ``replicate-thin-projections`` (X336): the same estimates under replicate weights. The laws, cells and
#: gates are those of ``tests/studies/replicate_thin_projections.py``, restated here.
_RTP_SLUG = "replicate-thin-projections"
PROPERTIES["replicate_projection_calibration"] = (
    "the intervals and joint test of projection coefficients under replicate weights stay calibrated where "
    "a few sampling units decide them: narrow coverage, SE-ratio and rejection bands, the same fits "
    "without the leverage correction and with one that ignores the strata as controls, and dense "
    "estimates that stay as wide as before"
)
IMPLEMENTATIONS["cleverly-replicate-thin-projections"] = (
    "`cleverly` projections of `TMLE` and `LTMLE` and a score assessment, on replicate weights, one "
    "five-fold split"
)
_RTP_UNITS = "80 sampling units of 25 rows"
_RTP_LAWS = {
    "proj_jkn": "difference projection, JKn with 40 pairs and lognormal weights, 55 thin rows in seven "
    "units",
    "proj_fill": "difference projection on V and X, JKn with 40 pairs and lognormal weights, 54 thin "
    "rows in six units that fill three pairs",
    "proj_brr": "difference projection, balanced repeated replication, 55 thin rows in seven units",
    "msm_boot": f"{_PTC_FAMILIES['msm']}, bootstrap with 200 replicates, 55 thin rows in seven units",
    "ltmle_jkn": f"{_PTC_FAMILIES['ltmle']}, JKn with 40 pairs, 90 thin rows in nine units",
    "score_brr": "score assessment of V, balanced repeated replication, 55 thin rows in seven units",
}
_RTP_LAWS = {name: f"{words}, {_RTP_UNITS}" for name, words in _RTP_LAWS.items()}
STUDY_SCENARIOS.update({(_RTP_SLUG, law): words for law, words in _RTP_LAWS.items()})
_RTP_CELLS = {
    **_RTP_LAWS,
    "dense_jkn": "difference projection, JKn with 40 pairs and lognormal weights, V on 12 rows of every "
    f"unit, {_RTP_UNITS}",
    "jack_msm": f"{_PTC_FAMILIES['msm']}, cluster jackknife, 55 thin rows in seven clusters, "
    f"{_RTP_UNITS}",
    "refit_msm": f"{_PTC_FAMILIES['msm']}, JK1 replicates refitted in sample, 55 thin rows in seven "
    f"units, {_RTP_UNITS}",
}
_RTP_READINGS = {
    "corrected": "the reported interval",
    "first_order": "the same fits without the leverage correction, at the design's degrees of freedom",
    "unmatched": "the same fits with the correction of a clustered fit, which ignores the strata",
}
#: The gated estimates of each cell, and those whose width is gated.
_RTP_GATED: dict[str, tuple[str, ...]] = {
    "proj_jkn": ("V",),
    "proj_fill": ("V",),
    "proj_brr": ("V",),
    "msm_boot": ("V", "a_V"),
    "ltmle_jkn": ("V", "d_V"),
    "score_brr": ("V", "risk"),
    "dense_jkn": ("one", "V"),
}
_RTP_WIDTHS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(_RTP_LAWS, ("one",)),
    "score_brr": ("one", "risk"),
    "dense_jkn": ("one", "V"),
}


def _rtp_estimates(cell: str) -> tuple[str, ...]:
    if cell not in _RTP_GATED:
        return ("V", "a_V")
    joint = ("joint",) if cell == "proj_fill" else ()
    return tuple(dict.fromkeys((*_RTP_GATED[cell], *_RTP_WIDTHS[cell], *joint)))


def _rtp_words(cell: str, estimate: str) -> str:
    if estimate == "joint":
        return "the joint test of V and X"
    if estimate == "risk":
        return "the risk difference of the score against the best constant"
    words = _PTC_TERMS[estimate]
    return f"{words} in the calibration" if cell == "score_brr" else words


def _rtp_reading(cell: str, reading: str) -> str:
    if cell not in _RTP_GATED and reading == "first_order":
        return "the same interval at the reference of the whole fit"
    return _RTP_READINGS[reading]


def _rtp_band(cell: str, estimate: str) -> str:
    dense = cell == "dense_jkn" or estimate == "risk"
    return "inside 0.935 to 0.965" if dense else "inside 0.94 to 0.97"


def _rtp_required(cell: str, estimate: str, reading: str) -> str:
    gated = estimate in _RTP_GATED.get(cell, ())
    if reading == "unmatched":
        if gated:
            return "control: the 99% interval of the root-mean-square SE ratio not inside 0.93 to 1.07, its lower limit above 1"
        return _DIAGNOSTIC_REQUIRED
    if reading == "first_order":
        if estimate == "joint":
            return "control: the rejection rate fails the band 0.03 to 0.06, its lower limit above 0.05"
        if gated and cell != "dense_jkn" and estimate != "risk":
            return f"control: coverage not {_rtp_band(cell, estimate)}, its upper limit below 0.95"
        return _DIAGNOSTIC_REQUIRED
    rules = []
    if estimate == "joint":
        rules = ["the rejection rate of the true coefficients inside 0.03 to 0.06", _PTC_WITHHELD]
    elif gated:
        rules = [
            f"coverage {_rtp_band(cell, estimate)}",
            "the 99% interval of the root-mean-square SE ratio inside 0.93 to 1.07",
            _PTC_WITHHELD,
        ]
    if estimate in _RTP_WIDTHS.get(cell, ()):
        rules.append(_PTC_WIDTH)
    return "; ".join(rules) or _DIAGNOSTIC_REQUIRED


STUDY_CELLS.update(
    {
        (_RTP_SLUG, "replicate_projection_calibration", f"{cell}__{estimate}__{reading}"): (
            f"{words}; {_rtp_words(cell, estimate)}: {_rtp_reading(cell, reading)}",
            _rtp_required(cell, estimate, reading),
        )
        for cell, words in _RTP_CELLS.items()
        for reading in _RTP_READINGS
        if reading != "unmatched" or cell == "proj_fill"
        for estimate in _rtp_estimates(cell)
    }
)
STUDY_ESTIMANDS.update(
    {
        (_RTP_SLUG, name): words
        for name, words in {
            "V": _PTC_TERMS["V"],
            "a_V": _PTC_TERMS["a_V"],
            "d_V": _PTC_TERMS["d_V"],
            "risk": "the risk difference of the score against the best constant",
        }.items()
    }
)

STUDY_CELLS.update(
    {
        (_CAR_SLUG, "clustered_arm_calibration", f"{law}__{name}__{reading}"): (
            f"{words}; {_CAR_ESTIMATES[name]}: {_CAR_READINGS[reading][0]}",
            _car_required(law, reading, control),
        )
        for law, words in _CAR_LAWS.items()
        for name in _CAR_ESTIMATES
        if name != "att" or law not in ("fold15", "drtmle14")
        for reading, control in {"shipped": False, **_CAR_BESIDE.get((law, name), {})}.items()
    }
)

STUDY_CELLS.update(
    {
        (_PTC_SLUG, "thin_projection_calibration", f"{cell}__{estimate}__{reading}"): (
            f"{words}; {_ptc_words(cell, estimate)}: {_PTC_READINGS[reading]}",
            _ptc_required(cell, estimate, reading),
        )
        for cell, words in _PTC_CELLS.items()
        for reading in _PTC_READINGS
        for estimate in _ptc_estimates(cell)
    }
)
STUDY_ESTIMANDS.update(
    {
        (_PTC_SLUG, name): words
        for name, words in {
            "V": _PTC_TERMS["V"],
            "a_V": _PTC_TERMS["a_V"],
            "d_V": _PTC_TERMS["d_V"],
            "V_1": "the coefficient of V for the first cause or in the first blip",
            "a_V_1": _PTC_CAUSES["a_V_1"],
            "V_2": _PTC_CAUSES["V_2"],
            "a_V_2": _PTC_CAUSES["a_V_2"],
            "R_2": _PTC_BLIPS["R_2"],
        }.items()
    }
)

# --------------------------------------------- the targeting floor of the outcome scale
#: ``outcome-floor-targeting``: one sample of each law, fitted once for every targeting floor. Mirrored
#: from ``tests.studies.outcome_floor_targeting``, which this module cannot import.
_OFT_SLUG = "outcome-floor-targeting"
_OFT = "outcome_floor"
IMPLEMENTATIONS["cleverly-outcome-floor-targeting"] = "`cleverly`, default targeting floor"
PROPERTIES[_OFT] = (
    "the default targeting floor removes the bias of a fixed floor, keeps the interval calibrated and "
    "does not let a learner that memorizes run away"
)
_OFT_ARMS = {
    "ey1": "the treated mean",
    "ey0": "the untreated mean",
    "ate": "the difference",
}
_OFT_BIAS = "the 99% interval of the standardized bias inside ±0.15"
_OFT_BIAS_CONTROL = "the 99% interval of the standardized bias wholly outside ±0.15"
_OFT_CALIBRATION = "SE ratio and coverage intervals both inside their calibration bands"
_OFT_SPREAD = {
    "near_4000": "1.10",
    "near_20000": "1.25",
}
_OFT_MEAN = (
    "the 99% interval of the mean difference from the fixed floor, over the SD there, inside ±0.35"
)
_OFT_FIT = (
    "the upper limits of the rate of runaways at most 1% and of converged runaways at most 0.5%, and "
    "a share of converged fits no more than 5 points below that at the fixed floor"
)
_OFT_POLICY = (
    "standardized bias inside ±0.25, coverage lower bound at least 0.90 and the 99% SE-ratio lower "
    "bound between 0.93 and 1.25"
)
_OFT_COST = "a cost up to 1,000,000 with a mean near 1,000 to 2,000"
_OFT_TREES = "six visits and unpruned tree hazards"
_OFT_CELLS = {
    "cost": f"{_OFT_COST}, true outcome function and wrong propensity, n = 5,000",
    "cost_fitted": f"{_OFT_COST}, two fitted models, n = 20,000",
    "rare": "a binary outcome with risks 0.0001 and 0.02, true risks and wrong propensity, n = 20,000",
    "hazard": "survival over six visits, true rare hazards and wrong propensity, n = 20,000",
    "hazard_fitted": "survival over six visits, two fitted models of rare hazards, n = 20,000",
    "tree_1000": f"{_OFT_TREES}, few events, n = 1,000",
    "tree_2000": f"{_OFT_TREES}, few events, n = 2,000",
    "tree_4000": f"{_OFT_TREES}, hazards lower by a factor of 7.4, n = 4,000",
    "tree_early": "four visits, unpruned tree hazards, a first hazard of 0.001 and later ones of 0.05, "
    "n = 12,000",
    "tree_onestep": "four visits, unpruned tree hazards, a first hazard of 0.0015, one walk for every "
    "risk, n = 8,000",
    "tree_causes": "two causes over three visits, unpruned tree hazards and the separable walk, "
    "n = 6,000",
    "cost_visits": f"two treatment visits and no effect, {_OFT_COST}, true regressions, n = 5,000",
    "msm_arm": "a working model of two arms with risks near 0.002 and 0.3, n = 50,000",
    "near_4000": "1-nearest-neighbour risks near 0.05 and 0.005, n = 4,000",
    "near_20000": "1-nearest-neighbour risks near 0.05 and 0.001, n = 20,000",
    "near_fixed": "risks of 0.0002 and 0.9998, true risks and wrong propensity, n = 100,000",
    "pricing_2": "2-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000",
    "pricing_5": "5-node law P of mtp-pricing, LTMLE with variance='policy_weighted', n = 5,000",
    "visits_tree": "two treatment visits, unpruned tree regressions, n = 4,000",
    "visits_near": "two treatment visits, 1-nearest-neighbour regressions, n = 4,000",
    "visits_fixed": "two treatment visits, risks of 0.0002 and 0.9998, true regressions, n = 20,000",
}
_OFT_READINGS = {
    "auto": "the default floor",
    "fixed": "the floor pair 0.0005 and 0.9995, clipped after each step",
    "tiny": "the floor pair 1e-9",
    "no_residual": "the default floor without its residual term",
    "start": "the untargeted plug-in",
    "wald": "the default floor with the default Wald interval",
    "narrow": "the policy-weighted standard error times 0.60",
    "wide": "the policy-weighted standard error times 1.40",
}
_OFT_SURVIVAL = tuple(f"{arm}_t{t}" for t in (1, 6) for arm in _OFT_ARMS)
_OFT_CAUSES = tuple(
    f"{plan}_{cause}_t{t}"
    for t in (1, 3)
    for plan in ("sep", "a0")
    for cause in ("death", "relapse")
)
#: Each cell: its targets, those the gates read at the default floor, its controls by reading, and its
#: other readings.
_OFT_TARGETS: dict[
    str, tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]], tuple[str, ...]]
] = {
    "cost": (tuple(_OFT_ARMS), tuple(_OFT_ARMS), {"fixed": ("ey0", "ate")}, ()),
    "cost_fitted": (tuple(_OFT_ARMS), tuple(_OFT_ARMS), {}, ()),
    "rare": (tuple(_OFT_ARMS), tuple(_OFT_ARMS), {"fixed": ("ey1", "ate")}, ()),
    "hazard": (_OFT_SURVIVAL, _OFT_SURVIVAL, {"fixed": ("ey0_t6",)}, ()),
    "hazard_fitted": (_OFT_SURVIVAL, _OFT_SURVIVAL, {}, ()),
    **{
        name: (
            ("ey1_t6", "ey0_t6", "ate_t6", "fit"),
            ("fit", "ey1_t6", "ey0_t6"),
            {"start": ("ey0_t6",)},
            ("fixed",),
        )
        for name in ("tree_1000", "tree_2000", "tree_4000")
    },
    **{
        name: (
            (*(f"{arm}_t{t}" for t in (1, 4) for arm in _OFT_ARMS), "fit"),
            ("fit", "ey1_t4", "ey0_t4"),
            {"start": ("ey0_t4",)},
            ("fixed",),
        )
        for name in ("tree_early", "tree_onestep")
    },
    "tree_causes": (
        (*_OFT_CAUSES, "fit"),
        ("fit", *_OFT_CAUSES[4:]),
        {"start": ("a0_relapse_t3",)},
        ("fixed",),
    ),
    "cost_visits": (tuple(_OFT_ARMS), tuple(_OFT_ARMS), {"fixed": ("ey0",)}, ()),
    "msm_arm": (("intercept", "slope"), ("intercept",), {}, ()),
    "near_4000": (tuple(_OFT_ARMS), ("ey0",), {"tiny": ("ey0",)}, ("fixed",)),
    "near_20000": (tuple(_OFT_ARMS), ("ey0",), {"tiny": ("ey0",)}, ("fixed",)),
    "near_fixed": (tuple(_OFT_ARMS), ("ate",), {"no_residual": ("ate",)}, ()),
    "pricing_2": (("ey", "ate"), ("ey", "ate"), {"narrow": ("ey", "ate")}, ("wald", "wide")),
    "pricing_5": (
        ("ey", "ate"),
        ("ey", "ate"),
        dict.fromkeys(("wald", "narrow", "wide"), ("ey", "ate")),
        (),
    ),
    "visits_tree": (tuple(_OFT_ARMS), (), {}, ("fixed", "tiny")),
    "visits_near": (tuple(_OFT_ARMS), (), {}, ("fixed", "tiny")),
    "visits_fixed": (tuple(_OFT_ARMS), (), {}, ("no_residual",)),
}
_OFT_POLICY_CONTROLS = {
    "narrow": "the 99% coverage upper bound must fall below 0.90",
    "wald": "the 99% coverage upper bound must fall below 0.95",
    "wide": "the 99% SE-ratio lower bound must lie above 1.25",
}


def _oft_target(name: str) -> str:
    """What a target of the study is, in words."""
    plain = {
        **_OFT_ARMS,
        "fit": "the largest risk of the fit",
        "intercept": "the intercept, which is the untreated risk",
        "slope": "the slope, which is the difference",
        "ey": "the mean under price_down",
    }
    if name in plain:
        return plain[name]
    head, visit = name.rsplit("_t", 1)
    arm = {"ey1": "the treated risk", "ey0": "the untreated risk", "ate": "the risk difference"}
    if head in arm:
        return f"{arm[head]} by visit {visit}"
    plan, cause = head.split("_")
    who = {"sep": "under the separable plan", "a0": "untreated"}[plan]
    return f"the risk of {cause} by visit {visit}, {who}"


def _oft_required(cell: str, target: str, reading: str) -> str:
    """The declared rule of a property cell of the study."""
    _, gated, controls, _ = _OFT_TARGETS[cell]
    if reading != "auto" and target not in controls.get(reading, ()):
        return _DIAGNOSTIC_REQUIRED
    if reading == "auto" and target not in gated:
        return _DIAGNOSTIC_REQUIRED
    if cell.startswith("pricing"):
        nominal = ", and the 99% coverage upper bound reaches 0.95" if cell == "pricing_5" else ""
        return _OFT_POLICY_CONTROLS.get(reading, _OFT_POLICY + nominal)
    if cell.startswith("tree"):
        if target == "fit":
            return _OFT_FIT
        return _OFT_MEAN if reading == "auto" else _OFT_MEAN.replace("inside", "wholly outside")
    if cell in _OFT_SPREAD:
        limit = _OFT_SPREAD[cell]
        if reading == "tiny":
            return f"the lower end of the SD ratio to the fixed floor above {limit}"
        return (
            f"the upper end of the SD ratio to the fixed floor at most {limit}, and the mean "
            "difference from it inside ±0.25 SD"
        )
    if cell in ("cost_fitted", "hazard_fitted"):
        return _OFT_CALIBRATION
    return _OFT_BIAS if reading == "auto" else _OFT_BIAS_CONTROL


STUDY_SCENARIOS[(_OFT_SLUG, "cost_fitted")] = _OFT_CELLS["cost_fitted"]
STUDY_ESTIMANDS.update({(_OFT_SLUG, name): words for name, words in _OFT_ARMS.items()})
STUDY_CELLS.update(
    {
        (_OFT_SLUG, _OFT, f"{cell}__{target}__{reading}"): (
            f"{_OFT_CELLS[cell]}; {_oft_target(target)}: {_OFT_READINGS[reading]}",
            _oft_required(cell, target, reading),
        )
        for cell, (targets, _, controls, others) in _OFT_TARGETS.items()
        for reading in dict.fromkeys(("auto", *controls, *others))
        for target in targets
    }
)
