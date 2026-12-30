"""The targets each support row declares, against the committed artifacts of its studies.

A longitudinal row lists the targets its studies measured
(:attr:`cleverly._support.SupportRow.targets`), and an estimate of any other target is
experimental. This module rebuilds that list from the artifacts. Each primary scenario and each
property cell below is mapped to the row its fit reaches. The estimand it scored becomes a
target through the plans that the study's own fit function resolves. A declaration passes when
a gated check of the row scored both ends of its visit range, and every scored primary must be
declared, so the two lists agree in both directions.

A point row that declares targets is checked the same way, against :data:`POINT_SCORED`: its
declarations are exactly the arm functionals its studies scored with every gated cell passing,
and one red cell whose shortfall the row states.

A plan reads as what it assigns through each visit. A rule that treats everyone first is the
always plan at visit 1, and ``stay`` of ``hazard-multinode``, which draws its first treatment,
is a stochastic policy there.
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import replace

import pandas as pd
import pytest

from cleverly._support import (
    Descriptor,
    MeasuredTarget,
    SupportRow,
    Target,
    TargetInterval,
    TargetStatistic,
    registered_rows,
)
from cleverly._support_rows import LONGITUDINAL_ROWS, STUDIED_PLANS
from cleverly.longitudinal._target_descriptors import plan_descriptors
from tests import end_of_study_targets as end
from tests import structural_targets as snmm
from tests.documents import ROOT
from tests.studies.evidence.registry import registered
from tests.studies.support_cases import CASES, PLAN_CASES, resolved_plans

ROWS = {row.id: row for row in LONGITUDINAL_ROWS}
DECLARED = {row.id: row for row in LONGITUDINAL_ROWS if row.targets is not None}

#: The primary scenarios whose cleverly fits reach each row: ``row -> (study, scenario)``.
PRIMARIES: dict[str, tuple[tuple[str, str], ...]] = {
    "G11": (("canonical-ltmle-survival", "censored_survival_curve"),),
    "G12": (("canonical-ltmle-survival-crossfit", "censored_survival_curve"),),
    "G13.in_sample": (("canonical-ltmle-competing", "censored_competing_risk_curve"),),
    "G13.cross_fitted": (("canonical-ltmle-competing-crossfit", "censored_competing_risk_curve"),),
    "G14.survival": (("point-treatment-survival", "survival"),),
    "G14.competing": (("point-treatment-survival", "competing"),),
    "G17.survival": (("point-treatment-survival-crossfit", "survival"),),
    "G17.three_arm": (("point-treatment-survival-crossfit", "three_arm"),),
    "G18.stochastic": (("point-treatment-survival-policies", "policy"),),
    "G18.policy": (("point-treatment-survival-policies", "mtp"),),
    "G24.survival.in_sample": (("longitudinal-sdr", "sdr_survival"),),
    "G27": (("longitudinal-repeated-outcome", "censored_repeated_outcome"),),
    "G29.g3": (("parametric-gformula", "g3_nice"),),
    "G30.survival": (("point-survival-hazard", "survival"),),
    "G30.competing": (("point-survival-hazard", "competing"),),
    "G31.survival": (("point-survival-curve", "survival"),),
    "G31.isotonic": (("isotonic-binding", "LG2"),),
    "G32.survival": (("point-survival-curve-crossfit", "survival"),),
    "G34.survival.in_sample": (("longitudinal-incremental-dropout", "survival_folds_1"),),
    "G34.survival.cross_fitted": (("longitudinal-incremental-dropout", "survival_folds_5"),),
    "G37.in_sample": (("longitudinal-repeated-ipsi", "repeated_folds_1"),),
    "G37.cross_fitted": (("longitudinal-repeated-ipsi", "repeated_folds_5"),),
    "G38.in_sample": (("longitudinal-repeated-sdr", "repeated_folds_1"),),
    "G38.cross_fitted": (("longitudinal-repeated-sdr", "repeated_folds_5"),),
    "G44.law_s": (("longitudinal-repeated-crossfit", "law_s"),),
    "G45.mean_model": (("survival-node-bounds", "mean_model"),),
    "G45.hazard_model": (("survival-node-bounds", "hazard_model"),),
    "G48.in_sample": (("eliminated-competing-events", "ltmle_time_varying"),),
    "G48.cross_fitted": (("eliminated-competing-events", "ltmle_time_varying_crossfit"),),
    "G48.hazard": (("eliminated-competing-events", "hazard_held_baseline"),),
    "G49.in_sample": (("separable-effects", "in_sample"),),
    "G49.cross_fitted": (("separable-effects", "cross_fitted"),),
    "G50.in_sample": tuple(
        ("survival-ctmle", scenario)
        for scenario in (
            "or1_qcorrect",
            "or10_qcorrect",
            "or15_qcorrect",
            "or15_qcorrect_n2000",
            "s2_or10_qcorrect",
            "s2_or15_qcorrect",
        )
    ),
    "G50.cross_fitted": (("survival-ctmle", "or10_qcorrect_crossfit"),),
    "G51.estimated": tuple(("survival-dr-tmle", f"both_{n}k") for n in (1, 4, 16)),
    "G51.declared": tuple(("survival-dr-tmle", f"known_{n}k") for n in (1, 4, 16)),
    "G55.scaled_var.survival": (("option-stopping-ltmle", "L4"),),
    "G61.levels": (("hazard-mtp", "levels"),),
    "G61.density": (("hazard-mtp", "gaussian_density"),),
    "G61.classifier": (("hazard-mtp", "gaussian_classifier"),),
    "G61.vector": (("hazard-mtp", "vector"),),
    "G62.three_node": (("hazard-multinode", "base"),),
    "G62.four_node": (("hazard-multinode", "four"),),
    "G63.held.in_sample": (("hazard-time-varying", "one_cause"),),
    "G63.held.competing": (("hazard-time-varying", "competing"),),
    "G63.held.mtp": (("hazard-time-varying", "three_arm"),),
    "G63.multinode.in_sample": (("hazard-time-varying-multinode", "multinode"),),
    "G65.iterative.in_sample": (("option-ratio-trim-hazard", "LH"),),
    "G68": (("deep-ltmle-stack", "deep_ltmle_stack_survival"),),
}

_CALIBRATION = "interval_calibration/{}__correctly_specified"
_X13 = "point-treatment-survival"
_X11B = "point-survival-curve"
_X11B_FOLDS = "point-survival-curve-crossfit"
_BOOT = "full-refit-bootstrap-and-derived-contrasts"
_NODES = "hazard-time-varying-multinode"
_SDR = "longitudinal-repeated-sdr"
_IPSI = "longitudinal-repeated-ipsi"
_FIVE = "ate_regimen[arm1 vs arm0 @ t=5]"
_DEATH = "ate_regimen[arm1 vs arm0, death @ t=4]"
_ARM0 = "risk_regimen[arm0 @ t=5]"
_RULE = "treat then treat after an outcome"
_CONTINUE = "treat then continue if l2 positive"

#: The property cells that carry a declaration no primary scored:
#: ``row -> (study, family/cell, estimand, interval)``.
CELLS: dict[str, tuple[tuple[str, str, str, TargetInterval], ...]] = {
    "G11.nodes4": (
        (
            _BOOT,
            _CALIBRATION.format("boot_risk2_survival"),
            "risk_regimen[always @ t=2]",
            "percentile",
        ),
        (
            _BOOT,
            _CALIBRATION.format("boot_risk4_survival"),
            "risk_regimen[always @ t=4]",
            "percentile",
        ),
        (_BOOT, _CALIBRATION.format("rr_survival"), "rr_regimen[always vs never @ t=4]", "wald"),
        (
            _BOOT,
            _CALIBRATION.format("survival_rr_survival"),
            "survival_rr_regimen[always vs never @ t=4]",
            "wald",
        ),
    ),
    "G14.three_arm": (
        (_X13, _CALIBRATION.format("three_arm_t3"), "ate_regimen[arm2 vs arm0 @ t=3]", "wald"),
    ),
    "G14.continuous_time": (
        (_X13, _CALIBRATION.format("continuous_t4"), "ate_regimen[arm1 vs arm0 @ t=4]", "wald"),
    ),
    "G14.end_of_study": (
        (_X13, _CALIBRATION.format("end_of_study"), "ate_regimen[arm1 vs arm0]", "wald"),
    ),
    "G15": ((_X13, _CALIBRATION.format("weighted_t5"), _FIVE, "wald"),),
    "G16": ((_X13, "clustered_inference/clustered_t5__cluster_robust", _ARM0, "wald"),),
    "G24.survival.cross_fitted": (
        (
            "longitudinal-sdr",
            _CALIBRATION.format("survival_h2"),
            "ate_regimen[always vs never @ t=2]",
            "wald",
        ),
    ),
    "G24.competing": (
        (
            "longitudinal-sdr",
            _CALIBRATION.format("competing_h2"),
            "ate_regimen[always vs never, death @ t=2]",
            "wald",
        ),
    ),
    "G31.competing": ((_X11B, _CALIBRATION.format("competing_t4"), _DEATH, "wald"),),
    "G31.three_arm": (
        (_X11B, _CALIBRATION.format("rule_t3"), "ate_regimen[rule vs arm0 @ t=3]", "wald"),
        (_X11B, _CALIBRATION.format("policy_t3"), "ate_regimen[policy vs arm0 @ t=3]", "wald"),
    ),
    "G31.weighted": ((_X11B, _CALIBRATION.format("weighted_t5"), _FIVE, "wald"),),
    "G31.weighted_per_horizon": (
        (_X11B, _CALIBRATION.format("weighted_t5_per_horizon"), _FIVE, "wald"),
    ),
    "G31.clustered": ((_X11B, "clustered_inference/clustered_t5__cluster_robust", _ARM0, "wald"),),
    "G31.clustered_per_horizon": (
        (_X11B, "clustered_inference/clustered_t5_per_horizon__cluster_robust", _ARM0, "wald"),
    ),
    "G31.isotonic": (
        (_X11B, _CALIBRATION.format("isotonic_t2"), "risk_regimen[always @ t=2]", "wald"),
    ),
    "G32.survival_per_horizon": (
        (_X11B_FOLDS, _CALIBRATION.format("survival_t5_per_horizon"), _FIVE, "wald"),
    ),
    "G32.competing": ((_X11B_FOLDS, _CALIBRATION.format("competing_t4"), _DEATH, "wald"),),
    "G34.competing": (
        (
            "longitudinal-incremental-dropout",
            _CALIBRATION.format("competing_contrast_x2_h3"),
            "ate_regimen[odds x2 vs natural course, event @ t=3]",
            "wald",
        ),
    ),
    "G37.bounded": tuple(
        (_IPSI, f"interval_calibration/{cell}_t3__continuous", f"{estimand} @ t=3]", "wald")
        for cell, estimand in (
            ("ipsi_0.5", "ey_regimen[odds x0.5"),
            ("ipsi_1.0", "ey_regimen[natural course"),
            ("ipsi_2.0", "ey_regimen[odds x2"),
            ("ipsi_0.5_vs_1.0", "ate_regimen[odds x0.5 vs natural course"),
            ("ipsi_2.0_vs_1.0", "ate_regimen[odds x2 vs natural course"),
        )
    ),
    "G38.continuous": tuple(
        (_SDR, f"interval_calibration/{cell}_t3__continuous", f"{estimand} @ t=3]", "wald")
        for cell, estimand in (
            ("never", "ey_regimen[never"),
            ("always", "ey_regimen[always"),
            ("rule", f"ey_regimen[{_RULE}"),
            ("always_vs_never", "ate_regimen[always vs never"),
            ("rule_vs_never", f"ate_regimen[{_RULE} vs never"),
        )
    ),
    "G55.sample_size.survival": (
        ("option-stopping-ltmle", "interval_calibration/l4_ss_one_step__widened", _FIVE, "wald"),
    ),
    "G61.cross_fitted": (
        (
            "hazard-mtp",
            _CALIBRATION.format("gaussian_crossfit_contrast"),
            "ate_regimen[shift vs natural @ t=5]",
            "wald",
        ),
        (
            "hazard-mtp",
            _CALIBRATION.format("gaussian_crossfit_risk"),
            "risk_regimen[shift @ t=5]",
            "wald",
        ),
    ),
    "G63.held.cross_fitted": (
        (
            "hazard-time-varying",
            _CALIBRATION.format("crossfit_contrast"),
            "ate_regimen[always vs never @ t=5]",
            "wald",
        ),
        (
            "hazard-time-varying",
            _CALIBRATION.format("crossfit_risk"),
            "risk_regimen[always @ t=5]",
            "wald",
        ),
    ),
    "G63.multinode.cross_fitted": (
        (
            _NODES,
            _CALIBRATION.format("crossfit_contrast"),
            "ate_regimen[always vs never @ t=3]",
            "wald",
        ),
        (
            _NODES,
            _CALIBRATION.format("crossfit_policy"),
            "ate_regimen[policy vs never @ t=3]",
            "wald",
        ),
    ),
    **{
        f"G65.{walk}.{folds}": tuple(
            (
                "option-ratio-trim-hazard",
                f"hazard_trim_point/{walk}_{stem}_{regimen}",
                f"risk_regimen[{regimen} @ t=3]",
                "point",
            )
            for regimen in ("always", "policy")
        )
        for walk in ("iterative", "one_step")
        for folds, stem in (("in_sample", "in_sample"), ("cross_fitted", "stacked"))
    },
}

#: The other calibration cells of the same studies: ``(study, family/cell pattern, row, estimand)``.
#: They score a target that a primary scored too, so they carry no declaration alone, but a red
#: one still needs its shortfall stated.
REPEATED: tuple[tuple[str, str, str, str], ...] = (
    *(
        (f"canonical-ltmle-survival{suffix}", f"interval_calibration/{stem}__.*", row, estimand)
        for suffix, row in (("", "G11"), ("-crossfit", "G12"))
        for stem, estimand in (
            (r"static_t(\d)", r"ate_regimen[always vs never @ t=\1]"),
            (r"dynamic_t(\d)", rf"ate_regimen[{_CONTINUE} vs never @ t=\1]"),
        )
    ),
    *(
        (f"canonical-ltmle-competing{suffix}", f"interval_calibration/{stem}__.*", row, estimand)
        for suffix, row in (("", "G13.in_sample"), ("-crossfit", "G13.cross_fitted"))
        for stem, estimand in (
            ("death_static_t2", "ate_regimen[always vs never, death @ t=2]"),
            ("relapse_dynamic_t2", "ate_regimen[continue_if_l2 vs never, relapse @ t=2]"),
        )
    ),
    (
        "deep-ltmle-stack",
        r".*/ate_t(\d)__stacked_initial",
        "G68",
        r"ate_regimen[always vs never @ t=\1]",
    ),
    (
        "deep-ltmle-stack",
        r".*/risk_(\w+)_t(\d)__stacked_initial",
        "G68",
        r"risk_regimen[\1 @ t=\2]",
    ),
    (
        "eliminated-competing-events",
        ".*/hazard_a1_t3__.*",
        "G48.hazard",
        "ate_regimen[a1 vs a0 @ t=3]",
    ),
    (
        "eliminated-competing-events",
        ".*/ltmle_always_t2__.*",
        "G48.in_sample",
        "ate_regimen[always vs never @ t=2]",
    ),
    *(
        ("hazard-mtp", f".*/{fit}_{stem}__.*", row, f"{estimand} @ t={visit}]")
        for fit, row, visit in (
            ("levels", "G61.levels", 5),
            ("gaussian_density", "G61.density", 5),
            ("untruncated_density", "G61.density", 5),
            ("gaussian_classifier", "G61.classifier", 5),
            ("vector", "G61.vector", 1),
        )
        for stem, estimand in (
            ("contrast", "ate_regimen[shift vs natural"),
            ("risk", "risk_regimen[shift"),
        )
    ),
    *(
        ("hazard-multinode", f".*/{fit}_{stem}__.*", row, f"{estimand} @ t={visit}]")
        for fit, row, visit in (("base", "G62.three_node", 3), ("four", "G62.four_node", 4))
        for stem, estimand in (
            ("contrast", "ate_regimen[always vs never"),
            ("(rule|policy|stay)", r"risk_regimen[\1"),
        )
    ),
    *(
        ("hazard-time-varying", f".*/{stem}__.*", row, estimand)
        for stem, row, estimand in (
            ("one_cause_contrast", "G63.held.in_sample", "ate_regimen[always vs never @ t=5]"),
            ("one_cause_risk", "G63.held.in_sample", "risk_regimen[always @ t=5]"),
            (
                "competing_contrast",
                "G63.held.competing",
                "ate_regimen[always vs never, relapse @ t=4]",
            ),
            ("competing_risk", "G63.held.competing", "cif_regimen[always, relapse @ t=4]"),
            ("three_arm_contrast", "G63.held.mtp", "ate_regimen[up vs natural @ t=5]"),
            ("three_arm_risk", "G63.held.mtp", "risk_regimen[up @ t=5]"),
        )
    ),
    *(
        (_NODES, f".*/multinode_{stem}__.*", "G63.multinode.in_sample", estimand)
        for stem, estimand in (
            ("contrast", "ate_regimen[always vs never @ t=3]"),
            ("(rule|policy)", r"ate_regimen[\1 vs never @ t=3]"),
            ("risk", "risk_regimen[always @ t=3]"),
        )
    ),
    ("isotonic-binding", ".*/projected_t1__.*", "G31.isotonic", "risk_regimen[never @ t=1]"),
    *(
        (
            "longitudinal-incremental-dropout",
            f".*/survival_contrast_x2_h3{suffix}__.*",
            row,
            "ate_regimen[odds x2 vs natural course @ t=3]",
        )
        for suffix, row in (
            ("", "G34.survival.cross_fitted"),
            ("_in_sample", "G34.survival.in_sample"),
        )
    ),
    (
        "longitudinal-repeated-crossfit",
        ".*/s_contrast_h2__.*",
        "G44.law_s",
        "ate_regimen[always vs never @ t=2]",
    ),
    *(
        (_IPSI, rf".*/ipsi_{odds}_t(\d)__{folds}", row, rf"{estimand} @ t=\1]")
        for folds, row in (("in_sample", "G37.in_sample"), ("crossfit", "G37.cross_fitted"))
        for odds, estimand in (
            ("0.5", "ey_regimen[odds x0.5"),
            ("1.0", "ey_regimen[natural course"),
            ("2.0", "ey_regimen[odds x2"),
            ("0.5_vs_1.0", "ate_regimen[odds x0.5 vs natural course"),
            ("2.0_vs_1.0", "ate_regimen[odds x2 vs natural course"),
        )
    ),
    *(
        (study, rf".*/{stem}_t(\d)__{fits}", row, rf"{estimand} @ t=\1]")
        for study, fits, row in (
            ("longitudinal-repeated-outcome", "estimated_mechanisms", "G27"),
            (_SDR, "in_sample", "G38.in_sample"),
            (_SDR, "crossfit(?:_boosted)?", "G38.cross_fitted"),
        )
        for stem, estimand in (
            ("never", "ey_regimen[never"),
            ("always", "ey_regimen[always"),
            ("rule", f"ey_regimen[{_RULE}"),
            ("always_vs_never", "ate_regimen[always vs never"),
            ("rule_vs_never", f"ate_regimen[{_RULE} vs never"),
        )
    ),
    ("option-stopping-ltmle", ".*/l4_sv_one_step__.*", "G55.scaled_var.survival", _FIVE),
    *(
        ("parametric-gformula", f".*/nice_g3_{stem}__.*", "G29.g3", estimand)
        for stem, estimand in (
            ("contrast_h4", "ate_regimen[treat_all_4 vs treat_none_4, relapse @ t=4]"),
            (r"(relapse|death)_h(\d)", r"cif_regimen[treat_all_4, \1 @ t=\2]"),
        )
    ),
    *(
        (study, ".*/survival_t5__.*", row, _FIVE)
        for study, row in (
            (_X13, "G14.survival"),
            ("point-treatment-survival-crossfit", "G17.survival"),
            ("point-survival-hazard", "G30.survival"),
            (_X11B, "G31.survival"),
            (_X11B_FOLDS, "G32.survival"),
        )
    ),
    (_X13, ".*/competing_t4__.*", "G14.competing", _DEATH),
    ("point-survival-hazard", ".*/competing_t4__.*", "G30.competing", _DEATH),
    (
        "point-treatment-survival-crossfit",
        ".*/three_arm_t3__.*",
        "G17.three_arm",
        "ate_regimen[arm2 vs arm0 @ t=3]",
    ),
    *(
        ("point-treatment-survival-policies", f".*/{stem}_t5__.*", row, estimand)
        for stem, row, estimand in (
            ("policy", "G18.stochastic", "ate_regimen[baseline policy vs natural course @ t=5]"),
            ("mtp", "G18.policy", "ate_regimen[baseline minus one vs natural course @ t=5]"),
        )
    ),
    (
        "separable-effects",
        ".*/in_sample_sde_relapse_t3__.*",
        "G49.in_sample",
        "ate_regimen[sep10 vs a0, relapse @ t=3]",
    ),
    (
        "separable-effects",
        ".*/cross_fitted_sep01_death_t3__.*",
        "G49.cross_fitted",
        "cif_regimen[sep01, death @ t=3]",
    ),
    ("survival-dr-tmle", ".*/both_rd__.*", "G51.estimated", "ate_regimen[a1 vs a0 @ t=5]"),
    *(
        ("survival-node-bounds", f".*/{model}_{stem}__.*", f"G45.{model}", estimand)
        for model in ("mean_model", "hazard_model")
        for stem, estimand in (("rd5", _FIVE), ("f5_arm1", "risk_regimen[arm1 @ t=5]"))
    ),
)

#: The primary scenarios (``primary/<scenario>``) and calibration cells of these studies that score
#: no target of a declaring row, and why. A pattern names its cells, so a new cell fails until it
#: is placed.
ELSEWHERE: tuple[tuple[str, str, str], ...] = (
    (
        _BOOT,
        r".*/(boot_rmst_survival|rmst_(contrast_)?(survival|crossfit))__correctly_specified",
        "restricted means, which have their own calibration table",
    ),
    (
        _X13,
        ".*/rmst_5__correctly_specified",
        "restricted means, which have their own calibration table",
    ),
    (
        "deep-ltmle-stack",
        r".*/(ate|risk_always|risk_never)_t[35]__stacked_declared",
        "a declared mechanism, which matches no support row",
    ),
    (
        "hazard-multinode",
        "primary/msm|.*/msm_dose(_W1)?__correctly_specified",
        "working-model coefficients",
    ),
    (
        "longitudinal-repeated-outcome",
        r".*/(always|never|rule|(always|rule)_vs_never)_t3"
        "__(continuous_gaussian|crossfit_glm|crossfit_boosted)",
        "fits that match no support row",
    ),
)

#: The property families that read an estimate's bias or its interval.
CALIBRATION_FAMILIES = (
    "interval_calibration",
    "standardized_bias",
    "clustered_inference",
    "clustered_calibration",
    "weighted_calibration",
)

#: The gated checks that read red, whose rows must state the shortfall: the words that state it.
RED: dict[tuple[str, str], str] = {
    ("G15", _CALIBRATION.format("weighted_t5")): "finite-sample shortfall",
    ("G17.three_arm", _CALIBRATION.format("three_arm_t3")): "finite-sample shortfall",
    ("G34.competing", _CALIBRATION.format("competing_contrast_x2_h3")): (
        "X19-competing-calibration"
    ),
    ("G68", "ate_regimen[always vs never @ t=3]"): "coverage",
    ("G68", "ate_regimen[always vs never @ t=5]"): "coverage",
    ("G68", "risk_regimen[always @ t=5]"): "coverage",
    ("G68", "interval_calibration/risk_always_t3__stacked_initial"): "SE ratio",
    ("G68", "interval_calibration/risk_always_t5__stacked_initial"): "SE ratio",
    ("G68", "standardized_bias/ate_t5__stacked_initial"): "bias",
}

#: Rows whose studies report points alone, so their primaries scored no interval.
POINT_ROWS = frozenset({"G50.in_sample", "G50.cross_fitted", "G65.iterative.in_sample"})

#: What the limits of a row that declares a rule, a stochastic policy or a modified treatment
#: policy call the member studied, where :data:`STUDIED_PLANS` does not say it.
NAMED_PLANS: dict[str, tuple[str, ...]] = {
    "G61.levels": ("moved up one level",),
    "G61.density": ("shifted by one with the cap",),
    "G61.classifier": ("shifted by one",),
    "G61.cross_fitted": ("additive shifts only",),
    "G61.vector": ("the dose shifted by one and the arm kept",),
    "G62.three_node": (
        "a known rule of W",
        "a known policy that reads the previous arm",
        "a draw at node 1 then kept",
    ),
    "G62.four_node": ("a known policy over 16 paths",),
    "G63.held.mtp": ("moved up one level at node 1",),
    "G63.multinode.in_sample": (
        "a known rule of W1 and L_k",
        "a known policy that reads L_k and the previous arm",
    ),
    "G63.multinode.cross_fitted": ("a known policy that reads L_k and the previous arm",),
    **{
        f"G39.{engine}.tau3_cross_fitted_censored": ("a 12% multiplicative increase",)
        for engine in ("ltmle", "sdr")
    },
    **dict.fromkeys(("RZ04", "RZ05"), ("a known dynamic rule",)),
    **dict.fromkeys(
        (row for row in CELLS if row.startswith("G65.")),
        ("a known policy that treats with probability 0.7",),
    ),
}

# The end-of-study rows add their tables to those of the curves.
PRIMARIES |= end.PRIMARIES
CELLS |= end.CELLS
REPEATED += end.REPEATED
ELSEWHERE += end.ELSEWHERE
RED |= end.RED
POINT_ROWS |= end.POINT_ROWS

_STATISTICS: dict[str, TargetStatistic] = {
    "ate": "difference",
    "rr": "risk_ratio",
    "or": "odds_ratio",
    "survival_rr": "survival_ratio",
}
_NAME = re.compile(
    r"(?P<kind>\w+)_regimen\[(?P<label>.+?)(?: vs (?P<reference>.+?))?"
    r"(?:, (?P<cause>\w+))?(?: @ t=(?P<visit>\d+))?\]"
)
#: The estimands of ``riesz-regimen``, which names them after its plans.
_RIESZ_NAMES = {
    "s11": "ey_regimen[s11]",
    "s00": "ey_regimen[s00]",
    "d": "ey_regimen[d]",
    "contrast": "ate_regimen[s11 vs s00]",
}
#: The separable arms of the study, whose plans no :class:`Plan` holds: relapse then death.
_SEPARABLE = {"sep10": "separable(1,0;first=1)", "sep01": "separable(0,1;first=1)"}


@functools.cache
def _artifact(slug: str, name: str) -> pd.DataFrame:
    record = next(item for item in registered() if item.slug == slug)
    return pd.read_csv(record.artifacts / name)


@functools.cache
def _plans(row: str) -> tuple[dict[str, tuple[Descriptor, ...]], tuple[str, ...], int]:
    """The descriptors by label, the causes and the visits of the study fits of a row."""
    cases = [case for case in (*CASES, *PLAN_CASES) if case.row == row]
    found: dict[str, tuple[Descriptor, ...]] = {}
    for case in cases:
        data, plans = resolved_plans(case)
        for plan in plans:
            read = plan_descriptors(plan, data, simulated_rules=row.startswith("G29."))
            # Two studies that give one name to two plans would score one target as the other.
            assert found.setdefault(plan.label, read) == read, (row, case.cell, plan.label)
    if row.startswith("G49."):
        found |= {label: (name,) * data.n_times for label, name in _SEPARABLE.items()}
    return found, tuple(data.cause_labels), data.n_times


def _target(row: str, estimand: str) -> Target:
    """The target an estimand name of a study stands for, on the study's own plans."""
    match = _NAME.fullmatch(estimand)
    assert match is not None, estimand
    descriptors, causes, visits = _plans(row)
    visit = int(match["visit"] or visits)
    labels = [match["label"], *([match["reference"]] if match["reference"] else [])]
    return Target(
        _STATISTICS.get(match["kind"], "level"),
        tuple(descriptors[label][visit - 1] for label in labels),
        visit,
        causes.index(match["cause"]) if match["cause"] else 0,
    )


@functools.cache
def _calibration_cells(slug: str) -> dict[str, tuple[float, bool]]:
    """Every positive calibration cell of a study: its true value and whether it passed."""
    table = _artifact(slug, "properties.csv")
    table = table[table["property"].isin(CALIBRATION_FAMILIES) & (table["role"] == "positive")]
    if table.empty:  # a study of points alone, whose table has no column of true values
        return {}
    names = table["property"] + "/" + table["cell"]
    return {
        name: (float(truth), bool(passed))
        for name, truth, passed in zip(names, table["truth"], table["passed"], strict=True)
    }


def _full(pattern: str, name: str) -> bool:
    return re.fullmatch(pattern, name) is not None


def _repeated(slug: str, name: str) -> list[tuple[str, str]]:
    """The row and estimand of a cell that :data:`REPEATED` places."""
    return [
        (row, match.expand(estimand))
        for study, pattern, row, estimand in REPEATED
        if study == slug and (match := re.fullmatch(pattern, name))
    ]


def _primary_scenarios(slug: str) -> set[str]:
    """Every primary scenario of a study that a cleverly fit scored."""
    table = _artifact(slug, "performance-tests.csv")
    return set(table.loc[table["implementation"].str.startswith("cleverly"), "scenario"])


def _elsewhere(slug: str, name: str) -> list[str]:
    """The reasons :data:`ELSEWHERE` gives for a scenario or cell."""
    return [
        why for study, pattern, why in ELSEWHERE if study == slug and re.fullmatch(pattern, name)
    ]


def _studies() -> set[str]:
    return {slug for entries in (PRIMARIES, CELLS) for row in entries.values() for slug, *_ in row}


@functools.cache
def _structural_scores() -> dict[str, list[tuple[Target, TargetInterval, str, bool]]]:
    return snmm.scored(ROWS, _artifact)


def test_structural_study_plans_resolve_to_the_expected_codes_and_references() -> None:
    snmm.check_resolution()


def _check_structural_targets(row: SupportRow) -> None:
    assert row.targets is not None
    expected = {
        MeasuredTarget(
            target.statistic,
            target.regimens,
            (target.visit, target.visit),
            (target.cause,),
            interval,
        )
        for target, interval, _, _ in _structural_scores()[row.id]
        if target.visit is not None
    }
    assert set(row.targets) == expected, ("structural targets", row.id)
    assert len(row.targets) == len(expected)


def test_structural_targets_match_the_gated_records_in_both_directions() -> None:
    assert set(_structural_scores()) == {row for row in DECLARED if row.startswith("G42.")}
    for row in _structural_scores():
        _check_structural_targets(DECLARED[row])


@functools.cache
def _scored(row: str) -> list[tuple[Target, TargetInterval, str, bool]]:
    """Every check of a row: its target, its interval, its name and whether it passed."""
    if row.startswith("G42."):
        return _structural_scores()[row]
    found: list[tuple[Target, TargetInterval, str, bool]] = []
    primary: TargetInterval = "point" if row in POINT_ROWS else "wald"
    for slug, scenario in PRIMARIES.get(row, ()):
        table = _artifact(slug, "performance-tests.csv")
        table = table[
            (table["scenario"] == scenario) & table["implementation"].str.startswith("cleverly")
        ]
        assert len(table), (slug, scenario)
        gates = end.LONG_HORIZON_GATES.get((slug, scenario))
        for estimand, passed in zip(table["estimand"], table["passed"], strict=True):
            if gates is not None and estimand not in gates:
                continue
            stem = estimand.removesuffix("__bca")
            interval: TargetInterval = "bca" if stem != estimand else primary
            target = _target(row, _RIESZ_NAMES.get(stem, stem))
            found.append((target, interval, estimand, bool(passed)))
    for slug, name, estimand, interval in CELLS.get(row, ()):
        table = _artifact(slug, "properties.csv")
        family, cell = name.split("/")
        table = table[(table["property"] == family) & (table["cell"] == cell)]
        assert len(table) == 1 and table["role"].item() == "positive", (slug, name)
        found.append((_target(row, estimand), interval, name, bool(table["passed"].item())))
    for slug in sorted({study for study, _, placed, _ in REPEATED if placed == row}):
        for name, (_, passed) in _calibration_cells(slug).items():
            found += [
                (_target(row, estimand), "wald", name, passed)
                for placed, estimand in _repeated(slug, name)
                if placed == row
            ]
    return found


def _unscored(row: SupportRow) -> list[MeasuredTarget]:
    """The declared targets with an end visit, a cause or an interval no check scored."""
    assert row.targets is not None
    scored = {(target, interval) for target, interval, _, _ in _scored(row.id)}
    assert all(item.visits is not None for item in row.targets)
    return [
        item
        for item in row.targets
        if not all(
            (Target(item.statistic, item.regimens, visit, cause), item.interval) in scored
            for visit in item.visits or ()
            for cause in item.causes
        )
    ]


@pytest.mark.parametrize("row", sorted(DECLARED))
def test_each_declared_target_was_scored_at_both_ends_of_its_visits(row: str) -> None:
    assert _unscored(DECLARED[row]) == []


@pytest.mark.parametrize("row", sorted(set(PRIMARIES) | set(CELLS)))
def test_each_scored_target_is_declared(row: str) -> None:
    declared = DECLARED[row].targets
    assert declared is not None
    missing = [
        name
        for target, interval, name, _ in _scored(row)
        if not any(item.covers(target, interval) for item in declared)
    ]
    assert missing == []


@pytest.mark.parametrize("slug", sorted(_studies()))
def test_every_calibration_cell_of_a_study_is_placed_once(slug: str) -> None:
    """A cell is a declaration's own, a repeat of a scored target, or evidence for another row."""
    own = [name for row in CELLS.values() for study, name, *_ in row if study == slug]
    for name in _calibration_cells(slug):
        placed = own.count(name) + len(_repeated(slug, name)) + len(_elsewhere(slug, name))
        assert placed == 1, (slug, name, placed)


@pytest.mark.parametrize("slug", sorted(_studies()))
def test_every_primary_scenario_of_a_study_is_placed_once(slug: str) -> None:
    mapped = [name for row in PRIMARIES.values() for study, name in row if study == slug]
    for scenario in sorted(_primary_scenarios(slug)):
        placed = mapped.count(scenario) + len(_elsewhere(slug, f"primary/{scenario}"))
        assert placed == 1, (slug, scenario, placed)


@pytest.mark.parametrize("row", sorted(PRIMARIES))
def test_a_primary_is_mapped_to_the_row_that_cites_it(row: str) -> None:
    """The scenarios a row names in its ``cells`` are its own, and the folds match its key."""
    for slug in {study for study, _ in PRIMARIES[row]}:
        mapped = {name for study, name in PRIMARIES[row] if study == slug}
        cited = set(ROWS[row].cells) & _primary_scenarios(slug)
        assert not cited or cited == mapped, (row, cited ^ mapped)
        folds = {match[1] for name in mapped if (match := re.search(r"folds_(\d)$", name))}
        if folds:
            splitting = "in_sample" if folds == {"1"} else "cross_fitted"
            assert splitting in ROWS[row].key.splitting, row


def test_a_repeated_cell_scores_the_estimand_it_is_placed_on() -> None:
    """The true value of the cell is the primary's, so a wrong pattern cannot name its estimand.

    Sibling rows share true values, so this does not check the row. A ratio cell states the log
    of its ratio. The cells of :data:`~tests.end_of_study_targets.OTHER_TRUTH` have no primary
    with their true value and are not compared.
    """
    aliases = {estimand: name for name, estimand in _RIESZ_NAMES.items()}
    compared, skipped = 0, set()
    for slug in sorted(_studies()):
        for name, (truth, _) in _calibration_cells(slug).items():
            for row, estimand in _repeated(slug, name):
                exempt = [
                    entry for entry in end.OTHER_TRUTH if entry[0] == slug and _full(entry[1], name)
                ]
                if exempt:
                    skipped.update(exempt)
                    continue
                table = _artifact(slug, "summary.csv")
                scenarios = [scenario for study, scenario in PRIMARIES[row] if study == slug]
                named = aliases.get(estimand, estimand) if slug == "riesz-regimen" else estimand
                table = table[table["estimand"] == named]
                if "untruncated" not in name:
                    table = table[table["scenario"].isin(scenarios)]
                assert len(table), (slug, name)
                ratio = estimand.startswith(("rr_", "or_", "survival_rr_"))
                truths = [math.log(value) if ratio else value for value in table["truth"]]
                assert any(abs(value - truth) < 1e-8 for value in truths), (slug, name)
                compared += 1
    assert compared > 150
    assert skipped == set(end.OTHER_TRUTH)


def test_a_repeated_cell_is_placed_on_the_row_that_cites_it() -> None:
    checked = 0
    for slug in _studies():
        for name in _calibration_cells(slug):
            stem = name.split("/")[1].split("__")[0]
            citing = {row for row in DECLARED if slug in ROWS[row].evidence}
            citing = {row for row in citing if {stem, name} & set(ROWS[row].cells)}
            for row, _ in _repeated(slug, name):
                assert not citing or row in citing, (slug, name, row, citing)
                checked += bool(citing)
    assert checked > 20


def test_a_study_fit_reaches_the_row_its_primary_is_mapped_to() -> None:
    """``test_support_rows.py`` fits each support case and reads its row, which this map repeats."""
    checked = set()
    for case in CASES:
        for slug, _ in PRIMARIES.get(case.row, ()):
            assert slug in ROWS[case.row].evidence, case.row
            scenarios = set(_artifact(slug, "performance-tests.csv")["scenario"])
            if case.cell in scenarios:
                assert case.cell in {name for _, name in PRIMARIES[case.row]}, case.row
                checked.add(case.row)
    assert len(checked) >= 30, sorted(checked)


def test_a_red_check_supports_a_target_only_where_the_row_states_its_shortfall() -> None:
    red = {(row, name) for row in DECLARED for _, _, name, passed in _scored(row) if not passed}
    assert red == set(RED)
    for (row, _), words in RED.items():
        stated = " ".join((*ROWS[row].limits, *(text for _, text in ROWS[row].shortfalls)))
        assert words in stated, row


def test_every_regimen_row_declares_its_targets_and_the_others_are_pinned() -> None:
    regimens = {row.id for row in LONGITUDINAL_ROWS if "regimens" in row.key.family}
    assert regimens == set(DECLARED)
    elsewhere = {row.id for row in registered_rows() if row.targets is not None} - set(DECLARED)
    assert elsewhere == set(POINT_SCORED)


def test_a_row_that_measured_a_class_of_plans_names_the_member_studied() -> None:
    classes = {
        "rule",
        "stochastic",
        "mtp",
        "tuned",
        "tuned_fold_average",
        "fitted_fold_average",
        "dose",
        "dose_rule",
    }
    needing = {
        row.id
        for row in DECLARED.values()
        for item in row.targets or ()
        for regimen in item.regimens
        if classes & set(regimen if isinstance(regimen, tuple) else (regimen,))
    }
    assert needing == set(STUDIED_PLANS) | set(NAMED_PLANS)
    assert not set(STUDIED_PLANS) & set(NAMED_PLANS)
    for name, text in STUDIED_PLANS.items():
        assert text in ROWS[name].limits
    for name, phrases in NAMED_PLANS.items():
        stated = " ".join(ROWS[name].limits)
        assert [phrase for phrase in phrases if phrase not in stated] == [], name


def test_structural_inventory_rejects_wrong_and_missing_targets() -> None:
    def rejected(row: SupportRow, targets: tuple[MeasuredTarget, ...]) -> None:
        with pytest.raises(AssertionError, match="structural targets"):
            _check_structural_targets(replace(row, targets=targets))

    three = DECLARED["G42.three_nodes"]
    assert three.targets is not None
    rejected(three, (*three.targets, MeasuredTarget("level", ("1",), (3, 3))))
    rejected(three, tuple(t for t in three.targets if t.statistic != "level"))
    rejected(three, tuple(t for t in three.targets if t.regimens[0] != ("1", "0", "1")))
    for row_id, path in (
        ("G42.categorical", ("2", "1")),
        ("G42.dose", ("dose=0.5", "dose=0.25000000000000006")),
    ):
        row = DECLARED[row_id]
        assert row.targets is not None
        level = next(t for t in row.targets if t.statistic == "level")
        for wrong in (
            replace(level, regimens=(path,)),
            replace(level, visits=(3, 3)),
            replace(level, causes=(1,)),
            replace(level, interval="point"),
        ):
            rejected(row, tuple(wrong if t == level else t for t in row.targets))


def test_structural_inventory_rejects_a_five_fold_cell_on_the_repeated_row() -> None:
    single, repeated = ROWS["G42.two_nodes"], ROWS["G42.repeated"]
    cell = f"{snmm.REPEATED}:interval_calibration/s2_ate_r11_k5__correctly_specified"
    changed = {
        **ROWS,
        single.id: replace(single, cells=tuple(c for c in single.cells if c != cell)),
        repeated.id: replace(repeated, cells=(*repeated.cells, cell)),
    }
    with pytest.raises(AssertionError, match="calibration citations"):
        snmm.scored(changed, _artifact)


@pytest.mark.parametrize("substitute", ["spread0__contrast", "spread1__level_n"])
def test_structural_inventory_rejects_width_and_diagnostic_citations(substitute: str) -> None:
    row = ROWS["G42.clustered"]
    cells = tuple(c.replace("spread1__contrast", substitute) for c in row.cells)
    with pytest.raises(AssertionError, match="calibration citations"):
        snmm.scored({**ROWS, row.id: replace(row, cells=cells)}, _artifact)


@pytest.mark.parametrize(
    ("column", "error"),
    [
        ("passed", "calibration failed"),
        ("duplicate", "calibration multiplicity"),
        ("truth", "s2_ate_r11_k5"),
    ],
)
def test_structural_inventory_checks_each_record_even_when_targets_repeat(
    column: str, error: str
) -> None:
    def mutated(slug: str, name: str) -> pd.DataFrame:
        table = _artifact(slug, name)
        if slug != snmm.REPEATED or name != "properties.csv":
            return table
        selected = table["cell"] == "s2_ate_r11_k5__correctly_specified"
        if column == "duplicate":
            return pd.concat([table, table[selected]], ignore_index=True)
        changed = table.copy()
        changed.loc[selected, column] = False if column == "passed" else 0.0
        return changed

    with pytest.raises(AssertionError, match=error):
        snmm.scored(ROWS, mutated)


def test_the_inventory_fails_on_a_declaration_no_check_scored() -> None:
    """The mutation controls of this module: each wrong declaration must be reported."""
    level = MeasuredTarget("level", ("1",), (5, 5))
    row = DECLARED["G15"]
    assert row.targets is not None
    assert _unscored(replace(row, targets=(*row.targets, level))) == [level]
    # The cross-fitted survival row scored one difference, not what its in-sample twin did.
    twin = replace(
        DECLARED["G24.survival.cross_fitted"], targets=DECLARED["G24.survival.in_sample"].targets
    )
    assert _unscored(twin)
    wide = MeasuredTarget("difference", ("1", "0"), (1, 5))
    assert _unscored(replace(row, targets=(wide,))) == [wide]
    first_cause = replace(DECLARED["G31.competing"].targets[0], causes=(0,))  # type: ignore[index]
    assert _unscored(replace(DECLARED["G31.competing"], targets=(first_cause,))) == [first_cause]


@pytest.mark.parametrize(
    ("row", "wrong"),
    [
        # One difference was scored, and neither level.
        ("G25", MeasuredTarget("level", ("1",), (2, 2))),
        # The policy-weighted cells scored a policy at both nodes, and never a Wald twin of it.
        ("G10.continuous", MeasuredTarget("level", (("natural", "mtp"),), (2, 2), (0,), "policy")),
        # A BCa row and no Wald row gates the level of the top arm.
        ("G46.tmle.categorical_k5", MeasuredTarget("level", ("2",), (5, 5))),
        (
            "G41.ltmle_cross_fitted_classifier",
            MeasuredTarget("level", ("tuned_fold_average",), (2, 2)),
        ),
        ("G10.rr_tilt", MeasuredTarget("level", ("rr0.5",), (2, 2))),
        ("G25", MeasuredTarget("level", ("learned",), (2, 2))),
    ],
)
def test_a_wrong_end_of_study_declaration_is_unscored(row: str, wrong: MeasuredTarget) -> None:
    declared = DECLARED[row]
    assert declared.targets is not None
    assert _unscored(replace(declared, targets=(*declared.targets, wrong))) == [wrong]


def test_a_reporting_row_of_a_long_horizon_study_scores_no_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read as gated, a row that only reports would ask for a target the row does not declare."""
    row = "G46.tmle.categorical_k5"
    declared = DECLARED[row].targets
    assert declared is not None
    monkeypatch.setattr(end, "LONG_HORIZON_GATES", {})
    assert [
        name
        for target, interval, name, _ in _scored.__wrapped__(row)
        if not any(item.covers(target, interval) for item in declared)
    ]


def test_the_reference_table_places_every_declaring_row_once() -> None:
    """``longitudinal-tmle.md`` groups the declaring rows; a bare id stands for its variants."""
    page = (ROOT / "docs/technical-reference/longitudinal-tmle.md").read_text(encoding="utf-8")
    section = page.split("## Which estimates a support row covers\n")[1].split("\n## ")[0]
    tables = section.split("| what the study scored | rows |\n")[1:]
    lines = [line for table in tables for line in table.split("\n\n")[0].splitlines()]
    named = [name for line in lines for name in re.findall(r"`((?:G|RZ)[\w.]+)`", line)]
    placed = [
        row
        for name in named
        for row in DECLARED
        if row == name or (name not in DECLARED and row.startswith(f"{name}."))
    ]
    assert sorted(placed) == sorted(DECLARED)


# ------------------------------------------------------------------------ point rows

_COMPOSITE = "composite-missing-drtmle"
_TARGETS = "composite-tmle-targets"
_TWO_ARM = ("ey0", "ey1", "ate", "rr", "or")
_THREE_ARM = (
    *(f"ey[{arm}]" for arm in ("high", "low", "mid")),
    *(f"{stem}[{arm} vs high]" for stem in ("ate", "rr", "or") for arm in ("low", "mid")),
)
_ROBUST = ("both_correct", "outcome_drift", "mechanism_drift")


def _corrected(prefix: str, estimand: str) -> tuple[tuple[str, str], ...]:
    return tuple((f"corrected_mar_inference/{prefix}__{cell}", estimand) for cell in _ROBUST)


#: The pair of the three-arm law that ``composite-missing-drtmle`` did not score.
_LOW_MID = tuple(f"{stem}[low vs mid]" for stem in ("ate", "rr", "or"))


def _token(estimand: str) -> str:
    """An estimand's name inside a cell of ``composite-tmle-targets``."""
    return estimand.replace("[", "_").replace("]", "").replace(" ", "_")


def _ordinary(
    scenario: str, label: str, names: tuple[str, ...]
) -> tuple[tuple[str, str, str], ...]:
    """The checks of ``composite-tmle-targets`` on each functional of the composite TMLE."""
    settings = (
        ("tables", "correctly_specified"),
        ("drift", "outcome_drift"),
        ("saturated", "correctly_specified"),
    )
    return tuple(
        (_TARGETS, check, name)
        for name in names
        for check in (
            f"primary/{scenario}/{name}",
            *(
                f"{family}/{setting}__{label}__{_token(name)}__{suffix}"
                for family in ("interval_calibration", "target_bias")
                for setting, suffix in settings
            ),
        )
    )


def _guarded_pair() -> tuple[tuple[str, str, str], ...]:
    """Its checks on the pair ``low`` and ``mid`` of the guarded fit."""
    stem = "guarded__three_arm__"
    return tuple(
        (_TARGETS, check, name)
        for name in _LOW_MID
        for check in (
            f"primary/three_arm_mar_outcome_and_treatment/guarded_{_token(name)}",
            f"interval_calibration/{stem}{_token(name)}__correctly_specified",
            f"target_bias/{stem}{_token(name)}__correctly_specified",
            f"corrected_mar_inference/{stem}{_token(name)}__outcome_drift",
            f"corrected_mar_inference/{stem}{_token(name)}__mechanism_drift",
        )
    )


#: The gated checks that score an arm functional of each declaring point row:
#: ``row -> (study, check, estimand)``. A check is ``primary/<scenario>/<published name>`` or
#: ``<family>/<cell>``.
POINT_SCORED: dict[str, tuple[tuple[str, str, str], ...]] = {
    "D10.outcome": tuple(
        (_COMPOSITE, check, estimand)
        for check, estimand in (
            *((f"primary/binary_observational_mar/{name}", name) for name in _TWO_ARM),
            *_corrected("composite_observational_ate", "ate"),
        )
    ),
    "D10.outcome_treatment": tuple(
        (_COMPOSITE, check, estimand)
        for check, estimand in (
            *((f"primary/binary_mar_outcome_and_treatment/{name}", name) for name in _TWO_ARM),
            *_corrected("composite_binary_ate", "ate"),
            ("interval_calibration/ate__correctly_specified", "ate"),
        )
    ),
    "D10.three_arm": (
        *(
            (_COMPOSITE, check, estimand)
            for check, estimand in (
                *(
                    (f"primary/three_arm_mar_outcome_and_treatment/{name}", name)
                    for name in _THREE_ARM
                ),
                *_corrected("composite_three_arm_ate_low", "ate[low vs high]"),
                *_corrected("composite_three_arm_ate_mid", "ate[mid vs high]"),
            )
        ),
        *_guarded_pair(),
    ),
    "D10.tmle_outcome_treatment": (
        (_COMPOSITE, "primary/binary_mar_outcome_and_treatment/tmle_ate", "ate"),
        (_COMPOSITE, "ordinary_targeting/binary", "ate"),
        *_ordinary("binary_mar_outcome_and_treatment", "binary", _TWO_ARM),
    ),
    "D10.tmle_three_arm": (
        (
            _COMPOSITE,
            "primary/three_arm_mar_outcome_and_treatment/tmle_ate_mid",
            "ate[mid vs high]",
        ),
        (_COMPOSITE, "ordinary_targeting/three_arm", "ate[mid vs high]"),
        *_ordinary("three_arm_mar_outcome_and_treatment", "three_arm", (*_THREE_ARM, *_LOW_MID)),
    ),
    "T04": tuple(
        ("fold-targeted-cvtmle", check, "ate")
        for check in ("primary/binary/ate", "interval_calibration/correctly_specified")
    ),
    **{
        f"T53.stacked.{outcome}": (
            (
                "option-outcome-by-arm",
                f"interval_calibration/stacked_{outcome}__correctly_specified",
                "ate",
            ),
        )
        for outcome in ("binary", "bounded")
    },
    "T54.stacked": (
        (
            "option-treatment-adjustment",
            "interval_calibration/stacked__correctly_specified",
            "ate",
        ),
    ),
}
#: The red checks of a declared target, and the words of the limit that states the shortfall.
POINT_RED = {
    ("D10.three_arm", "primary/three_arm_mar_outcome_and_treatment/ey[high]"): "high-arm truth row"
}
#: The arm codes of the composite three-arm law, whose labels sort in this order.
_CODES = {"high": "0", "low": "1", "mid": "2"}
_STEMS: dict[str, TargetStatistic] = {
    "ey": "level",
    "ate": "difference",
    "rr": "risk_ratio",
    "or": "odds_ratio",
}


def _arm_target(estimand: str) -> Target:
    """The target of an arm functional's published name, a contrast against ``high`` or arm 0."""
    match = re.fullmatch(r"(ey|ate|rr|or)(\d?)(?:\[(\w+)(?: vs (\w+))?\])?", estimand)
    assert match is not None, estimand
    stem, code, first, second = match.groups()
    if first is not None:
        arms = tuple(_CODES[arm] for arm in (first, second) if arm)
    else:
        arms = (code,) if code else ("1", "0")
    return Target(_STEMS[stem], arms, None)


def _point_passes(slug: str, check: str) -> bool:
    """Whether a gated check of a point study passed in the committed artifacts."""
    family, _, cell = check.partition("/")
    if family == "primary":
        scenario, _, estimand = cell.partition("/")
        table = _artifact(slug, "performance-tests.csv")
        table = table[
            table["implementation"].str.startswith("cleverly")
            & (table["scenario"] == scenario)
            & (table["estimand"] == estimand)
        ]
    else:
        table = _artifact(slug, "properties.csv")
        table = table[(table["property"] == family) & (table["cell"] == cell)]
        assert table["role"].tolist() == ["positive"], (slug, check)
    assert len(table) == 1, (slug, check)
    return bool(table["passed"].item())


def _measured_arms(row: str) -> set[Target]:
    """The functionals of a point row whose every check passed or states its shortfall."""
    passed: dict[Target, bool] = {}
    for slug, check, estimand in POINT_SCORED[row]:
        target = _arm_target(estimand)
        fine = _point_passes(slug, check) or (row, check) in POINT_RED
        passed[target] = passed.get(target, True) and fine
    return {target for target, fine in passed.items() if fine}


def _undirected(target: Target) -> tuple[str, frozenset[Descriptor]]:
    return target.statistic, frozenset(target.regimens)


@pytest.mark.parametrize("row", sorted(POINT_SCORED))
def test_a_point_row_declares_exactly_what_its_studies_scored(row: str) -> None:
    declared = next(item for item in registered_rows() if item.id == row)
    assert declared.targets is not None
    assert {slug for slug, _, _ in POINT_SCORED[row]} == set(declared.evidence)
    assert all((item.visits, item.interval) == (None, "wald") for item in declared.targets)
    found = [_undirected(Target(item.statistic, item.regimens, None)) for item in declared.targets]
    assert len(found) == len(set(found))
    assert set(found) == {_undirected(target) for target in _measured_arms(row)}


def test_every_control_of_the_targets_study_passed() -> None:
    """The study declares no target of a law while one of the law's controls is red."""
    table = _artifact(_TARGETS, "properties.csv")
    controls = table[table["role"] == "control"]
    assert len(controls) == 45
    assert controls["passed"].all()


def test_a_red_point_check_is_pinned_and_stated() -> None:
    red = {
        (row, check)
        for row, checks in POINT_SCORED.items()
        for slug, check, _ in checks
        if not _point_passes(slug, check)
    }
    assert red == set(POINT_RED)
    limits = {row.id: " ".join(row.limits) for row in registered_rows()}
    for (row, _), words in POINT_RED.items():
        assert words in limits[row], row


@pytest.mark.parametrize("study", [_COMPOSITE, _TARGETS])
def test_every_primary_of_a_composite_study_is_placed_on_a_point_row(study: str) -> None:
    table = _artifact(study, "performance-tests.csv")
    table = table[table["implementation"].str.startswith("cleverly")]
    published = {
        f"primary/{scenario}/{estimand}"
        for scenario, estimand in zip(table["scenario"], table["estimand"], strict=True)
    }
    placed = [
        check
        for checks in POINT_SCORED.values()
        for slug, check, _ in checks
        if slug == study and check.startswith("primary/")
    ]
    assert sorted(placed) == sorted(published)


def test_every_gated_positive_of_the_targets_study_is_placed_on_a_point_row() -> None:
    table = _artifact(_TARGETS, "properties.csv")
    positive = table[table["role"] == "positive"]
    published = set(positive["property"] + "/" + positive["cell"])
    placed = {check for checks in POINT_SCORED.values() for slug, check, _ in checks}
    assert published <= placed


def test_the_published_names_read_as_the_targets_a_fit_maps() -> None:
    """The names above and the library's own map agree on every functional of both laws."""
    from cleverly._support import arm_targets
    from tests.studies import _composite_targets_law as law

    for scenario, names in ((law.BINARY, _TWO_ARM), (law.THREE_ARM, _THREE_ARM)):
        result = law.fit(law.draw(scenario, 600, 1), law.LAWS[scenario], "tables")
        mapped = arm_targets(result.data, result.config.reference_arm).targets
        assert {name: _arm_target(name) for name in names} == {name: mapped[name] for name in names}


def test_point_placements() -> None:
    from tests import point_targets as point

    rows = {r.id: r for r in registered_rows() if r.key.kind == "point"}
    point.verify(rows, point.placements(POINT_SCORED))


@pytest.mark.parametrize(
    "plant,message",
    [
        ("T52-P4", "T52.scaled_var.one_step.binary unmeasured family"),
        ("T55-ATT", "wrong citation"),
        ("drop", "dropped pass"),
        ("twice", "duplicate pass"),
        ("stale", "stale or missing exception"),
    ],
)
def test_point_inventory_rejects(plant: str, message: str) -> None:
    from tests import point_targets as point

    rows = {r.id: r for r in registered_rows() if r.key.kind == "point"}
    placed = point.placements(POINT_SCORED)
    exceptions = point.EXCEPTIONS.copy()
    if plant == "T52-P4":
        r = rows[point.STOP]
        rows[r.id] = replace(r, key=replace(r.key, family=r.key.family | {"P4"}))
    elif plant == "T55-ATT":
        r = rows["T55.stacked"]
        rows[r.id] = replace(
            r,
            cells=tuple(
                c.replace("atc_known_score_stacked", "att_known_score_in_sample") for c in r.cells
            ),
        )
    elif plant == "drop":
        placed.pop()
    elif plant == "twice":
        placed.append(placed[-1])
    else:
        exceptions["T13"] = ("X364", {"obsolete"})
    with pytest.raises(AssertionError, match=message):
        point.verify(rows, placed, exceptions)


@pytest.mark.parametrize(
    "key,row",
    [
        (("fold-targeted-cvtmle", "correctly_specified"), "T04"),
        (("policy-point-mtp", "classifier_route__correctly_specified"), "T22"),
        (("canonical-ctmle-selector", "correctly_specified"), "C01.greedy"),
    ],
)
def test_point_inventory_rejects_a_row_the_cells_fit_does_not_reach(
    key: tuple[str, str], row: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import point_targets as point

    rows = {r.id: r for r in registered_rows() if r.key.kind == "point"}
    placed = [*point.placements(POINT_SCORED), (key, row, False)]
    monkeypatch.delitem(point.UNLICENSED, key)
    with pytest.raises(AssertionError, match="wrong row"):
        point.verify(rows, placed)
