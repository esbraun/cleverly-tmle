"""The targets each support row declares, against the committed artifacts of its studies.

A longitudinal row lists the targets its studies measured
(:attr:`cleverly._support.SupportRow.targets`), and an estimate of any other target is
experimental. This module rebuilds that list from the artifacts. Each primary scenario and each
property cell below is mapped to the row its fit reaches. The estimand it scored becomes a
target through the plans that the study's own fit function resolves. A declaration passes when
a gated check of the row scored both ends of its visit range, and every scored primary must be
declared, so the two lists agree in both directions.

A plan reads as what it assigns through each visit. A rule that treats everyone first is the
always plan at visit 1, and ``stay`` of ``hazard-multinode``, which draws its first treatment,
is a stochastic policy there.
"""

from __future__ import annotations

import functools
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
from tests.documents import ROOT
from tests.studies.evidence.registry import registered
from tests.studies.support_cases import CASES, resolved_plans

ROWS = {row.id: row for row in LONGITUDINAL_ROWS}
DECLARED = {row.id: row for row in LONGITUDINAL_ROWS if row.targets is not None}
CURVES = frozenset({"survival", "competing", "repeated"})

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
        for scenario in ("or1_qcorrect", "or10_qcorrect", "or15_qcorrect", "s2_or15_qcorrect")
    ),
    "G50.cross_fitted": (("survival-ctmle", "or10_qcorrect_crossfit"),),
    "G51.estimated": (("survival-dr-tmle", "both_1k"), ("survival-dr-tmle", "both_16k")),
    "G51.declared": (("survival-dr-tmle", "known_1k"), ("survival-dr-tmle", "known_16k")),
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

#: The gated checks that read red, whose rows must state the shortfall: the words that state it.
RED: dict[tuple[str, str], str] = {
    ("G15", _CALIBRATION.format("weighted_t5")): "finite-sample shortfall",
    ("G34.competing", _CALIBRATION.format("competing_contrast_x2_h3")): (
        "X19-competing-calibration"
    ),
    ("G68", "ate_regimen[always vs never @ t=3]"): "coverage",
    ("G68", "ate_regimen[always vs never @ t=5]"): "coverage",
    ("G68", "risk_regimen[always @ t=5]"): "coverage",
}

#: Rows whose studies report points alone, so their primaries scored no interval.
POINT_ROWS = frozenset({"G50.in_sample", "G50.cross_fitted"})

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
    **dict.fromkeys(
        (row for row in CELLS if row.startswith("G65.")),
        ("a known policy that treats with probability 0.7",),
    ),
}

#: The end-of-study regimen rows that do not declare their targets yet, so nothing checks the
#: target of their estimates. A new row of that kind declares its targets instead of joining.
_UNDECLARED = """
    G01 G02 G03 G04 G05.cross_fitted G05.in_sample G06 G07 G08.in_sample G08.cross_fitted
    G10.continuous G10.continuous_cross_fitted G10.categorical G10.rr_tilt
    G10.continuous_atoms G21 G23.in_sample G23.cross_fitted G24.mtp.in_sample
    G24.mtp.in_sample_atoms G24.mtp.cross_fitted G24.policy.in_sample
    G24.policy.cross_fitted G25 G26.clusters_200 G26.clusters_20 G33.cross_fitted
    G33.in_sample G33.known G33.two_nodes G34.in_sample G34.cross_fitted G34.weighted
    G34.clustered G28.d2.gcomp G28.d2.ipw.hajek G28.d2.ipw.horvitz_thompson G28.g.gcomp
    G28.g.ipw.hajek G28.g.ipw.horvitz_thompson G29.g1 G29.g2_g5 G29.g4 G42.two_nodes
    G42.three_nodes G42.categorical G42.dose G42.weighted G42.clustered G42.repeated
    G35.density G35.classifier G36.density G36.classifier G39.ltmle.tau2 G39.sdr.tau2
    G39.ltmle.tau3 G39.sdr.tau3 G39.ltmle.tau3_cross_fitted G39.sdr.tau3_cross_fitted
    G39.ltmle.tau3_revenue G39.ltmle.tau5 G39.sdr.tau5 G39.ltmle.tau3_cross_fitted_censored
    G39.sdr.tau3_cross_fitted_censored G40.tau2 G40.tau3 G40.tau5 G41.ltmle G41.sdr
    G41.ltmle_cross_fitted G41.ltmle_cross_fitted_classifier G41.ltmle_atoms
    G41.ltmle_cross_fitted_atoms G41.ltmle_cross_fitted_fitted
    G41.ltmle_cross_fitted_stopping G41.ltmle_repeated_classifier G44.law_d.tmle
    G44.law_d.sdr G44.law_c G44.law_i G43.cross_fitted G43.complete G46.tmle.binary_k3
    G46.tmle.binary_k4 G46.tmle.binary_k5 G46.tmle.categorical_k3 G46.tmle.categorical_k4
    G46.tmle.categorical_k5 G46.tmle.categorical_k5_crossfit G46.sdr.sdr_binary_k3
    G46.sdr.sdr_binary_k4 G46.sdr.sdr_binary_k5 G46.sdr.sdr_categorical_k5
    G46.sdr.sdr_categorical_k5_crossfit G46.sdr.sdr_categorical_k3
    G46.sdr.sdr_categorical_k4 G46.tmle.categorical_k5_learned
    G46.sdr.sdr_categorical_k5_learned G47 G47.three_node G64 G67.linearized_in_sample_brr
    G67.linearized_in_sample_jkn G67.refit_in_sample_brr G67.refit_in_sample_jkn
    G55.scaled_var.end_of_study G55.sample_size.end_of_study G56.ltmle.in_sample
    G56.ltmle.cross_fitted G56.sdr.in_sample G56.sdr.cross_fitted G57 RZ04 RZ05
"""
UNDECLARED = frozenset(_UNDECLARED.split())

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
#: The separable arms of the study, whose plans no :class:`Plan` holds: relapse then death.
_SEPARABLE = {"sep10": "separable(1,0;first=1)", "sep01": "separable(0,1;first=1)"}


@functools.cache
def _artifact(slug: str, name: str) -> pd.DataFrame:
    record = next(item for item in registered() if item.slug == slug)
    return pd.read_csv(record.artifacts / name)


@functools.cache
def _plans(row: str) -> tuple[dict[str, tuple[Descriptor, ...]], tuple[str, ...], int]:
    """The descriptors by label, the causes and the visits of the study fit of a row."""
    case = next(case for case in CASES if case.row == row)
    data, plans = resolved_plans(case)
    found = {plan.label: plan_descriptors(plan, data) for plan in plans}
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


def _scored(row: str) -> list[tuple[Target, TargetInterval, str, bool]]:
    """Every check of a row: its target, its interval, its name and whether it passed."""
    found: list[tuple[Target, TargetInterval, str, bool]] = []
    primary: TargetInterval = "point" if row in POINT_ROWS else "wald"
    for slug, scenario in PRIMARIES.get(row, ()):
        table = _artifact(slug, "performance-tests.csv")
        table = table[
            (table["scenario"] == scenario) & table["implementation"].str.startswith("cleverly")
        ]
        assert len(table), (slug, scenario)
        for estimand, passed in zip(table["estimand"], table["passed"], strict=True):
            found.append((_target(row, estimand), primary, estimand, bool(passed)))
    for slug, name, estimand, interval in CELLS.get(row, ()):
        table = _artifact(slug, "properties.csv")
        family, cell = name.split("/")
        table = table[(table["property"] == family) & (table["cell"] == cell)]
        assert len(table) == 1 and table["role"].item() == "positive", (slug, name)
        found.append((_target(row, estimand), interval, name, bool(table["passed"].item())))
    return found


def _unscored(row: SupportRow) -> list[MeasuredTarget]:
    """The declared targets with an end visit, a cause or an interval no check scored."""
    assert row.targets is not None
    scored = {(target, interval) for target, interval, _, _ in _scored(row.id)}
    return [
        item
        for item in row.targets
        if not all(
            (Target(item.statistic, item.regimens, visit, cause), item.interval) in scored
            for visit in item.visits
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


def test_a_red_check_supports_a_target_only_where_the_row_states_its_shortfall() -> None:
    red = {(row, name) for row in DECLARED for _, _, name, passed in _scored(row) if not passed}
    assert red == set(RED)
    for (row, _), words in RED.items():
        stated = " ".join((*ROWS[row].limits, *(text for _, text in ROWS[row].shortfalls)))
        assert words in stated, row


def test_every_curve_row_declares_its_targets_and_the_others_are_pinned() -> None:
    regimens = {row.id: row for row in LONGITUDINAL_ROWS if "regimens" in row.key.family}
    curves = {name for name, row in regimens.items() if CURVES & row.key.family}
    assert set(DECLARED) == curves | {"G14.end_of_study"}
    assert set(regimens) - set(DECLARED) == UNDECLARED
    assert all(row.targets is None for row in registered_rows() if row.id not in DECLARED)


def test_a_row_that_measured_a_class_of_plans_names_the_member_studied() -> None:
    classes = {"rule", "stochastic", "mtp"}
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


def test_the_reference_table_places_every_declaring_row_once() -> None:
    """``longitudinal-tmle.md`` groups the declaring rows; a bare id stands for its variants."""
    page = (ROOT / "docs/technical-reference/longitudinal-tmle.md").read_text(encoding="utf-8")
    section = page.split("## Which estimates a support row covers\n")[1].split("\n## ")[0]
    table = section.split("| what the study scored | rows |\n")[1].split("\n\n")[0]
    named = re.findall(r"`(G[\w.]+)`", table)
    placed = [
        row
        for name in named
        for row in DECLARED
        if row == name or (name not in DECLARED and row.startswith(f"{name}."))
    ]
    assert sorted(placed) == sorted(DECLARED)
