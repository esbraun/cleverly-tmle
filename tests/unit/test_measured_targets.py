"""An estimate reads supported only where its row's studies measured its own target.

The fits are the studies' own, taken from :data:`tests.studies.support_cases.CASES` with their
seeds, learners and options, and refitted here with other plans, visits or bounds. The names
each row should support are written out, so nothing here reads the declarations it tests.
``test_measured_target_inventory.py`` checks the declarations against the committed artifacts.

The last class turns each part of the rule off in turn. Every mutation must move a label that
these tests pin, so no part of the rule can be dropped unseen.
"""

from __future__ import annotations

import copy
import functools
import re
import warnings
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import cleverly
from cleverly import _support, _support_rows
from cleverly._support import FLOOR_OPENING, MeasuredTarget, Support, Target, qualify_target
from cleverly._support_rows import LONGITUDINAL_ROWS
from cleverly.inference import results as results_module
from cleverly.interventions import Incremental, RiskRatioTilt, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen, Separable
from cleverly.longitudinal import _target_descriptors as descriptors_module
from cleverly.longitudinal import estimator as estimator_module
from cleverly.longitudinal._target_descriptors import UNRECOGNIZED, plan_descriptors
from cleverly.longitudinal.regimen import resolve_plans
from cleverly.sensitivity.evalue import evalue
from cleverly.validation.longitudinal import _fitted_scores
from cleverly.validation.score import DEFAULT_TOLERANCE
from tests import end_of_study_targets as end
from tests.studies import _isotonic_binding_law as isotonic_law
from tests.studies import canonical_mtp_tuning as tuning_study
from tests.studies import canonical_mtp_tuning_extensions as tuning_extensions
from tests.studies import mtp_tuning_properties as tuning_properties
from tests.studies import outcome_floor_targeting
from tests.studies.support_cases import CASES, resolved_plans, study_fit

# The shared fits run once per worker, so one worker takes the module.
pytestmark = [
    pytest.mark.usefixtures("module_without_sparse_arm_label", "module_without_longitudinal_width"),
    pytest.mark.xdist_group("measured_targets"),
]

Change = Callable[[Any], Any]


@functools.cache
def _declared(row: str) -> tuple[Any, Any, dict[str, Any]]:
    """The study's fit of ``row``, or of ``row/cell`` for a row whose first case is another one."""
    name, _, cell = row.partition("/")
    return study_fit(
        next(case for case in CASES if case.row == name and case.cell.startswith(cell))
    )


def _fit(row: str, *, rows: int | None = None, **changes: Any) -> Any:
    """The study's fit of ``row``, on its first ``rows`` rows, with estimator attributes changed."""
    estimator, data, settings = _declared(row)
    estimator = copy.copy(estimator)
    for name, value in changes.items():
        assert hasattr(estimator, name), name
        setattr(estimator, name, value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data if rows is None else data.iloc[:rows], **settings)


@functools.cache
def _study(row: str) -> Any:
    return _fit(row)


@functools.cache
def _bootstrapped() -> Any:
    """G11.nodes4 with the 200 percentile refits its cells ran."""
    return _fit("G11.nodes4", n_bootstrap=200)


def _row_targets(row: str) -> tuple[MeasuredTarget, ...]:
    return next(item for item in LONGITUDINAL_ROWS if item.id == row).targets or ()


def _supported(result: Any) -> set[str]:
    return {
        name for name, estimate in result.estimates.items() if estimate.support.label == "supported"
    }


def _risk(label: str, *visits: int) -> set[str]:
    return {f"risk_regimen[{label} @ t={visit}]" for visit in visits}


def _difference(label: str, reference: str, *visits: int) -> set[str]:
    return {f"ate_regimen[{label} vs {reference} @ t={visit}]" for visit in visits}


#: What each study fit supports, by row. Every other name it reports is experimental.
SUPPORTED: dict[str, set[str]] = {
    "G15": _difference("arm1", "arm0", 5),
    "G31.weighted": _difference("arm1", "arm0", 5),
    "G31.weighted_per_horizon": _difference("arm1", "arm0", 5),
    "G32.survival_per_horizon": _difference("arm1", "arm0", 5),
    "G31.competing": {"ate_regimen[arm1 vs arm0, death @ t=4]"},
    "G32.competing": {"ate_regimen[arm1 vs arm0, death @ t=4]"},
    "G24.competing": {"ate_regimen[always vs never, death @ t=2]"},
    "G11.nodes4": set(),
    "G12.nodes4": set(),
    "G14.three_arm": _difference("arm2", "arm0", 3),
    "G14.continuous_time": _difference("arm1", "arm0", 4),
    "G14.end_of_study": {"ate_regimen[arm1 vs arm0]"},
    "G24.survival.cross_fitted": _difference("always", "never", 2),
    "G31.three_arm": _difference("rule", "arm0", 3) | _difference("policy", "arm0", 3),
    "G31.isotonic": _risk("never", 1) | _risk("always", 2),
    "G29.g3": {
        "cif_regimen[treat_all_4, relapse @ t=2]",
        "cif_regimen[treat_all_4, relapse @ t=4]",
        "cif_regimen[treat_all_4, death @ t=4]",
        "ate_regimen[treat_all_4 vs treat_none_4, relapse @ t=4]",
    },
    "G34.competing": {"ate_regimen[odds x2 vs natural course, event @ t=3]"},
    "G61.cross_fitted": _risk("shift", 5) | _difference("shift", "natural", 5),
    "G63.held.cross_fitted": _risk("always", 5) | _difference("always", "never", 5),
    "G63.multinode.cross_fitted": _difference("always", "never", 3)
    | _difference("policy", "never", 3),
    "G65.one_step.in_sample": _risk("always", 3) | _risk("policy", 3),
}

#: The study fits whose every estimate stays supported, with the number they report. The rows
#: that license a band are here, since a band is supported only when its members are.
CONTROLS = {
    "G11": 10,
    "G13.in_sample": 20,
    "G14.survival": 15,
    "G27": 15,
    "G30.survival": 15,
    "G31.survival": 15,
    "G32.survival": 15,
    "G44.law_s": 9,
    "G61.levels": 15,
    "G62.three_node": 27,
    "G63.held.mtp": 15,
    "G63.multinode.in_sample": 21,
}


def _level(*labels: str) -> set[str]:
    return {f"ey_regimen[{label}]" for label in labels}


def _versus(reference: str, *labels: str) -> set[str]:
    return {f"ate_regimen[{label} vs {reference}]" for label in labels}


#: The same for the rows of an outcome measured once.
END_OF_STUDY: dict[str, set[str]] = {
    "G08.cross_fitted/crossfit": _level("low") | _versus("low", "mix"),
    "G24.policy.cross_fitted": _versus("low", "mix"),
    "G25": _versus("never", "always"),
    "G29.g1": _level("treat_all", "treat_none", "rule", "odds x2")
    | _versus("treat_none", "treat_all"),
    "G29.g4": _level("shift_half", "dose_half", "rule_dose")
    | _versus("natural course", "shift_half"),
    "G34.weighted": _versus("natural course", "odds x0.5"),
}

#: The end-of-study fits whose every estimate stays supported, with the number they report.
END_OF_STUDY_CONTROLS = {
    "G01": 5,
    "G10.continuous": 7,
    "G10.rr_tilt": 3,
    "G23.in_sample": 5,
    "G33.cross_fitted": 5,
    "G39.ltmle.tau2": 5,
    "G41.ltmle": 1,
    "G41.ltmle_cross_fitted_classifier": 1,
    "G44.law_c": 3,
    "G56.ltmle.in_sample": 1,
}
SUPPORTED |= END_OF_STUDY
CONTROLS |= END_OF_STUDY_CONTROLS


def _check_target_labels(result: Any, row: str, expected: set[str]) -> None:
    """Check the whole measured set first, then the exact exceptions in the display."""
    flags = {
        "G29.g1": {"ate_regimen[rule vs treat_none]", "ate_regimen[odds x2 vs treat_none]"},
        "G63.multinode.cross_fitted": _difference("policy", "never", 3)
        | _difference("rule", "never", 3),
        "G63.multinode.in_sample": _difference("policy", "never", 3)
        | _difference("rule", "never", 3),
    }.get(row, set())
    assert {n for n, e in result.estimates.items() if e._flag} == flags
    ordinary = {n for n, e in result.estimates.items() if e.support._ordinary.label == "supported"}
    assert ordinary == expected
    assert _supported(result) == expected - flags
    for name in flags:
        estimate = result[name]
        assert estimate.support.label == "experimental"
        assert estimate._added > 0 and estimate._flag in estimate.support.reason


class TestStudyFits:
    @pytest.mark.parametrize("row", sorted(SUPPORTED))
    def test_only_the_measured_targets_read_supported(self, row: str) -> None:
        result = _study(row)
        assert SUPPORTED[row] <= set(result.estimates)
        _check_target_labels(result, row, SUPPORTED[row])
        name_of_row = row.partition("/")[0]
        for name in set(result.estimates) - SUPPORTED[row]:
            support = result[name].support
            found = (support.label, support.row, support.evidence)
            assert found == ("experimental", name_of_row, ())
            assert support.reason.startswith(f"Row {name_of_row} "), support.reason
            ordinary = support._ordinary
            assert ordinary.row_record is not None and ordinary.row_record.label == "supported"
            assert support.row_record is not None
            assert support.row_record.label == (
                "experimental" if result[name]._flag else "supported"
            )

    @pytest.mark.parametrize("row", sorted(CONTROLS))
    def test_a_fully_measured_curve_keeps_every_label(self, row: str) -> None:
        result = _study(row)
        assert len(result.estimates) == CONTROLS[row]
        _check_target_labels(result, row, set(result.estimates))

    @pytest.mark.parametrize("row", ["G11", "G13.in_sample", "G27", "G62.three_node"])
    def test_a_measured_band_keeps_its_support(self, row: str) -> None:
        bands = _fit(row, simultaneous=True).simultaneous
        assert bands.support.label == "supported"

    def test_the_reason_names_what_the_row_measured(self) -> None:
        reasons = {
            "G15": "Row G15 measured only the difference between static arms 1 and 0 at visit 5, "
            "not this estimate.",
            "G31.competing": "Row G31.competing measured only the difference between static arms "
            "1 and 0 for the second cause at visit 4, not this estimate.",
            "G61.cross_fitted": "Row G61.cross_fitted measured only the level of the studied "
            "modified treatment policy at visit 5 and the difference between the studied modified "
            "treatment policy and the natural course at visit 5, not this estimate.",
        }
        for row, sentence in reasons.items():
            result = _study(row)
            found = {result[name].support.reason for name in result.estimates} - {
                result[name].support.reason for name in SUPPORTED[row]
            }
            assert len(found) == 1 and found.pop().startswith(sentence)

    @pytest.mark.parametrize("row", ["G15", "G11.nodes4", "G61.cross_fitted", "G31.competing"])
    def test_the_check_moves_no_number(self, row: str, monkeypatch: pytest.MonkeyPatch) -> None:
        checked = _fit(row, simultaneous=True)
        monkeypatch.setattr(estimator_module, "qualify_target", lambda record, *_: record)
        plain = _fit(row, simultaneous=True)
        assert _supported(plain) == set(plain.estimates) != _supported(checked)
        for name, estimate in checked.estimates.items():
            other = plain[name]
            assert (estimate.psi, estimate.std_error, estimate.ci, estimate.pvalue) == (
                other.psi,
                other.std_error,
                other.ci,
                other.pvalue,
            )
            assert np.array_equal(estimate.influence_curve, other.influence_curve)
            assert estimate.inference == other.inference
        assert checked.simultaneous.bands == plain.simultaneous.bands


class TestEndOfStudyIntervals:
    """The interval of an estimate is a part of its target."""

    def test_a_row_without_an_interval_supports_the_scored_point(self) -> None:
        """One percentile cell of the row passed and one failed, so it licenses points alone."""
        result = _fit("G05.in_sample", n_bootstrap=0)
        assert result.estimates and _supported(result) == set()
        support = Support("supported", "", evidence=("x",), row="G05.in_sample")
        labels = {
            regimens: qualify_target(support, Target(statistic, regimens, 2), "point").label
            for statistic, regimens in (
                ("level", ("1",)),
                ("level", ("0",)),
                ("difference", ("1", "0")),
            )
        }
        assert labels == {
            ("1",): "supported",
            ("0",): "experimental",
            ("1", "0"): "experimental",
        }

    @pytest.mark.parametrize("engine", ["tmle", "sdr"])
    def test_a_row_whose_one_cell_is_a_control_supports_nothing(self, engine: str) -> None:
        stem = "categorical_k5_learned"
        row = f"G46.{engine}.{'sdr_' if engine == 'sdr' else ''}{stem}"
        assert next(item for item in LONGITUDINAL_ROWS if item.id == row).targets == ()
        result = _fit(row, rows=1000)
        assert result.estimates and _supported(result) == set()
        # A withheld interval would leave the point, which no cell of the row measured either.
        support = Support("supported", "", evidence=("x",), row=row)
        checked = qualify_target(support, Target("level", ("stochastic",), 5), "point")
        assert checked.label == "experimental"
        assert checked.reason.startswith(f"Row {row} did not measure this estimate.")

    def test_the_policy_weighted_interval_is_supported_where_a_cell_scored_it(self) -> None:
        plain = _study("G10.continuous")
        weighted = _fit("G10.continuous", variance="policy_weighted")
        assert _supported(plain) == set(plain.estimates)
        # Both cells scored a policy that shifts at the two nodes, so one that starts at the
        # second node, whose first node is the natural course, has no cell.
        later = {name for name in weighted.estimates if "scale at 2" in name}
        assert len(later) == 2 and _supported(weighted) == set(weighted.estimates) - later
        assert "policy-weighted interval of" in weighted["ey_regimen[scale at 2]"].support.reason
        assert weighted["ey_regimen[natural]"].support.label == "supported"

    def test_a_ratio_is_supported_where_a_cell_scored_it(self) -> None:
        names = ("ey_regimen[always]", "ey_regimen[never]")
        assert _study("G01").ratio(*names).support.label == "supported"
        assert _study("G01").ratio(*names, kind="or").support.label == "supported"
        assert _study("G02").ratio(*names).support.label == "experimental"


class TestMeasuredBands:
    """A band whose own cell passed keeps its support where a member has no cell."""

    ROW = "G23.cross_fitted/six_regimens"

    @pytest.mark.parametrize(
        ("row", "cell"),
        [
            ("G23.cross_fitted", "six_regimens"),
            ("G46.tmle.binary_k5", "k5__simultaneous_band"),
            ("G46.tmle.categorical_k5", "k5__simultaneous_band"),
        ],
    )
    def test_a_measured_set_is_the_studys_own(self, row: str, cell: str) -> None:
        """The set holds each level of the band fit and each difference from its reference."""
        case = next(item for item in CASES if (item.row, item.cell) == (row, cell))
        estimator, _, _ = study_fit(case)
        data, plans = resolved_plans(case)
        found = {plan.label: plan_descriptors(plan, data)[-1] for plan in plans}
        reference = found.pop(estimator.reference or plans[0].label)
        visit = data.n_times
        members = {Target("level", (reference,), visit)}
        for plan in found.values():
            members |= {
                Target("level", (plan,), visit),
                Target("difference", (plan, reference), visit),
            }
        declared = next(item for item in LONGITUDINAL_ROWS if item.id == row).measured_bands
        assert declared == (frozenset(members),)

    def test_every_measured_set_is_checked(self) -> None:
        rows = {row.id for row in LONGITUDINAL_ROWS if row.measured_bands}
        assert rows == {"G23.cross_fitted", "G46.tmle.binary_k5", "G46.tmle.categorical_k5"}

    def test_the_exemption_reads_the_whole_set_and_no_member(self) -> None:
        result = _study(self.ROW)
        assert result.simultaneous.support.label == "supported"
        assert set(result.estimates) - _supported(result) == _level("early") | _versus(
            "never", "early"
        )
        fewer = _fit(self.ROW, regimens=_early())
        assert fewer.simultaneous.support.label == "experimental"


def _early() -> dict[str, Any]:
    """Two plans of the measured band, whose set no cell scored."""
    estimator, _, _ = _declared(TestMeasuredBands.ROW)
    return {name: estimator.regimens[name] for name in ("never", "early")}


class TestTuners:
    def test_the_studied_tuners_are_those_of_the_rows_cells(self) -> None:
        """Every scored cell of a tuned row, by the study's own configuration of it."""
        words = {
            "dose_quantile": "quantile",
            "law_q": "quantile",
            "quantile": "quantile",
            "quantile_regression": "regression",
            "regression": "regression",
        }
        cells = {label: item[:2] for label, item in tuning_properties.CELLS.items()} | {
            label: (item.node2, item.target)
            for label, item in tuning_extensions.CELLS.items()
            if item.node2 != "fitted"
        }
        found: dict[str, set[tuple[str, str]]] = {"G41.sdr": {("population", "quantile")}}
        for label, (kind, target) in cells.items():
            name = f"interval_calibration/{label}__correctly_specified"
            placed = [
                row for row, entries in end.CELLS.items() for _, cell, *_ in entries if cell == name
            ] + [row for _, pattern, row, _ in end.REPEATED if re.fullmatch(pattern, name)]
            assert len(placed) == 1, label
            found.setdefault(placed[0], set()).add((target, words[kind]))
        assert found == {row: set(pairs) for row, pairs in _support_rows.STUDIED_TUNERS.items()}

    def test_the_target_check_alone_tells_the_fold_average_apart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _every_tuner(monkeypatch)
        result = _fit(
            "G41.ltmle_cross_fitted_classifier", **_tuned("dose_quantile", "fold_average")
        )
        support = result["ey_regimen[tuned_cap, fold average]"].support
        assert support.label == "experimental" and "tuned cap" in support.reason

    def test_an_unstudied_tuner_is_named_in_the_reason(self) -> None:
        result = _fit("G41.sdr", **_tuned("quantile_regression", "population"))
        reason = result["ey_regimen[tuned_cap]"].support.reason
        assert "tunes its cap with a quantile regression for the population target" in reason
        kept = _fit("G41.ltmle", **_tuned("quantile_regression", "population"))
        assert kept["ey_regimen[tuned_cap]"].support.label == "supported"


def _constant_rule(label: str, code: int) -> DynamicRegimen:
    return DynamicRegimen(label, (lambda h: np.full(len(h), code, dtype=int),), rule_kind="known")


def _one_hot(code: int, arms: int) -> Stochastic:
    return Stochastic(
        lambda frame: np.tile(np.eye(arms)[code], (len(frame), 1)), "q", density_kind="known"
    )


class TestPlans:
    """A plan is what it assigns through a visit, not its label or its declaration."""

    def test_a_learned_plan_remains_recognized_without_a_support_row(self) -> None:
        from cleverly.longitudinal import LearnedRegimen
        from cleverly.longitudinal.learned import learned_plan
        from tests.unit.test_longitudinal_learned_regimen import fit

        result = fit()
        plan = learned_plan(LearnedRegimen(), result.data)
        assert plan_descriptors(plan, result.data) == ("learned", "learned")
        assert _supported(result) == set()

    def test_swapped_labels_do_not_move_the_supported_targets(self) -> None:
        swapped = _fit("G55.scaled_var.survival", regimens={"arm0": 1, "arm1": 0})
        assert _supported(swapped) == _risk("arm0", 5) | _difference("arm1", "arm0", 5)

    def test_a_reversed_difference_is_the_measured_one(self) -> None:
        reversed_ = _fit("G15", reference="arm1")
        assert _supported(reversed_) == _difference("arm0", "arm1", 5)

    @pytest.mark.parametrize(
        "arm", [1, _constant_rule("rule", 1), _one_hot(1, 3)], ids=["code", "rule", "one_hot"]
    )
    def test_a_constant_plan_is_the_code_it_assigns(self, arm: Any) -> None:
        result = _fit("G31.three_arm", regimens={"arm0": 0, "rule": arm})
        assert _supported(result) == set()

    def test_a_plan_no_study_scored_reads_supported_only_while_it_is_a_scored_one(self) -> None:
        result = _fit("G11", regimens={"never": 0, "stop": (1, 0), "start": (0, 1)})
        assert _supported(result) == (
            _risk("never", 1, 2)
            | _risk("stop", 1)
            | _risk("start", 1)
            | _difference("stop", "never", 1)
        )

    def test_a_studied_rule_reads_as_the_always_plan_before_it_branches(self) -> None:
        plans = _study("G11")._targets()
        label = "treat then continue if l2 positive"
        assert plans[f"risk_regimen[{label} @ t=1]"] == Target("level", ("1",), 1)
        assert plans[f"ate_regimen[{label} vs never @ t=2]"] == Target(
            "difference", ("rule", "0"), 2
        )

    def test_a_drawn_plan_then_kept_names_its_nodes(self) -> None:
        targets = _study("G62.three_node")._targets()
        assert [targets[f"risk_regimen[stay @ t={t}]"].regimens for t in (1, 2, 3)] == [
            ("stochastic",),
            (("stochastic", "rule"),),
            (("stochastic", "rule", "rule"),),
        ]

    def test_a_node_reads_the_rows_still_in_the_study(self) -> None:
        """A rule that treats every row at risk is the always plan, whatever filler the rest hold."""

        def treat_at_risk(history: Any) -> np.ndarray:
            return np.isfinite(np.asarray(history["L2"], dtype=float)).astype(int)

        result = _study("G11")
        data = result.data
        rule = DynamicRegimen("rule", (1, treat_at_risk), rule_kind="known")
        (plan,) = resolve_plans((rule,), data)
        at_risk = data.uncensored_through(1) & data.event_free_through(1)
        assert set(plan.values[at_risk, 1]) == {1.0}
        assert set(plan.values[~at_risk, 1]) != {1.0}
        assert plan_descriptors(plan, data) == ("1", "1")

    def test_a_tuned_or_risk_ratio_tilted_node_matches_no_curve_declaration(self) -> None:
        """The support key or a refusal stops these fits first; the descriptor does not rely on it."""
        data = _study("G11").data
        plain = DynamicRegimen("plain", (1, 1), rule_kind="known")
        tilted = DynamicRegimen("tilted", (1, RiskRatioTilt(0.5)))
        kept, tilt = resolve_plans((plain, tilted), data)
        assert plan_descriptors(kept, data) == ("1", "1")
        assert plan_descriptors(tilt, data) == ("1", ("1", "rr0.5"))
        tuned = replace(kept, tuning=(SimpleNamespace(time=2, component=None),))
        assert plan_descriptors(tuned, data) == ("1", ("1", "tuned"))
        component = replace(kept, tuning=(SimpleNamespace(time=2, component="dose"),))
        assert plan_descriptors(component, data) == ("1", ("1", UNRECOGNIZED))
        for plan in ("rr0.5", "tuned", UNRECOGNIZED, "mtp"):
            target = Target("level", (("1", plan),), 2)
            assert not any(item.covers(target, "wald") for item in _row_targets("G11"))

    def test_a_dose_that_changes_by_node_is_no_studied_dose(self) -> None:
        plans = {"held": (1.0,) * 3, "raised": (0.5, 0.5, 1.0)}
        result = _fit("G29.g4", regimens=plans, reference="held")
        targets = result._targets()
        assert targets["ey_regimen[held]"].regimens == ("dose",)
        assert targets["ey_regimen[raised]"].regimens == (("dose", "dose", "dose"),)
        assert _supported(result) == _level("held")

    def test_a_loaded_simulated_fit_keeps_its_rule(self, tmp_path: Any) -> None:
        result = _study("G29.g1")
        result.save(tmp_path / "fit.pkl")
        loaded = cleverly.load(tmp_path / "fit.pkl")
        assert loaded._targets()["ey_regimen[rule]"] == Target("level", ("rule",), 3)
        assert _supported(loaded) == _supported(result)

    @pytest.mark.parametrize(
        ("regimen", "words"),
        [
            ("learned", "the fit's own learned regimen"),
            ("tuned", "the policy with a tuned cap"),
            ("tuned_fold_average", "the fold average of the policy with a tuned cap"),
            ("fitted_fold_average", "the fold average of the fitted policy"),
            ("dose", "the studied fixed dose"),
            ("dose_rule", "the studied dose rule"),
            ("rr0.25", "the risk-ratio tilt 0.25"),
            (("1", "2"), "the plan (arm 1, then arm 2)"),
            (("0", "stochastic"), "the plan (arm 0, then the studied stochastic policy)"),
        ],
    )
    def test_a_reason_names_each_kind_of_plan(self, regimen: Any, words: str) -> None:
        assert _support._regimen_text(regimen) == words

    def test_a_held_node_is_never_read(self) -> None:
        result = _study("G15")
        plan = next(p for p in result.repeats[0].replay_recipe.plans if p.label == "arm1")
        assert (result.data.n_decisions, result.data.n_times) == (1, 5)
        assert plan_descriptors(plan, result.data) == ("1",) * 5

    def test_an_unscored_separable_arm_is_experimental(self) -> None:
        def arm(relapse: int, death: int) -> Separable:
            return Separable(arms={"relapse": relapse, "death": death}, first="death")

        study = _study("G49.in_sample")
        assert set(study.estimates) - _supported(study) == {"ate_regimen[sep10 vs a0, death @ t=1]"}
        other = _fit("G49.in_sample", regimens={"a0": 0, "a1": 1, "sep21": arm(2, 1)})
        assert _supported(other) == {name for name in other.estimates if "sep21" not in name}

    def test_a_tilt_is_supported_at_its_scored_factors_only(self) -> None:
        natural = (Incremental(1.0, name="natural"),) * 3

        def tilt(*factors: float) -> tuple[Incremental, ...]:
            return tuple(Incremental(factor) for factor in factors)

        result = _fit(
            "G34.survival.in_sample",
            rows=4000,
            horizons=None,
            reference="natural",
            regimens={
                "natural": natural,
                "x2": tilt(2.0, 2.0, 2.0),
                "x1.5": tilt(1.5, 1.5, 1.5),
                "mixed": tilt(2.0, 0.5, 2.0),
                "mapping": (Incremental({1: 4.0, 0: 2.0}),) * 3,
            },
        )
        visits = (1, 2, 3)
        assert _supported(result) == (
            _risk("natural", *visits)
            | _risk("x2", *visits)
            | _risk("mapping", *visits)
            | _risk("mixed", 1)
            | _difference("x2", "natural", *visits)
            | _difference("mapping", "natural", *visits)
            | _difference("mixed", "natural", 1)
        )

    def test_a_subset_of_visits_keeps_each_visits_own_label(self) -> None:
        result = _fit("G15", horizons=[2, 5])
        assert len(result.estimates) == 6
        assert _supported(result) == _difference("arm1", "arm0", 5)

    def test_the_cause_is_its_position_in_the_data(self) -> None:
        estimator, data, settings = _declared("G24.competing")
        outcome = settings["outcome"]
        swapped = {**settings, "outcome": dict(reversed(outcome.items()))}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = copy.copy(estimator).fit(data, **swapped)
        assert list(outcome) == ["relapse", "death"]
        assert _supported(result) == {"ate_regimen[always vs never, relapse @ t=2]"}


class TestDerivedEstimates:
    @pytest.mark.parametrize("row", ["G11.nodes4", "G12.nodes4"])
    def test_a_restricted_mean_keeps_its_own_calibration(self, row: str) -> None:
        result = _study(row)
        assert result.rmst("always", 5).support.label == "supported"
        assert result.rmst("always", 5, versus="never").support.label == "supported"
        assert result.rmst("never", 5).support.label == "experimental"

    def test_only_the_measured_ratios_read_supported(self) -> None:
        def label(row: str, visit: int = 4, **settings: Any) -> str:
            names = [f"risk_regimen[{arm} @ t={visit}]" for arm in ("always", "never")]
            return str(_study(row).ratio(*names, **settings).support.label)

        assert label("G11.nodes4") == label("G11.nodes4", view="survival") == "supported"
        assert label("G11.nodes4", kind="or") == label("G11.nodes4", 3) == "experimental"
        assert label("G12.nodes4") == "experimental"
        # The reversed ratio flips the sign of the log ratio and of its curve: the same evidence.
        never, always = (f"risk_regimen[{arm} @ t=4]" for arm in ("never", "always"))
        for settings, expected in (
            ({}, "supported"),
            ({"view": "survival"}, "supported"),
            ({"kind": "or"}, "experimental"),
        ):
            backwards = _study("G11.nodes4").ratio(never, always, **settings)
            assert backwards.support.label == expected
        across = _study("G11.nodes4").ratio(
            "risk_regimen[always @ t=4]", "risk_regimen[never @ t=3]"
        )
        assert across.support.label == "experimental"

    def test_the_evalue_reads_the_label_of_its_ratio(self) -> None:
        """No row of a held design measured a ratio, so the E-value of a measured curve is not."""
        result = _study("G14.survival")
        pair = ("risk_regimen[arm1 @ t=5]", "risk_regimen[arm0 @ t=5]")
        ratio, found = result.ratio(*pair), evalue(result, pair)
        assert found.support == ratio.support and ratio.support.label == "experimental"

    def test_a_contrast_is_experimental_even_where_it_rebuilds_a_measured_difference(self) -> None:
        names = ["risk_regimen[arm1 @ t=5]", "risk_regimen[arm0 @ t=5]"]
        rebuilt = _study("G15").contrast(lambda x: x[0] - x[1], names)
        assert rebuilt.support.label == "experimental"

    def test_the_levels_a_contrast_records_are_checked_as_levels(self) -> None:
        contrast = _study("G15")["ate_regimen[arm1 vs arm0 @ t=5]"]
        assert contrast.support.label == "supported"
        assert [level.support.label for level in contrast.components] == ["experimental"] * 2

    def test_the_percentile_intervals_have_their_own_targets(self) -> None:
        result = _bootstrapped()
        supported = {
            name
            for name, estimate in result.estimates.items()
            if estimate.bootstrap.support.label == "supported"
        }
        assert supported == _risk("always", 2, 3, 4)
        assert _supported(result) == set()
        assert result.rmst("always", 5).bootstrap.support.label == "supported"
        ratio = result.ratio("risk_regimen[always @ t=4]", "risk_regimen[never @ t=4]")
        assert (ratio.support.label, ratio.bootstrap.support.label) == (
            "supported",
            "experimental",
        )

    def test_a_contrast_of_measured_percentile_risks_is_experimental(self) -> None:
        names = ["risk_regimen[always @ t=2]", "risk_regimen[always @ t=4]"]
        change = _bootstrapped().contrast(lambda x: x[1] - x[0], names)
        assert change.bootstrap.support.label == "experimental"

    def test_a_direct_bootstrap_summary_of_measured_risks_is_experimental(self) -> None:
        """:func:`derived_bootstrap` cannot name what the function of its inputs estimates."""
        result = _bootstrapped()
        names = ["risk_regimen[always @ t=2]", "risk_regimen[always @ t=4]"]
        assert {result[name].bootstrap.support.label for name in names} == {"supported"}
        summary = results_module.derived_bootstrap(
            result.estimates, result.bootstrap, names, lambda x: x[1] - x[0], alpha=0.05
        )
        assert summary is not None
        assert summary.support.label == "experimental"


def _truncated(row: str, bound: float) -> dict[str, Any]:
    result = _study(row)
    replay = estimator_module._refit_bound(result, result.repeats[0], (bound, 1.0))
    return dict(replay.estimates)


class TestLaterReaders:
    """What reads a label after the fit shows the checked one."""

    def test_a_replay_past_the_bound_states_both_reasons(self) -> None:
        replayed = _truncated("G15", 0.2)
        level = replayed["risk_regimen[arm1 @ t=5]"].support
        assert "measured only the difference" in level.reason
        assert _support.TRUNCATION_OPENING in level.reason
        # The record a restricted mean reads never regains support past the bound.
        assert level.row_record is not None and level.row_record.label == "experimental"
        difference = replayed["ate_regimen[arm1 vs arm0 @ t=5]"].support
        assert difference.label == "experimental" and "measured only" not in difference.reason

    def test_a_replay_at_the_fitted_bound_reproduces_the_labels(self) -> None:
        bound = _study("G15").config.g_bounds
        low = bound[0] if isinstance(bound, tuple) else 0.01
        assert {name: e.support for name, e in _truncated("G15", low).items()} == {
            name: e.support for name, e in _study("G15").estimates.items()
        }

    def test_the_sparse_note_reaches_the_record_before_the_check(self) -> None:
        from cleverly.estimators._arm_leverage import with_sparse_note

        noted = with_sparse_note(_study("G15")["risk_regimen[arm1 @ t=5]"], "A note.")
        assert "measured only" in noted.support.reason and "A note." in noted.support.reason
        assert noted.support.row_record.label == "experimental"
        assert "measured only" not in noted.support.row_record.reason

    def test_a_withheld_interval_is_checked_against_every_interval(self) -> None:
        record = _study("G11.nodes4")["risk_regimen[always @ t=4]"].support.row_record
        target = Target("level", ("1",), 4)
        assert qualify_target(record, target, "wald").label == "experimental"
        # The percentile cells scored this point estimate, so it stays supported alone.
        assert qualify_target(record, target, "point") == record
        assert qualify_target(record, replace(target, regimens=("0",)), "point").label == (
            "experimental"
        )

    def test_the_table_and_the_summary_show_the_label(self) -> None:
        result = _study("G15")
        frame = result.to_frame().set_index(
            "estimand" if "estimand" in result.to_frame() else "name"
        )
        assert not any(c.startswith("support") for c in frame.columns)
        for name, label in (
            ("risk_regimen[arm1 @ t=5]", "experimental"),
            ("ate_regimen[arm1 vs arm0 @ t=5]", "supported"),
        ):
            assert result[name].support.label == label
            assert frame.loc[name, "cautions"] == "same_rows"
            assert "same_rows" in frame.loc[name, "caution_counts"]
            assert "the rate condition" in frame.loc[name, "assumptions"]
        text = " ".join(str(result.summary()).split())
        assert text.count("the rate condition") == 1
        assert "measured other estimates" not in text
        assert "a feature the validation study" not in text

    def test_the_figure_notes_name_the_measured_targets(self) -> None:
        plotting = pytest.importorskip("cleverly.plotting")
        result = _study("G15")
        for figure in (plotting.curve(result), plotting.forest(result)):
            notes = " ".join(plotting.notes(figure))
            assert notes.count("the models were fitted and evaluated on the same rows") == 1
            assert notes.count("The interval assumes learner fits that converge fast enough") == 1
            assert "the rate condition" in notes and "result.assess()" in notes
            assert "The validation study measured" not in notes
            assert "G15" not in notes

    def test_save_and_load_keep_the_labels_and_the_ratio(self, tmp_path: Any) -> None:
        result = _study("G11.nodes4")
        result.save(tmp_path / "fit.pkl")
        loaded = cleverly.load(tmp_path / "fit.pkl")
        assert {n: e.support for n, e in loaded.estimates.items()} == {
            n: e.support for n, e in result.estimates.items()
        }
        ratio = loaded.ratio("risk_regimen[always @ t=4]", "risk_regimen[never @ t=4]")
        assert ratio.support.label == "supported"

    def test_each_draw_of_a_repeated_fit_is_checked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _only_one_target(monkeypatch, "G44.law_s", MeasuredTarget("level", ("1",), (3, 3)))
        result = _fit("G44.law_s")
        assert result.n_repeats > 1
        assert _supported(result) == _risk("always", 3)
        for repeat in result._repeats:
            labels = {n for n, e in repeat.estimates.items() if e.support.label == "supported"}
            assert labels == _risk("always", 3)


def _only_one_target(patch: pytest.MonkeyPatch, row: str, target: MeasuredTarget) -> None:
    """Replace the declaration of one registered row."""
    rows = tuple(
        replace(item, targets=(target,)) if item.id == row else item
        for item in _support_rows.LONGITUDINAL_ROWS
    )
    patch.setattr(_support_rows, "LONGITUDINAL_ROWS", rows)


# ------------------------------------------------------------------------- mutations


def _loose(part: str) -> Callable[[pytest.MonkeyPatch], None]:
    """Drop one part of the match."""

    def covers(self: MeasuredTarget, target: Target, interval: str) -> bool:
        regimens = self.regimens
        same = {
            "statistic": self.statistic == target.statistic,
            "regimens": target.regimens in (regimens, regimens[::-1]),
            "cause": target.cause in self.causes,
            "visit": self.visits[0] <= target.visit <= self.visits[1],
            "interval": interval in ("point", self.interval),
        }
        if part == "statistic":
            same["regimens"] = target.regimens[0] in regimens
        return all(value for name, value in same.items() if name != part)

    return lambda patch: patch.setattr(MeasuredTarget, "covers", covers)


def _by_kind(patch: pytest.MonkeyPatch) -> None:
    """Describe a plan by how it was declared, not by what it assigns."""
    exact = descriptors_module.plan_descriptors

    def by_kind(plan: Any, data: Any, **settings: Any) -> Any:
        rule = any(callable(node) for node in getattr(plan.regimen, "plan", ()))
        return ("rule",) * data.n_times if rule else exact(plan, data, **settings)

    patch.setattr(descriptors_module, "plan_descriptors", by_kind)


def _whole_plan(patch: pytest.MonkeyPatch) -> None:
    """Read every node of the plan at every visit."""
    exact = descriptors_module.plan_descriptors
    patch.setattr(
        descriptors_module,
        "plan_descriptors",
        lambda plan, data, **settings: (exact(plan, data, **settings)[-1],) * data.n_times,
    )


def _codes_as_rule(patch: pytest.MonkeyPatch) -> None:
    """Call a plan of unequal codes a rule."""
    exact = descriptors_module._combined
    patch.setattr(
        descriptors_module,
        "_combined",
        lambda nodes: "rule" if len(set(nodes)) > 1 else exact(nodes),
    )


def _empty_as_undeclared(patch: pytest.MonkeyPatch) -> None:
    """Test ``not row.targets`` in place of ``row.targets is None``."""
    exact = _support._row_of

    def row_of(record: Support) -> Any:
        row = exact(record)
        return None if row is None or not row.targets else row

    patch.setattr(_support, "_row_of", row_of)


def _skipped(condition: Callable[[Any, str], bool]) -> Callable[[pytest.MonkeyPatch], None]:
    """Skip the check of the records ``condition(target, interval)`` picks."""
    exact = estimator_module.qualify_target
    return lambda patch: patch.setattr(
        estimator_module,
        "qualify_target",
        lambda record, target, interval: (
            record if condition(target, interval) else exact(record, target, interval)
        ),
    )


def _checked_inputs(patch: pytest.MonkeyPatch) -> None:
    """Combine a restricted mean and a ratio from the checked records."""
    patch.setattr(results_module, "before_target_check", lambda support: support)


def _without_components(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(
        estimator_module,
        "_checked_targets",
        lambda estimates, targets: {
            name: estimator_module.with_target_check(estimate, targets.get(name))
            for name, estimate in estimates.items()
        },
    )


def _renamed(find: str, word: str) -> Callable[[pytest.MonkeyPatch], None]:
    """Read every node descriptor that starts with ``find`` as ``word``."""
    exact = descriptors_module._node_descriptor

    def renamed(*args: Any, **settings: Any) -> str:
        found = exact(*args, **settings)
        return word if found.startswith(find) else found

    return lambda patch: patch.setattr(descriptors_module, "_node_descriptor", renamed)


def _codes_of_simulated_rules(patch: pytest.MonkeyPatch) -> None:
    """Read a rule of the g-formula by the codes it gives the observed rows."""
    exact = descriptors_module.plan_descriptors
    patch.setattr(
        descriptors_module,
        "plan_descriptors",
        lambda plan, data, **_: exact(plan, data),
    )


def _interval_as(kind: str, other: str) -> Callable[[pytest.MonkeyPatch], None]:
    """Read an interval of ``kind`` as one of ``other``."""
    exact = estimator_module.qualify_target
    return lambda patch: patch.setattr(
        estimator_module,
        "qualify_target",
        lambda record, target, interval: exact(
            record, target, other if interval == kind else interval
        ),
    )


def _any_band_exempt(patch: pytest.MonkeyPatch) -> None:
    """Read the members of every band from before the target check."""
    exact = estimator_module.band_support

    def exempt(classification: Any, status: Any, supports: Any, **settings: Any) -> Any:
        unchecked = [_support.before_target_check(item) for item in supports]
        return exact(classification, status, unchecked, **settings)

    patch.setattr(estimator_module, "band_support", exempt)


def _band_members_exempt(patch: pytest.MonkeyPatch) -> None:
    """Read a member of a measured band as measured alone."""
    exact = estimator_module.qualify_target

    def exempt(record: Support, target: Any, interval: Any) -> Support:
        row = _support._row_of(record)
        bands = () if row is None else row.measured_bands
        return record if any(target in band for band in bands) else exact(record, target, interval)

    patch.setattr(estimator_module, "qualify_target", exempt)


def _every_tuner(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(_support_rows, "STUDIED_TUNERS", {})


def _fold_average_as_population(patch: pytest.MonkeyPatch) -> None:
    """Drop both readers of a tuned policy's target: the tuner check and the descriptor."""
    _every_tuner(patch)
    _renamed("tuned_fold_average", "tuned")(patch)


def _narrow_band() -> str:
    return str(_fit(TestMeasuredBands.ROW, regimens=_early()).simultaneous.support.label)


def _tuned(kind: str, target: str) -> dict[str, Any]:
    return {"regimens": [tuning_study.regimen(kind, target)]}


def _label(row: str, name: str, **changes: Any) -> Callable[[], str]:
    return lambda: str(_fit(row, **changes)[name].support.label)


def _percentile() -> str:
    estimate = _bootstrapped()["risk_regimen[never @ t=4]"]
    summary = estimate.bootstrap
    unchecked = replace(estimate, bootstrap=replace(summary, support=summary.support.row_record))
    checked = estimator_module.with_bootstrap_target_check(unchecked, Target("level", ("0",), 4))
    return str(checked.bootstrap.support.label)


def _component() -> str:
    contrast = _fit("G15")["ate_regimen[arm1 vs arm0 @ t=5]"]
    return str(contrast.components[0].support.label)


def _percentile_contrast() -> str:
    names = ["risk_regimen[always @ t=2]", "risk_regimen[always @ t=4]"]
    return str(_bootstrapped().contrast(lambda x: x[1] - x[0], names).bootstrap.support.label)


_STOP: dict[str, Any] = {"regimens": {"never": 0, "stop": (1, 0)}}
_SWAPPED: dict[str, Any] = {"regimens": {"arm0": 1, "arm1": 0}}
_CONSTANT: dict[str, Any] = {"regimens": {"arm0": 0, "rule": _constant_rule("rule", 1)}}
_RULE = "treat then continue if l2 positive"
_CONSTANT_SIMULATED: dict[str, Any] = {
    "regimens": {
        "none": 0,
        "rule": DynamicRegimen(
            "rule", (lambda h: np.ones(len(h), dtype=int),) * 3, rule_kind="known"
        ),
    },
    "reference": "none",
}
_HALF: dict[str, Any] = {
    "regimens": {"natural": (RiskRatioTilt(1.0),) * 2, "half": (RiskRatioTilt(0.5),) * 2}
}
_HIGH_K5 = "G46.tmle.categorical_k5/categorical_k5_high"


#: ``id -> (mutation, probe, the label without the mutation)``.
def _bootstrap_band() -> str:
    """The bootstrap band of the study's fit, with five refits in place of the study's count."""
    row = "G46.tmle.categorical_k5/k5__simultaneous_band"
    result = _fit(row, n_bootstrap=5, bootstrap_interval="bca", simultaneous=True)
    return str(result.bootstrap_band.support.label)


def _bootstrap_band_without_targets(patch: pytest.MonkeyPatch) -> None:
    """The estimator does not tell the bootstrap band which targets it holds."""
    exact = estimator_module.band_support

    def support(*args: Any, kind: str = "band", targets: Any = (), **settings: Any) -> Any:
        kept = () if kind == "bootstrap_band" else targets
        return exact(*args, kind=kind, targets=kept, **settings)

    patch.setattr(estimator_module, "band_support", support)


MUTATIONS: dict[str, tuple[Callable[[pytest.MonkeyPatch], None], Callable[[], str], str]] = {
    "statistic": (_loose("statistic"), _label("G15", "risk_regimen[arm1 @ t=5]"), "experimental"),
    "regimens": (
        _loose("regimens"),
        _label("G14.three_arm", "ate_regimen[arm1 vs arm0 @ t=3]"),
        "experimental",
    ),
    "cause": (
        _loose("cause"),
        _label("G24.competing", "ate_regimen[always vs never, relapse @ t=2]"),
        "experimental",
    ),
    "visit": (_loose("visit"), _label("G15", "ate_regimen[arm1 vs arm0 @ t=4]"), "experimental"),
    "interval": (
        _loose("interval"),
        _label("G11.nodes4", "risk_regimen[always @ t=4]"),
        "experimental",
    ),
    "declared_kind": (
        _by_kind,
        _label("G31.three_arm", "ate_regimen[rule vs arm0 @ t=3]", **_CONSTANT),
        "experimental",
    ),
    "whole_plan": (_whole_plan, _label("G11", f"risk_regimen[{_RULE} @ t=1]"), "supported"),
    "codes_as_rule": (
        _codes_as_rule,
        _label("G11", "risk_regimen[stop @ t=2]", **_STOP),
        "experimental",
    ),
    "empty_as_undeclared": (
        _empty_as_undeclared,
        _label("G12.nodes4", "risk_regimen[always @ t=4]"),
        "experimental",
    ),
    "point_exempt": (
        _skipped(lambda target, interval: interval == "point"),
        _label("G65.one_step.in_sample", "risk_regimen[never @ t=3]"),
        "experimental",
    ),
    "restricted_means_from_checked_risks": (
        _checked_inputs,
        lambda: str(_study("G11.nodes4").rmst("always", 5).support.label),
        "supported",
    ),
    "contrast_unchecked": (
        _skipped(lambda target, interval: target is None),
        _percentile_contrast,
        "experimental",
    ),
    "bootstrap_unchecked": (
        _skipped(lambda target, interval: interval == "percentile"),
        _percentile,
        "experimental",
    ),
    "components_unchecked": (_without_components, _component, "experimental"),
    "fold_average_as_population": (
        _fold_average_as_population,
        _label(
            "G41.ltmle_cross_fitted_classifier",
            "ey_regimen[tuned_cap, fold average]",
            **_tuned("dose_quantile", "fold_average"),
        ),
        "experimental",
    ),
    "every_tuner": (
        _every_tuner,
        _label("G41.sdr", "ey_regimen[tuned_cap]", **_tuned("quantile_regression", "population")),
        "experimental",
    ),
    "simulated_rule_as_its_code": (
        _codes_of_simulated_rules,
        _label("G29.g1", "ate_regimen[rule vs none]", **_CONSTANT_SIMULATED),
        "experimental",
    ),
    "risk_ratio_tilt_without_its_number": (
        _renamed("rr", "rr0.25"),
        _label("G10.rr_tilt", "ey_regimen[half]", **_HALF),
        "experimental",
    ),
    "policy_interval_as_wald": (
        _interval_as("policy", "wald"),
        _label("G10.continuous", "ey_regimen[scale at 2]", variance="policy_weighted"),
        "experimental",
    ),
    "wald_interval_as_bca": (
        _interval_as("wald", "bca"),
        _label(f"{_HIGH_K5}", "ey_regimen[high]", n_bootstrap=0),
        "experimental",
    ),
    "bootstrap_band_without_its_targets": (
        _bootstrap_band_without_targets,
        _bootstrap_band,
        "supported",
    ),
    "any_band_exempt": (_any_band_exempt, _narrow_band, "experimental"),
    "band_members_exempt": (
        _band_members_exempt,
        lambda: str(_fit(TestMeasuredBands.ROW)["ey_regimen[early]"].support.label),
        "experimental",
    ),
}


def _labels_as_descriptors(patch: pytest.MonkeyPatch) -> None:
    """Read ``armK`` as code K, in place of the code the plan assigns."""
    patch.setattr(
        descriptors_module,
        "plan_descriptors",
        lambda plan, data, **_: (plan.label.removeprefix("arm"),) * data.n_times,
    )


MUTATIONS["labels"] = (
    _labels_as_descriptors,
    _label("G55.scaled_var.survival", "risk_regimen[arm1 @ t=5]", **_SWAPPED),
    "experimental",
)


class TestMutations:
    @pytest.mark.parametrize("name", list(MUTATIONS))
    def test_a_dropped_part_of_the_rule_moves_a_pinned_label(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mutate, probe, right = MUTATIONS[name]
        assert probe() == right
        mutate(monkeypatch)
        assert probe() == ({"supported", "experimental"} - {right}).pop()

    def test_the_unprojected_levels_are_checked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The band of an isotonic fit is built at levels no other reader sees."""
        seen: list[dict[str, str]] = []
        exact = estimator_module._SequentialEstimator._bands

        def bands(self: Any, estimates: Any, *args: Any, **settings: Any) -> Any:
            seen.append({name: e.support.label for name, e in estimates.items()})
            return exact(self, estimates, *args, **settings)

        monkeypatch.setattr(estimator_module._SequentialEstimator, "_bands", bands)
        case = next(case for case in CASES if case.slug == "isotonic-binding")
        estimator, _, settings = study_fit(case)
        estimator.simultaneous = True
        # At the study's 2,000 rows, visit 2 has so few events that the few-events rule labels
        # most fits, so the samples are larger.
        for seed in range(12):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = estimator.fit(isotonic_law.draw(8000, seed), **settings)
            floors = [row.outcome_floor for row in result.diagnostics.score_equations().rows]
            few = any(floor is not None and floor.few_events for floor in floors)
            if result.repeats[0].isotonic_moves and not few:
                break
        # The projection moved a level, so the band was built at the unprojected ones.
        assert result.repeats[0].isotonic_moves
        labels = {name for name, label in seen[-1].items() if label == "supported"}
        assert labels == _risk("never", 1) | _risk("always", 2)


# ------------------------------------------------------------------ the few-events label


def own_floors(result: Any, name: str) -> list[Any]:
    """The floors of the solves behind ``name``, from the score report and the name's parts."""
    regimens, cause, horizon = result.parameter_index[name]
    return [
        row.outcome_floor
        for row in result.diagnostics.score_equations().rows
        if (row.cause, row.horizon) == (cause, horizon) and row.regimen in regimens.split(" vs ")
    ]


def fitted_rows(result: Any) -> list[Any]:
    """The score rows of the fit's own solves, as the fit reads them before it reports."""
    return list(
        _fitted_scores(
            result.data, result.scaler, result.msm, result.repeats, tolerance=DEFAULT_TOLERANCE
        ).rows
    )


def labelled(estimates: Any) -> set[str]:
    return {name for name, item in estimates.items() if FLOOR_OPENING in str(item.support.reason)}


def by_definition(result: Any) -> set[str]:
    """The estimates with few events behind a solve of their own regimens, cause and horizon."""
    return {
        name
        for name in result.estimates
        if any(floor is not None and floor.few_events for floor in own_floors(result, name))
    }


def quiet_fit(estimator: Any, data: Any, settings: dict[str, Any], **changes: Any) -> Any:
    estimator = copy.copy(estimator)
    for name, value in changes.items():
        setattr(estimator, name, value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data, **settings)


def component_labels(estimates: Any) -> dict[tuple[str, str], bool]:
    return {
        (name, level.name): FLOOR_OPENING in str(level.support.reason)
        for name, item in estimates.items()
        for level in item.components or ()
    }


def without_labels(result: Any) -> Any:
    """``result`` as if its fit had labelled no estimate, components included."""

    def bare(item: Any) -> Any:
        support = replace(item.support, label="supported", reason="", row_record=None)
        parts = None if item.components is None else tuple(map(bare, item.components))
        return replace(item, support=support, components=parts)

    def stripped(items: Any) -> dict[str, Any]:
        return {name: bare(item) for name, item in items.items()}

    draws = tuple(replace(r, estimates=stripped(r.estimates)) for r in result._repeats)
    return replace(result, estimates=stripped(result.estimates), _repeats=draws)


class TestTheLabelOfFewEventsBelongsToAnEstimate:
    @pytest.fixture(scope="class")
    def competing(self) -> tuple[Any, Any, dict[str, Any]]:
        """Two causes, two visits and three regimens on a registered row, on 400 rows."""
        case = next(case for case in CASES if case.row == "G13.cross_fitted")
        return study_fit(case)

    @pytest.fixture(scope="class")
    def result(self, competing: tuple[Any, Any, dict[str, Any]]) -> Any:
        return quiet_fit(*competing)

    @pytest.fixture(scope="class")
    def isotonic(self) -> Any:
        """A sample whose curve ``always`` has few events at visit 2 alone, and ``never`` none."""
        case = next(case for case in CASES if case.slug == "isotonic-binding")
        estimator, _, settings = study_fit(case)
        return quiet_fit(estimator, isotonic_law.draw(2000, 0), settings)

    def test_an_estimate_reads_its_own_regimens_cause_and_horizon(self, result: Any) -> None:
        few = by_definition(result)
        assert few and few < set(result.estimates)
        assert labelled(result.estimates) == few
        # A contrast takes the label of either risk it reads.
        for name in few:
            for level in result.estimates[name].components or ():
                assert (level.name in few) == (FLOOR_OPENING in str(level.support.reason))

    def test_a_contrast_reads_its_reference(
        self, competing: tuple[Any, Any, dict[str, Any]]
    ) -> None:
        result = quiet_fit(*competing, reference="always")
        contrast = "ate_regimen[never vs always, death @ t=2]"
        own, base = "cif_regimen[never, death @ t=2]", "cif_regimen[always, death @ t=2]"
        few = labelled(result.estimates)
        assert few == by_definition(result)
        assert base in few and contrast in few and own not in few
        labels = component_labels(result.estimates)
        assert labels[contrast, base] and not labels[contrast, own]

    def test_a_restricted_mean_reads_each_risk_it_sums(
        self, competing: tuple[Any, Any, dict[str, Any]]
    ) -> None:
        restricted = quiet_fit(*competing, restricted_horizons=(2, 3))
        few = labelled(restricted.estimates)
        for name, (_, weights) in restricted.restricted_weights.items():
            assert (name in few) == bool(few & set(weights))
        assert few & set(restricted.restricted_weights)
        assert set(restricted.restricted_weights) - few

    def test_the_bootstrap_and_a_saved_result_keep_the_labels(
        self, competing: tuple[Any, Any, dict[str, Any]], tmp_path: Any
    ) -> None:
        result = quiet_fit(*competing, n_bootstrap=8, simultaneous=True, random_state=1)
        few = labelled(result.estimates)
        assert few and few < set(result.estimates)
        assert {
            name
            for name, item in result.estimates.items()
            if FLOOR_OPENING in str(item.bootstrap.support.reason)
        } == few
        for band in (result.simultaneous, result.bootstrap_band):
            assert band.support.label == "experimental"
            assert FLOOR_OPENING in band.support.reason
        result.save(tmp_path / "result")
        loaded = cleverly.load(tmp_path / "result")
        assert labelled(loaded.estimates) == few
        assert component_labels(loaded.estimates) == component_labels(result.estimates)

    @pytest.mark.parametrize("name", ["result", "isotonic"])
    def test_a_replay_reads_the_label_from_its_own_solves(
        self, name: str, request: pytest.FixtureRequest
    ) -> None:
        """A replay of a fit without labels adds the fit's own, on each component too."""
        fitted = request.getfixturevalue(name)
        for given in (fitted, without_labels(fitted)):
            replay = estimator_module._refit_bound(given, given.repeats[0], given.config.g_bounds)
            assert labelled(replay.estimates) == labelled(fitted.estimates)
            assert component_labels(replay.estimates) == component_labels(fitted.estimates)

    def test_the_fit_reads_every_draw(
        self, competing: tuple[Any, Any, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the second draw has few events behind this risk."""
        seen: list[frozenset[str]] = []
        exact = estimator_module._with_enough_events

        def spy(*args: Any) -> frozenset[str]:
            seen.append(exact(*args))
            return seen[-1]

        monkeypatch.setattr(estimator_module, "_with_enough_events", spy)
        result = quiet_fit(*competing, repeats=2, random_state=0)
        few = [
            {
                (fit.regimen.label, fit.cause, fit.horizon)
                for fit in draw.fits.values()
                if any(floor.few_events for floor in estimator_module._solve_floors((fit,)))
            }
            for draw in result.repeats
        ]
        late = few[1] - few[0]
        assert late
        (enough,) = seen
        for name, place in result.parameter_index.items():
            if " vs " not in place[0]:
                assert (name in enough) == (place not in few[0] | few[1])

    def test_a_working_model_takes_one_label(self, result: Any) -> None:
        fits = tuple(result.fits.values())
        read = estimator_module._label_reads(
            {"one": fits[:1], "other": fits[1:2]}, fits, model=True, isotonic=False
        )
        assert read == {"one": fits, "other": fits}

    def test_one_draw_with_few_events_labels_the_estimate(self, result: Any) -> None:
        """An estimate that a second draw labels keeps the label, and one it does not is free."""
        contributors = [
            {
                name: tuple(
                    fit
                    for fit in result.repeats[0].fits.values()
                    if (fit.cause, fit.horizon) == result.parameter_index[name][1:]
                    and fit.regimen.label in result.parameter_index[name][0].split(" vs ")
                )
                for name in result.estimates
            }
        ]
        rows = fitted_rows(result)
        enough = estimator_module._with_enough_events(rows, contributors)
        assert enough == set(result.estimates) - labelled(result.estimates)
        name = min(enough)
        other = {**contributors[0], name: contributors[0][min(labelled(result.estimates))]}
        assert estimator_module._with_enough_events(rows, [*contributors, other]) == enough - {name}
        # A solve that no estimate is known to read leaves every estimate labelled.
        assert estimator_module._with_enough_events(rows, [{name: contributors[0][name]}]) == set()

    def test_an_isotonic_level_reads_every_horizon_of_its_curve(self, isotonic: Any) -> None:
        assert by_definition(isotonic) == _risk("always", 2) | {
            "ate_regimen[always vs never @ t=2]"
        }
        assert labelled(isotonic.estimates) == set(isotonic.estimates) - (
            _risk("never", 1) | _risk("never", 2)
        )

    def test_two_visits_with_risks_near_both_ends_label_every_estimate(self) -> None:
        """The cell ``visits_fixed`` of the registered study covers 0.80, so no estimate is free."""
        law = outcome_floor_targeting.CELLS["visits_fixed"].law
        frame = law.draw(20_000, np.random.default_rng(1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = LTMLE(
                {"treated": 1, "control": 0},
                reference="control",
                n_folds=5,
                random_state=0,
                **law._learners(),
            ).fit(
                frame,
                outcome="y",
                treatment=["a1", "a2"],
                baseline=["w"],
                time_varying=[[], ["l"]],
            )
        first, second = result.fits.values()
        contrast = "ate_regimen[treated vs control]"
        contributors = {
            f"ey_regimen[{first.regimen.label}]": (first,),
            f"ey_regimen[{second.regimen.label}]": (second,),
            contrast: (first, second),
        }
        assert set(contributors) == set(result.estimates)
        rows = fitted_rows(result)
        assert any(row.outcome_floor.few_events for row in rows)
        assert estimator_module._with_enough_events(rows, [contributors]) == set()
