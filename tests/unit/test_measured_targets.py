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
import warnings
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import cleverly
from cleverly import _support
from cleverly._support import MeasuredTarget, Support, Target, qualify_target
from cleverly._support_rows import LONGITUDINAL_ROWS
from cleverly.inference import results as results_module
from cleverly.interventions import Incremental, RiskRatioTilt, Stochastic
from cleverly.longitudinal import DynamicRegimen, Separable
from cleverly.longitudinal import _target_descriptors as descriptors_module
from cleverly.longitudinal import estimator as estimator_module
from cleverly.longitudinal._target_descriptors import UNRECOGNIZED, plan_descriptors
from cleverly.longitudinal.regimen import resolve_plans
from cleverly.sensitivity.evalue import evalue
from tests.studies.support_cases import CASES, study_fit

# The shared fits run once per worker, so one worker takes the module.
pytestmark = [
    pytest.mark.usefixtures("module_without_sparse_arm_label"),
    pytest.mark.xdist_group("measured_targets"),
]

Change = Callable[[Any], Any]


@functools.cache
def _declared(row: str) -> tuple[Any, Any, dict[str, Any]]:
    return study_fit(next(case for case in CASES if case.row == row))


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
    """G11.nodes4 with the 200 percentile refits its cells ran, on fewer rows."""
    return _fit("G11.nodes4", rows=500, n_bootstrap=200)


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


class TestStudyFits:
    @pytest.mark.parametrize("row", sorted(SUPPORTED))
    def test_only_the_measured_targets_read_supported(self, row: str) -> None:
        result = _study(row)
        assert SUPPORTED[row] <= set(result.estimates)
        assert _supported(result) == SUPPORTED[row]
        for name in set(result.estimates) - SUPPORTED[row]:
            support = result[name].support
            assert (support.label, support.row, support.evidence) == ("experimental", row, ())
            assert support.reason.startswith(f"Row {row} "), support.reason
            assert support.row_record is not None and support.row_record.label == "supported"

    @pytest.mark.parametrize("row", sorted(CONTROLS))
    def test_a_fully_measured_curve_keeps_every_label(self, row: str) -> None:
        result = _study(row)
        assert len(result.estimates) == CONTROLS[row]
        assert _supported(result) == set(result.estimates)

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


def _constant_rule(label: str, code: int) -> DynamicRegimen:
    return DynamicRegimen(label, (lambda h: np.full(len(h), code, dtype=int),), rule_kind="known")


def _one_hot(code: int, arms: int) -> Stochastic:
    return Stochastic(
        lambda frame: np.tile(np.eye(arms)[code], (len(frame), 1)), "q", density_kind="known"
    )


class TestPlans:
    """A plan is what it assigns through a visit, not its label or its declaration."""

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

    def test_a_tuned_or_risk_ratio_tilted_node_matches_no_declaration(self) -> None:
        """The support key or a refusal stops these fits first; the descriptor does not rely on it."""
        data = _study("G11").data
        plain = DynamicRegimen("plain", (1, 1), rule_kind="known")
        tilted = DynamicRegimen("tilted", (1, RiskRatioTilt(0.5)))
        kept, tilt = resolve_plans((plain, tilted), data)
        assert plan_descriptors(kept, data) == ("1", "1")
        assert plan_descriptors(tilt, data) == ("1", ("1", UNRECOGNIZED))
        tuned = replace(kept, tuning=(SimpleNamespace(time=2),))
        assert plan_descriptors(tuned, data) == ("1", ("1", UNRECOGNIZED))
        for target in (Target("level", (("1", UNRECOGNIZED),), 2), Target("level", ("mtp",), 2)):
            assert not any(item.covers(target, "wald") for item in _row_targets("G11"))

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
        column = next(c for c in frame.columns if c.startswith("support"))
        assert frame.loc["risk_regimen[arm1 @ t=5]", column] == "experimental"
        assert frame.loc["ate_regimen[arm1 vs arm0 @ t=5]", column] == "supported"
        text = " ".join(str(result.summary()).split())
        assert "because the validation study of this kind of fit measured other estimates" in text
        assert "a feature the validation study" not in text

    def test_the_figure_notes_name_the_measured_targets(self) -> None:
        plotting = pytest.importorskip("cleverly.plotting")
        result = _study("G15")
        for figure in (plotting.curve(result), plotting.forest(result)):
            notes = " ".join(plotting.notes(figure))
            assert "The validation study measured only the difference" in notes
            assert "not this estimate" in notes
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
        for repeat in result.repeats:
            labels = {n for n, e in repeat.estimates.items() if e.support.label == "supported"}
            assert labels == _risk("always", 3)


def _only_one_target(patch: pytest.MonkeyPatch, row: str, target: MeasuredTarget) -> None:
    """Replace the declaration of one registered row."""
    from cleverly import _support_rows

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

    def by_kind(plan: Any, data: Any) -> Any:
        rule = any(callable(node) for node in getattr(plan.regimen, "plan", ()))
        return ("rule",) * data.n_times if rule else exact(plan, data)

    patch.setattr(descriptors_module, "plan_descriptors", by_kind)


def _whole_plan(patch: pytest.MonkeyPatch) -> None:
    """Read every node of the plan at every visit."""
    exact = descriptors_module.plan_descriptors
    patch.setattr(
        descriptors_module,
        "plan_descriptors",
        lambda plan, data: (exact(plan, data)[-1],) * data.n_times,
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

#: ``id -> (mutation, probe, the label without the mutation)``.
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
}


def _labels_as_descriptors(patch: pytest.MonkeyPatch) -> None:
    """Read ``armK`` as code K, in place of the code the plan assigns."""
    patch.setattr(
        descriptors_module,
        "plan_descriptors",
        lambda plan, data: (plan.label.removeprefix("arm"),) * data.n_times,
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
        estimator, data, settings = study_fit(case)
        estimator.simultaneous = True
        for seed in range(20):
            sample = data.sample(frac=1.0, replace=True, random_state=seed).reset_index(drop=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = estimator.fit(sample, **settings)
            if result.repeats[0].isotonic_moves:
                break
        # The projection moved a level, so the band was built at the unprojected ones.
        assert result.repeats[0].isotonic_moves
        labels = {name for name, label in seen[-1].items() if label == "supported"}
        assert labels == _risk("never", 1) | _risk("always", 2)
