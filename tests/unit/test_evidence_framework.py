"""The evidence framework's own instruments, checked without any committed artefact.

The tests that matter here are the last two classes: they pin the property the whole package
is built around -- a verdict must not get harder to earn as the Monte Carlo evidence grows --
and they do it by exhibiting the rule that fails it beside the rule that does not.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from cleverly.validation import ReplicationRecord, summarize_replications
from tests.studies import clustered_arm_reference, snmm_near_floor
from tests.studies.evidence import claims, inference
from tests.studies.evidence.claims import matches
from tests.studies.evidence.document import render
from tests.studies.evidence.inference import (
    Interval,
    bootstrap,
    clopper_pearson,
    coverage_for_se_ratio,
    lower_bound,
    once_per_input,
    percentile_interval,
    se_ratio_for_coverage,
    standardized_bias_verdict,
    student_interval,
    upper_bound,
)
from tests.studies.evidence.pairing import paired_wide
from tests.studies.evidence.properties import (
    Rate,
    bootstrap_draw_blocks,
    cell_groups,
    cell_summary,
    mean_difference_interval,
    paired_se_ratio_interval,
    rate,
    ratio_intervals,
    require_accounted,
    summarize_cells,
)
from tests.studies.evidence.property_verdicts import (
    COVERAGE_CONTROLS,
    DIAGNOSTIC_ROLE,
    ROOT_N_SLOPE_MARGIN,
    SE_CONTROL_SIDES,
    Necessity,
    alternative_target_necessity_verdicts,
    alternative_target_verdicts,
    calibration_rule,
    calibration_verdicts,
    se_ratio_leaves_band,
)
from tests.studies.evidence.registry import Margins, StudyRecord, registered
from tests.studies.evidence.seeds import replicate_seed, stream_seed

CONFIDENCE = 0.99


def _seed_record(**changes: object) -> StudyRecord:
    values: dict[str, object] = {
        "name": "seed test",
        "slug": "seed-test",
        "artifacts": Path("."),
        "document": "test.md",
        "anchor": "test",
        "scenarios": {"z0": ("ate",), "z1": ("ate",)},
        "replicates": 2,
        "n": 50,
        "seed": 17,
    }
    values.update(changes)
    return StudyRecord(**values)  # type: ignore[arg-type]


def test_scenario_seed_owners_share_only_the_declared_primary_stream() -> None:
    independent = _seed_record()
    shared = _seed_record(scenario_seed_owners={"z1": "z0"})
    assert replicate_seed(independent, "z0", 1) != replicate_seed(independent, "z1", 1)
    assert replicate_seed(shared, "z0", 1) == replicate_seed(shared, "z1", 1)
    assert replicate_seed(shared, "z0", 0) != replicate_seed(shared, "z0", 1)


def test_scenario_seed_owners_reject_unknown_or_chained_owners() -> None:
    with pytest.raises(ValueError, match="unknown scenarios"):
        _seed_record(scenario_seed_owners={"z1": "missing"})
    with pytest.raises(ValueError, match="point directly"):
        _seed_record(scenario_seed_owners={"z1": "z0", "z0": "z1"})


def test_calibration_verdicts_refuse_an_unknown_control_kind() -> None:
    summary = pd.DataFrame(
        {
            "property": ["interval_calibration"],
            "cell": ["static__unknown_control"],
            **{
                f"{prefix}_ci_{endpoint}": [1.0]
                for prefix in (
                    "se_ratio",
                    "efficiency_empirical",
                    "efficiency_reported",
                    "coverage",
                )
                for endpoint in ("lower", "upper")
            },
        }
    )

    with pytest.raises(ValueError, match="unknown calibration cell kind 'unknown_control'"):
        calibration_verdicts(summary, margins=Margins(), efficiency_band=(0.9, 1.1))


def test_calibration_verdicts_read_a_bandless_study_on_the_se_ratio_alone() -> None:
    """A study with no exact efficiency ratio publishes no efficiency columns to read.

    Its positive arm answers to the SE ratio and coverage.  Its noise arm answers to the
    SE-ratio rule, because added noise inflates the empirical spread while the reported
    standard errors stay put, so the ratio falls below its band.  Reading the absent
    efficiency columns at all would raise :class:`KeyError`, which is what pins the lazy read.
    """
    summary = pd.DataFrame(
        {
            "property": ["interval_calibration"] * 3,
            "cell": [
                "ate__treatment_correct",
                "ate__shrunken_se_control",
                "ate__noise_control",
            ],
            "se_ratio_ci_lower": [0.98, 0.68, 0.70],
            "se_ratio_ci_upper": [1.02, 0.72, 0.74],
            "coverage_ci_lower": [0.94, 0.80, 0.80],
            "coverage_ci_upper": [0.96, 0.86, 0.86],
            "passed": [False, False, False],
        }
    )
    assert not any(column.startswith("efficiency_") for column in summary.columns)

    calibration_verdicts(
        summary, margins=Margins(), efficiency_band=None, positive_suffix="treatment_correct"
    )
    assert list(summary["passed"]) == [True, True, True]

    # The positive arm is judged on the SE ratio and coverage alone.  Move coverage out of its
    # band and the verdict must turn, with the efficiency columns still absent.
    moved = summary.copy()
    moved.loc[0, "coverage_ci_upper"] = 0.99
    calibration_verdicts(
        moved, margins=Margins(), efficiency_band=None, positive_suffix="treatment_correct"
    )
    assert list(moved["passed"]) == [False, True, True]

    # The noise arm is judged by the SE-ratio rule.  Put its ratio back inside the band and the
    # arm stops discriminating, so its verdict must turn.
    inert = summary.copy()
    inert.loc[2, ["se_ratio_ci_lower", "se_ratio_ci_upper"]] = [0.98, 1.02]
    calibration_verdicts(
        inert, margins=Margins(), efficiency_band=None, positive_suffix="treatment_correct"
    )
    assert list(inert["passed"]) == [True, True, False]


def test_a_diagnostic_calibration_row_states_no_verdict() -> None:
    """A diagnostic row publishes its intervals and passes; the same intervals fail a positive."""
    summary = pd.DataFrame(
        {
            "property": ["interval_calibration"] * 2,
            "cell": ["optimal__L", "nonexc__L"],
            "role": ["diagnostic", "positive"],
            "se_ratio_ci_lower": [0.60, 0.60],
            "se_ratio_ci_upper": [0.70, 0.70],
            "coverage_ci_lower": [0.70, 0.70],
            "coverage_ci_upper": [0.80, 0.80],
            "passed": [False, False],
        }
    )
    calibration_verdicts(summary, margins=Margins(), efficiency_band=None, positive_suffix="L")
    assert list(summary["passed"]) == [True, False]


def test_an_inflated_standard_error_control_must_rise_above_the_band() -> None:
    """The control of the other direction, which the omitted-variable bound study declares.

    One interval, (1.08, 1.12), lies wholly above the calibration band (0.93, 1.07): it
    passes as an inflated control and fails as a positive arm and as a shrunken control.
    An interval that straddles the upper edge, (1.05, 1.10), resolves nothing and fails as
    the control.
    """
    summary = pd.DataFrame(
        {
            "property": ["interval_calibration"] * 4,
            "cell": [
                "att_lower__inflated_se_control",
                "att_lower__correctly_specified",
                "att_lower__shrunken_se_control",
                "att_upper__inflated_se_control",
            ],
            "se_ratio_ci_lower": [1.08, 1.08, 1.08, 1.05],
            "se_ratio_ci_upper": [1.12, 1.12, 1.12, 1.10],
            "coverage_ci_lower": [0.95, 0.95, 0.95, 0.95],
            "coverage_ci_upper": [0.97, 0.97, 0.97, 0.97],
            "passed": [False, False, False, True],
        }
    )
    calibration_verdicts(summary, margins=Margins(), efficiency_band=None)
    assert list(summary["passed"]) == [True, False, False, False]
    assert SE_CONTROL_SIDES == {
        "shrunken_se_control": "below",
        "inflated_se_control": "above",
        "term_dropped_control": "below",
        "population_truth_control": "below",
        "row_variance_control": "below",
        "independent_splits_control": "below",
        "unnormalised_curve_control": "below",
        "share_dropped_control": "below",
        "interpolating_control": "below",
        "mar_variance_control": "below",
        "atom_term_dropped_control": "below",
        "atom_normalisation_control": "below",
        "continuity_form_control": "above",
        "untargeted_control": "above",
    }
    with pytest.raises(ValueError, match="unknown side"):
        se_ratio_leaves_band(Interval(1.0, 1.1), (0.93, 1.07), "beside")  # type: ignore[arg-type]


def test_a_wrong_gamma_control_must_cover_below_the_band() -> None:
    """The X82 SH control: a bound at a smaller gamma read against the declared bound's truth.

    A coverage interval wholly below the band floor 0.92 passes as the control and fails as a
    positive arm. One that reaches the floor resolves nothing and fails. The accounting rule
    has exactly one clause for the kind, and it reads coverage against the same floor.
    """
    summary = pd.DataFrame(
        {
            "property": ["interval_calibration"] * 3,
            "cell": [
                "SH1_ate_lower__wrong_gamma_control",
                "SH1_ate_lower__correctly_specified",
                "SH1_ate_upper__wrong_gamma_control",
            ],
            "se_ratio_ci_lower": [0.98, 0.98, 0.98],
            "se_ratio_ci_upper": [1.02, 1.02, 1.02],
            "coverage_ci_lower": [0.30, 0.30, 0.90],
            "coverage_ci_upper": [0.40, 0.40, 0.93],
            "passed": [False, True, True],
        }
    )
    calibration_verdicts(summary, margins=Margins(), efficiency_band=None)
    assert list(summary["passed"]) == [True, False, False]

    rule = calibration_rule(efficiency_band=None)
    control = pd.Series({"role": "control", "cell": "SH1_ate_lower__wrong_gamma_control"})
    clauses = [clause for clause in rule.clauses if clause.applies(None, control)]  # type: ignore[arg-type]
    assert [clause.name for clause in clauses] == ["wrong-gamma coverage below band"]
    (clause,) = clauses
    context = SimpleNamespace(margins=Margins())
    for index, expected in ((0, True), (2, False)):
        row = summary.loc[index]
        assert clause.read(context, row).passed is expected  # type: ignore[arg-type]


def test_a_validation_rule_control_must_cover_below_the_band() -> None:
    """The X11 PR C control: a learned rule fitted on the rows that evaluate it.

    It reads coverage against the band floor exactly as the wrong-gamma control does, through
    its own accounting clause, and a coverage interval that reaches the floor fails it.
    """
    assert COVERAGE_CONTROLS == {
        "wrong_gamma_control": "wrong-gamma coverage below band",
        "validation_rule_control": "validation-rule coverage below band",
        "pooled_tuner_truth_control": "pooled-tuner-truth coverage below band",
        "respondent_truth_control": "respondent-truth coverage below band",
        "observed_pass_control": "observed-pass coverage below band",
        "shifted_read_control": "shifted-read coverage below band",
        "observed_pass_k_control": "observed-pass coverage on K below band",
        "shifted_read_k_control": "shifted-read coverage on K below band",
    }
    summary = pd.DataFrame(
        {
            "property": ["interval_calibration"] * 2,
            "cell": ["blip__validation_rule_control", "weighted__validation_rule_control"],
            "se_ratio_ci_lower": [0.98, 0.98],
            "se_ratio_ci_upper": [1.02, 1.02],
            "coverage_ci_lower": [0.30, 0.90],
            "coverage_ci_upper": [0.40, 0.93],
            "passed": [False, True],
        }
    )
    calibration_verdicts(summary, margins=Margins(), efficiency_band=None)
    assert list(summary["passed"]) == [True, False]
    rule = calibration_rule(efficiency_band=None)
    control = pd.Series({"role": "control", "cell": "blip__validation_rule_control"})
    clauses = [clause for clause in rule.clauses if clause.applies(None, control)]  # type: ignore[arg-type]
    assert [clause.name for clause in clauses] == ["validation-rule coverage below band"]
    (clause,) = clauses
    context = SimpleNamespace(margins=Margins())
    for index, expected in ((0, True), (1, False)):
        assert clause.read(context, summary.loc[index]).passed is expected  # type: ignore[arg-type]


def test_an_alternative_target_control_must_recover_the_target_it_claims() -> None:
    rng = np.random.default_rng(4)
    noise = rng.normal(scale=0.1, size=200)
    rows = pd.DataFrame.from_records(
        [
            {
                "property": "weight_necessity",
                "cell": f"ate__{cell}",
                "role": role,
                "replicate": replicate,
                "n": 1000,
                "requested_replicates": len(noise),
                "failed_replicates": 0,
                "truth": 0.0,
                "estimate": float(value + (0.0 if role == "positive" else 1.0)),
                "std_error": 0.1,
                "covered": 1,
                "rejected": 0,
            }
            for replicate, value in enumerate(noise)
            for cell, role in (("weighted", "positive"), ("omitted_control", "control"))
        ]
    )
    margins = Margins()
    summary = summarize_cells(
        rows,
        margin=margins.standardized_bias,
        confidence_level=margins.confidence_level,
        alpha=margins.alpha,
    )
    summary["passed"] = False
    summary["property_passed"] = pd.Series([None] * len(summary), dtype=object, index=summary.index)
    record = StudyRecord(
        name="test",
        slug="test",
        artifacts=Path("."),
        document="test.md",
        anchor="test",
        scenarios={"test": ("ate",)},
        replicates=len(noise),
        n=1000,
        seed=0,
    )

    alternative_target_necessity_verdicts(
        summary,
        rows,
        record,
        Necessity(
            family="weight_necessity",
            labels=("ate",),
            arms=("weighted", "omitted_control"),
            alternative_truths={"ate": 1.0},
            column="necessity_displacement",
            threshold=0.5,
        ),
    )
    assert summary["passed"].all()
    assert summary["property_passed"].all()

    changed = summary.copy()
    alternative_target_necessity_verdicts(
        changed,
        rows,
        record,
        Necessity(
            family="weight_necessity",
            labels=("ate",),
            arms=("weighted", "omitted_control"),
            alternative_truths={"ate": 0.5},
            column="necessity_displacement",
            threshold=0.5,
        ),
    )
    control = changed.loc[changed["role"] == "control"]
    assert not bool(control["alternative_bias_equivalent"].iloc[0])
    assert not bool(control["passed"].iloc[0])
    assert not changed["property_passed"].any()


def test_a_control_with_no_paired_arm_still_answers_to_its_alternative_target() -> None:
    """``alternative_target_verdicts`` ANDs one named cell and leaves every other cell alone."""
    rng = np.random.default_rng(5)
    noise = rng.normal(scale=0.1, size=2_000)
    rows = pd.DataFrame.from_records(
        [
            {
                "property": "double_robustness",
                "cell": f"ate__{cell}",
                "role": role,
                "replicate": replicate,
                "n": 1000,
                "requested_replicates": len(noise),
                "failed_replicates": 0,
                "truth": 0.0,
                "estimate": float(value + (0.0 if role == "positive" else 1.0)),
                "std_error": 0.1,
                "covered": 1,
                "rejected": 0,
            }
            for replicate, value in enumerate(noise)
            for cell, role in (("mechanism_correct", "positive"), ("both_wrong", "control"))
        ]
    )
    margins = Margins()
    summary = summarize_cells(
        rows,
        margin=margins.standardized_bias,
        confidence_level=margins.confidence_level,
        alpha=margins.alpha,
    )
    summary["passed"] = True
    summary["property_passed"] = pd.Series([None] * len(summary), dtype=object, index=summary.index)
    record = StudyRecord(
        name="test",
        slug="test",
        artifacts=Path("."),
        document="test.md",
        anchor="test",
        scenarios={"test": ("ate",)},
        replicates=len(noise),
        n=1000,
        seed=0,
    )

    recovered = alternative_target_verdicts(
        summary,
        rows,
        record,
        family="double_robustness",
        alternative_truths={"ate__both_wrong": 1.0},
    )
    assert recovered == [True]
    assert summary["passed"].all()
    # Only the named control row carries the alternative columns.
    flagged = summary.set_index("cell")["alternative_bias_equivalent"].notna()
    assert flagged.to_dict() == {"ate__both_wrong": True, "ate__mechanism_correct": False}
    assert summary["property_passed"].isna().all()

    changed = summary.copy()
    recovered = alternative_target_verdicts(
        changed,
        rows,
        record,
        family="double_robustness",
        alternative_truths={"ate__both_wrong": 0.5},
    )
    assert recovered == [False]
    verdicts = changed.set_index("cell")["passed"]
    assert not bool(verdicts["ate__both_wrong"])
    assert bool(verdicts["ate__mechanism_correct"])
    with pytest.raises(ValueError, match="no rows"):
        alternative_target_verdicts(
            changed,
            rows,
            record,
            family="double_robustness",
            alternative_truths={"ate__absent": 0.0},
        )


class TestInterval:
    def test_within_and_outside_are_not_each_others_negation(self) -> None:
        interval = Interval(-0.1, 0.4)
        assert not interval.within(-0.25, 0.25)
        assert not interval.outside(-0.25, 0.25)

    def test_resolution_is_the_tightest_margin_the_interval_could_have_supported(self) -> None:
        assert Interval(0.85, 1.18).resolution(1.0) == pytest.approx(0.18)


class TestExactCoverageInterval:
    @pytest.mark.parametrize(("successes", "trials"), [(380, 400), (1500, 1600), (17, 20)])
    def test_the_endpoints_solve_the_binomial_tail_equations(
        self, successes: int, trials: int
    ) -> None:
        """The defining identities, not a comparison with another implementation.

        The Clopper--Pearson lower endpoint is the ``p`` at which observing at least this
        many successes has probability ``alpha/2``; the upper endpoint is its mirror.
        """
        interval = clopper_pearson(successes, trials, confidence_level=CONFIDENCE)
        tail = (1.0 - CONFIDENCE) / 2.0
        assert binom.sf(successes - 1, trials, interval.low) == pytest.approx(tail, rel=1e-9)
        assert binom.cdf(successes, trials, interval.high) == pytest.approx(tail, rel=1e-9)

    def test_a_degenerate_column_is_reported_as_degenerate(self) -> None:
        assert clopper_pearson(0, 400, confidence_level=CONFIDENCE).low == 0.0
        assert clopper_pearson(400, 400, confidence_level=CONFIDENCE).high == 1.0


class TestStandardErrorCoverageCorrespondence:
    def test_a_correctly_scaled_standard_error_gives_nominal_coverage(self) -> None:
        assert coverage_for_se_ratio(1.0, alpha=0.05) == pytest.approx(0.95)

    def test_the_map_inverts(self) -> None:
        for coverage in (0.88, 0.90, 0.93, 0.95):
            ratio = se_ratio_for_coverage(coverage, alpha=0.05)
            assert coverage_for_se_ratio(ratio, alpha=0.05) == pytest.approx(coverage)

    def test_a_ten_percent_understatement_costs_the_coverage_the_docs_claim(self) -> None:
        assert coverage_for_se_ratio(0.90, alpha=0.05) == pytest.approx(0.9223, abs=5e-5)

    def test_margins_refuse_a_sanity_band_that_would_bind_before_the_coverage_floor(self) -> None:
        with pytest.raises(ValueError, match="tighter than"):
            Margins(coverage_floor=0.90, se_ratio_sanity=(0.95, 1.20))

    def test_the_calibration_band_has_to_be_tighter_than_the_screen_it_sits_inside(self) -> None:
        """Otherwise the calibration cell restates the screen and catches nothing new."""
        with pytest.raises(ValueError, match="adds no claim"):
            Margins(se_ratio_sanity=(0.80, 1.20), calibration_se_ratio=(0.75, 1.25))

    def test_a_calibration_band_no_valid_estimator_could_satisfy_is_refused(self) -> None:
        with pytest.raises(ValueError, match="correctly scaled"):
            Margins(calibration_se_ratio=(1.01, 1.07))
        with pytest.raises(ValueError, match="nominal rate"):
            Margins(alpha=0.05, calibration_coverage=(0.96, 0.99))

    def test_the_calibration_band_is_the_one_that_catches_a_ten_percent_understatement(
        self,
    ) -> None:
        """The gap finding 4 named, stated as an arithmetic fact rather than a policy.

        A standard error 10% too small leaves coverage at 0.922 -- above the 0.90 floor and
        inside the sanity band, which :meth:`Margins.__post_init__` will not let anyone
        tighten past 0.8392.  Only the calibration band separates the two.
        """
        margins = Margins()
        assert coverage_for_se_ratio(0.90, alpha=margins.alpha) > margins.coverage_floor
        assert margins.se_ratio_sanity[0] < 0.90
        assert margins.calibration_se_ratio[0] > 0.90


class TestBootstrapEngine:
    def _arrays(self) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(0)
        values = rng.normal(size=64)
        return {"left": values, "right": values.copy()}

    def test_columns_are_resampled_on_one_index_draw(self) -> None:
        """Two copies of one column must stay identical under resampling.

        This is the pairing the cross-implementation comparison rests on: resample each
        column separately and every paired statistic silently compares replication *i* of one
        implementation with replication *j* of the other.
        """
        samples = bootstrap(
            self._arrays(),
            {"difference": lambda draw: np.abs(draw["left"] - draw["right"]).max(axis=1)},
            replicates=200,
            seed=3,
        )["difference"]
        assert samples.max() == 0.0

    def test_the_same_seed_gives_the_same_interval(self) -> None:
        statistic = {"mean": lambda draw: draw["left"].mean(axis=1)}
        first = bootstrap(self._arrays(), statistic, replicates=500, seed=11)["mean"]
        second = bootstrap(self._arrays(), statistic, replicates=500, seed=11)["mean"]
        assert np.array_equal(first, second)

    def test_unequal_columns_are_refused_rather_than_broadcast(self) -> None:
        with pytest.raises(ValueError, match="different lengths"):
            bootstrap(
                {"a": np.zeros(4), "b": np.zeros(5)},
                {"mean": lambda draw: draw["a"].mean(axis=1)},
                replicates=10,
                seed=0,
            )

    def test_one_sided_bounds_sit_where_the_percentiles_do(self) -> None:
        samples = np.arange(1000, dtype=float)
        assert upper_bound(samples, confidence_level=0.99) == pytest.approx(989.01)
        assert lower_bound(samples, confidence_level=0.99) == pytest.approx(9.99)
        interval = percentile_interval(samples, confidence_level=0.99)
        assert (interval.low, interval.high) == pytest.approx((4.995, 994.005))

    def test_the_block_size_moves_no_draw(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Blocks of any size read one stream, so the size is a matter of speed alone."""
        arrays = self._arrays()
        values = np.column_stack([arrays["left"], arrays["left"] ** 2])
        whole = np.take(
            values, np.random.default_rng(5).integers(0, len(values), size=(300, len(values))), 0
        )
        statistic = {"mean": lambda draw: draw["left"].mean(axis=1)}
        expected = bootstrap(arrays, statistic, replicates=300, seed=5, batch_size=300)["mean"]
        for size in (1, 1_000, 1 << 17):
            monkeypatch.setattr("tests.studies.evidence.properties.BOOTSTRAP_BLOCK_ELEMENTS", size)
            monkeypatch.setattr(inference, "BOOTSTRAP_BLOCK_ELEMENTS", size)
            rng = np.random.default_rng(5)
            blocks = list(bootstrap_draw_blocks(values, replicates=300, rng=rng))
            assert np.array_equal(np.concatenate(blocks), whole)
            assert np.array_equal(
                bootstrap(arrays, statistic, replicates=300, seed=5)["mean"], expected
            )


def _arm(values: np.ndarray, std_errors: np.ndarray, truth: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "replicate": np.arange(len(values)),
            "n": 100,
            "estimate": values,
            "std_error": std_errors,
            "truth": truth + np.arange(len(values)) / 100.0,
            "requested_replicates": len(values),
            "failed_replicates": 0,
        }
    )


class TestOncePerInput:
    """A remembered interval is the interval a fresh draw gives, whichever input moves."""

    DRAWS: ClassVar = {"replicates": 200, "confidence_level": 0.99, "seed": 7}

    def test_a_repeated_input_is_computed_once_and_a_changed_one_again(self) -> None:
        calls: list[int] = []
        values = np.arange(6.0)

        def ask(array: np.ndarray, *settings: int) -> int:
            return once_per_input("probe", [array], settings, lambda: calls.append(0) or len(calls))

        assert ask(values, 1) == ask(values.copy(), 1) == 1
        changed = values.copy()
        changed[3] = np.nextafter(changed[3], 9.0)
        assert [ask(changed, 1), ask(values, 2), ask(values.reshape(2, 3), 1)] == [2, 3, 4]
        assert ask(values, 1) == 1
        with pytest.raises(TypeError, match="object array"):
            ask(values.astype(object), 1)

    def test_every_input_of_each_remembered_interval_is_in_its_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Move one input at a time: the remembered answer must equal the one of an empty memory.

        An input left out of a key would return the interval of the call before it.
        """
        rng = np.random.default_rng(3)
        a, b, se, other = rng.normal(size=(4, 50))
        se, other = np.exp(se), np.exp(other)
        margins = dataclasses.replace(
            clustered_arm_reference.STUDY.margins, bootstrap_replicates=200
        )
        short = dataclasses.replace(margins, bootstrap_replicates=100)
        level = dataclasses.replace(margins, confidence_level=0.9)
        base, options = _arm(a, se), self.DRAWS

        def with_margins(module, function, chosen, *arrays, seed=7):
            def call():
                with monkeypatch.context() as patch:
                    patch.setattr(
                        module, "STUDY", dataclasses.replace(module.STUDY, margins=chosen)
                    )
                    return function(*arrays, seed=seed)

            return call

        moved = [
            options,
            *(
                {**options, name: value}
                for name, value in (("replicates", 100), ("confidence_level", 0.9), ("seed", 8))
            ),
        ]
        families = [
            [lambda o=o: mean_difference_interval(a, **o) for o in moved]
            + [lambda: mean_difference_interval(b, **options)],
            [lambda o=o: ratio_intervals(base, **o) for o in moved]
            + [
                lambda: ratio_intervals(_arm(b, se), **options),
                lambda: ratio_intervals(_arm(a, other), **options),
                lambda: ratio_intervals(base, truth_varies=True, **options),
                lambda: ratio_intervals(base, bound=0.8, **options),
                lambda: ratio_intervals(base, bound=0.9, **options),
                lambda: ratio_intervals(base.assign(n=400), bound=0.9, **options),
            ],
            [lambda o=o: paired_se_ratio_interval(base, _arm(a, other), **o) for o in moved]
            + [
                lambda: paired_se_ratio_interval(_arm(a, other), base, **options),
                lambda: paired_se_ratio_interval(base, _arm(a, other * se), **options),
            ],
        ]
        for module, function in (
            (clustered_arm_reference, clustered_arm_reference.rms_ratio_interval),
            (clustered_arm_reference, clustered_arm_reference.median_ratio_interval),
            (snmm_near_floor, snmm_near_floor.rms_ratio_interval),
        ):
            families.append(
                [
                    with_margins(module, function, margins, a, se),
                    with_margins(module, function, short, a, se),
                    with_margins(module, function, level, a, se),
                    with_margins(module, function, margins, a, se, seed=8),
                    with_margins(module, function, margins, b, se),
                    with_margins(module, function, margins, a, other),
                ]
            )
        for calls in families:
            fresh = []
            for call in calls:
                monkeypatch.setattr(inference, "_REMEMBERED", {})
                fresh.append(call())
            # Each input moves its own answer, so an omitted one could not pass unseen.
            assert all(x != y for x, y in itertools.combinations(fresh, 2))
            monkeypatch.setattr(inference, "_REMEMBERED", {})
            assert [call() for call in calls] == fresh
            assert [call() for call in calls] == fresh


class TestPairing:
    def _rows(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "replicate": [0, 0, 1, 1, 2, 2],
                "implementation": ["a", "b"] * 3,
                "estimate": [1.0, 1.1, 2.0, 2.2, 3.0, 3.3],
                "std_error": [0.1, 0.1, 0.2, math.nan, 0.3, 0.3],
            }
        )

    def test_a_gap_in_one_column_drops_the_replication_from_all_of_them(self) -> None:
        paired = paired_wide(
            self._rows(),
            ("estimate", "std_error"),
            implementations=("a", "b"),
        )
        assert paired.dropped == 1
        assert paired.column("estimate", "a").tolist() == [1.0, 3.0]
        assert paired.column("estimate", "b").tolist() == [1.1, 3.3]

    def test_a_missing_row_reaches_the_pairing_only_as_a_recorded_failure(self) -> None:
        """The pairing reports a drop; the refusal of an unrecorded one is the schema's (RM39a2)."""
        rows = self._rows().loc[lambda frame: ~frame["std_error"].isna()]
        paired = paired_wide(rows, ("estimate",), implementations=("a", "b"))
        assert paired.dropped == 1 and len(paired) == 2

    def test_a_missing_implementation_is_named(self) -> None:
        with pytest.raises(KeyError, match="absent"):
            paired_wide(self._rows(), ("estimate",), implementations=("a", "c"))


def _biased_sample(bias: float, replicates: int, *, seed: int = 5) -> np.ndarray:
    """Errors of an estimator whose bias is a fixed fraction of its sampling spread."""
    rng = np.random.default_rng(seed)
    draws = rng.normal(size=replicates)
    return bias + (draws - draws.mean()) / draws.std(ddof=1)


class TestVerdictsDoNotPunishEvidence:
    """The framework's property: with the summary fixed, more replications keep a verdict.

    Each test runs the same estimator -- a fixed bias of a fifth of a standard deviation, or
    a fixed 93% coverage -- at four Monte Carlo budgets, and asserts the bounded-margin rule
    is stable while exhibiting the significance-shaped rule that flips.  The flipping rule is
    not a strawman: both were in the study this framework replaced.

    The empirical summary is held fixed across budgets, so these tests show the mechanism
    behind the limit (the interval narrowing around a fixed summary), not the probability
    itself: a property strictly inside its margin passes with probability tending to one.
    It is not a sample-path guarantee:
    :meth:`test_one_more_replication_can_lose_a_realized_verdict` pins a realized verdict that
    one added replication reverses (Codex Q2).
    """

    BUDGETS = (200, 800, 3200, 12800)

    @staticmethod
    def _never_lost(flags: list[bool]) -> bool:
        """A verdict, once earned, is not taken away at a larger budget with the same summary."""
        return all(later >= earlier for earlier, later in itertools.pairwise(flags))

    def test_standardized_bias_equivalence_survives_more_replications(self) -> None:
        verdicts = [
            standardized_bias_verdict(
                _biased_sample(0.20, replicates), margin=0.25, confidence_level=CONFIDENCE
            ).equivalent
            for replicates in self.BUDGETS
        ]
        assert self._never_lost(verdicts), verdicts
        assert verdicts[0] is False, "the smallest budget should not already be able to say this"
        assert verdicts[-1] is True, verdicts

    def test_the_significance_rule_it_replaced_flips_the_other_way(self) -> None:
        """``|bias| <= 3.5 * bias_se`` on the same estimator, for contrast.

        Not a strawman: this was the ``truth_compatible`` rule in the study that this
        framework replaced, and it is why quadrupling the replication count would have turned
        the published suite red without a line of estimator code changing.
        """
        flags = []
        for replicates in self.BUDGETS:
            errors = _biased_sample(0.20, replicates)
            bias_se = float(np.std(errors, ddof=1) / math.sqrt(replicates))
            flags.append(abs(float(np.mean(errors))) <= 3.5 * bias_se)
        assert self._never_lost(list(reversed(flags))), flags
        assert flags[0] is True and flags[-1] is False, flags

    def test_a_real_deficiency_is_established_rather_than_tolerated(self) -> None:
        """The margin cuts both ways: a bias beyond it is *shown* to be beyond it."""
        verdicts = [
            standardized_bias_verdict(
                _biased_sample(0.35, replicates), margin=0.25, confidence_level=CONFIDENCE
            ).discriminated
            for replicates in self.BUDGETS
        ]
        assert self._never_lost(verdicts), verdicts
        assert verdicts[0] is False and verdicts[-1] is True, verdicts
        assert not any(
            standardized_bias_verdict(
                _biased_sample(0.35, replicates), margin=0.25, confidence_level=CONFIDENCE
            ).equivalent
            for replicates in self.BUDGETS
        )

    @staticmethod
    def _covered(rate_: float, replicates: int) -> int:
        return round(rate_ * replicates)

    def test_a_coverage_floor_survives_more_replications(self) -> None:
        verdicts = [
            clopper_pearson(
                self._covered(0.93, replicates), replicates, confidence_level=CONFIDENCE
            ).low
            >= 0.90
            for replicates in self.BUDGETS
        ]
        assert self._never_lost(verdicts), verdicts
        assert verdicts[-1] is True, verdicts

    def test_one_more_replication_can_lose_a_realized_verdict(self) -> None:
        """The monotonicity above holds the coverage rate fixed; one run's count does not.

        376 of 400 covered clears the 0.90 floor.  Adding one replication that misses moves
        the rate from 0.9400 to 0.9377 and the lower bound below the floor, which is why
        ``how-to-read.md`` states the guarantee for the probability of a pass.
        """
        before = clopper_pearson(376, 400, confidence_level=CONFIDENCE).low
        after = clopper_pearson(376, 401, confidence_level=CONFIDENCE).low
        assert before == pytest.approx(0.9025959242, abs=1e-8)
        assert after == pytest.approx(0.8997982246, abs=1e-8)
        assert before >= 0.90 > after

    def test_requiring_the_interval_to_contain_nominal_coverage_flips(self) -> None:
        """The clause this replaced, on an estimator whose true coverage is 93%."""
        flags = [
            clopper_pearson(
                self._covered(0.93, replicates), replicates, confidence_level=CONFIDENCE
            ).contains(0.95)
            for replicates in self.BUDGETS
        ]
        assert self._never_lost(list(reversed(flags))), flags
        assert flags[0] is True and flags[-1] is False, flags


class TestRateEstimator:
    def _rows(self, exponent: float, *, replicates: int = 400, seed: int = 1) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        frames = []
        for size in (500, 2000, 8000):
            spread = size**exponent
            estimates = rng.normal(scale=spread, size=replicates)
            frames.append(
                pd.DataFrame(
                    {
                        "property": "rate",
                        "cell": f"n_{size}",
                        "n": size,
                        "truth": 0.0,
                        "estimate": estimates,
                        "std_error": np.full(replicates, spread * 1.96 / norm.ppf(0.975)),
                        "covered": 1,
                        "rejected": 0,
                        "requested_replicates": replicates,
                        "failed_replicates": 0,
                        "replicate": np.arange(replicates),
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def _fitted(self, exponent: float, *, replicates: int = 400, seed: int = 1) -> Rate:
        return rate(
            self._rows(exponent, replicates=replicates, seed=seed),
            property_name="rate",
            statistic="spread",
            bootstrap_replicates=2000,
            confidence_level=CONFIDENCE,
            seed=0,
        )

    def test_a_root_n_sampling_distribution_is_recognised(self) -> None:
        fitted = self._fitted(-0.5)
        assert fitted.equivalent_to(-0.5, ROOT_N_SLOPE_MARGIN)
        assert fitted.excludes(-0.25)

    def test_a_slower_contraction_is_rejected(self) -> None:
        """The check has to be able to fail, which the ratio of two mean standard errors could not."""
        fitted = self._fitted(-0.25)
        assert not fitted.equivalent_to(-0.5, ROOT_N_SLOPE_MARGIN)
        assert not fitted.excludes(-0.25)

    def test_the_margin_bounded_rate_verdict_survives_more_replications(self) -> None:
        """The rule the studies use, on a distribution that really does contract at root-n."""
        verdicts = [
            self._fitted(-0.5, replicates=replicates).equivalent_to(-0.5, ROOT_N_SLOPE_MARGIN)
            for replicates in (200, 800, 3200)
        ]
        assert all(verdicts), verdicts

    def test_requiring_the_interval_to_contain_the_exact_rate_flips_the_other_way(self) -> None:
        """The clause this replaced, on a sampling distribution that is root-n for any purpose.

        An exponent of -0.52 is inside any margin a study of this kind declares, and the
        published reported-SE rate cleared exact containment of -1/2 by 4.4e-5 -- so the rule
        was one quadrupling away from turning a passing study red with no estimator change.
        """
        flags = [
            self._fitted(-0.52, replicates=replicates).consistent_with(-0.5)
            for replicates in (200, 800, 3200)
        ]
        assert flags[0] is True and flags[-1] is False, flags
        assert all(
            self._fitted(-0.52, replicates=replicates).equivalent_to(-0.5, ROOT_N_SLOPE_MARGIN)
            for replicates in (200, 800, 3200)
        )

    def test_two_sizes_are_refused_because_a_ratio_is_not_a_rate(self) -> None:
        rows = self._rows(-0.5)
        with pytest.raises(ValueError, match="at least three"):
            rate(
                rows.loc[rows["n"] != 2000],
                property_name="rate",
                statistic="spread",
                bootstrap_replicates=100,
                confidence_level=CONFIDENCE,
                seed=0,
            )


class TestResamplingStreams:
    """Two published intervals must not share their bootstrap indices."""

    def test_every_named_stream_of_every_study_is_distinct(self) -> None:
        labels = [
            ("root_n_rate", "empirical_sd"),
            ("root_n_rate", "reported_se"),
            ("interval_calibration", "correctly_specified"),
            ("crossfit_overfitting", "in_sample_control"),
            ("crossfit_overfitting", "coverage_gain"),
            ("performance", "cleverly", "binary", "ate"),
            ("equivalence", "binary", "ate"),
        ]
        studies = registered()
        seeds = [stream_seed(study, *label) for study in studies for label in labels]
        assert len(set(seeds)) == len(seeds), "two analyses would resample on the same stream"

    def test_the_two_rate_rows_no_longer_share_a_per_size_stream(self) -> None:
        """``rate`` spawns its per-size children instead of adding the size index.

        Adding it made ``empirical_sd``'s stream for one size identical to ``reported_se``'s
        for the next, because the two callers' base seeds were themselves one apart -- so
        two of the three sizes behind each published slope were resampled identically.
        """
        study = registered()[0]

        def children(cell: str) -> set[tuple[int, ...]]:
            root = np.random.SeedSequence(stream_seed(study, "root_n_rate", cell))
            return {(*child.spawn_key, child.entropy) for child in root.spawn(3)}

        assert not children("empirical_sd") & children("reported_se")


class TestReplicationAccounting:
    @staticmethod
    def _complete_rows() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "property": "p",
                "cell": "c",
                "replicate": [0, 1, 2],
                "n": 100,
                "requested_replicates": 3,
                "failed_replicates": 0,
                "truth": 0.0,
                "estimate": [0.1, -0.1, 0.0],
                "std_error": [0.1, 0.1, 0.1],
                "covered": [1, 1, 1],
                "rejected": [0, 0, 0],
            }
        )

    @staticmethod
    def _short_rows(*, failed: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "property": "p",
                "cell": "c",
                "replicate": [0, 1],
                "n": 100,
                "requested_replicates": 3,
                "failed_replicates": failed,
                "truth": 0.0,
                "estimate": [0.1, -0.1],
                "std_error": [0.1, 0.1],
                "covered": [1, 1],
                "rejected": [0, 0],
            }
        )

    def test_a_recorded_lost_replication_is_accepted(self) -> None:
        # RM39 b2: the driver stamps the record, and the stamp explains the gap.
        require_accounted(self._short_rows(failed=1))
        summary = summarize_cells(
            self._short_rows(failed=1).assign(role="positive"),
            margin=0.25,
            confidence_level=0.99,
            alpha=0.05,
        )
        assert summary.loc[0, ["replicates", "failed_replicates"]].tolist() == [2, 1]

    def test_a_lost_replication_without_its_stamp_stops_the_summary(self) -> None:
        with pytest.raises(ValueError, match="do not explain"):
            require_accounted(self._short_rows(failed=0))

    def test_a_stamp_that_does_not_match_the_gap_stops_the_summary(self) -> None:
        with pytest.raises(ValueError, match="do not explain"):
            require_accounted(self._short_rows(failed=2))

    def test_a_cell_that_lost_replications_needs_two_survivors(self) -> None:
        rows = self._short_rows(failed=2).iloc[:1]
        with pytest.raises(ValueError, match="two survivors"):
            require_accounted(rows)

    def test_a_complete_one_replication_cell_is_accepted(self) -> None:
        rows = self._complete_rows().iloc[:1].assign(requested_replicates=1)
        require_accounted(rows)

    def test_duplicate_and_missing_replication_ids_stop_the_summary(self) -> None:
        rows = self._complete_rows()
        rows.loc[1, "replicate"] = 0
        with pytest.raises(ValueError, match="duplicate or missing replicate ids"):
            require_accounted(rows)

    def test_fractional_replication_ids_stop_the_summary(self) -> None:
        rows = self._complete_rows()
        rows["replicate"] += 0.1
        with pytest.raises(ValueError, match="duplicate or missing replicate ids"):
            require_accounted(rows)

    @pytest.mark.parametrize("column", ["requested_replicates", "failed_replicates"])
    def test_inconsistent_replication_metadata_stops_the_summary(self, column: str) -> None:
        rows = self._complete_rows()
        rows.loc[1, column] = 17
        with pytest.raises(ValueError, match=f"inconsistent {column.split('_')[0]}"):
            require_accounted(rows)

    @pytest.mark.parametrize("column", ["requested_replicates", "failed_replicates"])
    def test_fractional_replication_metadata_stops_the_summary(self, column: str) -> None:
        rows = self._complete_rows()
        rows[column] = rows[column].astype(float) + 0.5
        with pytest.raises(ValueError, match="non-integer"):
            require_accounted(rows)


class TestScoreAuditAccounting:
    @staticmethod
    def _data() -> dict[str, pd.DataFrame]:
        return {
            claims.FIT_DIAGNOSTICS: pd.DataFrame(
                {
                    "implementation": ["cleverly", "reference"] * 2,
                    "scenario": ["z0", "z0", "z1", "z1"],
                    "replicate": [0, 0, 1, 1],
                    "score_passed": [True, False, False, True],
                }
            )
        }

    @classmethod
    def _record(cls, directory: Path) -> StudyRecord:
        """A record whose committed ``fit-diagnostics.csv`` is :meth:`_data`'s audit."""
        cls._data()[claims.FIT_DIAGNOSTICS].to_csv(
            directory / claims.FIT_DIAGNOSTICS_FILE, index=False
        )
        return _seed_record(
            artifacts=directory,
            reference="reference",
            comparison="matching implementation",
            extra_artifacts=(claims.FIT_DIAGNOSTICS_FILE,),
        )

    def test_one_count_describes_two_paired_score_audits(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)
        data = self._data()
        assert claims.value(record, "score_audited_fits", data) == 2
        assert claims.value(record, "subject_score_failures", data) == 1
        assert claims.value(record, "reference_score_failures", data) == 1

    def test_a_missing_reference_audit_row_is_refused(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)
        data = self._data()
        data[claims.FIT_DIAGNOSTICS] = data[claims.FIT_DIAGNOSTICS].drop(index=3)
        with pytest.raises(ValueError, match="not paired"):
            claims.value(record, "score_audited_fits", data)

    def test_a_duplicate_audit_key_is_refused(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)
        data = self._data()
        duplicate = data[claims.FIT_DIAGNOSTICS].iloc[[0]]
        data[claims.FIT_DIAGNOSTICS] = pd.concat(
            [data[claims.FIT_DIAGNOSTICS], duplicate], ignore_index=True
        )
        with pytest.raises(ValueError, match="duplicate score-audit"):
            claims.value(record, "subject_score_failures", data)


class TestMechanismDiagnostics:
    """The per-arm OAT study writes ``fit-diagnostics.csv`` with mechanism columns, not a score
    audit.  The header decides which aggregates a study gains, so neither vocabulary reads a
    file of the other schema."""

    @staticmethod
    def _data() -> dict[str, pd.DataFrame]:
        return {
            claims.FIT_DIAGNOSTICS: pd.DataFrame(
                {
                    "scenario": ["z0", "z0", "z1", "z1"],
                    "replicate": [0, 1, 0, 1],
                    "rows_at_bound": [0.0, 2.0, 0.0, 0.0],
                    "gn_max_abs_diff": [1e-9, 5e-3, 3e-8, 2e-9],
                }
            )
        }

    @classmethod
    def _record(cls, directory: Path) -> StudyRecord:
        cls._data()[claims.FIT_DIAGNOSTICS].to_csv(
            directory / claims.FIT_DIAGNOSTICS_FILE, index=False
        )
        return _seed_record(
            artifacts=directory,
            reference="reference",
            comparison="matching implementation",
            extra_artifacts=(claims.FIT_DIAGNOSTICS_FILE,),
        )

    def test_the_mechanism_counts_read_the_committed_columns(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)
        data = self._data()
        assert claims.value(record, "mechanism_fits_with_rows_at_bound", data) == 1
        assert claims.value(record, "mechanism_max_rows_at_bound", data) == 2
        assert claims.value(record, "mechanism_max_gap", data) == 5e-3
        # The replication at a bound is the one with the large gap; off the bound, 3e-8.
        assert claims.value(record, "mechanism_max_gap_off_bound", data) == 3e-8

    def test_neither_schema_gains_the_other_vocabulary(self, tmp_path: Path) -> None:
        mechanism = set(claims.quantities(self._record(tmp_path)))
        audit_directory = tmp_path / "audit"
        audit_directory.mkdir()
        audit = set(claims.quantities(TestScoreAuditAccounting._record(audit_directory)))
        assert "score_audited_fits" in audit
        assert "mechanism_max_gap" in mechanism
        assert not {name for name in mechanism if "score" in name}
        assert not {name for name in audit if name.startswith("mechanism_")}


class TestOptionalReferenceArtifacts:
    def test_a_design_gap_row_is_quoted_by_reference(self, tmp_path: Path) -> None:
        pd.DataFrame(
            {"scenario": ["z0", "z1"], "estimand": ["ate", "ate"], "mean_design_gap": [0.5, 0.25]}
        ).to_csv(tmp_path / claims.DESIGN_GAP_FILE, index=False)
        record = _seed_record(artifacts=tmp_path, extra_artifacts=(claims.DESIGN_GAP_FILE,))
        data = {claims.DESIGN_GAP: pd.read_csv(tmp_path / claims.DESIGN_GAP_FILE)}
        assert claims.value(record, "design_gap[z1/ate]:mean_design_gap", data) == 0.25

    def test_a_study_without_the_file_cannot_quote_it(self) -> None:
        with pytest.raises(KeyError, match="does not publish"):
            claims.value(_seed_record(), "design_gap[z1/ate]:mean_design_gap", {})


class TestPrintedValues:
    @pytest.mark.parametrize(
        ("printed", "expected"),
        [("0.0145", True), ("0.0146", False), ("0.015", True), ("0.01", True), ("0.02", False)],
    )
    def test_a_quoted_figure_must_be_the_rounding_of_the_computed_one(
        self, printed: str, expected: bool
    ) -> None:
        assert matches(printed, 0.0145269) is expected

    def test_percentages_and_thousands_separators_are_understood(self) -> None:
        assert matches("88.75%", 0.8875)
        assert matches("1,600", 1600.0)

    @pytest.mark.parametrize(
        ("printed", "expected"),
        [("4.449e-08", True), ("4.45e-08", True), ("4e-08", True), ("4.448e-08", False)],
    )
    def test_a_scientific_figure_is_checked_to_its_significant_digits(
        self, printed: str, expected: bool
    ) -> None:
        assert matches(printed, 4.448596227441203e-08) is expected

    def test_a_figure_too_small_for_decimals_is_not_printed_as_zero(self) -> None:
        """The rule the six-decimal floor broke.

        ``0.000000`` is what a paired margin utilization of ``4.45e-08`` used to print as, and
        it is a *correct* rounding at six decimals -- ``matches`` was never wrong.  What was
        wrong is that a literal zero rounds to the same six decimals, so the published cell
        could not distinguish a comparison agreeing to solver precision from one never made.
        ``render`` is what has to tell them apart, and now does.
        """
        assert matches("0.000000", 4.448596227441203e-08)
        assert render(4.448596227441203e-08) == "4.449e-08"
        assert render(0.0) == "0"
        assert render(4.448596227441203e-08) != render(0.0)

    def test_a_declared_precision_shows_an_agreement_four_decimals_hides(self) -> None:
        """The rule the four-decimal rung breaks, one rung up from the zero it printed.

        ``render`` reads one value, so it cannot see a claim of agreement *between* two rows.
        An exact efficiency bound and the standard error measured against it agree to seven
        digits and print as the same four, which reads as a coincidence rather than as an
        implementation attaining its bound.  A study declares the precision that claim needs.
        """
        bound, subject = 0.13204392, 0.13204485
        assert render(bound) == render(subject)
        assert render(bound, 7) != render(subject, 7)
        assert render(bound, 7) == "0.1320439"

    def test_a_declared_precision_widens_and_never_narrows(self) -> None:
        """A declaration adds digits a claim needs.  It cannot take away digits a value earned."""
        assert render(0.000_204_392, 4) == render(0.000_204_392) == "0.000204"
        assert render(4.448596227441203e-08, 7) == "4.449e-08"
        assert render(2000.0, 7) == "2000.0000000"
        assert render(2000.0) == "2000"

    def test_a_student_interval_needs_more_than_one_value(self) -> None:
        with pytest.raises(ValueError, match="at least two"):
            student_interval(np.array([1.0]), confidence_level=CONFIDENCE)


class TestDiagnosticRowsDoNotScore:
    """A row with no rule to fail must not raise the published pass ratio.

    ``fold_policy_diagnostics`` writes ``passed`` and ``property_passed`` ``True`` on every
    fold-policy row, because the family reports a comparison and decides no verdict.  Before
    the exclusion below, the stacked CV-TMLE row published ``17/17`` where the same study had
    published ``14/14`` with no diagnostic family at all, so the ratio improved by three rows
    that cannot fail.  The mutation control is the second test: it restores the arithmetic
    that produced ``17/17``, and it must move the count.
    """

    @staticmethod
    def _properties(diagnostics: int, *, diagnostic_passed: bool = True) -> pd.DataFrame:
        scored = pd.DataFrame(
            {
                "property": ["double_robustness", "double_robustness"],
                "cell": ["both_correct", "both_wrong"],
                "role": ["positive", "control"],
                "passed": [True, False],
                "property_passed": [True, True],
            }
        )
        if not diagnostics:
            return scored
        reported = pd.DataFrame(
            {
                "property": "fold_policy",
                "cell": [f"policy_{index}" for index in range(diagnostics)],
                "role": DIAGNOSTIC_ROLE,
                "passed": diagnostic_passed,
                "property_passed": diagnostic_passed,
            }
        )
        return pd.concat([scored, reported], ignore_index=True)

    def _counts(self, frame: pd.DataFrame) -> tuple[float, float, float]:
        record = registered()[0]
        data = {"properties": frame}
        return tuple(  # type: ignore[return-value]
            claims.value(record, name, data)
            for name in ("property_cells_passed", "property_cells_total", "property_cells_reported")
        )

    def test_adding_diagnostic_rows_cannot_move_the_pass_count(self) -> None:
        assert self._counts(self._properties(0)) == (1.0, 2.0, 0.0)
        assert self._counts(self._properties(3)) == (1.0, 2.0, 3.0)
        assert self._counts(self._properties(9)) == (1.0, 2.0, 9.0)

    def test_a_failing_diagnostic_row_cannot_move_it_either(self) -> None:
        """The exclusion is by role, not by the value of ``passed``.

        A diagnostic row that arrived ``False`` would otherwise lower the ratio, which is the
        same defect in the other direction: the count would report a verdict nobody declared.
        """
        assert self._counts(self._properties(3, diagnostic_passed=False)) == (1.0, 2.0, 3.0)

    def test_the_arithmetic_it_replaced_counts_them(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(claims, "_scored", lambda frame: frame)
        assert self._counts(self._properties(3)) == (4.0, 5.0, 3.0)


class TestAReferenceWithABracketedKey:
    """A key may carry one balanced pair of brackets, and an unbalanced one does not resolve.

    The learned-rule estimand is ``ey_learned_rule[learned rule]``, so a page that quotes a
    per-law endpoint names ``performance[<implementation>/<law>/ey_learned_rule[learned
    rule]]:coverage``.  A pattern that stopped at the first ``]`` could not read it, and one
    that ran to the last ``]:`` would also read a stray ``]`` into the key.
    """

    ESTIMAND = "ey_learned_rule[learned rule]"

    def _data(self) -> dict[str, pd.DataFrame]:
        return {
            "performance": pd.DataFrame(
                {
                    "implementation": ["subject", "subject"],
                    "scenario": ["z0", "z1"],
                    "estimand": [self.ESTIMAND, self.ESTIMAND],
                    "coverage": [0.8938, 0.9465],
                }
            )
        }

    def test_a_bracketed_estimand_resolves(self) -> None:
        name = f"performance[subject/z1/{self.ESTIMAND}]:coverage"
        assert claims.value(_seed_record(), name, self._data()) == 0.9465

    @pytest.mark.parametrize(
        "name",
        [
            "performance[subject/z1/ey_learned_rule[learned rule]]]:coverage",
            "performance[subject/z1/ey_learned_rule[learned rule]:coverage",
            "performance[subject/z1]]:coverage",
        ],
    )
    def test_an_unbalanced_bracket_is_rejected(self, name: str) -> None:
        assert claims._REFERENCE.match(name) is None
        with pytest.raises(KeyError, match="not a known quantity"):
            claims.value(_seed_record(), name, self._data())


def test_a_cell_summary_is_the_summary_of_the_cells_records() -> None:
    """``cell_summary`` builds from columns what one record per row gives, field for field."""
    rng = np.random.default_rng(20_261_031)
    size = 40
    estimates = rng.normal(size=size)
    estimates[3] = np.nan
    truths = rng.normal(size=size)
    std_errors = rng.uniform(0.5, 1.5, size)
    covered = rng.integers(0, 2, size)
    rejected = rng.integers(0, 2, size).astype(float)
    rejected[5] = 0.0
    records = tuple(
        ReplicationRecord(
            replicate=index,
            seed=-1,
            estimand="cell",
            truth=float(truth),
            estimate=float(estimate),
            std_error=float(std_error),
            lower=float(estimate - 1.96 * std_error),
            upper=float(estimate + 1.96 * std_error),
            covered=bool(hit),
            rejected=bool(reject),
            inference_estimate=float(estimate),
            alpha=0.05,
        )
        for index, (estimate, truth, std_error, hit, reject) in enumerate(
            zip(estimates, truths, std_errors, covered, rejected, strict=True)
        )
    )
    expected = summarize_replications(records, estimand="cell", n=400)
    built = cell_summary(estimates, truths, std_errors, covered, rejected, n=400, alpha=0.05)
    for field in dataclasses.fields(expected):
        want, got = getattr(expected, field.name), getattr(built, field.name)
        if isinstance(want, np.ndarray) or isinstance(got, np.ndarray):
            np.testing.assert_array_equal(got, want, err_msg=field.name, strict=True)
        else:
            assert got == want, field.name


def test_cell_groups_select_what_a_mask_selects() -> None:
    rows = pd.DataFrame(
        {
            "property": ["a", "b", "a", "a", "b"],
            "cell": ["x", "x", "y", "x", "y"],
            "estimate": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=[10, 11, 12, 13, 14],
    )
    groups = cell_groups(rows, "a")
    assert sorted(groups) == ["x", "y"]
    for cell, group in groups.items():
        masked = rows.loc[(rows["property"] == "a") & (rows["cell"] == cell)]
        pd.testing.assert_frame_equal(group, masked)


def test_a_study_s_row_files_are_read_on_their_first_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A document or a claim that reads no replication row holds none."""
    record = next(
        study
        for study in registered()
        if study.artifact("property-replicates.parquet").exists()
        and study.artifact("replicates.parquet").exists()
    )
    read: list[str] = []
    original = claims.read_rows

    def counted(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
        read.append(path.name)
        return original(path, columns)

    monkeypatch.setattr(claims, "read_rows", counted)
    data = claims.load(record)
    assert read == []
    assert "property_replicates" in data and "replicates" in data
    assert data.get("absent") is None
    rows = data["property_replicates"]
    assert read == ["property-replicates.parquet"]
    assert data["property_replicates"] is rows
    pd.testing.assert_frame_equal(rows, original(record.artifact("property-replicates.parquet")))
    with pytest.raises(KeyError):
        data["absent"]


def test_a_pattern_of_keys_reads_an_extreme_only_under_an_aggregate_suffix() -> None:
    """``__min``/``__max``/``__mean`` read a column over the rows a key pattern selects.

    A plain column keeps its one-row rule, so a pattern without a suffix is refused rather than
    reading whichever row the pattern happens to select first.
    """
    frame = pd.DataFrame(
        {
            "property": ["p", "p", "p", "q"],
            "cell": ["a__indep", "b__indep", "a__draw0", "a__indep"],
            "se_ratio": [0.3, 0.2, 0.95, 9.0],
        }
    )
    record = SimpleNamespace(slug="toy")
    data = {"properties": frame}
    read = claims.value
    assert read(record, "properties[p/*__indep]:se_ratio__max", data) == 0.3
    assert read(record, "properties[p/*__indep]:se_ratio__min", data) == 0.2
    assert read(record, "properties[p/*]:se_ratio__mean", data) == pytest.approx(1.45 / 3)
    assert read(record, "properties[p/a__draw0]:se_ratio", data) == 0.95
    with pytest.raises(KeyError, match="expected exactly one"):
        read(record, "properties[p/*__indep]:se_ratio", data)
    with pytest.raises(KeyError, match="selects no row"):
        read(record, "properties[p/*__none]:se_ratio__max", data)


def test_a_sizing_record_is_read_by_its_json_path() -> None:
    sizing = pd.DataFrame({"value": ['{"family_pass": {"pooled": 0.96}, "ladder_pass": 0.99}']})
    record = SimpleNamespace(slug="toy")
    data = {claims.SIZING: sizing}
    assert claims.value(record, "sizing[family_pass]:pooled", data) == 0.96
    assert claims.value(record, "sizing[]:ladder_pass", data) == 0.99
    with pytest.raises(KeyError, match="no key"):
        claims.value(record, "sizing[family_pass]:repeated", data)


@pytest.mark.parametrize("column", ["covered", "rejected"])
@pytest.mark.parametrize("bad", [None, pd.NA, np.nan, np.inf, -np.inf, 2, -1, "1", 1j, 1 - 1e-12])
def test_cell_summary_refuses_invalid_flags(column, bad):
    flags = {"covered": [True], "rejected": [0]}
    flags[column] = [bad]
    with pytest.raises(ValueError):
        cell_summary([1], [1], [1], **flags, n=1, alpha=0.05)


@pytest.mark.parametrize("dtype", [bool, np.int64, np.uint8, float, object])
def test_cell_summary_flag_arrays(dtype):
    flags = np.array([0, 1], dtype=dtype)
    result = cell_summary([1, 1], [1, 1], [1, 1], flags, flags, n=2, alpha=0.05)
    np.testing.assert_array_equal(result.covered, [0.0, 1.0])
    if dtype is not bool:
        flags[1] = 2
        with pytest.raises(ValueError, match="flag"):
            cell_summary([1, 1], [1, 1], [1, 1], flags, flags, n=2, alpha=0.05)
