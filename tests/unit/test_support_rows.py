"""The support rows and the cases that stand for them.

Each row of ``cleverly._support_rows`` names the studies that cover it. Each case of
``tests/studies/support_cases.py`` builds one fit of that configuration, or runs a study's own
fit to its classifier, and the case must classify onto its own row. A case that lands on another row fails, so a row cannot pass on
the evidence of a different study. The controls at the end change one setting of a case and
require the classification to move.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV

from cleverly._inference_status import CLUSTER_INTERVAL_FLOORS
from cleverly._support import (
    KEY_AXES,
    REGIMEN_KINDS,
    SupportRow,
    classify,
    classify_key,
    density_learner_family,
    point_key,
    regimen_kinds,
    registered_rows,
)
from cleverly._support_folds import MEASURED_FOLDS
from cleverly._support_rows import (
    EXEMPT_STUDIES,
    FAMILY_THEORY,
    LONGITUDINAL_ROWS,
    OPTION_ALLOWLIST,
    POINT_ROWS,
    merge_rows,
    rows_over,
)
from tests.studies.evidence.registry import ROOT, registered
from tests.studies.support_cases import (
    CASES,
    Observed,
    RowCase,
    _build,
    classification,
    frame,
)

ALL_ROWS = (*POINT_ROWS, *LONGITUDINAL_ROWS)
ROWS = {row.id: row for row in ALL_ROWS}
KINDS = {
    "point",
    "wald",
    "wald_t",
    "band",
    "bootstrap",
    "bootstrap_bca",
    "bootstrap_band",
    "derived",
    # Fix-5: ``variance="policy_weighted"``, licensed from ``mtp-policy-variance``.
    "wald_policy",
    # X123 (g): the binned restricted means, licensed from their RMST cells.
    "restricted_mean",
    "restricted_mean_difference",
}
OUTCOME_KINDS = {"end_of_study", "survival", "competing", "repeated"}
#: The options of X76 in a point key, at the values of a fit that declares none of them.
X76_POINT_DEFAULTS: dict[str, Any] = {
    "stopping": "relative",
    "step_bound": "none",
    "iterate": "last",
    "outcome_by_arm": False,
    "patience": False,
    "treatment_adjustment": False,
}
#: The rows, by id prefix, whose study declares an X76 option.  ``conditional-projection``
#: fits one outcome regression per arm.
X76_POINT_ROW_OPTIONS: dict[str, dict[str, Any]] = {
    "T49": {"outcome_by_arm": True},
    "T50": {"outcome_by_arm": True},
    # projection-evidence measured the pooled outcome regression on these keys.
    "T49.pooled": {"outcome_by_arm": False},
    "T50.pooled": {"outcome_by_arm": False},
    # projection-methods fits DR-TMLE and the per-arm C-TMLE with one pooled outcome regression.
    "T49.drtmle": {"outcome_by_arm": False},
    "T49.ctmle_oat": {"outcome_by_arm": False},
    "T53": {"outcome_by_arm": True},
    "T54": {"treatment_adjustment": True},
    # replicate-weight-tmle fits one outcome regression per arm in every cell.
    "T59": {"outcome_by_arm": True},
    "T52.scaled_var": {"stopping": "scaled_var"},
    "T52.sample_size": {"stopping": "sample_size"},
    "C12": {"patience": True},
}
X76_LONGITUDINAL_DEFAULTS: dict[str, Any] = {
    "ratio_trim": False,
    "markov_order": False,
    "stopping": "relative",
    "step_bound": "none",
    "iterate": "last",
}
#: The longitudinal rows, by id prefix, whose study declares an X76 option. ``row_options`` reads
#: a bare entry for every row of that first segment.
X76_LONGITUDINAL_ROW_OPTIONS: dict[str, dict[str, Any]] = {
    "G56": {"ratio_trim": True},
    "G65": {"ratio_trim": True},
    "G57": {"markov_order": True},
    "G55.scaled_var": {"stopping": "scaled_var"},
    "G55.sample_size": {"stopping": "sample_size"},
    "G41.ltmle_cross_fitted_stopping": {"stopping": "sample_size", "step_bound": "search"},
}


def row_options(declared: dict[str, dict[str, Any]], row_id: str) -> dict[str, Any]:
    """The options a row declares, read by its first id segment and by its first two."""
    parts = row_id.split(".")
    return declared.get(parts[0], {}) | declared.get(".".join(parts[:2]), {})


def engine_clashes(rows: tuple[SupportRow, ...]) -> set[str]:
    """The dotted rows whose engine differs from the row of their bare first id segment."""
    by_id = {row.id: row for row in rows}
    return {
        row.id
        for row in rows
        if "." in row.id
        and (bare := by_id.get(row.id.split(".")[0])) is not None
        and bare.key.engine != row.key.engine
    }


#: The key options that count the folds and the repeats of a cross-fitted fit.
SPLIT_COUNTS = frozenset(
    {"single_split_folds", "evaluation_folds", "outer_folds", "repeats", "mean_repeats"}
)


def classified(case: RowCase) -> Any:
    return classification(case)


def case_id(case: RowCase) -> str:
    return f"{case.row}-{case.slug}-{case.cell}"


def non_family(row: SupportRow) -> tuple[Any, ...]:
    axes = row.key.axes()
    return tuple(axes[name] for name in KEY_AXES if name != "family")


class TestRegistry:
    def test_the_registered_rows_are_the_point_and_longitudinal_rows(self) -> None:
        assert registered_rows() == ALL_ROWS

    def test_row_ids_are_unique(self) -> None:
        assert len(ROWS) == len(ALL_ROWS)

    def test_every_row_has_a_case_and_every_case_names_a_row(self) -> None:
        with_cases = {case.row for case in CASES}
        assert set(ROWS) - with_cases == set()
        assert with_cases - set(ROWS) == set()

    def test_no_two_point_rows_cover_the_same_fit(self) -> None:
        """Two rows with equal axes and a shared family would both match one fit."""
        for index, first in enumerate(POINT_ROWS):
            for second in POINT_ROWS[index + 1 :]:
                overlap = non_family(first) == non_family(second) and (
                    first.key.family & second.key.family
                )
                assert not overlap, (first.id, second.id)

    def test_no_two_longitudinal_rows_cover_the_same_fit(self) -> None:
        """A longitudinal fit holds one outcome kind, one reporting token and some regimen kinds."""
        for index, first in enumerate(LONGITUDINAL_ROWS):
            for second in LONGITUDINAL_ROWS[index + 1 :]:
                if non_family(first) != non_family(second):
                    continue
                shared_fixed = {
                    token
                    for token in (first.key.family & second.key.family)
                    if token in OUTCOME_KINDS | {"msm", "regimens"}
                }
                same_shape = len(shared_fixed) == 2
                regimens = (
                    (first.key.family & second.key.family) - OUTCOME_KINDS - {"msm", "regimens"}
                )
                assert not (same_shape and regimens), (first.id, second.id)

    def test_a_bare_row_id_names_the_engine_of_its_dotted_rows(self) -> None:
        """Where a dotless id is a row, every row under it as a prefix keys the same engine, so
        "row X" names one estimator (X165-F6). The allowlist is pinned to its members."""
        assert engine_clashes(ALL_ROWS) == {
            "T49.drtmle",
            "T49.drtmle.known",
            "T49.drtmle.known.continuous",
            "T49.ctmle_oat",
        }

    def test_the_engine_check_sees_a_bare_row_of_another_engine(self) -> None:
        """Mutation control: a bare ``G66`` row on the ``tmle`` engine (the learned three-node row
        before X165-F6) clashes with the ``blip_tmle`` rows under ``G66``."""
        learned = ROWS["G01"]
        clashes = engine_clashes((*ALL_ROWS, replace(learned, id="G66")))
        assert (
            {row for row in clashes if row.startswith("G66.")}
            == {row.id for row in ALL_ROWS if row.id.startswith("G66.")}
            != set()
        )

    def test_every_row_licenses_the_point_estimate_and_known_kinds(self) -> None:
        for row in ALL_ROWS:
            assert "point" in row.kinds, row.id
            assert row.kinds <= KINDS, row.id
            assert row.evidence and row.cells, row.id

    def test_c_tmle_rows_license_the_point_only_unless_the_interval_is_supplied(self) -> None:
        # C-TMLE0 (derivative) and the stacked per-arm curve supply an interval. Every other
        # collaborative path withholds it.
        supplied = ("derivative", "parametric_stack")
        for row in ALL_ROWS:
            if row.key.engine[0] == "collaborative_tmle":
                if any(part in row.key.engine for part in supplied):
                    assert "wald" in row.kinds, row.id
                else:
                    assert row.kinds == {"point"}, row.id

    def test_every_evidence_slug_is_a_registered_study(self) -> None:
        slugs = {record.slug for record in registered()}
        for row in ALL_ROWS:
            assert set(row.evidence) <= slugs, row.id


class TestCases:
    @pytest.mark.parametrize("case", CASES, ids=case_id)
    def test_a_case_classifies_to_its_own_row(self, case: RowCase) -> None:
        result = classified(case)
        assert result.row is not None, (case.row, result.nearest)
        assert result.row.id == case.row
        assert case.slug in result.row.evidence

    @pytest.mark.parametrize("name", sorted(MEASURED_FOLDS))
    def test_a_rows_fold_and_repeat_counts_are_those_of_a_study_fit(self, name: str) -> None:
        """No count is lower than every fit of its study (X310): a case realizes it exactly."""
        measured = {pair for pair in ROWS[name].key.options if pair[0] in SPLIT_COUNTS}
        assert measured
        realized = [set(classified(case).key.options) for case in CASES if case.row == name]
        assert any(measured <= options for options in realized)

    def test_each_row_has_a_case_for_each_evidence_slug(self) -> None:
        cased = {(case.row, case.slug) for case in CASES}
        for row in ALL_ROWS:
            for slug in row.evidence:
                assert (row.id, slug) in cased, (row.id, slug)

    def test_each_source_names_a_line_of_an_existing_file(self) -> None:
        for case in CASES:
            name, _, line = case.source.rpartition(":")
            path = ROOT / name
            assert path.is_file(), case.source
            assert 1 <= int(line) <= len(path.read_text(encoding="utf-8").splitlines()), case.source

    def test_every_registered_study_is_row_evidence_or_exempt(self) -> None:
        named = {slug for row in ALL_ROWS for slug in row.evidence}
        slugs = {record.slug for record in registered()}
        assert slugs - named - set(EXEMPT_STUDIES) == set()

    def test_an_exempt_study_is_registered_named_by_no_row_and_has_a_reason(self) -> None:
        named = {slug for row in ALL_ROWS for slug in row.evidence}
        slugs = {record.slug for record in registered()}
        assert set(EXEMPT_STUDIES) <= slugs
        assert not set(EXEMPT_STUDIES) & named
        assert all(reason.strip().endswith(".") for reason in EXEMPT_STUDIES.values())

    def test_a_synthetic_case_naming_another_studys_row_fails_the_evidence_check(self) -> None:
        wrong = replace(CASES[0], slug="canonical-ltmle")
        assert wrong.slug not in ROWS[wrong.row].evidence


class TestControls:
    """Each control changes one setting and must move the classification."""

    @staticmethod
    def case(row: str, slug: str | None = None) -> RowCase:
        return next(c for c in CASES if c.row == row and (slug is None or c.slug == slug))

    def test_a_case_named_for_another_row_fails(self) -> None:
        wrong = replace(self.case("T01.binary", "canonical-tmle"), row="T02.binary")
        assert classified(wrong).row.id != wrong.row  # type: ignore[union-attr]

    @pytest.mark.parametrize(
        ("row", "changes"),
        [
            ("T01.binary", {"cross_fit": True}),
            ("T01.binary", {"fluctuation": "linear"}),
            ("T02.binary", {"cv_evaluation": True}),
            ("T05.binary", {"repeats": 1}),
            ("T06", {"target_weights": True}),
            ("D01", {"guard": ("Q",)}),
            ("D08", {"randomized": False}),
            # One fold under the smallest count each row's study ran, and, for a row whose folds
            # evaluate the estimate, one fold more (X310).
            ("D02", {"n_folds": 4}),
            ("T11.stacked", {"n_folds": 4}),
            ("T11.fold_evaluated", {"n_folds": 6}),
            ("C11.repeated", {"repeats": 4}),
            ("C03", {"oat_design": "per_arm"}),
            # The classifier route fits no binned density and refuses a bin count, so the
            # control drops the row's density setting with the route.
            ("T22", {"ratio": "classifier", "density_bins": None}),
        ],
    )
    def test_one_changed_setting_leaves_the_row(self, row: str, changes: dict[str, Any]) -> None:
        case = self.case(row)
        estimator, data, estimands = case.build()
        assert classify(estimator, data, estimands).row.id == row  # type: ignore[union-attr]
        changed = copy.copy(estimator)
        for attribute, value in changes.items():
            setattr(changed, attribute, value)
        moved = classify(changed, data, estimands)
        assert moved.row is None or moved.row.id != row

    def test_a_cluster_count_below_the_floor_leaves_the_row(self) -> None:
        estimator, _, _ = self.case("T11.in_sample").build()
        clusters = CLUSTER_INTERVAL_FLOORS["tmle_in_sample"] - 1
        _, data, _ = _build(estimator, frame(clusters=clusters, n=30 * clusters), ("ate",))
        small = classify(estimator, data, ("ate",))
        assert small.row is None
        assert small.nearest is not None and "dependence" in small.nearest[1]

    def test_a_family_the_row_lacks_leaves_the_row(self) -> None:
        estimator, data, _ = self.case("T06").build()
        assert classify(estimator, data, ("ey1", "att")).row is None

    def test_a_row_covers_a_fit_of_a_subset_of_its_families(self) -> None:
        estimator, data, _ = self.case("T01.binary").build()
        assert classify(estimator, data, ("ate",)).row.id == "T01.binary"  # type: ignore[union-attr]


class TestDefaultMultiArmDRTMLE:
    """Fix-6 D6: the default cross-fitted three-arm ``DRTMLE`` reads row ``D12``.

    The row's cells are free strings, so this is the gate: a real fit of the default lands on
    ``D12``, and ``D12``'s key is the key of ``multi-arm-drtmle-foldwise``'s own fit.
    """

    @staticmethod
    def estimator(**settings: Any) -> Any:
        from sklearn.linear_model import LinearRegression, LogisticRegression

        from cleverly.estimators import DRTMLE

        return DRTMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            reduced_outcome_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            cross_fit=True,
            estimands=("ey", "ate"),
            reference=0.0,
            random_state=0,
            **settings,
        )

    def test_a_default_cross_fitted_three_arm_fit_reads_d12(self) -> None:
        result = (
            self.estimator()
            .fit(frame(600, arms=3, seed=1), outcome="Y", treatment="A", covariates=["W1", "W2"])
            .single()
        )
        supports = {estimate.support for estimate in result.estimates.values()}
        assert {support.row for support in supports} == {"D12"}
        assert {support.label for support in supports} == {"supported"}

    def test_d12_is_keyed_on_the_multi_arm_foldwise_study_fit(self) -> None:
        from tests.studies.support_cases import case_key

        (case,) = [c for c in CASES if c.slug == "multi-arm-drtmle-foldwise"]
        assert case_key(case) == ROWS["D12"].key

    def test_control_the_pooled_option_reads_d02(self) -> None:
        estimator, data, estimands = _build(
            self.estimator(reduced_crossfit="pooled"), frame(240, arms=3), ("ey", "ate")
        )
        assert classify(estimator, data, estimands).row.id == "D02"  # type: ignore[union-attr]


class TestDefaultStratifiedDRTMLE:
    """Fix-6 D6: the default cross-fitted stratified ``DRTMLE`` reads row ``D13``.

    As for ``D12``: a real fit of the default lands on ``D13``, and ``D13``'s key is the key of
    ``stratified-drtmle-foldwise``'s own fit.
    """

    @staticmethod
    def estimator(**settings: Any) -> Any:
        from sklearn.linear_model import LinearRegression, LogisticRegression

        from cleverly.estimators import DRTMLE

        return DRTMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            reduced_outcome_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            cross_fit=True,
            estimands=("ey", "ate"),
            random_state=0,
            **settings,
        )

    def test_a_default_cross_fitted_stratified_fit_reads_d13(self) -> None:
        """Its points and Wald intervals are supported; the row states the small-stratum SE."""
        from cleverly._support import support_for

        data = frame(600, strata=True, seed=1)
        result = (
            self.estimator()
            .fit(data, outcome="Y", treatment="A", covariates=["W1", "W2", "V"], strata=["V"])
            .single()
        )
        supports = {estimate.support for estimate in result.estimates.values()}
        assert {support.row for support in supports} == {"D13"}
        assert {support.label for support in supports} == {"supported"}
        estimator, prepared, estimands = _build(self.estimator(), data, ("ey", "ate"))
        classification = classify(estimator, prepared, estimands)
        point = support_for(classification, "influence_curve", kind="point")
        wald = support_for(classification, "influence_curve", kind="wald")
        assert (point.label, wald.label) == ("supported", "supported")
        assert any("SE ratio 0.9106" in limit for limit in wald.limits)

    def test_d13_is_keyed_on_the_stratified_foldwise_study_fit(self) -> None:
        from tests.studies.support_cases import case_key

        (case,) = [c for c in CASES if c.slug == "stratified-drtmle-foldwise"]
        assert case_key(case) == ROWS["D13"].key

    def test_control_the_pooled_option_reads_d03(self) -> None:
        estimator, data, estimands = _build(
            self.estimator(reduced_crossfit="pooled"), frame(240, strata=True), ("ey", "ate")
        )
        assert classify(estimator, data, estimands).row.id == "D03"  # type: ignore[union-attr]


class TestExpansion:
    def test_rows_over_makes_one_row_per_value(self) -> None:
        base = ROWS["T05.binary"]
        rows = rows_over(base, "dependence", {"a": "iid", "b": "t"})
        assert [row.id for row in rows] == ["T05.binary.a", "T05.binary.b"]
        assert rows[1].key.dependence == "t"
        assert rows[0].key == base.key

    def test_rows_over_refuses_the_family_axis(self) -> None:
        with pytest.raises(ValueError, match="cannot expand"):
            rows_over(ROWS["T06"], "family", {"a": frozenset({"P1"})})

    def test_merge_rows_refuses_rows_that_differ_beyond_the_family(self) -> None:
        with pytest.raises(ValueError, match="differ on more than the family"):
            merge_rows("X", ROWS["T01.binary"], ROWS["T02.binary"])

    def test_two_rows_with_one_key_are_a_match_error(self) -> None:
        estimator, data, estimands = TestControls.case("T06").build()
        key, learners = point_key(estimator, data, estimands)
        twin = replace(ROWS["T06"], id="TWIN")
        with pytest.raises(RuntimeError, match="all match one fit"):
            classify_key(key, learners, rows=[ROWS["T06"], twin])


class TestLongitudinalControls:
    """Each control changes one axis of a captured longitudinal key and must leave the row."""

    @staticmethod
    def observed(row: str, slug: str | None = None) -> Observed:
        case = next(c for c in CASES if c.row == row and (slug is None or c.slug == slug))
        built = case.build()
        assert isinstance(built, Observed)
        return built

    @pytest.mark.parametrize(
        ("row", "axis", "value"),
        [
            ("G01", "splitting", ("cross_fitted",)),
            ("G01", "weighting", "fixed"),
            ("G01", "dependence", "clustered"),
            ("G01", "dependence", "below_floor"),
            ("G01", "treatment", ("held", "2", "2")),
            ("G01", "treatment", ("2", "2", "2")),
            ("G01", "outcome", ("gaussian", "unbounded")),
            ("G01", "missing", ("complete",)),
            ("G01", "qualifiers", frozenset({"known_treatment@1"})),
            ("G01", "engine", ("sdr",)),
            ("G01", "family", frozenset({"end_of_study", "regimens", "mtp"})),
            ("G01", "family", frozenset({"survival", "regimens", "static"})),
            ("G21", "qualifiers", frozenset({"known_treatment@1", "known_treatment@2"})),
            # A partial declaration: both treatments, but retention at node 1 only.
            (
                "G21",
                "qualifiers",
                frozenset({"known_treatment@1", "known_treatment@2", "known_censoring@1"}),
            ),
            # The full declaration keyed without the node index, or without the role.
            ("G21", "qualifiers", frozenset({"known_treatment", "known_censoring"})),
            ("G21", "qualifiers", frozenset({"known@1", "known@2"})),
            # Retention declared at node 2 instead of node 1.
            ("G45.mean_model", "qualifiers", frozenset({"known_censoring@2"})),
            ("G45.hazard_model", "qualifiers", frozenset({"known_censoring@2"})),
            ("G45.mean_model", "qualifiers", frozenset({"known_treatment@1"})),
            ("G28.d2.ipw.hajek", "options", (("normalization", "hajek"),)),
            ("G10.continuous", "treatment", ("continuous", "2")),
            ("G35.density", "treatment", ("continuous", "continuous")),
            ("G36.classifier", "treatment", ("mixed", "mixed")),
        ],
    )
    def test_one_changed_axis_leaves_the_row(self, row: str, axis: str, value: Any) -> None:
        built = self.observed(row)
        assert classify_key(built.key, built.learners).row.id == row  # type: ignore[union-attr]
        moved = classify_key(replace(built.key, **{axis: value}), built.learners)
        assert moved.row is None or moved.row.id != row

    @pytest.mark.parametrize(
        ("row", "slug", "family", "other"),
        [
            ("G10.continuous", "longitudinal-mtp", "known", "adaptive"),
            ("G10.continuous", "mtp-boundaries", "known", "donsker"),
            ("G24.mtp.in_sample", "longitudinal-sdr", "known", "adaptive"),
            ("G41.ltmle", "mtp-tuning", "known", "adaptive"),
            ("G40.tau2", "mtp-pricing", "donsker", "adaptive"),
            ("G61.density", "hazard-mtp", "donsker", "adaptive"),
            ("G35.density", "vector-mtp", "known", "adaptive"),
        ],
    )
    def test_an_in_sample_density_row_covers_only_its_density_family(
        self, row: str, slug: str, family: str, other: str
    ) -> None:
        """As on the point key (X121): a row of one density family never covers another.

        The swapped key leaves the row. It may land on a row that measured the other family,
        as the two-node known and learned densities do (``G10.continuous`` and ``G40.tau2``).
        """
        built = self.observed(row, slug)
        assert dict(built.key.options)["density_learner_family"] == family
        assert classify_key(built.key, built.learners).row.id == row  # type: ignore[union-attr]
        options = tuple(
            (name, other if name == "density_learner_family" else value)
            for name, value in built.key.options
        )
        moved = classify_key(replace(built.key, options=options), built.learners)
        if moved.row is not None:
            assert moved.row.id != row
            assert dict(moved.row.key.options)["density_learner_family"] == other
        else:
            # The nearest row may tie with a neighbour; if it is this row, only options differ.
            assert moved.nearest is not None
            assert moved.nearest[0] != row or moved.nearest[1] == ("options",), moved.nearest

    def test_a_penalized_density_lands_on_the_learned_density_row(self) -> None:
        """X129: a ``LogisticRegressionCV`` density reads donsker, the family ``G40`` measured."""
        built = self.observed("G40.tau2", "mtp-pricing")

        def classified(learner: Any) -> Any:
            options = tuple(
                (name, density_learner_family(learner) if name == "density_learner_family" else v)
                for name, v in built.key.options
            )
            return classify_key(replace(built.key, options=options), built.learners).row

        assert classified(LogisticRegressionCV()).id == "G40.tau2"
        booster = classified(HistGradientBoostingClassifier())
        assert booster is None or booster.id != "G40.tau2"

    @pytest.mark.parametrize(
        ("row", "slug", "learner", "bins"),
        [
            ("G10.continuous_cross_fitted", "longitudinal-mtp", "known", 320),
            ("G24.mtp.cross_fitted", "longitudinal-sdr", "known", 320),
            ("G41.ltmle_cross_fitted", "mtp-tuning", "known", 320),
            ("G41.ltmle_cross_fitted_atoms", "mtp-tuning-extensions", "known", 320),
        ],
    )
    def test_a_cross_fitted_density_row_covers_only_its_density_learner(
        self, row: str, slug: str, learner: str, bins: int
    ) -> None:
        """As on the point key (X121): out of fold a row covers only its learner and bins."""
        built = self.observed(row, slug)
        options = dict(built.key.options)
        assert (options["density_learner"], options["density_bins"]) == (learner, bins)
        assert classify_key(built.key, built.learners).row.id == row  # type: ignore[union-attr]
        learned = "sklearn.ensemble._hist_gradient_boosting.gradient_boosting."
        for name, value in (
            ("density_learner", f"{learned}HistGradientBoostingClassifier()"),
            ("density_bins", bins + 10),
        ):
            moved = classify_key(
                replace(
                    built.key,
                    options=tuple((k, value if k == name else v) for k, v in built.key.options),
                ),
                built.learners,
            )
            assert moved.row is None, (name, moved.row)

    def test_every_density_row_at_a_dose_node_declares_its_density(self) -> None:
        for row in LONGITUDINAL_ROWS:
            options = dict(row.key.options)
            route = (
                options.get("ratio") == "density"
                and row.key.engine in (("tmle",), ("sdr",))
                and any(kind in ("continuous", "mixed") for kind in row.key.treatment)
            )
            in_sample = route and row.key.splitting == ("in_sample",)
            out_of_fold = route and row.key.splitting[0] == "cross_fitted"
            assert in_sample == ("density_learner_family" in options), row.id
            assert out_of_fold == ("density_learner" in options), row.id
            assert out_of_fold == ("density_bins" in options), row.id

    def test_a_guarded_row_without_its_family_is_refused(self) -> None:
        from cleverly._support_rows import long_row

        with pytest.raises(ValueError, match="declares density_learner_family"):
            long_row("X", ["s"], regimens=("mtp",), treatment=("continuous", "continuous"))
        with pytest.raises(ValueError, match="declares density_learner_family"):
            long_row("X", ["s"], density_learner_family="adaptive")
        dose = {"regimens": ("mtp",), "treatment": ("continuous", "continuous")}
        with pytest.raises(ValueError, match="declares density_learner"):
            long_row("X", ["s"], splitting=("cross_fitted",), **dose)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="declares density_learner"):
            long_row("X", ["s"], splitting=("cross_fitted",), density_learner="known")
        with pytest.raises(ValueError, match="density_bins is read only"):
            long_row("X", ["s"], density_bins=110)

    def test_a_longitudinal_case_with_no_row_names_its_nearest_row(self) -> None:
        built = self.observed("G01")
        result = classify_key(replace(built.key, weighting="estimated"), built.learners)
        assert result.row is None
        assert result.nearest is not None and result.nearest[1] == ("weighting",)

    def test_replicate_weights_estimated_read_experimental(self) -> None:
        """X2 S1 measured one estimated weighting only (post-stratification, cell P).

        The key records ``weights_estimated=True`` alone, not the weighting that made the
        weights or whether each replicate repeated it, so no ``T59`` row covers the flag.
        """
        built = self.observed("T59.linearized_stacked_brr")
        assert built.key.weighting == "fixed"
        result = classify_key(replace(built.key, weighting="estimated"), built.learners)
        assert result.row is None
        assert result.nearest == ("T59.linearized_stacked_brr", ("weighting",))

    def test_normalization_separates_the_two_ipw_rows(self) -> None:
        hajek = self.observed("G28.d2.ipw.hajek")
        ht = self.observed("G28.d2.ipw.horvitz_thompson")
        assert hajek.key != ht.key
        assert classify_key(ht.key, ht.learners).row.id == "G28.d2.ipw.horvitz_thompson"  # type: ignore[union-attr]

    @staticmethod
    def without_option(key: Any, name: str) -> Any:
        return replace(key, options=tuple(item for item in key.options if item[0] != name))

    def test_a_hazard_fit_never_matches_an_iterated_mean_row(self) -> None:
        hazard = self.observed("G30.survival", "point-survival-hazard")
        assert dict(hazard.key.options)["survival_model"] == "hazard"
        assert classify_key(hazard.key, hazard.learners).row.id == "G30.survival"  # type: ignore[union-attr]
        # The same design read as an iterated-mean fit is the registered G14 shape.
        mean = replace(
            hazard.key,
            options=tuple(
                (name, "iterated_mean" if name == "survival_model" else value)
                for name, value in hazard.key.options
            ),
        )
        assert classify_key(mean, hazard.learners).row.id == "G14.survival"  # type: ignore[union-attr]

    def test_the_hazard_row_states_that_its_bounds_rarely_bind(self) -> None:
        (row,) = [row for row in LONGITUDINAL_ROWS if row.id == "G45.hazard_model"]
        (record,) = [study for study in registered() if study.slug == "survival-node-bounds"]
        cells = pd.read_csv(record.artifact("properties.csv")).set_index("cell")
        share = cells.loc["hazard_model__binding", "moved_share"]
        assert f"the estimate moved on {share:.0%} of draws" in " ".join(row.limits)

    @pytest.mark.parametrize("row", ["G45.mean_model", "G45.hazard_model"])
    @pytest.mark.parametrize(
        ("name", "value"), [("node_bounds", False), ("hazard_pooling", "node")]
    )
    def test_a_bounded_row_covers_only_a_bounded_pooled_fit(
        self, row: str, name: str, value: Any
    ) -> None:
        bounded = self.observed(row)
        assert classify_key(bounded.key, bounded.learners).row.id == row  # type: ignore[union-attr]
        options = tuple((key, value if key == name else old) for key, old in bounded.key.options)
        moved = classify_key(replace(bounded.key, options=options), bounded.learners)
        assert moved.row is None or moved.row.id != row

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("node_bounds", True),
            ("hazard_pooling", "pooled"),
            ("ratio_trim", True),
            ("markov_order", True),
            ("tuned_cap", True),
            ("tuned_atoms", True),
            ("fitted_policy", True),
            ("stopping", "scaled_var"),
            ("stopping", "sample_size"),
            ("step_bound", "search"),
            ("iterate", "best"),
            ("later_covariates", True),
        ],
    )
    def test_an_x33_option_leaves_a_default_row(self, name: str, value: Any) -> None:
        # Each option moves a default fit off its row. A stopping rule on the G01 key lands on
        # its own G55 row (study option-stopping-ltmle), and a ratio trim on its G56 row (study
        # option-ratio-trim), which names no learner (X129); every other move matches no row,
        # because the option rows pin keys these fits do not carry.
        for row in ("G01", "G14.survival"):
            built = self.observed(row)
            assert classify_key(built.key, built.learners).row.id == row  # type: ignore[union-attr]
            options = tuple((key, value if key == name else old) for key, old in built.key.options)
            moved = classify_key(replace(built.key, options=options), built.learners).row
            if name == "stopping" and row == "G01":
                assert moved is not None and moved.id == f"G55.{value}.end_of_study"
            elif name == "ratio_trim" and row == "G01":
                assert moved is not None and moved.id == "G56.ltmle.in_sample"
            else:
                assert moved is None

    @pytest.mark.parametrize(
        "row",
        ["G41.ltmle", "G41.sdr", "G41.ltmle_cross_fitted", "G41.ltmle_cross_fitted_classifier"],
    )
    def test_only_a_tuned_cap_fit_reads_a_tuned_cap_row(self, row: str) -> None:
        # The fits of mtp-tuning tune their cap on the data. The same design with a declared
        # cap is a different curve, which no G41 cell measured.
        tuned = self.observed(row)
        assert ("tuned_cap", True) in tuned.key.options
        assert classify_key(tuned.key, tuned.learners).row.id == row  # type: ignore[union-attr]
        options = tuple(
            (key, False if key == "tuned_cap" else old) for key, old in tuned.key.options
        )
        declared = classify_key(replace(tuned.key, options=options), tuned.learners)
        assert declared.row is None or not declared.row.id.startswith("G41")

    def test_a_hazard_fit_with_no_row_is_experimental(self) -> None:
        # A hazard fit with estimated weights has no registered row, and the iterated-mean row
        # of the same design must not absorb it.
        hazard = self.observed("G30.survival", "point-survival-hazard")
        result = classify_key(replace(hazard.key, weighting="estimated"), hazard.learners)
        assert result.row is None
        mean = self.observed("G14.survival")
        moved = replace(
            mean.key,
            options=tuple(
                (name, "hazard" if name == "survival_model" else value)
                for name, value in mean.key.options
            ),
            weighting="estimated",
        )
        assert classify_key(moved, mean.learners).row is None

    def test_control_without_the_survival_model_option_the_hazard_row_collides(self) -> None:
        # Mutation control: the registered rows with the option removed from every key put
        # a hazard fit on two rows, which the classifier refuses.
        rows = [
            replace(row, key=self.without_option(row.key, "survival_model"))
            if row.key.kind == "longitudinal"
            else row
            for row in ALL_ROWS
        ]
        hazard = self.observed("G30.survival", "point-survival-hazard")
        with pytest.raises(RuntimeError):
            classify_key(
                self.without_option(hazard.key, "survival_model"), hazard.learners, rows=rows
            )

    def test_a_held_design_is_not_covered_by_a_free_one(self) -> None:
        held = self.observed("G14.end_of_study")
        free = self.observed("G01")
        assert held.key.treatment[0] == "held"
        assert classify_key(held.key, held.learners).row.id == "G14.end_of_study"  # type: ignore[union-attr]
        assert classify_key(free.key, free.learners).row.id == "G01"  # type: ignore[union-attr]

    def test_a_static_and_a_stochastic_categorical_fit_share_one_row(self) -> None:
        stochastic = self.observed("G08.in_sample", "stochastic-categorical-ltmle")
        static = self.observed("G08.in_sample", "canonical-categorical-ltmle")
        assert "stochastic" in stochastic.key.family and "stochastic" not in static.key.family
        for built in (stochastic, static):
            assert classify_key(built.key, built.learners).row.id == "G08.in_sample"  # type: ignore[union-attr]

    def test_a_cross_fitted_t_band_covers_static_plans_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """X342: the ``t`` cell of ``G08.cross_fitted`` fitted static plans."""
        from cleverly import _support
        from cleverly._support import T_BAND_OPTION

        def band(row: str, study: str) -> Any:
            built = self.observed(row, study)
            found = _support.classify_key(built.key, built.learners)
            estimate = _support.support_for(found, "influence_curve")
            assert (estimate.label, estimate.row) == ("supported", row)
            return _support.band_support(
                found, "influence_curve", [estimate], options=T_BAND_OPTION, draws=10_000
            )

        crossfit, stochastic = "G08.cross_fitted", "stochastic-categorical-ltmle"
        assert band(crossfit, "canonical-categorical-ltmle-crossfit").label == "supported"
        narrowed = band(crossfit, stochastic)
        assert narrowed.label == "experimental"
        assert "for the families end_of_study, regimens, static only" in narrowed.reason
        # The in-sample row has a cell of its own for a stochastic plan.
        assert band("G08.in_sample", stochastic).label == "supported"
        # Control: without the narrower families the cross-fitted band reads supported.
        rows = tuple(
            replace(row, kind_families=()) if row.id == crossfit else row
            for row in registered_rows()
        )
        monkeypatch.setattr(_support, "registered_rows", lambda: rows)
        assert band(crossfit, stochastic).label == "supported"

    @pytest.mark.parametrize("engine", ["ltmle", "sdr"])
    def test_censored_continuous_policy_fits_off_the_study_stay_experimental(
        self, engine: str
    ) -> None:
        # X77: the censored rows cover the cross-fitted classifier route only. The study's own
        # in-sample primary fit (exact ratio, one fold) and the density route with censoring
        # read experimental and name the nearest row.
        from tests.studies import canonical_mtp_pricing_censored as study
        from tests.studies import mtp_pricing_censored_common as law
        from tests.studies.support_cases import capture

        row = f"G39.{engine}.tau3_cross_fitted_censored"
        crossfit = self.observed(row)
        assert classify_key(crossfit.key, crossfit.learners).label == "supported"
        primary = capture(lambda: study.fit(law.sample(400, 0), estimator=engine))
        assert primary.key.missing == ("censoring",)
        assert primary.key.splitting == ("in_sample",)
        in_sample = classify_key(primary.key, primary.learners)
        assert in_sample.label == "experimental"
        assert in_sample.nearest == (f"G39.{engine}.tau3", ("missing",))
        options = tuple(
            (name, "density" if name == "ratio" else value) for name, value in crossfit.key.options
        )
        density = classify_key(replace(crossfit.key, options=options), crossfit.learners)
        assert density.label == "experimental"
        assert density.nearest == (row, ("options",))


class TestRegimenKinds:
    @staticmethod
    def plan(
        *, mtp: bool = False, tilt: bool = False, policy: bool = False, rule: bool = False
    ) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            has_mtp=mtp,
            has_tilt=tilt,
            has_policy=policy,
            regimen=SimpleNamespace(has_rule=rule),
        )

    def test_each_kind_has_a_plan_that_makes_it(self) -> None:
        make = self.plan
        assert regimen_kinds([make()]) == {"static"}
        assert regimen_kinds([make(policy=True)]) == {"stochastic"}
        assert regimen_kinds([make(mtp=True, policy=True)]) == {"mtp"}
        assert regimen_kinds([make(tilt=True, policy=True)]) == {"tilt"}
        assert regimen_kinds([make(rule=True)], simulated_rules=True) == {"rule"}

    def test_a_rule_is_static_unless_the_fit_simulates_it(self) -> None:
        make = self.plan
        assert regimen_kinds([make(rule=True)]) == {"static"}
        assert regimen_kinds([make(rule=True), make()], simulated_rules=True) == {"rule", "static"}
        assert regimen_kinds([make(rule=True, policy=True)], simulated_rules=True) == {
            "stochastic",
            "rule",
        }

    def test_mixed_plans_hold_every_kind(self) -> None:
        make = self.plan
        assert regimen_kinds([make(), make(policy=True), make(mtp=True)]) == {
            "static",
            "stochastic",
            "mtp",
        }

    def test_the_kinds_are_the_declared_ones(self) -> None:
        make = self.plan
        plans = [make(), make(mtp=True), make(tilt=True), make(policy=True), make(rule=True)]
        assert regimen_kinds(plans, simulated_rules=True) <= set(REGIMEN_KINDS)


class TestTheoryAndOptions:
    def test_every_family_a_row_holds_has_a_theory_anchor(self) -> None:
        families = {family for row in ALL_ROWS for family in row.key.family}
        assert families - set(FAMILY_THEORY) == set()

    def test_a_family_without_an_anchor_is_found(self) -> None:
        families = {family for row in ALL_ROWS for family in row.key.family}
        trimmed = {name: anchor for name, anchor in FAMILY_THEORY.items() if name != "survival"}
        assert families - set(trimmed) == {"survival"}

    def test_each_anchor_row_is_a_row_of_the_evidence_page(self) -> None:
        text = (ROOT / "docs" / "technical-reference" / "evidence.md").read_text(encoding="utf-8")
        for family, anchor in FAMILY_THEORY.items():
            if anchor.row:
                assert f"| {anchor.row} |" in text, family

    def test_each_anchor_names_existing_instruments(self) -> None:
        for family, anchor in FAMILY_THEORY.items():
            assert anchor.instruments, family
            for path in anchor.instruments:
                assert (ROOT / path).is_file(), (family, path)

    def test_the_families_with_no_evidence_page_row_are_listed(self) -> None:
        """The evidence page lacks a row for the longitudinal MTP and the longitudinal tilt."""
        open_rows = {family for family, anchor in FAMILY_THEORY.items() if not anchor.row}
        assert open_rows == {"mtp", "tilt"}

    def test_each_allowlisted_option_is_stated_in_its_cited_file(self) -> None:
        for name, cited in OPTION_ALLOWLIST.items():
            path = ROOT / cited
            assert path.is_file(), (name, cited)
            assert name in path.read_text(encoding="utf-8"), (name, cited)

    def test_no_allowlisted_option_is_a_key_option(self) -> None:
        keyed = {name for row in ALL_ROWS for name, _ in row.key.options}
        assert keyed & set(OPTION_ALLOWLIST) == set()

    def test_every_point_row_keys_the_x76_options_at_the_defaults_unless_it_declares_them(
        self,
    ) -> None:
        # A row that lost an option from its key would cover a fit that declares it.
        for row in POINT_ROWS:
            options = dict(row.key.options)
            expected = X76_POINT_DEFAULTS | row_options(X76_POINT_ROW_OPTIONS, row.id)
            assert {name: options.get(name) for name in expected} == expected, row.id

    def test_every_longitudinal_row_keys_the_x76_options_at_the_defaults(self) -> None:
        for row in LONGITUDINAL_ROWS:
            if row.key.engine == ("snmm",):
                # A structural key holds none of these options; a repeated one holds the
                # options of its splits instead (structural_key).
                continue
            if row.key.engine == ("blip_tmle",):
                # A blip key holds ``markov_order`` alone of these options (blip_key):
                # BlipProjection exposes no trim, stopping, step bound or iterate.
                assert dict(row.key.options)["markov_order"] is False, row.id
                continue
            options = dict(row.key.options)
            expected = X76_LONGITUDINAL_DEFAULTS | row_options(X76_LONGITUDINAL_ROW_OPTIONS, row.id)
            assert {name: options.get(name) for name in expected} == expected, row.id

    def test_the_allowlist_holds_the_declared_options(self) -> None:
        declared = {"n_folds", "learner_folds", "random_state", "n_jobs", "run_id"}
        assert declared <= set(OPTION_ALLOWLIST)
        # A fixed bound narrower than the studied one makes a fit experimental through the
        # truncation condition (X182-F5), so ``g_bounds`` is not an option a study covers at
        # every value.
        assert "g_bounds" not in OPTION_ALLOWLIST


# The fixture's calibrated arm count (about 157) sits just under the in-sample arm floor of 160,
# which would label the fit before the cluster threshold is read; this class's subject is the
# threshold, so it reads the fitted mechanism (X151-F18).
@pytest.mark.usefixtures("without_propensity_calibration")
class TestTheClusteredInSampleRowAtTheThreshold:
    """X182-F8: an in-sample clustered fit keeps its label across the 40-cluster threshold.

    At 40 clusters the fit reads the normal reference, key ``dependence="clustered"``, and row
    ``T12`` (``clustered-in-sample-tmle``) covers it with every ``P1`` and ``P2`` estimand. At 39
    it reads t with 37 degrees of freedom, and ``T11.in_sample`` covers its ``P1`` estimands;
    ``T11`` is ``P1`` only, so the same fit with ``rr`` and ``or`` stays experimental there. The
    mutation control removes ``T12`` and requires the 40-cluster fit to read experimental, so the
    label at 40 is ``T12``'s alone.

    ``T12`` measured clusters up to about 2.6 times the mean cluster size (X182-F13,
    ``CLUSTER_LIMITS``). A fit with a larger or a dominant cluster holds a larger
    ``cluster_size`` and reads experimental; the mutation control that reads every fit's
    clusters as equal requires the same fit to read ``T12``.
    """

    ESTIMANDS = ("ate", "ey1", "ey0", "rr", "or")

    @staticmethod
    def fit(clusters: int, estimands: tuple[str, ...], sizes: tuple[int, ...] | None = None) -> Any:
        from sklearn.linear_model import LogisticRegression

        from cleverly.estimators import TMLE
        from cleverly.learners import GLM

        if sizes is None:
            data = frame(n=10 * clusters, clusters=clusters)
        else:
            assert len(sizes) == clusters
            data = frame(n=sum(sizes))
            data["cluster"] = np.repeat(np.arange(clusters), sizes)
        return (
            TMLE(
                outcome_learner=LogisticRegression(C=1e6, max_iter=1000),
                treatment_learner=GLM(family="binomial"),
                cross_fit=False,
                estimands=estimands,
                simultaneous=False,
            )
            .fit(
                data,
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2"],
                id="cluster",
            )
            .single()
        )

    def test_forty_clusters_read_supported_by_t12(self) -> None:
        result = self.fit(40, self.ESTIMANDS)
        for name in self.ESTIMANDS:
            support = result[name].support
            assert (support.label, support.row) == ("supported", "T12"), name
            assert result[name].reference_df is None, name

    def test_thirty_nine_clusters_read_supported_by_t11_in_sample(self) -> None:
        result = self.fit(39, ("ate", "ey1", "ey0"))
        for name in ("ate", "ey1", "ey0"):
            support = result[name].support
            assert (support.label, support.row) == ("supported", "T11.in_sample"), name
            assert result[name].reference_df == 37, name
        ratios = self.fit(39, self.ESTIMANDS)
        assert {ratios[name].support.label for name in self.ESTIMANDS} == {"experimental"}

    def test_mutation_without_t12_forty_clusters_read_experimental(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly import _support

        rows = tuple(row for row in _support.registered_rows() if row.id != "T12")
        monkeypatch.setattr(_support, "registered_rows", lambda: rows)
        result = self.fit(40, self.ESTIMANDS)
        for name in self.ESTIMANDS:
            support = result[name].support
            assert support.label == "experimental", name
            assert support.row is None, name
            assert "dependence" in support.reason, name

    # Each design keeps at least 40 effective clusters in each arm (X151-F1 reads the effective
    # count, not the raw one), so the fit stays on the normal reference where ``T12`` sits and
    # the sparse-arm label (X151-F5) is set aside as another subject.
    #: One cluster of 30 rows beside 199 of 10: 2.97 times the mean size.
    LARGE: tuple[int, ...] = (30,) + (10,) * 199
    #: One cluster of 18 rows beside 110 of 2: 8.39 times the mean size.
    DOMINANT: tuple[int, ...] = (18,) + (2,) * 110

    @pytest.mark.usefixtures("without_sparse_arm_label")
    @pytest.mark.parametrize("sizes", [LARGE, DOMINANT], ids=["large", "dominant"])
    def test_large_or_dominant_cluster_reads_experimental(self, sizes: tuple[int, ...]) -> None:
        result = self.fit(len(sizes), self.ESTIMANDS, sizes)
        for name in self.ESTIMANDS:
            support = result[name].support
            assert (support.label, support.row) == ("experimental", None), name
            assert "cluster_size" in support.reason, name
            assert "times the mean cluster size" in support.reason, name

    @pytest.mark.usefixtures("without_sparse_arm_label")
    @pytest.mark.parametrize("sizes", [LARGE, DOMINANT], ids=["large", "dominant"])
    def test_mutation_with_equal_clusters_reads_t12(
        self, sizes: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly import _support

        monkeypatch.setattr(_support, "_cluster_imbalance", lambda data: (1.0, 1.0))
        result = self.fit(len(sizes), self.ESTIMANDS, sizes)
        for name in self.ESTIMANDS:
            support = result[name].support
            assert (support.label, support.row) == ("supported", "T12"), name


def test_no_row_measures_a_nondefault_submodel_alpha() -> None:
    assert not [row.id for row in ALL_ROWS if "submodel_alpha" in dict(row.key.options)]


@pytest.mark.parametrize(
    "case", [c for c in CASES if c.row.startswith(("C09.", "C10."))], ids=case_id
)
def test_a_collaborative_fit_that_sets_submodel_alpha_matches_no_row(
    case: RowCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly._support import support_for
    from cleverly.estimators import CTMLE

    result = classified(case)
    row = result.row
    assert row is ROWS[case.row]
    measured = dict(result.key.options).get("submodel_alpha")
    assert measured is None
    if case.row.startswith("C09."):
        assert row.kinds == {"point"}
        point = support_for(result, "working_mechanism_plugin")
        assert point.label == "supported" and case.slug in point.evidence
        assert "withheld" in " ".join(point.limits)
        assert support_for(result, "influence_curve").label == "experimental"
    else:
        from tests.studies.ctmle_derivative_properties import cells

        declared = {
            "C10.in_sample": "in_sample",
            "C10.stacked": "cross_fitted",
            "C10.multi_arm": "multi_arm",
            "C10.missing_outcome": "missing_outcome",
            "C10.clustered": "cluster_robust",
        }
        assert case.cell == declared[case.row]
        family = "clustered_inference" if case.row == "C10.clustered" else "interval_calibration"
        (cell,) = (c for c in cells() if (c.family, c.cell) == (family, case.cell))
        assert cell.estimand == ("ate[1.0 vs 0.0]" if case.row == "C10.multi_arm" else "ate")
        assert row.kinds == {"point", "wald"}
        (name,) = result.derivative_estimands
        assert name == cell.estimand or (cell.law.k == 3 and name == "ate[1 vs 0]")
        point = support_for(result, "working_mechanism_plugin", kind="point", estimand=name)
        assert point.label == "supported" and case.slug in point.evidence
        for kind in row.kinds:
            for target in (None, "ey0", "rr", "or", "ate[2.0 vs 0.0]"):
                record = support_for(result, "working_mechanism_plugin", kind=kind, estimand=target)
                assert record.label == "experimental" and case.slug not in record.evidence
                assert "checked only" in record.reason
            provisional = support_for(result, "influence_curve", kind=kind, estimand=name)
            assert provisional.label == "experimental" and case.slug not in provisional.evidence
            assert "interval procedure" in provisional.reason
        bare = replace(result, derivative_estimands=frozenset())
        assert support_for(bare, "working_mechanism_plugin", estimand=name).label == "experimental"
        if case.row == "C10.in_sample":
            assert "ctmle-derivative-coverage-draws" in " ".join(row.limits)
        if case.row == "C10.clustered":
            assert "100 clusters" in " ".join(row.limits) and "1.00 times" in " ".join(row.limits)

    # Substitute only the constructor used by this case, including captured sequence fits.
    from tests.studies import canonical_ctmle_derivative, canonical_ctmle_sequences

    module = (
        canonical_ctmle_sequences if case.row.startswith("C09.") else canonical_ctmle_derivative
    )
    for bound in (0.995, 0.9995):

        def changed(*, alpha: Any = None, bound: Any = bound, **kwargs: Any) -> Any:
            assert alpha in (None, "auto")
            return CTMLE(**kwargs, alpha=bound)

        with monkeypatch.context() as patch:
            patch.setattr(module, "CTMLE", changed)
            moved = classified(case)
        assert float(dict(moved.key.options)["submodel_alpha"]) == bound
        assert moved.row is None
        record = support_for(moved, "influence_curve")
        assert record.label == "experimental" and not record.evidence
        assert "submodel_alpha" in record.reason


def test_derivative_bound_does_not_override_cluster_limits() -> None:
    built = next(c for c in CASES if c.row == "C10.clustered").build()
    assert not isinstance(built, Observed)
    estimator, _, names = built
    fewer = frame(clusters=99, n=1980)
    unequal = frame(clusters=100, n=2000)
    unequal.loc[0, "cluster"] = unequal["cluster"].iloc[-1]
    for sample in (fewer, unequal):
        _, data, _ = _build(estimator, sample, names)
        result = classify(estimator, data, names)
        assert "submodel_alpha" not in dict(result.key.options)
        assert result.row is None
