"""The ``ovb_limit`` rows of a bound with no feature that ``ovb-limit-plain`` licenses (X326).

Each row must cite every passing cell of the fits it speaks for, equal what those fits recorded
on every axis, and state their lowest coverage. A fresh draw of each fit reads its row, and one
step past any axis does not.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.exceptions import OutcomeTailWarning
from cleverly.sensitivity.omitted_variable import (
    benchmark,
    omitted_variable_bounds,
    robustness_value,
)
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    FitConfiguration,
    StudyCells,
    VerdictEvidence,
    limit_causes,
    resolve,
)
from tests.studies import ovb_limit_plain as study
from tests.studies.evidence.inference import clopper_pearson

pytestmark = pytest.mark.xdist_group("ovb_limit_plain_registry")

RULE = interpretation.PLAIN_BOUND
ROWS = [row for row in VERDICT_EVIDENCE if (row.instrument, row.rule) == ("ovb_limit", RULE)]
#: Each study cell that licenses a row, to the row's name.
NAME_OF = {cell: name for name, cells in study.ROWS.items() for cell in cells}
FAMILIES = {
    study.DEFAULT_LEVEL: study.DEFAULT_FAMILY,
    study.UPPER_LEVEL: study.UPPER_FAMILY,
}
#: The scope field of each categorical axis, and the configuration's own name of it.
AXES = {
    "methods": "method",
    "estimand_kinds": "estimand_kind",
    "outcome_families": "outcome_family",
    "treatment_kinds": "treatment_kind",
    "cross_fitting": "cross_fitting",
    "inference": "inference",
    "known_mechanism": "known_mechanism",
    "arms": "arms",
    "nodes": "nodes",
    "procedures": "procedure",
    "targets": "target",
    "weighted": "weighted",
    "targeting_schemes": "targeting",
}


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    rows = pd.read_csv(study.STUDY.artifacts / "properties.csv")
    return rows.set_index(rows["property"] + "/" + rows["cell"])


def _cells_of(row: VerdictEvidence) -> tuple[str, ...]:
    """The study cells behind a row, read from the property cells it cites."""
    return tuple(dict.fromkeys(name.split("/")[1].split("_")[0] for name in row.cells))


def _row(cell: str) -> VerdictEvidence:
    (row,) = [row for row in ROWS if cell in _cells_of(row)]
    return row


@cache
def _fit(cell: str) -> Any:
    return study.fit(cell, study.draw(cell, study.CELLS[cell].n, 11), 5)


def _configuration(cell: str, estimand: str = "ate", level: float = 0.95) -> FitConfiguration:
    found = interpretation.fit_configuration(_fit(cell), estimand)
    return replace(found, level=level, strength=_row(cell).scope.strength_max)


def _check(row: VerdictEvidence, table: pd.DataFrame) -> None:
    """The row cites every cell of its fits at its levels, and each one passed."""
    unknown = [cell for cell in row.cells if cell not in table.index]
    assert not unknown, f"cites unknown cells {unknown}"
    red = [cell for cell in row.cells if not table.loc[cell, ["passed", "property_passed"]].all()]
    assert not red, f"cites red cells {red}"
    (name_of_row,) = {NAME_OF[cell] for cell in _cells_of(row)}
    due = {
        f"{FAMILIES[level]}/{name}"
        for level in row.scope.levels or ()
        for cell in study.ROWS[name_of_row]
        for name in study.property_cells(cell)
        if study.gated(cell, name.split("__")[1])
    }
    assert set(row.cells) == due, f"leaves out {sorted(due - set(row.cells))}"


def test_every_row_cites_its_passing_cells(table: pd.DataFrame) -> None:
    assert len(ROWS) == len(study.ROWS)
    for row in ROWS:
        assert row.study_ids == (study.STUDY.slug,)
        _check(row, table)


def test_control_a_red_or_missing_cell_is_seen(table: pd.DataFrame) -> None:
    row = ROWS[0]
    red = table.copy()
    red.loc[row.cells[0], "passed"] = False
    with pytest.raises(AssertionError, match="cites red cells"):
        _check(row, red)
    fewer = replace(row, studies=(StudyCells(study.STUDY.slug, row.cells[1:]),))
    with pytest.raises(AssertionError, match="leaves out"):
        _check(fewer, table)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: _cells_of(row)[0])
def test_the_sentence_gives_the_lowest_coverage(row: VerdictEvidence, table: pd.DataFrame) -> None:
    lowest = interpretation._PLAIN_LOWEST[NAME_OF[_cells_of(row)[0]]]
    assert set(lowest) == row.scope.levels
    for level, coverage in lowest.items():
        cells = [cell for cell in row.cells if cell.startswith(f"{FAMILIES[level]}/")]
        assert coverage == pytest.approx(table.loc[cells, "coverage"].min(), abs=0.00051)
        assert f"{100 * coverage:.1f}% for a {100 * level:g}% limit" in row.sentence


@pytest.mark.parametrize("row", ROWS, ids=lambda row: _cells_of(row)[0])
def test_a_row_equals_its_cells_on_every_axis(row: VerdictEvidence) -> None:
    cells, scope = _cells_of(row), row.scope
    fits = [_configuration(cell, token) for cell in cells for token in study.ESTIMANDS]
    for field, axis in AXES.items():
        assert getattr(scope, field) == {getattr(item, axis) for item in fits}, field
    specs = [study.CELLS[cell] for cell in cells]
    assert scope.n_min == min(spec.n for spec in specs)
    widths = {item.covariates_per_row**2 * item.n for item in fits}
    assert scope.covariates_squared_per_row_max == pytest.approx(max(widths))
    assert scope.columns_squared_per_row_max == pytest.approx(max(widths))
    assert all(item.fitted_columns == item.covariates_per_row * item.n for item in fits)
    strongest = max(study.strength_of(name) for spec in specs for name in spec.strengths)
    assert scope.strength_max == pytest.approx(strongest)
    assert scope.min_event_count_min == study.EVENT_FLOORS.get(cells[0])


@pytest.mark.parametrize("cell", NAME_OF)
def test_a_fresh_study_fit_reads_its_row(cell: str) -> None:
    row, spec = _row(cell), study.CELLS[cell]
    cf_y, cf_d, rho = study.STRENGTHS[spec.strengths[-1]]
    for estimand in study.ESTIMANDS:
        bound = omitted_variable_bounds(_fit(cell), estimand, cf_y=cf_y, cf_d=cf_d, rho=rho)
        assert bound.limit_reading.licensed, bound.limit_reading.sentence
        assert bound.limit_reading.sentence == row.sentence


STEPS: list[tuple[str, Mapping[str, Any]]] = [
    ("C5", {"outcome_family": "binomial", "min_event_count": 100}),
    ("C5", {"cross_fitting": "off"}),
    ("C5", {"cross_fitting": "folds=3"}),
    ("C5", {"cross_fitting": "folds=5,repeats=3"}),
    ("C5", {"strength": 0.28}),
    ("B10", {"strength": 0.707}),
    ("B10", {"min_event_count": 274}),
    ("B0", {"min_event_count": 274}),
    ("B0", {"strength": 0.71}),
    ("B0", {"in_sample_adaptive": True}),
    *[
        (cell, change)
        for cell in ("C5", "B0")
        for change in (
            {"arms": 3},
            {"weighted": True},
            {"clusters": 200},
            {"coarsened": True},
            {"known_mechanism": True},
            {"procedure": "g_bounds=(0.05, 0.95)"},
            {"estimand_kind": "rr"},
            {"n": 1999},
            {"fitted_columns": 11.0},
            {"uncounted_models": frozenset({"treatment"})},
            {"level": 0.90},
            {"level": 0.99},
        )
    ],
]


@pytest.mark.parametrize(("cell", "change"), STEPS, ids=str)
def test_one_step_past_an_axis_is_descriptive(cell: str, change: Mapping[str, Any]) -> None:
    configuration = _configuration(cell)
    assert resolve("ovb_limit", RULE, configuration).licensed
    assert not resolve("ovb_limit", RULE, replace(configuration, **change)).licensed


def test_the_squared_covariates_bind_where_the_ratio_does_not() -> None:
    """60 covariates at n = 20,000: p / n is .003, below the .005 of the cells at n = 2,000."""
    configuration = _configuration("C10")
    large = replace(configuration, n=20_000, covariates_per_row=60 / 20_000)
    scope = _row("C10").scope
    assert scope.mismatch(large) == "squared covariates per row 0.18"
    # Mutation control: without the cap, the fit reads the row.
    assert replace(scope, covariates_squared_per_row_max=None).covers(large)


def test_products_of_the_covariates_count_as_columns() -> None:
    """Ten covariates with all their products read like 65 covariates, and not like ten."""

    def products() -> Any:
        return make_pipeline(
            PolynomialFeatures(2, include_bias=False), LogisticRegression(max_iter=2000)
        )

    frame = study.draw("B5", 2500, 11)
    estimator = TMLE(
        outcome_learner=products(),
        treatment_learner=products(),
        n_folds=5,
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OutcomeTailWarning)
        fit = estimator.fit(frame, outcome="Y", treatment="A").single()
    bound = omitted_variable_bounds(fit, "ate")
    assert bound.limit_descriptive
    assert bound.limit_reading.causes == interpretation.LimitCauses(crowding="columns")
    assert interpretation.CROWDING_CLAUSES["columns"] in bound.limit_reading.sentence
    configuration = replace(interpretation.fit_configuration(fit, "ate"), level=0.95, strength=0.03)
    scope = _row("B5").scope
    assert [part.split(" row ")[0] for part in scope.mismatches(configuration)] == [
        "squared fitted columns per"
    ]
    # Mutation control: without the cap on columns, the fit reads the row.
    assert replace(scope, columns_squared_per_row_max=None).covers(configuration)


def test_products_behind_an_unread_step_are_descriptive() -> None:
    """At the measured strength the 95% limits of the ATE cover about 0.8, and no count reads it."""
    from sklearn.compose import ColumnTransformer

    basis = ColumnTransformer([("products", PolynomialFeatures(2), slice(0, 10))])
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=make_pipeline(basis, LogisticRegression(max_iter=2000)),
        n_folds=5,
        q_bounds=study.Q_BOUNDS,
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )
    fit = estimator.fit(study.draw("C5", 2000, 11), outcome="Y", treatment="A").single()
    assert fit["ate"].support.label == "supported"
    bound = omitted_variable_bounds(fit, "ate")
    assert bound.limit_descriptive
    assert bound.limit_reading.causes == interpretation.LimitCauses(crowding="uncounted")
    assert interpretation.CROWDING_CLAUSES["uncounted"] in bound.limit_reading.sentence


@pytest.mark.parametrize("cell", ["AC10", "AB10"])
def test_the_adaptive_cells_are_outside_every_row(cell: str) -> None:
    """Their in-scope share counts the label and the event floor, and no row holds their width."""
    found = interpretation.fit_configuration(_fit(cell), "ate")
    configuration = replace(found, level=0.95, strength=0.03)
    assert found.fitted_columns == 18.0
    assert not any(row.scope.covers(configuration) for row in ROWS)
    assert study.scope_fault(cell, "supported", found.min_event_count) == ""


def test_a_labelled_arm_mean_reads_as_its_short_name() -> None:
    """``ey[1]`` of a two-arm fit is ``ey1``: one curve, one bound and one reading."""
    frame = study.draw("B5", 2000, 11)
    estimator = TMLE(
        outcome_learner=LogisticRegression(max_iter=2000),
        treatment_learner=LogisticRegression(max_iter=2000),
        n_folds=5,
        estimands=("ey", "ey1", "ey0"),
        simultaneous=False,
        random_state=0,
    )
    # The labels sort in the order of the codes, so "new" is arm 0 here.
    named = frame.assign(A=np.where(frame["A"] == 1.0, "old", "new"))
    fit = estimator.fit(named, outcome="Y", treatment="A").single()
    for labelled, short in {"ey[old]": "ey1", "ey[new]": "ey0"}.items():
        assert fit[labelled].psi == fit[short].psi
        one, other = (omitted_variable_bounds(fit, name) for name in (labelled, short))
        assert (one.ci_lower, one.ci_upper) == (other.ci_lower, other.ci_upper)
        assert one.limit_reading == other.limit_reading and one.limit_reading.licensed
        assert one.robustness_value_ci == other.robustness_value_ci
        values = [robustness_value(fit, name)["limit_sentence"] for name in (labelled, short)]
        assert values[0] == values[1]


def test_a_benchmark_is_read_at_its_numbers_and_the_sentence_says_so() -> None:
    """The reading is that of the same numbers passed by hand, for strengths taken as fixed."""
    fit = _fit("C5")
    record = benchmark(fit, ("W1",), random_state=0)
    handed = omitted_variable_bounds(fit, "ate", benchmark=record)
    typed = omitted_variable_bounds(fit, "ate", cf_y=record.cf_y, cf_d=record.cf_d)
    assert (handed.ci_lower, handed.ci_upper) == (typed.ci_lower, typed.ci_upper)
    assert handed.limit_reading == typed.limit_reading and handed.limit_reading.licensed
    for row in (*ROWS, *[row for row in VERDICT_EVIDENCE if row.rule == "plugin"]):
        assert "the sampling error of a benchmark() that supplied them is not covered" in (
            row.sentence
        )


#: The edges of the two checks below, which the run did not declare: the bands of the gates, and
#: for the 97.5% limit the mirror of its floor about 0.975.
EDGES = {study.DEFAULT_FAMILY: (0.92, 0.98), study.UPPER_FAMILY: (0.955, 0.995)}


def _outside_the_edges(table: pd.DataFrame) -> set[str]:
    """The positive cells whose coverage, of all draws or of those in scope, leaves its edges."""
    positive = table.loc[table["role"] == "positive"]
    shares = positive.loc[positive["property"] == study.DEFAULT_FAMILY].set_index("cell")
    out = set()
    for family, (low, high) in EDGES.items():
        for _, row in positive.loc[positive["property"] == family].iterrows():
            share = shares.loc[row["cell"]]
            draws = round(share["in_scope_share"] * share["in_scope_share_draws"])
            inside = clopper_pearson(
                round(row["in_scope_coverage"] * draws), draws, confidence_level=0.99
            )
            if not (
                low <= min(row["coverage_ci_lower"], inside.low)
                and max(row["coverage_ci_upper"], inside.high) <= high
            ):
                out.add(f"{family}/{row['cell']}")
    return out


def test_no_cell_is_too_wide_or_short_inside_its_row(table: pd.DataFrame) -> None:
    assert _outside_the_edges(table) == set()
    # Mutation controls: the declared gates pass a 97.5% limit that always covers, and draws
    # outside the row that lift the coverage of those inside it.
    wide, short = table.copy(), table.copy()
    first, second = (f"{family}/B5_ate_lower__measured" for family in EDGES)
    wide.loc[second, ["coverage", "coverage_ci_lower", "coverage_ci_upper"]] = 1.0, 0.99978, 1.0
    assert _outside_the_edges(wide) == {second}
    short.loc[first, ["in_scope_share", "in_scope_coverage"]] = 0.92, 0.91848
    assert _outside_the_edges(short) == {first}


def _descriptive_for_its_estimate(cell: str, fit: Any, estimand: str) -> None:
    """The fit is inside the row, and only its experimental estimate withdraws the limits."""
    bound = omitted_variable_bounds(fit, estimand)
    configuration = replace(
        interpretation.fit_configuration(fit, estimand), level=0.95, strength=0.03
    )
    assert _row(cell).scope.covers(configuration)
    assert bound.limit_descriptive
    assert bound.limit_reading.causes == interpretation.LimitCauses(estimate=True)


def test_a_restricted_treatment_model_withdraws_the_limits_of_a_real_fit() -> None:
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=2000),
        n_folds=5,
        q_bounds=study.Q_BOUNDS,
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )
    fit = estimator.fit(
        study.draw("C5", 2000, 11), outcome="Y", treatment="A", treatment_covariates=["W1", "W2"]
    ).single()
    _descriptive_for_its_estimate("C5", fit, "ate")


def test_the_readings_agree_on_the_corners_of_every_row() -> None:
    """``resolve`` and ``limit_causes`` license the same fits, and one row covers each."""
    corners = [
        replace(_configuration(cell), cross_fitting=folds, outcome_family=family, level=level)
        for cell in ("C5", "B10", "B0")
        for folds in ("off", "folds=5", "folds=10")
        for family in ("gaussian", "binomial")
        for level in (0.95, 0.975, 0.9)
    ]
    licensed = 0
    for corner in corners:
        covering = [row for row in ROWS if row.scope.covers(corner)]
        assert len(covering) <= 1
        held = limit_causes("ovb_limit", RULE, corner) == interpretation.LimitCauses()
        assert held is bool(covering) is resolve("ovb_limit", RULE, corner).licensed
        licensed += held
    assert 0 < licensed < len(corners)


def test_the_estimate_caps_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    configuration = _configuration("C10")
    assert limit_causes("ovb_limit", RULE, configuration, supported=False).estimate
    monkeypatch.setattr(interpretation, "_CAPPED_FEATURES", frozenset({"learned_rule"}))
    assert not limit_causes("ovb_limit", RULE, configuration, supported=False).estimate


def test_a_licensed_limit_prints_no_note_and_a_descriptive_one_prints_one() -> None:
    fit = _fit("C10")
    licensed = omitted_variable_bounds(fit, "ate")
    value = robustness_value(fit, "ate")
    codes = [code for code in licensed.summary().note_codes if code.startswith("limits_")]
    # The robustness value is read at its own strength, which the rows may not reach.
    assert set(codes) <= {"limits_descriptive_strength"}
    assert bool(codes) is not value["limit_licensed"]
    assert np.isfinite(licensed.ci_lower)
    outside = omitted_variable_bounds(fit, "ate", level=0.9)
    assert outside.limit_descriptive and outside.to_dict()["limit_licensed"] is False
    assert outside.summary().note_codes.count("limits_descriptive_level") == 1


def test_a_plugin_bound_never_reads_these_rows() -> None:
    plugin = omitted_variable_bounds(_fit("C10"), "ate", nu2_estimator="plugin")
    assert plugin.limit_reading is None or plugin.limit_descriptive
