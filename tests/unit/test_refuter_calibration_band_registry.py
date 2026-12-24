"""The registry rows that the band-rank placebo study licenses (X82 SJ).

Each row's scope must lie inside passing size and power cells of the committed run, read from
``cells.csv`` and ``properties.csv``. A row licenses a verdict on a fit inside that scope and
leaves a fit outside it descriptive.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.interventions import ModifiedPolicy, Piece, Support
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE
from cleverly.validation import RefutationCheckpoint, refute
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    CalibrationCell,
    FitConfiguration,
    StudyCells,
    VerdictEvidence,
    check_scope_containment,
    resolve,
)
from cleverly.validation.refute import RefutationTest
from tests.studies import refuter_calibration_band as study
from tests.unit import _refute_checkpoint_support as support
from tests.unit import _verdict_record_support as record

ARTIFACTS = study.STUDY.artifacts
ROOT = Path(__file__).resolve().parents[2]


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if study.STUDY.slug in row.study_ids]


def _recorded_table() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / "cells.csv", keep_default_na=False)


def _cells(recorded_table: pd.DataFrame | None = None) -> dict[str, CalibrationCell]:
    """Every property cell of the run, keyed ``family/cell``, with its recorded configuration."""
    configurations = (_recorded_table() if recorded_table is None else recorded_table).set_index(
        "cell"
    )
    table = pd.read_csv(ARTIFACTS / "properties.csv")
    cells: dict[str, CalibrationCell] = {}
    for row in table.itertuples():
        name = str(row.cell).split("__", 1)[0]
        recorded = configurations.loc[name]
        events = recorded["min_event_count_min"]
        nodes = recorded["nodes"]
        fit = record.recorded(study.STUDY.slug, name)
        configuration = FitConfiguration(
            method=str(recorded["method"]),
            estimand_kind=str(recorded["estimand_kind"]),
            outcome_family=str(recorded["outcome_family"]),
            treatment_kind=str(recorded["treatment_kind"]),
            learners=tuple(str(recorded["learners"]).split(" | ")),
            cross_fitting=str(recorded["cross_fitting"]),
            inference=str(recorded["inference"]),
            known_mechanism=str(recorded["known_mechanism"]) == "True",
            n=int(recorded["n"]),
            covariates_per_row=float(recorded["covariates_per_row"]),
            min_event_count=None if events == "" else int(events),
            clusters=None,
            arms=int(recorded["arms"]),
            replicates=int(recorded["replicates"]),
            nodes=None if nodes == "" else int(float(nodes)),
            placebo_draw=str(recorded["placebo_draw"]),
            coarsened=str(recorded["coarsened"]) == "True",
            decisions=fit.decisions,
            horizon=fit.horizon,
            survival_model=fit.survival_model,
            regimens=fit.regimens,
            # The historical table predates the ratio route, the target and the settings.
            **record.new_axes(fit, weighted=str(recorded["weighted"]) == "True"),
        )
        kind: Literal["size", "power"] = "size" if row.property == "refuter_size" else "power"
        cells[f"{row.property}/{row.cell}"] = CalibrationCell(
            kind=kind, passed=bool(row.property_passed), configuration=configuration
        )
    return cells


def test_the_study_registers_one_placebo_row_per_cell() -> None:
    found = {(row.instrument, row.cells[0].split("/")[1].split("__")[0]) for row in _rows()}
    assert found == {("placebo", name) for name in study.CELLS}
    assert len(_rows()) == 2


def test_each_cell_recorded_its_declared_draw() -> None:
    configurations = pd.read_csv(ARTIFACTS / "cells.csv", keep_default_na=False).set_index("cell")
    for name, cell in study.CELLS.items():
        assert configurations.loc[name, "placebo_draw"] == cell.placebo_draw


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.cells[0])
def test_each_row_lies_inside_its_passing_cells(row: VerdictEvidence) -> None:
    assert check_scope_containment(row, _cells()) == []


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.cells[0])
def test_each_row_names_cells_the_run_recorded(row: VerdictEvidence) -> None:
    cells = _cells()
    assert all(cell in cells for cell in row.cells)
    assert {cells[cell].kind for cell in row.cells} == {"size", "power"}


def test_a_failed_size_cell_would_withdraw_the_row() -> None:
    # Deliberate-mutation control: the containment check reads the recorded verdicts.
    row = _rows()[0]
    cells = _cells()
    size = row.cells[0]
    cells[size] = replace(cells[size], passed=False)
    assert check_scope_containment(row, cells) == [
        f"{row.instrument}/{row.rule}: no passing size cell"
    ]


def test_a_failed_power_cell_would_withdraw_the_row() -> None:
    # The power-side twin of the size control.
    for row in _rows():
        cells = _cells()
        power = row.cells[1]
        cells[power] = replace(cells[power], passed=False)
        assert check_scope_containment(row, cells) == [
            f"{row.instrument}/{row.rule}: no passing power cell"
        ]


def _row(cell: str) -> VerdictEvidence:
    return next(row for row in _rows() if row.cells[0] == f"refuter_size/{cell}__placebo")


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
def test_a_row_widened_on_its_estimand_or_covariates_fails_containment(cell: str) -> None:
    # Every stated scope value has a control that can fail.
    row = _row(cell)
    assert row.scope.estimand_kinds is not None
    assert row.scope.covariates_per_row_max is not None
    kinds = replace(row.scope, estimand_kinds=row.scope.estimand_kinds | {"ate_policy"})
    assert check_scope_containment(replace(row, scope=kinds), _cells())
    wider = replace(row.scope, covariates_per_row_max=row.scope.covariates_per_row_max * 2)
    assert check_scope_containment(replace(row, scope=wider), _cells())


def test_a_lowered_event_floor_fails_containment() -> None:
    row = _row("LJ1")
    assert row.scope.min_event_count_min == 688
    lower = replace(row.scope, min_event_count_min=687)
    assert check_scope_containment(replace(row, scope=lower), _cells())


@pytest.mark.parametrize(
    "axis, widened",
    [
        ("placebo_draws", frozenset({"band_permute", "band_markov", "permute"})),
        ("nodes", frozenset({None, 2, 3})),
        ("treatment_kinds", frozenset({"continuous", "discrete"})),
    ],
)
def test_a_wider_row_fails_containment(axis: str, widened: frozenset[object]) -> None:
    # A row that claimed the unbanded draw, another node count or a discrete treatment would
    # reach fits no cell ran.
    for row in _rows():
        assert check_scope_containment(
            replace(row, scope=replace(row.scope, **{axis: widened})), _cells()
        )
    for row in _rows():
        smaller = replace(row, scope=replace(row.scope, n_min=1000))
        assert check_scope_containment(smaller, _cells())


#: One value of each axis that neither cell ran.
UNMEASURED = {
    "weighted": True,
    "targets": "band-capped shift +2 and natural course",
    "procedures": "another",
    "targeting_schemes": "one_step",
    "decisions": 1,
    "horizons": 1,
    "survival_models": "hazard",
    "regimens": "static and static",
}


@pytest.mark.parametrize("axis", UNMEASURED)
def test_a_row_dropped_or_widened_on_an_axis_of_the_fit_fails_containment(axis: str) -> None:
    for row in _rows():
        covered = getattr(row.scope, axis)
        if covered is None:
            # A point fit decides its treatment once, so its row states no longitudinal axis.
            assert row == _row("PJ1")
            continue
        dropped = replace(row, scope=replace(row.scope, **{axis: None}))
        assert any(
            f"axis {axis} is unrestricted" in text
            for text in check_scope_containment(dropped, _cells())
        )
        wider = replace(row, scope=replace(row.scope, **{axis: covered | {UNMEASURED[axis]}}))
        assert any(
            "has no passing size cell" in text for text in check_scope_containment(wider, _cells())
        )


def test_the_cells_hold_what_the_study_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mutation controls on the record and not on the built cell.
    weighted = _recorded_table().assign(weighted="True")
    assert all(check_scope_containment(row, _cells(weighted)) for row in _rows())
    actual = record.recorded
    for axis in ("target", "procedure", "ratio_route"):
        with monkeypatch.context() as patch:
            patch.setattr(
                record,
                "recorded",
                lambda *key, axis=axis: replace(actual(*key), **{axis: "another"}),
            )
            assert all(check_scope_containment(row, _cells()) for row in _rows())


def _pj1_placebo(n: int) -> RefutationTest:
    frame = study.draw_point(n, seed=7)
    result = study.fit_cell("PJ1", frame, seed=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result,
            estimand=study.CELLS["PJ1"].estimand,
            tests=("placebo",),
            n_replicates=study.REFITS,
            random_state=11,
        )
    return report["placebo"]


def test_a_covered_fit_gets_a_verdict_and_a_smaller_one_does_not() -> None:
    # PJ1's configuration at the calibrated n prints a verdict. Below n_min it is descriptive.
    covered, smaller = _pj1_placebo(2000), _pj1_placebo(1500)
    assert covered.passed is not None
    assert smaller.passed is None
    # X265: a verdict's reading says that the dose follows the band, not that it is independent.
    for test in (covered, smaller):
        assert "independent of covariates" not in test.scope_sentence
        assert "can still depend on the covariates through the band" in test.scope_sentence


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
def test_another_classifier_is_covered_and_the_sentence_names_the_measured_one(cell: str) -> None:
    """X263: the scope names no classifier, and the verdict's sentence says which one was run."""
    measured = _cells()[f"refuter_size/{cell}__placebo"].configuration
    other = replace(measured, learners=(*measured.learners[:-1], "LogisticRegression()"))
    assert other.learners != measured.learners
    for fit in (measured, other):
        resolution = resolve("placebo", "t", fit)
        assert resolution.licensed
        assert "quadratic logistic regression" in resolution.sentence
        assert "product-rate condition, which no cell measured" in resolution.sentence
    # Control: with four refits the same fit is outside the scope, whatever its classifier.
    assert not resolve("placebo", "t", replace(other, replicates=4)).licensed


def test_the_study_page_quotes_the_recorded_rejections() -> None:
    """X262: the prose under Result and the generated table give one count per size cell."""
    table = pd.read_csv(ARTIFACTS / "properties.csv").set_index("cell")
    counts = {
        cell: round(row.rejection_rate * row.replicates)
        for cell in ("PJ1", "LJ1")
        for row in [table.loc[f"{cell}__placebo"]]
    }
    page = " ".join((ROOT / study.STUDY.document).read_text(encoding="utf-8").split())
    trials = int(table.loc["LJ1__placebo"].replicates)
    assert (
        f"The size cells reject in {counts['PJ1']} (PJ1) and {counts['LJ1']} (LJ1) of {trials} "
        "trials" in page
    )


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
def test_only_the_measured_ratio_route_is_licensed(cell: str) -> None:
    row = _row(cell)
    cells = _cells()
    assert row.scope.ratio_routes == frozenset({"classifier"})
    for routes in (None, frozenset({"classifier", "density"})):
        widened = replace(row.scope, ratio_routes=routes)
        assert check_scope_containment(replace(row, scope=widened), cells)
    for key in row.cells:
        measured = cells[key].configuration
        assert resolve("placebo", "t", measured).licensed
        for route in ("density", None, "unrecognized"):
            changed = replace(measured, ratio_route=route)
            resolution = resolve("placebo", "t", changed)
            assert not resolution.licensed
            assert resolution.rung == "L0"
            # Change just size or just power. The other endpoint cannot supply its route.
            mutation = replace(cells[key], configuration=changed)
            assert check_scope_containment(row, {**cells, key: mutation})
            # Even a second cell with the right route cannot rescue this endpoint if
            # the classifier ran with a different number of draws.
            other = replace(cells[key], configuration=replace(measured, replicates=19))
            extra = f"{key}_other"
            combined = replace(row, studies=(replace(row.studies[0], cells=(*row.cells, extra)),))
            assert check_scope_containment(combined, {**cells, key: mutation, extra: other})


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
@pytest.mark.parametrize("axis", ["method", "estimand_kind", "placebo_draw"])
def test_only_the_same_band_design_takes_precedence(cell: str, axis: str) -> None:
    row = _row(cell)
    measured = _cells()[f"refuter_size/{cell}__placebo"].configuration
    fit = replace(measured, ratio_route=None, replicates=19)
    # A closer comparison that still misses on the draw count.
    neighbor = replace(
        row,
        studies=(StudyCells("other", ("cell",)),),
        scope=replace(
            row.scope, methods=None, estimand_kinds=None, placebo_draws=None, ratio_routes=None
        ),
    )
    rows = (neighbor, row)
    same = resolve("placebo", "t", fit, evidence=rows)
    assert "classifier density ratio" in same.plain and "19 repeats" in same.plain
    other = replace(fit, **{axis: "another"})
    assert resolve("placebo", "t", other, evidence=rows) == resolve(
        "placebo", "t", other, evidence=(neighbor,)
    )


# The study uses closures for the shift. Give those same pieces module-level functions
# so the checkpoint can identify the policy across processes.
def _knee(h: Any) -> np.ndarray:
    return np.asarray(study.point_upper(h)) - study.P_SHIFT


def _up(a: Any, h: Any) -> np.ndarray:
    return np.asarray(a) + study.P_SHIFT


def _inverse(b: Any, h: Any) -> np.ndarray:
    return np.asarray(b) - study.P_SHIFT


def _jacobian(b: Any, h: Any) -> np.ndarray:
    return np.ones_like(b, dtype=float)


def _original(cell: str, route: str | None, bins: int | None) -> Any:
    point = cell == "PJ1"
    frame = study.draw_point(2400, seed=4103) if point else study.draw_panel(2800, seed=5101)
    seed = 4201 if point else 5209
    if route == "published":
        return study.fit_cell(cell, frame, seed)
    options: dict[str, Any] = {
        "ratio": route,
        "density_bins": bins,
        "treatment_learner": LogisticRegression(max_iter=2000),
        "n_folds": 5,
        "simultaneous": False,
        "random_state": seed,
    }
    if point:
        pieces = (Piece(-np.inf, _knee, _up, _inverse, _jacobian), Piece(_knee, np.inf))
        policy = ModifiedPolicy("up", pieces=pieces, policy_kind="known")
        model = TMLE(
            policies=[study.NATURAL, policy],
            cross_fit=True,
            outcome_learner=LinearRegression(),
            q_bounds=study.P_Q_BOUNDS,
            **options,
        )
        return model.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_support=Support(study.point_lower, study.point_upper),
        ).single()
    return LTMLE(
        study.REGIMENS,
        reference="natural",
        outcome_learner=GLM(),
        pseudo_learner=GLM(),
        **options,
    ).fit(frame, continuous_treatment=study.PANEL_SUPPORTS, **study.PANEL_COLUMNS)


def _with_route(result: Any, route: str | None) -> Any:
    metadata = None if route is None else replace(result.config.ratio_route, route=route)
    return replace(result, config=replace(result.config, ratio_route=metadata))


def _controlled(
    monkeypatch: pytest.MonkeyPatch,
    result: Any,
    cell: str,
    routes: Sequence[str | None],
    *,
    offset: float = 0.0,
) -> list[tuple[float, float]]:
    """Vary provenance independently of the nondegenerate t reading."""
    pairs: list[tuple[float, float]] = []
    target = study.CELLS[cell].estimand

    def refit(self: Any, data: Any, **kwargs: Any) -> Any:
        index = len(pairs)
        psi, se = offset + (index - 9.5) / 100, (index + 1) / 100
        pairs.append((psi, se))
        draw = _with_route(result, routes[index])
        estimate = SimpleNamespace(psi=psi, plugin_std_error=se)
        return replace(draw, estimates={**draw.estimates, target: estimate})

    monkeypatch.setattr(type(result.estimator), "refit", refit)
    return pairs


def _report(result: Any, cell: str, count: int = 20, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return refute(
            result,
            estimand=study.CELLS[cell].estimand,
            random_state=4303 if cell == "PJ1" else 5303,
            n_replicates=count,
            **{"tests": ("placebo",), **options},
        )


def _check_reading(report: Any, result: Any, cell: str, pairs: list[tuple[float, float]]) -> None:
    test = report["placebo"]
    assert test.estimand == study.CELLS[cell].estimand
    assert test.original == result[test.estimand].psi
    assert not test.failures
    assert list(zip(test.values, test.standard_errors, strict=True)) == pairs
    values = np.array([x for x, _ in pairs])
    statistic = values.mean() / (values.std(ddof=1) / np.sqrt(len(values)))
    assert test.statistic == pytest.approx(statistic)
    assert test.statistic_pvalue == pytest.approx(
        2 * t.sf(abs(statistic), len(values) - 1), abs=1e-20
    )


def _descriptive(report: Any, reason: str) -> None:
    test = report["placebo"]
    assert test.rung == "L0" and test.verdict == "descriptive"
    assert test.passed is report.passed is None
    with pytest.raises(TypeError):
        bool(report)
    row = report.to_frame().iloc[0]
    assert row["rung"] == "L0" and row["verdict"] == "descriptive" and pd.isna(row["passed"])
    texts = [
        test.scope_sentence,
        test.evidence,
        " ".join(test.conditions),
        test.withheld,
        report.summary().as_text(),
        report.summary(detail="full").as_text(),
    ]
    for text in texts:
        normalized = " ".join(text.split())
        assert "classifier density ratio" in normalized and reason in normalized
        assert "L2" not in normalized and "passed" not in normalized and "failed" not in normalized


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
@pytest.mark.parametrize(
    "request_route,bins,expected",
    [
        ("published", None, "classifier"),
        ("classifier", None, "classifier"),
        ("density", None, "density"),
        (None, None, "classifier"),
        (None, 30, "density"),
    ],
)
def test_the_resolved_route_and_count_both_matter(
    monkeypatch: pytest.MonkeyPatch,
    cell: str,
    request_route: str | None,
    bins: int | None,
    expected: str,
) -> None:
    result = _original(cell, request_route, bins)
    assert result.config.ratio_route.route == expected
    flat = study.trial_configuration(result, study.CELLS[cell])
    assert flat["ratio_route"] == expected
    for count in (20, 19):
        pairs = _controlled(monkeypatch, result, cell, [expected] * count)
        report = _report(result, cell, count)
        assert len(pairs) == count
        _check_reading(report, result, cell, pairs)
        test = report["placebo"]
        if expected == "density":
            _descriptive(report, "The original fit used conditional density estimation")
        elif count == 20:
            assert test.rung == "L2" and test.passed is report.passed is True
        else:
            assert test.rung == "L0" and test.passed is report.passed is None
            with pytest.raises(TypeError):
                bool(report)
        if count == 19:
            assert "19" in test.scope_sentence and "19" in test.evidence


@pytest.fixture(scope="module", params=["PJ1", "LJ1"])
def classified(request: pytest.FixtureRequest) -> tuple[str, Any]:
    cell = request.param
    return cell, _original(cell, "classifier", None)


@pytest.mark.parametrize("offset", [0.0, 0.3])
def test_one_unverified_source_withholds_either_decision(
    classified: tuple[str, Any],
    offset: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell, result = classified
    for parent, draw, reason in [
        ("classifier", "classifier", ""),
        ("density", "classifier", "The original fit used conditional density estimation"),
        (None, "classifier", "could not be verified for the original fit"),
        ("other", "classifier", "could not be verified for the original fit"),
        ("classifier", "density", "A placebo refit used conditional density estimation"),
        ("classifier", None, "could not be verified for a placebo refit"),
        ("classifier", "other", "could not be verified for a placebo refit"),
    ]:
        original = _with_route(result, parent)
        routes: list[str | None] = ["classifier"] * 20
        routes[7] = draw
        pairs = _controlled(monkeypatch, result, cell, routes, offset=offset)
        report = _report(original, cell)
        assert len(pairs) == 20
        _check_reading(report, original, cell, pairs)
        if reason:
            _descriptive(report, reason)
        else:
            assert report["placebo"].passed is (offset == 0.0)
            assert report["placebo"].rung == "L2"
        assert result.config.ratio_route.route == "classifier"


def test_a_bad_placebo_draw_does_not_change_the_subset_reading(
    classified: tuple[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell, result = classified
    reports = []
    for route in ("classifier", "density"):
        routes = ["classifier"] * 40
        routes[7] = route
        pairs = _controlled(monkeypatch, result, cell, routes)
        reports.append(_report(result, cell, tests=("placebo", "subset")))
        assert len(pairs) == 40
    clean, changed = reports
    assert clean["placebo"].passed is True and changed["placebo"].passed is None
    assert clean["subset"].values
    assert support.walk(clean["subset"]) == support.walk(changed["subset"])


@pytest.mark.parametrize("route", ["classifier", "density", None])
def test_a_checkpoint_preserves_every_contributing_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str | None,
) -> None:
    result = _original("PJ1", "classifier", None)
    checkpoint = RefutationCheckpoint(tmp_path)
    routes = ["classifier"] * 20
    if route == "density":
        routes[2] = route
    pairs = _controlled(monkeypatch, result, "PJ1", routes)
    with pytest.raises(support.Stop):
        _report(result, "PJ1", checkpoint=checkpoint, progress=support.stopper(5))
    assert len(pairs) == 5
    if route is None:
        # A formerly valid checkpoint has no route field at all.
        path = sorted((tmp_path / "placebo").glob("draw-*.json"))[2]
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["fields"].pop("ratio_route") == "classifier"
        path.write_text(json.dumps(record), encoding="utf-8")
    for _ in range(2):
        report = _report(result, "PJ1", checkpoint=checkpoint)
        assert len(pairs) == 20
        _check_reading(report, result, "PJ1", pairs)
        if route == "classifier":
            assert report["placebo"].rung == "L2" and report.passed is True
        elif route == "density":
            _descriptive(report, "A placebo refit used conditional density estimation")
        else:
            _descriptive(report, "could not be verified for a placebo refit")
