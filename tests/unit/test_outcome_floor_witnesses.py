"""One witness for each reader of the outcome floor and of a score without a solution.

Each test fails when its reader falls back to the fixed margin of 0.0005, skips the check for a
solution, or does not pass a warning on.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._support import (
    FLOOR_OPENING,
    SEPARATION_OPENING,
    Classification,
    registered_rows,
)
from cleverly.data.mediation_data import MediationData
from cleverly.dose_response import DoseResponse
from cleverly.estimators import TMLE, MediationTMLE, _mediation_targeting
from cleverly.estimators import dose_response as dose_module
from cleverly.estimators.dose_response import DoseResponseTMLE
from cleverly.exceptions import DataError
from cleverly.fluctuation import InitialFit
from cleverly.fluctuation._score import separated_columns, separated_rows
from cleverly.inference.multiplier import constant_arm_members
from cleverly.interventions import Incremental, Rule, Static
from cleverly.longitudinal import LTMLE, BlipProjection, sequential
from cleverly.longitudinal import estimator as longitudinal_module
from cleverly.longitudinal import hazard_backward as backward
from cleverly.longitudinal import joint as joint_module
from cleverly.msm import MSM
from cleverly.riesz import nested as nested_module
from cleverly.utils.bounds import OUTCOME_FLOOR_CAP, OutcomeFloor
from tests.unit import _capability_sweep_support as sweep
from tests.unit import _tuned_sweep_kinds as kinds
from tests.unit import test_hazard_time_varying as time_varying
from tests.unit import test_joint_stack as joint_stack
from tests.unit import test_riesz_nested as riesz_nested
from tests.unit.test_outcome_floor_fits import costs, half
from tests.unit.test_outcome_floor_groups import label_cells

pytestmark = pytest.mark.filterwarnings("ignore")

SEPARATED = "separated_score_plugin"

# ------------------------------------------------------------------ rows without a solution


def rows_by_definition(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A row is separated when some direction helps it and hurts no other row."""
    sign, inside = np.where(y == 0.0, -1.0, 1.0), (y > 0.0) & (y < 1.0)
    ends = np.flatnonzero(~inside)
    out = np.zeros(len(y), dtype=bool)
    for i in ends:
        found = linprog(
            -sign[i] * x[i],
            A_ub=-(sign[ends, None] * x[ends]),
            b_ub=np.zeros(ends.size),
            A_eq=x[inside] if inside.any() else None,
            b_eq=np.zeros(int(inside.sum())) if inside.any() else None,
            bounds=[(-1.0, 1.0)] * x.shape[1],
        )
        out[i] = found.fun < -1e-7
    return out


def test_the_separated_rows_are_those_of_the_definition() -> None:
    rng = np.random.default_rng(0)
    some = 0
    for draw in range(300):
        n, k = int(rng.integers(4, 25)), int(rng.integers(1, 4))
        x = (
            rng.normal(size=(n, k)) * (rng.random((n, k)) < 0.6)
            if draw % 2
            else rng.integers(-1, 2, (n, k)).astype(float)
        )
        y = rng.binomial(1, rng.choice([0.1, 0.3, 0.5]), n).astype(float)
        if draw % 5 == 0:
            soft = rng.random(n) < 0.2
            y[soft] = rng.random(int(soft.sum()))
        expected = rows_by_definition(x, y)
        np.testing.assert_array_equal(separated_rows(x, y, np.ones(n)), expected)
        some += bool(expected.any())
    assert some > 20


def test_a_column_is_open_when_the_other_rows_do_not_fix_it() -> None:
    # The first column holds one arm without events; the two later columns share rows that vary.
    x = np.array([[1.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 1], [0, 1, 1]])
    y = np.array([0.0, 0, 0, 1, 0, 1])
    rows = separated_rows(x, y, np.ones(6))
    np.testing.assert_array_equal(rows, [True, True, False, False, False, False])
    np.testing.assert_array_equal(
        separated_columns(x, np.ones(6, dtype=bool), rows), [True, False, False]
    )
    # A fold without the second arm says nothing about that arm's column.
    np.testing.assert_array_equal(
        separated_columns(x, np.arange(6) < 2, rows), [True, False, False]
    )


# ------------------------------------------------------------------- the withheld intervals


def followers_without_events(n: int = 2000) -> pd.DataFrame:
    """No arm is constant, but no follower of the rule ``a = s`` has an event."""
    rng = np.random.default_rng(1)
    s, a = rng.binomial(1, 0.2, n), rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.3, n) * (a != s)
    return pd.DataFrame({"y": y, "a": a, "s": s, "w": rng.normal(size=n)})


@pytest.mark.parametrize(
    "settings",
    [{"cross_fit": False}, {}, {"targeting_scheme": "fold"}, {"cv_evaluation": True}],
    ids=["in sample", "pooled", "fold", "cv_evaluation"],
)
@pytest.mark.parametrize("levels", [False, True])
def test_a_rule_whose_followers_have_no_event_is_withheld(
    settings: dict[str, Any], levels: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TMLE, "_check_levels", levels)
    result = (
        TMLE(
            interventions=(
                Static(0.0, name="never"),
                Rule(lambda frame: np.asarray(frame["s"]), name="rule", rule_kind="known"),
            ),
            outcome_learner=LogisticRegression(),
            treatment_learner=half(),
            random_state=0,
            **settings,
        )
        .fit(followers_without_events(), outcome="y", treatment="a", covariates=["w", "s"])
        .single()
    )
    assert result["ey_regime[rule]"].inference == (
        "constant_arm_cell_plugin" if levels else SEPARATED
    )
    assert result["ey_regime[never]"].inference == "influence_curve"
    # A band over a family that holds the withheld member would be a statement about the rest.
    assert "ey_regime[rule]" in constant_arm_members(result.estimates)
    assert result.simultaneous is None


def test_an_arm_that_one_fold_cannot_solve_is_withheld() -> None:
    # Arm 0 has one event, so four of the five fold-specific steps have no solution for it.
    # The rows of the fold that has the event fix that fold's coefficient alone.
    rng = np.random.default_rng(0)
    a, y = rng.binomial(1, 0.5, 800), rng.binomial(1, 0.3, 800)
    y[a == 0] = 0
    y[np.flatnonzero(a == 0)[0]] = 1
    frame = pd.DataFrame({"y": y, "a": a, "w": rng.normal(size=800)})
    result = (
        TMLE(
            targeting_scheme="fold",
            n_folds=5,
            estimands=("ey", "ate"),
            outcome_learner=LogisticRegression(),
            treatment_learner=half(),
            random_state=0,
        )
        .fit(frame, outcome="y", treatment="a", covariates=["w"])
        .single()
    )
    fluctuation = result.fluctuations["mean"]
    assert [record.separation is None for record in fluctuation.folds].count(False) == 4
    statuses = {name: estimate.inference for name, estimate in result.estimates.items()}
    assert statuses == {"ey[0]": SEPARATED, "ey[1]": "influence_curve", "ate": SEPARATED}


@pytest.mark.parametrize("estimands", [("att",), ("ate", "att", "atc")], ids=["att", "all"])
def test_an_effect_among_the_treated_beside_a_free_arm_withholds_inference(
    estimands: tuple[str, ...],
) -> None:
    # The joint score can be solved even though the control variance is missing.
    rng = np.random.default_rng(0)
    a = rng.binomial(1, 0.5, 2000)
    frame = pd.DataFrame({"y": a * rng.gamma(4.0, 100.0, 2000), "a": a, "w": rng.normal(size=2000)})
    result = (
        TMLE(
            estimands=estimands,
            q_bounds=(0.0, 3000.0),
            outcome_learner=LinearRegression(),
            treatment_learner=half(),
            random_state=0,
        )
        .fit(frame, outcome="y", treatment="a", covariates=["w"])
        .single()
    )
    assert result["att"].inference == "constant_arm_cell_plugin"
    assert not result["att"].supplies_inference
    assert FLOOR_OPENING not in result["att"].support.reason


def one_stratum_without_events(n: int = 3000) -> pd.DataFrame:
    """Arm 0 has events in stratum 0 and none in stratum 1."""
    rng = np.random.default_rng(0)
    s, a = rng.binomial(1, 0.3, n), rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.3, n) * ((a == 1) | (s == 0))
    return pd.DataFrame({"y": y, "a": a, "s": s, "w": rng.normal(size=n)})


@pytest.mark.parametrize(
    "settings", [{}, {"cv_evaluation": True, "n_folds": 5}], ids=["pooled", "cv"]
)
def test_a_mean_over_a_stratum_without_events_keeps_its_interval_and_reads_experimental(
    settings: dict[str, Any],
) -> None:
    # The step solves one column per arm and stratum.  The column of the whole arm is the sum
    # of two of them, and the rows of stratum 0 fix it.  Its interval leaves out the variance
    # of stratum 1, which no label but this one says.
    def fit(frame: pd.DataFrame) -> Any:
        estimator = TMLE(
            estimands=("ey", "ate"),
            outcome_learner=LogisticRegression(),
            treatment_learner=half(),
            random_state=0,
            **settings,
        )
        return estimator.fit(
            frame, outcome="y", treatment="a", covariates=["w", "s"], strata="s"
        ).single()

    frame = one_stratum_without_events()
    result = fit(frame)
    assert result["ey[0]"].inference == result["ate"].inference == "influence_curve"
    for name in ("ey[0]", "ey[1]", "ate"):
        assert result[name].support.label == "experimental"
        assert result[name].support.reason.count(SEPARATION_OPENING) == 1
    withheld = {name for name, e in result.estimates.items() if e.inference != "influence_curve"}
    assert withheld == {"ey[0][s=1]", "ate[s=1]"}

    # The same rows with events in the empty cell have a solution, and the sentence goes.
    frame.loc[(frame["a"] == 0) & (frame["s"] == 1), "y"] = np.resize([0, 0, 1], 3000)[
        : int(((frame["a"] == 0) & (frame["s"] == 1)).sum())
    ]
    assert SEPARATION_OPENING not in fit(frame)["ey[0]"].support.reason


def panel(n: int = 1500) -> pd.DataFrame:
    """Costs at two visits.  Those never treated, in the stratum ``s = 1``, cost nothing."""
    rng = np.random.default_rng(3)
    s = rng.binomial(1, 0.4, n)
    a1, a2 = rng.binomial(1, 0.5, (2, n))
    y = rng.gamma(4.0, 10.0, n) * ~((s == 1) & (a1 + a2 == 0))
    return pd.DataFrame({"y": y, "s": s, "w": rng.normal(size=n), "a1": a1, "a2": a2})


@pytest.mark.parametrize("n_folds", [1, 2])
@pytest.mark.parametrize("levels", [False, True])
def test_a_working_model_withholds_the_coefficient_of_a_cell_that_costs_nothing(
    n_folds: int,
    levels: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(LTMLE, "_check_levels", levels)
    result = LTMLE(
        {"always": 1, "never": 0},
        msm=MSM(design=label_cells, terms=("c00", "c01", "c10", "c11"), design_kind="known"),
        outcome_learner=LinearRegression(),
        treatment_learner=half(),
        q_bounds=(0.0, 1e3),
        n_folds=n_folds,
        random_state=0,
    ).fit(panel(), outcome="y", treatment=["a1", "a2"], baseline=["s", "w"], time_varying=[[], []])
    status = {name: estimate.inference for name, estimate in result.estimates.items()}
    assert status.pop("msm_regimen[c01]") == ("constant_node_plugin" if levels else SEPARATED)
    assert set(status.values()) == {"influence_curve"}

    # The other coefficients keep an interval beside the separated rows, so a fit that matches
    # a registered row still reads experimental.  No row matches this one, so one is given.
    matched = Classification(result.config.support_key, {}, registered_rows()[0], None, ())
    updated, _, _ = longitudinal_module._with_score_verdict(
        matched, "tmle", result.data, result.scaler, result.msm, result.repeats, None, policy=False
    )
    assert updated is not None
    assert sum(c.condition.startswith(SEPARATION_OPENING) for c in updated.conditions) == 1


@pytest.mark.parametrize("continuous", [False, True])
def test_a_clustered_coefficient_without_a_solution_shows_no_plug_in_interval(
    continuous: bool,
) -> None:
    """Fitted values that run to zero leave few clusters to decide the coefficient.

    The status for few deciding units shows a plug-in interval, and this one's standard error
    leaves out the rows that ran to zero, so that status may not replace the first.
    """
    rng = np.random.default_rng(0)
    n = 900
    v = rng.binomial(1, 0.5, n).astype(float)
    a = rng.binomial(1, 0.5, n).astype(float)
    y = np.where((a == 1) & (v == 1), 0.0, rng.binomial(1, 0.3, n)).astype(float)
    if continuous:
        v = v * rng.uniform(1.0, 2.0, n)
    frame = pd.DataFrame({"W": rng.normal(size=n), "V": v, "A": a, "Y": y})
    frame["id"] = np.repeat(np.arange(n // 5), 5)

    def design(arm: Any, rows: Any) -> np.ndarray:
        level, modifier = np.full(len(rows), float(arm)), np.asarray(rows["V"], dtype=float)
        return np.column_stack([np.ones(len(rows)), level, modifier, level * modifier])

    result = TMLE(
        cross_fit=False,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        msm=MSM(design=design, terms=("1", "a", "v", "av"), design_kind="known"),
    ).fit(frame, outcome="Y", treatment="A", covariates=["W", "V"], id="id")
    estimate = result.single()["msm[av]"]
    assert estimate.inference in {SEPARATED, "constant_arm_cell_plugin"}
    assert np.all(np.isnan(estimate.plugin_interval))


def test_a_fold_of_a_regimen_that_costs_nothing_withholds_the_regimen() -> None:
    """Each fold solves its own score, and one without a solution is enough."""
    frame = kinds.lawq.sample(400, 3)
    regimen = [kinds._quantile_regimen("fold_average")]
    name = "ey_regimen[tuned, fold average]"
    first = kinds._panel_fit(regimen, frame)
    assert first[name].inference == "influence_curve"
    outcome = kinds.PANEL_COLUMNS["outcome"]
    frame.loc[np.asarray(first.folds.assignment) == 1, outcome] = 0.0
    second = kinds._panel_fit(regimen, frame)
    np.testing.assert_array_equal(first.folds.assignment, second.folds.assignment)
    assert second[name].inference == SEPARATED


# --------------------------------------------------------------------------------- mediation


def mediation_fit(frame: pd.DataFrame, functional: str = "interventional", **kwargs: Any) -> Any:
    settings: dict[str, Any] = {**sweep._mediation_learners(), "n_folds": 10, "random_state": 0}
    if functional == "incremental":
        settings["interventions"] = (Incremental(2.0),)
    data = MediationData.from_design(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder="Z",
    )
    return MediationTMLE(functional=functional, **{**settings, **kwargs}).fit(data)


def test_a_mediation_tilt_without_a_solution_ends_the_fit() -> None:
    frame = sweep._mediation_frame()
    frame.loc[frame["A"] == 0, "Y"] = 0
    with pytest.raises(DataError, match="no finite solution"):
        mediation_fit(frame)


def test_an_incremental_mediation_fit_checks_its_last_tilts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every row enters each of these tilts, so only a check that says no can end the fit."""
    monkeypatch.setattr(_mediation_targeting, "finite_root", lambda *a, **k: False)
    with pytest.raises(DataError, match="no finite solution"):
        mediation_fit(sweep._mediation_frame(), "incremental")


@pytest.mark.parametrize("functional", ["interventional", "incremental"])
def test_a_mediation_label_reads_its_floors_and_its_number(
    functional: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = sweep._mediation_frame()
    blocks = [name for name in mediation_fit(frame, functional) if name.startswith("ey_med")]

    def labels(result: Any) -> set[str]:
        return {result[name].support.label for name in blocks}

    shipped = mediation_fit(frame, functional)
    assert labels(shipped) == {"supported"}
    scores = shipped.diagnostics.score_equations().to_frame().set_index("name")
    assert scores.loc["b[0]", "outcome_lower"] == (pytest.approx(OUTCOME_FLOOR_CAP))
    assert np.isfinite(scores.loc[scores.index.str.startswith(("v[", "u[")), "outcome_lower"]).all()

    number = mediation_fit(frame, functional, submodel_alpha=0.9995)
    assert labels(number) == {"experimental"}
    assert "submodel_alpha=0.9995" in number[blocks[0]].support.reason

    warn_of_few_events(monkeypatch, _mediation_targeting)
    few = mediation_fit(frame, functional)
    assert labels(few) == {"experimental"}
    assert FLOOR_OPENING in few[blocks[0]].support.reason


def warn_of_few_events(monkeypatch: pytest.MonkeyPatch, module: Any, name: str = "") -> None:
    """Every floor ``module`` resolves reports too few events, and is otherwise unchanged."""
    name = name or "resolve_outcome_floor"
    original = getattr(module, name)

    def few(*args: Any, **kwargs: Any) -> OutcomeFloor:
        return dataclasses.replace(original(*args, **kwargs), few_events=True)

    monkeypatch.setattr(module, name, few)


# ------------------------------------------------------------------------------- dose curves


def doses(frame: pd.DataFrame, **settings: Any) -> Any:
    return DoseResponseTMLE(
        DoseResponse(doses=(2.0, 2.5, 3.0), bandwidths=(0.8,), support=(0.5, 4.5)),
        treatment_learner=LogisticRegression(max_iter=1000),
        random_state=0,
        n_folds=10,
        **settings,
    ).fit(frame, outcome="Y", treatment="A", covariates=["W"])


def dose_law(n: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    w = rng.normal(size=n)
    a = rng.normal(2.5 + 0.6 * w, 1.2)
    return pd.DataFrame({"A": a, "W": w, "Y": rng.gamma(4.0, 0.5 + 0.2 * np.abs(a) + 0.2 * w**2)})


def test_a_dose_curve_follows_outcomes_that_are_small_in_their_range() -> None:
    narrow, wide = (
        doses(
            dose_law(),
            outcome_learner=LinearRegression(),
            fluctuation="logistic",
            q_bounds=(0.0, upper),
        )
        for upper in (1e6, 1e7)
    )
    for name in narrow.estimates:
        assert abs(narrow[name].psi - wide[name].psi) < 0.01 * narrow[name].std_error


def test_a_dose_label_reads_its_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = dose_law()
    frame["Y"] = (frame["Y"] > 4.0).astype(int)
    learner = LogisticRegression(max_iter=1000)
    shipped = doses(frame, outcome_learner=learner)
    assert {e.support.label for e in shipped.estimates.values()} == {"supported"}
    warn_of_few_events(monkeypatch, dose_module, "resolve_dose_floor")
    few = doses(frame, outcome_learner=learner)
    for support in [few.band.support, *(e.support for e in few.estimates.values())]:
        assert support.label == "experimental"
        assert FLOOR_OPENING in support.reason and "1e-05" in support.reason


# --------------------------------------------------------------------------------- blip fits


def test_a_blip_label_reads_its_node_floors_and_its_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.studies import blip_projection as study

    frame = study.draw("p_cf", 0)

    def fit(**settings: Any) -> Any:
        return BlipProjection(
            [1, 2],
            features=study._features("P"),
            weights=study._weights("P"),
            weights_kind="known",
            simultaneous=False,
            n_folds=study.N_FOLDS,
            random_state=0,
            **study.LEARNERS["saturated"](),
            **settings,
        ).fit(frame, **study._columns("P"))

    shipped = fit()
    name = next(iter(shipped.estimates))
    assert shipped[name].support.row == "G66.end_of_study.two_nodes"
    assert shipped[name].support.label == "supported"
    number = fit(alpha=0.9995)
    assert number[name].support.label == "experimental"
    assert "submodel_alpha" in number[name].support.reason
    warn_of_few_events(monkeypatch, sequential)
    few = fit()
    assert few[name].support.label == "experimental"
    assert FLOOR_OPENING in few[name].support.reason


# ------------------------------------------------------- the other solvers read their own pair


@pytest.fixture
def pair() -> OutcomeFloor:
    return OutcomeFloor(1e-7, 1.0 - 1e-7)


def test_the_joint_stack_clips_both_candidates_at_the_resolved_pair(
    pair: OutcomeFloor, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell = joint_stack._cell()
    low = joint_stack._shifted(cell["network"], -12.0)
    monkeypatch.setattr(joint_module, "resolve_outcome_floor", lambda *a, **k: pair)
    stacked, _ = joint_module.stack_cell(
        cell["data"],
        cell["plan"],
        cell["horizon"],
        low,
        low,
        folds=cell["folds"],
        scaler=cell["scaler"],
        alpha="auto",
    )
    lowest = min(float(np.nanmin(values)) for values in stacked.initial.values())
    assert pair.lower <= lowest < 0.1 * OUTCOME_FLOOR_CAP


def test_a_backward_hazard_panel_walks_in_its_resolved_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = backward.hazard_floors
    monkeypatch.setattr(
        backward,
        "hazard_floors",
        lambda *a, **k: {
            horizon: dataclasses.replace(floor, lower=1e-7, upper=1.0 - 1e-7)
            for horizon, floor in original(*a, **k).items()
        },
    )
    law = time_varying.HeldLaw()
    with time_varying.spied("node_panel") as panels:
        time_varying.fit(law, {"always": 1, "never": 0}, alpha="auto")
    assert panels
    assert {panel.inputs.floor.lower for panel in panels} == {1e-7}


def test_a_nested_riesz_stage_reads_its_own_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    floors: list[OutcomeFloor] = []
    solve = nested_module.solve_stage

    def spy(*args: Any, **kwargs: Any) -> Any:
        floors.append(kwargs["floor"])
        return solve(*args, **kwargs)

    monkeypatch.setattr(nested_module, "solve_stage", spy)
    original = nested_module.resolve_outcome_floor
    monkeypatch.setattr(
        nested_module,
        "resolve_outcome_floor",
        lambda *a, **k: dataclasses.replace(original(*a, **k), lower=1e-7),
    )
    riesz_nested._fit("nested3")
    assert floors and {floor.lower for floor in floors} == {1e-7}


def test_a_later_round_of_a_tilt_does_not_clip_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first round clips its start; each later one starts from a targeted fit."""
    floors: list[OutcomeFloor] = []
    original = InitialFit.started

    def started(self: InitialFit, floor: OutcomeFloor) -> InitialFit:
        floors.append(floor)
        return original(self, floor)

    monkeypatch.setattr(InitialFit, "started", started)
    TMLE(
        incremental=[Incremental(2.0)],
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        q_bounds=(0.0, 1e5),
        cross_fit=False,
        random_state=0,
    ).fit(costs(600), outcome="y", treatment="a", covariates=["w", "s"])
    first, *later = floors
    assert first.clip_start and first.lower < OUTCOME_FLOOR_CAP
    assert later and not any(floor.clip_start for floor in later)
    assert {(floor.lower, floor.upper) for floor in later} == {(first.lower, first.upper)}


@pytest.fixture(autouse=True)
def _quiet() -> Iterator[None]:
    with np.errstate(all="ignore"):
        yield
