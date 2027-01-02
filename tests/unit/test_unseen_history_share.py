"""The share of a policy's population in treatment histories that no unit has (X355).

Each share is compared with a second implementation, a number computed by hand, or the move of
the estimate when the outcome model moves in the missing history.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.exceptions import PositivityWarning
from cleverly.interventions import (
    DoseQuantile,
    FittedPolicy,
    Incremental,
    JointPolicy,
    ModifiedPolicy,
    Randomizer,
    Shift,
    Stochastic,
)
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    Repeated,
    SequentialGComputation,
    SequentialIPW,
)
from cleverly.longitudinal.unseen_history import _tilt_ends

from ._unseen_history_support import (
    GROUP_COLUMNS,
    GROUP_DRAWS,
    LATE_COLUMNS,
    UNSEEN,
    Constant,
    Moved,
    Saturated,
    drawn,
    group_law,
    group_plan,
    interaction_model,
    late_draws,
    late_plan,
    late_start,
    logistic,
    quiet,
    record,
    share_by_hand,
    share_of,
    table,
)

ITERATED: dict[str, Any] = {"pseudo_learner": LinearRegression()}
HAZARD: dict[str, Any] = {"survival_model": "hazard", "targeting": "iterative"}
MODELS = {"iterated mean": ITERATED, "hazard": HAZARD}
#: A late start at which the possible shift is close to half a standard error in every draw.
LATE_NEAR_CUTOFF = 0.01846


def settings(**extra: Any) -> dict[str, Any]:
    return {
        "outcome_learner": logistic(),
        "treatment_learner": logistic(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
        **extra,
    }


def by_hand_late(result: Any, frame: pd.DataFrame, horizon: int = 3, **kw: Any) -> Any:
    return share_by_hand(
        result,
        frame,
        late_draws(),
        treatment=["A1", "A2", "A3"][:horizon],
        outcome=["Y1", "Y2", "Y3"],
        censoring=["C1", "C2", "C3"],
        **kw,
    )


def by_hand_group(result: Any, frame: pd.DataFrame, **kw: Any) -> float:
    return float(
        share_by_hand(
            result, frame, GROUP_DRAWS, treatment=["A1", "A2"], outcome=["Y1", "Y2"], **kw
        )[-1][0]
    )


# ------------------------------------------------------------------------------- T1


@pytest.fixture(scope="module")
def late_fits() -> dict[str, tuple[Any, pd.DataFrame]]:
    frame = late_start()
    return {
        name: (
            quiet(
                lambda model=model: LTMLE(
                    {"late": late_plan(), "never": 0},
                    reference="never",
                    horizons=[1, 2, 3],
                    **settings(censoring_learner=logistic(), **model),
                ).fit(frame, **LATE_COLUMNS)
            ),
            frame,
        )
        for name, model in MODELS.items()
    }


def test_the_late_start_record_is_the_share_by_hand(late_fits: Any) -> None:
    result, frame = late_fits["iterated mean"]
    expected = by_hand_late(result, frame)
    found = record(result, "late")
    np.testing.assert_allclose(
        [node.share for node in found.nodes], [share for share, _ in expected], rtol=1e-10
    )
    assert found.share == found.nodes[-1].share
    for node, (_, parts) in zip(found.nodes, expected, strict=True):
        assert node.largest == pytest.approx(max(parts.values(), default=0.0), rel=1e-10)
    # Visit 2 holds .5 * .3 less those with an event or lost, visit 3 those not started at 2.
    assert found.nodes[0].share == 0.0
    assert found.nodes[1].share == pytest.approx(0.5 * 0.3 * 0.86, abs=0.02)
    assert found.largest.time == 2
    assert found.largest.level == ("A2", 1)
    assert found.largest.history == (("A1", 0),)
    assert found.largest.describe() == "A2 = 1 at time 2 after (A1 = 0)"
    assert record(result, "never") is None


@pytest.mark.parametrize("name", MODELS)
def test_a_horizon_reads_the_visits_up_to_it(late_fits: Any, name: str) -> None:
    """The first horizon has no missing history, so its interval stays in the same fit."""
    result, _ = late_fits[name]
    first = result.estimates["risk_regimen[late @ t=1]"]
    last = result.estimates["risk_regimen[late @ t=3]"]
    assert record(result, "late", 1).share == 0.0
    assert record(result, "late", 2).share < record(result, "late", 3).share
    assert first.inference != UNSEEN
    assert first.ci[0] < first.psi < first.ci[1]
    assert last.inference == UNSEEN
    if name == "hazard":  # row G62.three_node covers this fit
        assert first.support.label == "supported"
    assert last.support.label == "experimental"
    assert "F46" in last.support.evidence
    share = record(result, "late", 3).share
    possible = share * np.sqrt(last.psi * (1 - last.psi)) / last.plugin_std_error
    assert last.unseen.shift / last.plugin_std_error == pytest.approx(possible, rel=1e-10)
    assert possible > 5


def test_a_level_that_some_unit_has_after_the_history_is_seen() -> None:
    frame = late_start(start=0.15)
    result = quiet(
        lambda: LTMLE(
            {"late": late_plan()}, **settings(censoring_learner=logistic(), **ITERATED)
        ).fit(frame, **LATE_COLUMNS)
    )
    assert record(result, "late").share == 0.0
    assert all(e.inference != UNSEEN for e in result.estimates.values())


# ------------------------------------------------------------------------------- T2


def late_group(x: np.ndarray) -> np.ndarray:
    """Untreated at visit 1 and treated at visit 2, among the columns ``W, A1, A2``."""
    return (x[:, 1] == 0) & (x[:, 2] == 1) if x.shape[1] == 3 else np.zeros(len(x), dtype=bool)


def group_move(estimator: Any, frame: pd.DataFrame, eps: float = 0.01, **options: Any) -> Any:
    """The fit, and the move of its risk per unit of error in the missing history."""
    fits = [
        quiet(
            lambda e=e: estimator(
                {"q": group_plan()},
                horizons=[2],
                **settings(outcome_learner=Moved(late_group, e), **options),
            ).fit(frame, **GROUP_COLUMNS)
        )
        for e in (0.0, eps)
    ]
    psi = [next(iter(fit.estimates.values())).psi for fit in fits]
    return fits[0], (psi[1] - psi[0]) / eps


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("n_folds", [1, 5])
def test_the_share_is_the_move_of_the_estimate(estimator: Any, n_folds: int) -> None:
    """The holders of the history are not the policy's population: their mean gives .01."""
    frame = group_law()
    result, move = group_move(estimator, frame, pseudo_learner=Saturated(), n_folds=n_folds)
    share = record(result, "q").share
    assert share == pytest.approx(by_hand_group(result, frame), rel=1e-10)
    assert share == pytest.approx(move, rel=0.03)
    assert share == pytest.approx(0.19, abs=0.03)


def test_the_raw_weight_is_read_under_a_bound() -> None:
    """The bounded weight gives about .03, while a flexible earlier regression passes it all on."""
    result, move = group_move(LTMLE, group_law(), pseudo_learner=Saturated(), g_bounds=(0.1, 1.0))
    assert record(result, "q").share == pytest.approx(move, rel=0.03)
    assert move > 0.15


@pytest.mark.parametrize("estimator", [LTMLE, SDR])
@pytest.mark.parametrize("n_folds", [1, 5])
def test_the_untrimmed_weight_is_read_under_a_ratio_trim(estimator: Any, n_folds: int) -> None:
    frame = group_law()
    options = {"pseudo_learner": Saturated(), "n_folds": n_folds}
    plain, _ = group_move(estimator, frame, **options)
    trimmed, _ = group_move(estimator, frame, ratio_trim=0.95, **options)
    fit = next(iter(trimmed.fits.values()))
    assert fit.trimmed_share > 0
    assert record(trimmed, "q").share == pytest.approx(record(plain, "q").share, rel=1e-8)
    assert next(iter(trimmed.estimates.values())).inference == UNSEEN


@pytest.mark.parametrize(
    ("events", "expected"), [((0.05, 0.05), 0.19), ((0.5, 0.05), 0.19), ((0.05, 0.5), 0.10)]
)
def test_the_paths_read_each_unit_s_own_survival(
    events: tuple[float, float], expected: float
) -> None:
    """The policy starts late only where ``W = 1``, so the event rate there is what counts."""
    result = quiet(
        lambda: LTMLE({"q": group_plan()}, horizons=[2], **settings(**HAZARD)).fit(
            group_law(n=8000, events=events), **GROUP_COLUMNS
        )
    )
    assert record(result, "q").share == pytest.approx(expected, abs=0.012)


def test_the_paths_start_from_the_initial_hazards() -> None:
    """With a hazard of .2 everywhere the share is .5 * .5 * .8 * .8 exactly."""
    result = quiet(
        lambda: LTMLE(
            {"q": group_plan()},
            horizons=[2],
            **settings(outcome_learner=Constant(0.2), **HAZARD),
        ).fit(group_law(), **GROUP_COLUMNS)
    )
    found = record(result, "q")
    assert found.share == pytest.approx(0.16, abs=1e-12)
    assert found.largest.describe() == "A2 = 1 at time 2 after (A1 = 0)"


def test_only_a_follower_makes_a_history_seen() -> None:
    """Units that start late where the policy never starts them leave no residual behind."""
    frame = group_law()
    first = frame.index[(frame["W"] == 0) & (frame["A1"] == 0) & (frame["Y1"] == 0)][:40]
    frame.loc[first, "A2"] = 1
    for options in (ITERATED, HAZARD):
        result = quiet(
            lambda options=options: LTMLE(
                {"q": group_plan()}, horizons=[2], **settings(**options)
            ).fit(frame, **GROUP_COLUMNS)
        )
        assert record(result, "q").share == pytest.approx(0.19, abs=0.03)


def scope_law() -> tuple[pd.DataFrame, Any]:
    """No unit with ``W = 1`` is untreated at visit 1, and the policy treats those later."""
    i = np.arange(320)
    w = i % 2
    y1 = (i // 2 % 5 == 0).astype(float)
    frame = pd.DataFrame({"W": w, "A1": np.where(w == 1, 1, i // 2 % 2), "Y1": y1})
    frame["A2"] = np.where(y1 == 1, np.nan, 0.0)
    frame["Y2"] = np.maximum(y1, i // 2 % 7 == 0)

    def second(h: Any) -> np.ndarray:
        return share_of(0.9 * ((np.asarray(h["W"]) == 1) & (np.asarray(h["A1"]) == 0)), h)

    return frame, second


@pytest.mark.parametrize(
    ("first", "expected"), [(drawn(lambda h: share_of(0.5, h), "half"), 0.18), (0, 0.36)]
)
def test_the_paths_count_histories_that_no_unit_reaches(first: Any, expected: float) -> None:
    """The hazard model evaluates the policy at every path, the iterated mean at the units'.

    With a hazard of .2 the hazard model's share is .5 * P(A1 = 0) * .9 * .8.  At the units'
    own histories the second policy never treats, so it was resolved as a rule there.
    """
    frame, second = scope_law()
    plan = DynamicRegimen("q", (first, drawn(second, "second")))
    shares = [
        record(
            quiet(
                lambda options=options: LTMLE(
                    {"q": plan},
                    horizons=[2],
                    **settings(
                        outcome_learner=Constant(0.2), treatment_learner=Constant(), **options
                    ),
                ).fit(frame, **GROUP_COLUMNS)
            ),
            "q",
        ).share
        for options in (HAZARD, ITERATED)
    ]
    assert shares[0] == pytest.approx(expected, abs=1e-12)
    assert shares[1] == 0.0


@pytest.mark.parametrize(("event", "shown"), [(1.0, True), (0.0, False)])
def test_a_history_whose_units_all_had_the_event_adds_nothing(event: float, shown: bool) -> None:
    """The fit holds the hazard at one there, whatever the learner predicts."""
    frame = group_law()
    untreated = frame["A1"] == 0
    frame.loc[untreated, "Y1"] = event
    frame.loc[untreated, "A2"] = np.nan if event else 0.0
    frame["Y2"] = np.maximum(frame["Y2"], frame["Y1"])
    for options in (HAZARD, ITERATED):
        result = quiet(
            lambda options=options: LTMLE(
                {"q": group_plan()},
                horizons=[2],
                **settings(outcome_learner=Constant(0.2), **options),
            ).fit(frame, **GROUP_COLUMNS)
        )
        share = record(result, "q").share
        # Where nobody had the event the held hazard is zero, so all .2 of the policy is there.
        assert share == (0.0 if shown else pytest.approx(0.2, abs=0.03))


def test_the_held_cells_count_everyone_at_risk() -> None:
    """One follower of a history had the event, and 700 other units of the history did not."""
    rng = np.random.default_rng(0)
    w = np.repeat([0, 1], 1000)
    a1 = np.r_[np.zeros(700), np.ones(300), np.zeros(1), np.ones(999)].astype(int)
    y1 = np.r_[
        np.ones(35), np.zeros(665), rng.binomial(1, 0.05, 300), 1, rng.binomial(1, 0.05, 999)
    ].astype(int)
    a2 = np.where(y1 == 1, np.nan, a1 * rng.integers(0, 2, 2000))
    y2 = np.maximum(y1, rng.binomial(1, 0.18, 2000))
    frame = pd.DataFrame({"W": w, "A1": a1, "Y1": y1, "A2": a2, "Y2": y2})
    plan = DynamicRegimen(
        "q",
        (
            drawn(lambda h: share_of(np.where(np.asarray(h["W"]) == 1, 0.5, 1.0), h), "first"),
            group_plan().plan[1],
        ),
    )
    result = quiet(
        lambda: LTMLE({"q": plan}, horizons=[2], **settings(**HAZARD)).fit(frame, **GROUP_COLUMNS)
    )
    # W = 1 is half, and the policy leaves half of it untreated.  Its one follower had the event,
    # so nobody follows either level at visit 2.  The others survive with probability .95.
    assert record(result, "q").share == pytest.approx(0.25 * 0.95, abs=0.012)
    assert next(iter(result.estimates.values())).inference == UNSEEN


# ------------------------------------------------------------------------------- T3


ROUTES: dict[str, tuple[Any, dict[str, Any]]] = {
    "iterated mean": (LTMLE, ITERATED),
    "sdr": (SDR, ITERATED),
    "ipw": (SequentialIPW, {}),
    "g-computation": (SequentialGComputation, ITERATED),
}


@pytest.mark.parametrize(
    ("name", "outcome"),
    [(name, outcome) for name in ROUTES for outcome in ("survival", "end of study")]
    + [("iterated mean", "repeated"), ("sdr", "repeated")],
)
def test_every_route_and_outcome_reads_the_same_share(name: str, outcome: str) -> None:
    estimator, options = ROUTES[name]
    options = settings(censoring_learner=logistic(), **options)
    if name == "ipw":
        del options["outcome_learner"]
    frame = late_start()
    columns: dict[str, Any] = dict(LATE_COLUMNS)
    if outcome != "survival":
        rng = np.random.default_rng(4)
        n = len(frame)
        first = frame["A1"].to_numpy()
        for k in (2, 3):
            before = frame[f"A{k - 1}"].to_numpy()
            frame[f"A{k}"] = np.where(before == 1, rng.random(n) < 0.8, 0.0)
            assert not ((first == 0) & (frame[f"A{k}"] == 1)).any()
        for k in (1, 2, 3):
            frame[f"Y{k}"] = 10 + frame["W"] + rng.normal(size=n)
        columns = {
            "outcome": "Y3" if outcome == "end of study" else Repeated(["Y1", "Y2", "Y3"]),
            "treatment": ["A1", "A2", "A3"],
            "baseline": ["W"],
        }
        options["outcome_learner"] = LinearRegression()
        options.pop("censoring_learner")
        if name == "ipw":
            del options["outcome_learner"]
    result = quiet(lambda: estimator({"late": late_plan()}, **options).fit(frame, **columns))
    names: dict[str, Any] = {"treatment": ["A1", "A2", "A3"]}
    if outcome == "survival":
        names |= {"outcome": ["Y1", "Y2", "Y3"], "censoring": ["C1", "C2", "C3"]}
    expected = share_by_hand(result, frame, late_draws(), **names)[-1][0]
    found = record(result, "late")
    assert found.share == pytest.approx(expected, rel=1e-10)
    assert found.share > 0.15
    last = list(result.estimates.values())[-1]
    assert last.inference == UNSEEN
    if outcome != "survival":
        sd = np.std(frame["Y3"])
        assert found.shift == pytest.approx(expected * sd, rel=1e-10)


def test_a_treatment_model_without_a_finite_prediction_withholds() -> None:
    """An empty level makes the default model singular.  The share is then not known, not zero."""
    frame = table({(0, 0): 400, (1, 0): 200, (1, 1): 200}, seed=4)
    frame["Y"] = np.random.default_rng(5).integers(0, 2, len(frame))

    def second(late: float) -> Any:
        return drawn(lambda h: share_of(np.where(np.asarray(h["A1"]) == 1, 0.5, late), h), "second")

    columns: dict[str, Any] = {"outcome": "Y", "treatment": ["A1", "A2"], "baseline": ["W"]}
    first = drawn(lambda h: share_of(0.5, h), "first")
    regimens = {
        "late": DynamicRegimen("late", (first, second(0.3))),
        "never late": DynamicRegimen("never late", (first, second(0.0))),
    }
    with (
        warnings.catch_warnings(action="ignore"),
        pytest.warns(PositivityWarning, match="'late' at horizon 2.*is not known"),
    ):
        result = SequentialGComputation(
            regimens, reference="never late", simultaneous=False, n_folds=1
        ).fit(frame, **columns)
    assert np.isnan(record(result, "late").share)
    assert result["ey_regimen[late]"].inference == UNSEEN
    assert result["ate_regimen[late vs never late]"].inference == UNSEEN
    # This policy gives nobody the empty level, whatever the model predicts.
    assert record(result, "never late").share == 0.0
    assert result["ey_regimen[never late]"].inference != UNSEEN


@pytest.mark.parametrize("trim", [None, 0.95])
def test_a_fitted_probability_of_zero_makes_the_share_unknown(trim: float | None) -> None:
    """The bounded weight of the untreated units is large, so their share is not zero."""
    frame = table({(0, 0): 400, (1, 0): 200, (1, 1): 200}, seed=4)
    frame["W"] = np.random.default_rng(0).normal(size=len(frame))

    def fit(late: float, **extra: Any) -> Any:
        second = drawn(
            lambda h: share_of(np.where(np.asarray(h["A1"]) == 1, 0.5, late), h), "second"
        )
        plan = DynamicRegimen("q", (drawn(lambda h: share_of(0.5, h), "first"), second))
        options = {"treatment_learner": Constant(1.0), "ratio_trim": trim} | extra
        return quiet(
            lambda: LTMLE({"q": plan, "both": 1}, **settings(**(ITERATED | options))).fit(
                frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"]
            )
        )

    late = fit(0.3)
    assert np.isnan(record(late, "q").share)
    assert late["ey_regimen[q]"].unseen.shift == np.inf
    assert record(fit(0.0), "q").share == 0.0
    if trim is None:
        # Two of the four coefficients read only the static plan, up to the rounding of a solve.
        coefficients = fit(0.3, msm=interaction_model({"q": 1.0, "both": 0.0}))
        withheld = {n for n, e in coefficients.estimates.items() if e.inference == UNSEEN}
        assert withheld == {"msm_regimen[z]", "msm_regimen[z:W]"}


def test_a_tilt_adds_nothing_at_a_level_it_never_gives() -> None:
    """Also where the weight of the unit before the tilt is not known."""
    ends = _tilt_ends(
        np.array([[0.5, 0.5, 0.0]]),
        np.ones(3),
        np.array([0]),
        np.array([np.nan]),
        np.array([2.0]),
    )
    assert np.isnan(ends[0, 0, :2]).all()
    assert ends[0, 0, 2] == 0.0


def test_the_hazard_model_with_a_later_covariate_reads_its_weights() -> None:
    frame = group_law()
    frame["L2"] = np.where(
        frame["Y1"] == 1, np.nan, np.random.default_rng(1).integers(0, 2, len(frame))
    )
    result = quiet(
        lambda: LTMLE(
            {"q": group_plan()},
            horizons=[2],
            **settings(survival_model="hazard", targeting="one_step", **ITERATED),
        ).fit(frame, **GROUP_COLUMNS, time_varying=[[], ["L2"]])
    )
    assert record(result, "q").share == pytest.approx(by_hand_group(result, frame), rel=1e-10)


@pytest.mark.parametrize(
    "options", [ITERATED, {"survival_model": "hazard", "targeting": "one_step"}]
)
def test_three_levels_and_two_causes(options: dict[str, Any]) -> None:
    """A unit leaves the risk set at an event of either cause."""
    rng = np.random.default_rng(6)
    n = 2400
    w = rng.integers(0, 2, n)
    a1 = rng.integers(0, 3, n)
    a2 = rng.integers(0, 3, n).astype(float)
    a2[(a1 == 1) & (a2 == 2)] = 0
    first, second = rng.random((2, n)) < 0.2, rng.random((2, n)) < 0.2
    y1, z1 = first[0], first[1] & ~first[0]
    gone = y1 | z1
    y2, z2 = y1 | (~gone & second[0]), z1 | (~gone & second[1] & ~second[0])
    frame = pd.DataFrame(
        {
            "W": w,
            "A1": a1,
            "Y1": y1.astype(float),
            "Z1": z1.astype(float),
            "A2": np.where(gone, np.nan, a2),
            "Y2": y2.astype(float),
            "Z2": z2.astype(float),
        }
    )
    plan = DynamicRegimen(
        "q",
        (
            drawn(lambda h: np.tile([0.2, 0.5, 0.3], (len(h), 1)), "first"),
            drawn(lambda h: np.tile([0.3, 0.3, 0.4], (len(h), 1)), "second"),
        ),
    )
    result = quiet(
        lambda: LTMLE({"q": plan}, horizons=[2], **settings(**options)).fit(
            frame,
            outcome={"y": ["Y1", "Y2"], "z": ["Z1", "Z2"]},
            treatment=["A1", "A2"],
            baseline=["W"],
        )
    )
    both = frame.assign(E1=gone.astype(float))
    draws = [
        lambda d: np.tile([0.2, 0.5, 0.3], (len(d), 1)),
        lambda d: np.tile([0.3, 0.3, 0.4], (len(d), 1)),
    ]
    expected = share_by_hand(result, both, draws, treatment=["A1", "A2"], outcome=["E1", "E1"])
    fits = list(result.fits.values())
    assert len(fits) == 2
    for fit in fits:
        # The paths read the hazards of both causes in place of the weights.
        close = 1e-10 if options is ITERATED else 0.01
        assert fit.unseen_history.share == pytest.approx(expected[-1][0], rel=close)
        assert fit.unseen_history.largest.describe() == "A2 = 2 at time 2 after (A1 = 1)"
        # By hand: .5 at level 1, .64 free of both causes, .4 sent to level 2.
        assert fit.unseen_history.share == pytest.approx(0.5 * 0.64 * 0.4, abs=0.02)


def test_the_missing_histories_add_up() -> None:
    """Five levels: no history reaches the cutoff alone, and together they pass it."""
    frame = table({(a, b): 6 for a in range(5) for b in range(5) if a != b}, seed=3)
    flat = drawn(lambda h: np.full((len(h), 5), 0.2), "flat")
    result = quiet(
        lambda: LTMLE(
            {"q": DynamicRegimen("q", (flat, flat))},
            **settings(treatment_learner=DummyClassifier(), **ITERATED),
        ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"])
    )
    found = record(result, "q")
    assert found.share == pytest.approx(0.2, rel=1e-10)
    assert found.largest.largest == pytest.approx(0.04, rel=1e-10)
    estimate = next(iter(result.estimates.values()))
    alone = found.largest.largest * np.sqrt(0.3 * 0.7) / estimate.plugin_std_error
    assert alone < 0.5 < estimate.unseen.shift / estimate.plugin_std_error


# ------------------------------------------------------------------------------- T4


@pytest.mark.parametrize("name", MODELS)
def test_a_level_lost_to_censoring(name: str) -> None:
    """Every unit that took the treatment at baseline is lost after the first visit."""
    i = np.arange(600)
    rng = np.random.default_rng(0)
    y1 = (rng.random(600) < 0.1).astype(float)
    frame = pd.DataFrame({"W": i % 2, "A": i // 2 % 2, "C1": 1, "Y1": y1})
    frame["C2"] = np.where(y1 == 1, np.nan, np.where(frame["A"] == 1, 0.0, 1.0))
    frame["Y2"] = np.where(frame["C2"] == 1, rng.random(600) < 0.2, np.nan)
    half = Stochastic(lambda h: share_of(0.5, h), "half", density_kind="known")
    result = quiet(
        lambda: LTMLE(
            {"q": DynamicRegimen("q", (half,))},
            horizons=[1, 2],
            **settings(censoring_learner=Constant(0.8), **MODELS[name]),
        ).fit(
            frame,
            outcome=["Y1", "Y2"],
            treatment="A",
            baseline=["W"],
            censoring=["C1", "C2"],
        )
    )
    assert record(result, "q", 1).share == 0.0
    late = record(result, "q", 2)
    assert late.share == pytest.approx(0.5 * 0.9, abs=0.03)
    assert late.largest.describe() == (
        "(A = 1), which no unit still under observation at time 2 has"
    )
    first, second = result.estimates.values()
    assert first.inference != UNSEEN
    assert second.inference == UNSEEN


# ------------------------------------------------------------------------------- T5


def two_visit_fit(plan: DynamicRegimen, frame: pd.DataFrame, **options: Any) -> Any:
    later = options.pop("time_varying", None)
    columns = {} if later is None else {"time_varying": later}
    return quiet(
        lambda: LTMLE({"q": plan}, **settings(**ITERATED, **options)).fit(
            frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"], **columns
        )
    )


UP = ModifiedPolicy("up", apply=lambda a, h: np.minimum(np.asarray(a) + 1, 2), policy_kind="known")


def test_a_rule_after_a_draw_can_leave_the_data() -> None:
    frame = table({(0, 0): 500, (1, 0): 250, (1, 1): 250})
    frame["L2"] = frame["A1"]  # a rule reads covariates, not treatments
    treat = DynamicRegimen(
        "q",
        (
            drawn(lambda h: share_of(0.5, h), "half"),
            lambda h: (np.asarray(h["L2"]) == 0).astype(int),
        ),
        rule_kind="known",
    )
    options = {"treatment_learner": DummyClassifier(), "time_varying": [[], ["L2"]]}
    result = two_visit_fit(treat, frame, **options)
    assert record(result, "q").share == pytest.approx(0.5, rel=1e-10)
    static = two_visit_fit(DynamicRegimen("q", (0, 0)), frame)
    assert record(static, "q") is None


def test_a_modified_policy_can_leave_the_data() -> None:
    """The policy moves every unit up one level at visit 2, and nobody has (0, 2)."""
    frame = table({(0, 0): 200, (0, 1): 300, (1, 0): 150, (1, 1): 150, (1, 2): 200})
    natural = ModifiedPolicy("as is", apply=lambda a, h: np.asarray(a), policy_kind="known")
    result = two_visit_fit(
        DynamicRegimen("q", (natural, UP)), frame, treatment_learner=DummyClassifier()
    )
    # The 300 of 1,000 units at (0, 1) go to (0, 2).
    assert record(result, "q").share == pytest.approx(0.3, rel=1e-10)


@pytest.mark.parametrize("route", [LTMLE, SDR])
@pytest.mark.parametrize("other_target", ["population", "fold_average"])
def test_a_fitted_policy_reads_each_units_own_fold(
    route: Any, other_target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each fold starts another share late, and the estimate averages the folds with equal weight.

    So a unit counts by its part of its own fold's weight, in the share, in what its last visit adds
    and in the contrast with another policy that uses the same history.
    """
    frame = table({(0, 0): 600, (1, 0): 300, (1, 1): 300}, seed=3).sample(frac=1, random_state=0)
    frame = frame.reset_index(drop=True)
    owner = np.repeat([0, 1, 2], [600, 300, 300])
    weight = np.random.default_rng(5).uniform(0.5, 1.5, len(frame)) * np.array([1, 3, 2])[owner]
    frame["weight"] = weight
    folds = Folds(assignment=owner, n_folds=3)
    monkeypatch.setattr(
        "cleverly.longitudinal.estimator._SequentialEstimator._folds",
        lambda self, data, seed=None: folds,
    )
    natural = ModifiedPolicy("as is", apply=lambda a, h: np.asarray(a), policy_kind="known")

    def start(late: float) -> ModifiedPolicy:
        return ModifiedPolicy(
            f"start {late}",
            apply=lambda a, h, e: np.maximum(np.asarray(a), e),
            randomizer=Randomizer((0, 1), (1 - late, late)),
            policy_kind="known",
        )

    def by_fold(late: tuple[float, ...]) -> FittedPolicy:
        chosen = iter(late)
        return FittedPolicy("chosen", fit=lambda h: start(next(chosen)), target="fold_average")

    late, other = (0.1, 0.3, 0.6), (0.3, 0.3, 0.3)
    if other_target == "fold_average":
        other = (0.5, 0.2, 0.4)

    def fit(eps: float) -> Any:
        second = by_fold(other) if other_target == "fold_average" else start(other[0])
        regimens = {
            "q": DynamicRegimen("q", (natural, by_fold(late))),
            "other": DynamicRegimen("other", (natural, second)),
        }
        options = {
            "n_folds": 3,
            "treatment_learner": DummyClassifier(),
            "pseudo_learner": Saturated(),
            "outcome_learner": Moved(at(0, 1), eps),
        }
        return quiet(
            lambda: route(regimens, **settings(**options)).fit(
                frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"], weights="weight"
            )
        )

    result, moved = fit(0.0), fit(0.01)
    names = [
        n for key in ("q", "other") for n in result.estimates if n.startswith(f"ey_regimen[{key}")
    ]
    helds = [
        next(f for f in result.fits.values() if f.regimen.label.startswith(key)).unseen_history
        for key in ("q", "other")
    ]
    held_back = np.flatnonzero(frame["A1"] == 0)
    in_fold = weight / (3 * np.bincount(owner, weights=weight)[owner])
    in_all = in_fold if other_target == "fold_average" else weight / weight.sum()
    masses = [
        (np.array(shares)[owner] * part)[held_back]
        for shares, part in ((late, in_fold), (other, in_all))
    ]
    for name, held, mass in zip(names, helds, masses, strict=True):
        assert held.share == pytest.approx(mass.sum(), rel=1e-10)
        np.testing.assert_array_equal(held.last.index, 2 * held_back + 1)
        np.testing.assert_allclose(held.last.mass, mass, rtol=1e-10)
        if route is SDR:  # the LTMLE fluctuation passes on a little less
            move = (moved[name].psi - result[name].psi) / 0.01
            assert held.share == pytest.approx(move, rel=1e-6)
    assert result[names[0]].inference == UNSEEN

    sds = [np.sqrt(result[name].psi * (1 - result[name].psi)) for name in names]
    apart = np.abs(np.subtract(*(held.last.prediction for held in helds)))
    lead = np.where(masses[0] >= masses[1], sds[0], sds[1])
    net = lead * np.abs(masses[0] - masses[1]) + np.minimum(*masses) * apart
    shift = np.minimum(net, sds[0] * masses[0] + sds[1] * masses[1]).sum()
    contrast = result.contrast(lambda p: p[0] - p[1], names)
    assert contrast.unseen.shift == pytest.approx(shift, rel=1e-5)


def tilt(*odds: float) -> Incremental:
    return Incremental({level: float(value) for level, value in enumerate(odds)})


def at(first: int, second: int) -> Any:
    """Where the design ``W, A1, A2`` holds one path; level 2 of three is its own column."""

    def where(x: np.ndarray) -> np.ndarray:
        if x.shape[1] == 2:  # a rule gives everybody the same level, which leaves the design
            return x[:, 1] == first
        level = x[:, 2] if x.shape[1] == 3 else np.where(x[:, 2] == 1, 1, 2 * x[:, -1])
        return (x[:, 1] == first) & (level == second)

    return where


def tilt_fit(plan: DynamicRegimen, frame: pd.DataFrame, **options: Any) -> Any:
    columns = {
        name: options.pop(name)
        for name in ("weights", "treatment_probabilities", "censoring")
        if name in options
    }
    merged = {"pseudo_learner": LinearRegression(), "treatment_learner": DummyClassifier()}
    return quiet(
        lambda: IPSI({"q": plan}, **settings(**(merged | options))).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], []],
            **columns,
        )
    )


def tilt_moves(
    plan: DynamicRegimen, frame: pd.DataFrame, empty: list[tuple[int, int]], **options: Any
) -> tuple[Any, float]:
    """The fit, and the sum over the empty histories of the absolute move of the estimate."""
    eps = 0.01
    base = tilt_fit(plan, frame, outcome_learner=Moved(at(9, 9)), **options)
    psi = next(iter(base.estimates.values())).psi
    moves = [
        next(
            iter(
                tilt_fit(
                    plan, frame, outcome_learner=Moved(at(*path), eps), **options
                ).estimates.values()
            )
        ).psi
        - psi
        for path in empty
    ]
    return base, float(np.sum(np.abs(moves)) / eps)


THREE_LEVELS = {(0, 0): 750, (0, 1): 250, (1, 0): 50, (1, 1): 150, (1, 2): 800}
TWO_EMPTY = {(0, 0): 1000, (1, 0): 200, (1, 1): 300, (1, 2): 500}
ONE_EACH = {(0, 0): 750, (0, 1): 250, (1, 0): 400, (1, 2): 600}
TWO_LEVELS = {(0, 0): 700, (1, 0): 150, (1, 1): 150}
AS_IS = Incremental(1.0)
HALF = drawn(lambda h: share_of(0.5, h), "half")


@pytest.mark.parametrize(
    ("cells", "plan", "empty", "expected"),
    [
        (THREE_LEVELS, (AS_IS, tilt(1, 4, 2)), [(0, 2)], 0.0250),
        (THREE_LEVELS, (AS_IS, tilt(1, 4, 1.375)), [(0, 2)], 0.0),
        (THREE_LEVELS, (AS_IS, tilt(1, 1, 1)), [(0, 2)], 0.0),
        (TWO_EMPTY, (AS_IS, tilt(1, 4, 2)), [(0, 1), (0, 2)], 0.1332),
        (TWO_EMPTY, (AS_IS, tilt(1, 0.2, 3)), [(0, 1), (0, 2)], 0.0778),
        (ONE_EACH, (AS_IS, tilt(1, 4, 2)), [(0, 2), (1, 1)], 0.0147),
        (TWO_LEVELS, (Incremental(2.0), 1), [(0, 1)], None),
        (TWO_LEVELS, (Incremental(2.0), HALF), [(0, 1)], None),
        (TWO_LEVELS, (HALF, Incremental(2.0)), [(0, 1)], None),
        (TWO_LEVELS, (Incremental(0.5), Incremental(0.5)), [(0, 1)], None),
        (TWO_LEVELS, (Incremental(100.0), Incremental(100.0)), [(0, 1)], None),
    ],
)
def test_a_tilt_counts_what_the_estimate_moves(
    cells: Any, plan: Any, empty: Any, expected: float | None
) -> None:
    """A fitted tilt has terms of both signs, one from the level each unit really took."""
    result, move = tilt_moves(DynamicRegimen("q", plan), table(cells), empty)
    share = record(result, "q").share
    assert share == pytest.approx(move, abs=2e-4)
    if expected is not None:
        assert share == pytest.approx(expected, abs=5e-5)
    if expected == 0.0:
        assert share == 0.0  # rounding residue of the two terms does not count
        assert next(iter(result.estimates.values())).inference != UNSEEN


@pytest.mark.parametrize(("odds", "missing"), [((1, 1, 1), [1]), ((1, 0.2, 0.2), [1, 2])])
def test_a_tilt_counts_the_level_of_a_censored_unit(
    odds: tuple[float, ...], missing: list[int]
) -> None:
    """Everybody who takes level 1 late is lost, so no follower holds it, and some units do.

    The treatment term reads the level that those units took.  On the second plan the terms of
    the two missing levels have opposite signs, and each level has an error of its own.
    """
    frame = table({(0, 0): 600, (0, 1): 150, (1, 0): 250, (1, 1): 500, (1, 2): 500})
    frame["C1"] = 1.0
    frame["C2"] = np.where((frame["A1"] == 0) & (frame["A2"] == 1), 0.0, 1.0)
    frame.loc[frame["C2"] == 0, "Y"] = np.nan
    result, move = tilt_moves(
        DynamicRegimen("q", (AS_IS, tilt(*odds))),
        frame,
        [(0, level) for level in missing],
        censoring=["C1", "C2"],
    )
    assert record(result, "q").share == pytest.approx(move, abs=2e-4)
    if odds == (1, 1, 1):
        assert move == pytest.approx(150 / 2000, abs=1e-6)


def test_a_tilt_reads_the_observation_weights() -> None:
    frame = table(TWO_EMPTY)
    rng = np.random.default_rng(3)
    frame["wt"] = np.where(frame["A2"] == 1, 3.0, 1.0) * rng.uniform(0.5, 1.5, len(frame))
    frame.loc[rng.random(len(frame)) < 0.05, "wt"] = 0.0
    result, move = tilt_moves(
        DynamicRegimen("q", (Incremental(2.0), tilt(1, 4, 2))),
        frame,
        [(0, 1), (0, 2)],
        weights="wt",
    )
    assert record(result, "q").share == pytest.approx(move, abs=2e-4)
    assert move > 0.05


def test_declared_probabilities_count_a_tilt_in_full() -> None:
    """The level is possible and empty by chance; the influence function has no second term."""
    frame = table(TWO_LEVELS)
    frame["one"], frame["none"] = 0.3, 0.7
    frame["late1"] = np.where(frame["A1"] == 1, 0.5, 0.1)
    frame["late0"] = 1 - frame["late1"]
    result, move = tilt_moves(
        DynamicRegimen("q", (AS_IS, Incremental(2.0))),
        frame,
        [(0, 1)],
        treatment_probabilities={
            "A1": {0: "none", 1: "one"},
            "A2": {0: "late0", 1: "late1"},
        },
    )
    # .7 untreated first, and the tilt gives level 1 the share .2 / 1.1 there.
    assert record(result, "q").share == pytest.approx(0.7 * 0.2 / 1.1, rel=1e-10)
    assert move == pytest.approx(0.7 * 0.2 / 1.1, abs=2e-4)


class Rare(DummyClassifier):
    """Marginal shares at visit 1; at visit 2 level 1 has probability ``p`` after no treatment."""

    def __init__(self, p: float = 0.1) -> None:
        super().__init__()
        self.p = p

    def predict_proba(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.shape[1] == 1:
            return super().predict_proba(x)
        return share_of(np.where(x[:, 1] == 0, self.p, 0.5), x)


@pytest.mark.parametrize(
    ("odds", "pi", "first", "passes", "larger"),
    [(1.0, 0.1, 30, "all", "raw"), (0.2, 0.1, 30, "none", "raw"), (0.2, 0.9, 60, "none", "bound")],
)
def test_a_tilt_under_a_bound_takes_the_larger_end(
    odds: float, pi: float, first: int, passes: str, larger: str
) -> None:
    """Few units are untreated first, so a bound cuts their weight.

    The treatment term keeps the bounded weight.  The prediction's own part has the raw one when
    the earlier regression passes the error on, and the bounded one when it passes nothing on.
    """
    frame = table({(0, 0): first, (1, 0): 1000 - first // 2, (1, 1): 1000 - first // 2})
    pseudo: Any = Saturated()
    if passes == "none":

        class Flat(LinearRegression):
            def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Any:
                return super().fit(np.zeros_like(np.asarray(x, float)), np.full(len(y), 0.3))

            def predict(self, x: Any) -> np.ndarray:
                return np.full(len(x), 0.3)

        pseudo = Flat()
    result, move = tilt_moves(
        DynamicRegimen("q", (HALF, Incremental(odds))),
        frame,
        [(0, 1)],
        treatment_learner=Rare(pi),
        pseudo_learner=pseudo,
        g_bounds=(0.1, 1.0),
    )
    untreated = first / 2000
    raw, bounded = 0.5 / untreated, 0.5 / 0.1
    q = odds * pi / (odds * pi + 1 - pi)
    r = 1 / (odds * pi + 1 - pi)
    ends = [
        abs(raw * q - bounded * r * q) * untreated,
        abs(bounded * q * (1 - r)) * untreated,
    ]
    assert (ends[0] > ends[1]) == (larger == "raw")
    share = record(result, "q").share
    assert share == pytest.approx(max(ends), rel=1e-8)
    assert share > 0.0
    assert ends[0 if passes == "all" else 1] == pytest.approx(move, abs=3e-3)


def test_the_natural_course_counts_no_level_that_is_only_predicted() -> None:
    """Without a bound the two parts cancel at a level that nobody has but the model allows."""
    result, move = tilt_moves(DynamicRegimen("q", (AS_IS, AS_IS)), table(TWO_LEVELS), [(0, 1)])
    assert move == pytest.approx(0.0, abs=1e-9)
    assert record(result, "q").share == 0.0


@pytest.mark.parametrize("ratio", ["density", "classifier"])
def test_a_mixed_node_leaves_the_history(ratio: str) -> None:
    """A flag and a dose at visit 1.  Nobody without the flag has level 2 at visit 2.

    The flag is no part of the history, so the policy that moves everybody up finds level 2
    held.  The density-ratio diagnostics cover the mixed node.
    """
    rng = np.random.default_rng(0)
    n = 1200
    flag = rng.integers(0, 2, n)
    later = rng.integers(0, 3, n)
    later[(flag == 0) & (later == 2)] = 0
    frame = pd.DataFrame(
        {
            "W": rng.integers(0, 2, n),
            "F1": flag,
            "D1": rng.normal(size=n),
            "A2": later,
            "Y": rng.integers(0, 2, n),
        }
    )
    dose = JointPolicy("dose", {"D1": Shift(0.1, cap=None)}, policy_kind="known")
    result = quiet(
        lambda: LTMLE(
            {"q": DynamicRegimen("q", (dose, UP))}, **settings(ratio=ratio, **ITERATED)
        ).fit(
            frame,
            outcome="Y",
            treatment=[["F1", "D1"], "A2"],
            baseline=["W"],
            continuous_treatment=["D1"],
        )
    )
    assert record(result, "q").share == 0.0
    assert [node.time for node in record(result, "q").nodes] == [1, 2]
    # The warning on units at risk reads the categorical visit only.
    shares = result.diagnostics.support().to_frame()["share_at_risk_below_bound"]
    assert shares.isna().tolist() == [True, False]


# ------------------------------------------------------------------------------- T6


@pytest.mark.parametrize("n_folds", [1, 5])
@pytest.mark.parametrize("name", MODELS)
def test_one_unit_makes_a_history_seen_in_the_whole_sample(name: str, n_folds: int) -> None:
    """The count reads the whole sample: a fold that trains without the unit does not matter."""
    frame = group_law()
    unit = frame.index[(frame["W"] == 1) & (frame["A1"] == 0) & (frame["Y1"] == 0)][0]
    for level, seen in ((1.0, True), (0.0, False)):
        frame.loc[unit, "A2"] = level
        result = quiet(
            lambda: LTMLE(
                {"q": group_plan()}, horizons=[2], **settings(**MODELS[name], n_folds=n_folds)
            ).fit(frame, **GROUP_COLUMNS)
        )
        assert (record(result, "q").share == 0.0) is seen


def test_each_repeat_reads_its_own_weights() -> None:
    frame = group_law(n=600)
    result = quiet(
        lambda: LTMLE(
            {"q": group_plan()}, horizons=[2], **settings(**ITERATED, n_folds=3, repeats=3)
        ).fit(frame, **GROUP_COLUMNS)
    )
    shares = []
    for draw in result.repeats:
        found = next(iter(draw.fits.values())).unseen_history.share
        assert found == pytest.approx(
            by_hand_group(result, frame, mechanism=draw.mechanism), rel=1e-10
        )
        shares.append(found)
    assert len(set(shares)) == 3
    assert next(iter(result.estimates.values())).inference == UNSEEN


def test_one_withheld_draw_withholds_the_combined_estimate() -> None:
    options = settings(**ITERATED, censoring_learner=logistic(), n_folds=3, repeats=3)
    result = quiet(
        lambda: LTMLE({"late": late_plan(LATE_NEAR_CUTOFF)}, horizons=[3], **options).fit(
            late_start(1000), **LATE_COLUMNS
        )
    )
    name = "risk_regimen[late @ t=3]"
    drawn_apart = [draw.estimates[name].inference == UNSEEN for draw in result._repeats]
    assert not drawn_apart[0]
    assert any(drawn_apart)
    assert result[name].inference == UNSEEN


# ------------------------------------------------------------------------------- T7


@pytest.mark.parametrize("name", MODELS)
def test_a_unit_of_weight_zero_holds_no_history(name: str) -> None:
    frame = group_law()
    late = frame.index[(frame["W"] == 1) & (frame["A1"] == 0) & (frame["Y1"] == 0)][:3]
    frame.loc[late, "A2"] = 1.0
    frame["wt"] = 1.0
    frame.loc[late, "wt"] = 0.0
    fit = lambda: LTMLE(  # noqa: E731
        {"q": group_plan()}, horizons=[2], **settings(**MODELS[name])
    ).fit(frame, weights="wt", **GROUP_COLUMNS)
    result = quiet(fit)
    assert record(result, "q").share == pytest.approx(0.19, abs=0.04)
    frame.loc[late, "wt"] = 1.0
    assert record(quiet(fit), "q").share == 0.0


@pytest.mark.parametrize("name", MODELS)
def test_the_share_reads_the_observation_weights_once(name: str) -> None:
    """Twice the rows and twice the weight are the same sample."""
    frame = group_law(n=1000)
    frame["wt"] = np.where(frame["W"] == 1, 2.0, 1.0)
    doubled = pd.concat([frame, frame[frame["W"] == 1]], ignore_index=True).assign(wt=1.0)
    learner = {"outcome_learner": Constant(0.2)} if name == "hazard" else {}
    results = [
        quiet(
            lambda d=d: LTMLE(
                {"q": group_plan()}, horizons=[2], **settings(**(MODELS[name] | learner))
            ).fit(d, weights="wt", **GROUP_COLUMNS)
        )
        for d in (frame, doubled)
    ]
    shares = [record(result, "q").share for result in results]
    assert shares[0] == pytest.approx(shares[1], rel=1e-6)
    if name == "hazard":
        # Two thirds of the weight have W = 1: .5 * .8 of them, times .8 without an event.
        assert shares[0] == pytest.approx(2 / 3 * 0.32, abs=1e-12)
    else:
        assert shares[0] == pytest.approx(by_hand_group(results[0], frame, weights="wt"), rel=1e-9)


def test_a_static_plan_is_not_judged() -> None:
    """The units that follow a static plan are its histories, so the rule reads policies only."""
    result = quiet(
        lambda: LTMLE({"always": 1, "never": 0}, horizons=[2], **settings(**ITERATED)).fit(
            group_law(), **GROUP_COLUMNS
        )
    )
    assert all(fit.unseen_history is None for fit in result.fits.values())
    assert all(estimate.unseen is None for estimate in result.estimates.values())


@pytest.mark.parametrize("route", [LTMLE, SDR])
def test_a_population_target_keeps_the_ordinary_weights(
    route: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cap tuned for the population has a plan per fold too, and its estimate is one mean."""
    rng, n = np.random.default_rng(1), 1200
    owner = np.repeat([0, 1, 2], [600, 300, 300])
    first = rng.binomial(1, np.array([0.3, 0.5, 0.7])[owner])
    last = first * rng.binomial(1, 0.5, n)
    frame = pd.DataFrame(
        {"W": rng.normal(size=n), "A1": first, "D": rng.normal(size=n), "A3": last}
    )
    frame["Y"] = rng.binomial(1, 0.3 + 0.2 * last)
    folds = Folds(assignment=owner, n_folds=3)
    monkeypatch.setattr(
        "cleverly.longitudinal.estimator._SequentialEstimator._folds",
        lambda self, data, seed=None: folds,
    )
    natural = ModifiedPolicy("as is", apply=lambda a, h: np.asarray(a), policy_kind="known")
    late = ModifiedPolicy(
        "late",
        apply=lambda a, h, e: np.maximum(np.asarray(a), e),
        randomizer=Randomizer((0, 1), (0.7, 0.3)),
        policy_kind="known",
    )
    share: dict[str, float] = {}
    for target in ("population", "fold_average"):
        plan = (natural, Shift(0.2, cap=DoseQuantile(0.9), target=target), late)
        estimator = route(
            {"q": DynamicRegimen("q", plan)},
            n_folds=3,
            treatment_learner=LogisticRegression(),
            outcome_learner=LinearRegression(),
            pseudo_learner=LinearRegression(),
            density_bins=20,
            random_state=0,
        )
        result = quiet(
            lambda: estimator.fit(  # noqa: B023
                frame,
                outcome="Y",
                treatment=["A1", "D", "A3"],
                baseline=["W"],
                continuous_treatment=["D"],
            )
        )
        share[target] = next(iter(result.fits.values())).unseen_history.share
    unit = 0.3 * (first == 0)
    assert share["population"] == pytest.approx(unit.mean(), rel=0.04)
    by_fold = np.mean([unit[owner == k].mean() for k in range(3)])
    assert share["fold_average"] == pytest.approx(by_fold, rel=0.04)
