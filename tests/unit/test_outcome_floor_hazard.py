"""The hazard walk's interval on whole fits: a risk near one, and the likelihood check."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly.longitudinal import LTMLE, LongitudinalData, SurvivalCTMLE, separable
from cleverly.longitudinal import hazard as hz
from tests.discrete_law_point_survival import survival_law
from tests.unit.test_outcome_floor_fits import KnownClass, half
from tests.unit.test_separable_effects_law import SEPARABLE
from tests.unit.test_separable_effects_law import _fit as separable_fit

pytestmark = pytest.mark.filterwarnings("ignore")

VISITS = 6


def expit(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)))


def panel(n: int, c: float, seed: int) -> pd.DataFrame:
    """Six visits of a rare event with hazard ``exp(c + 1.3 w + .5 a)``."""
    rng = np.random.default_rng(seed)
    w = np.clip(rng.normal(size=n), -3, 3)
    a = (rng.random(n) < expit(w)).astype(float)
    frame = {"W": w, "A": a}
    alive, y = np.ones(n, dtype=bool), np.zeros(n)
    for t in range(1, VISITS + 1):
        event = alive & (rng.random(n) < np.minimum(np.exp(c + 1.3 * w + 0.5 * a), 0.5))
        y = np.where(event, 1.0, y)
        alive &= ~event
        frame[f"Y{t}"] = y.copy()
    return pd.DataFrame(frame)


def survival(frame: pd.DataFrame, visits: int, **settings: Any) -> Any:
    return LTMLE(
        {"treated": 1, "control": 0},
        reference="control",
        horizons=[visits],
        survival_model="hazard",
        simultaneous=False,
        random_state=0,
        **settings,
    ).fit(
        frame,
        outcome=[f"Y{t}" for t in range(1, visits + 1)],
        treatment="A",
        baseline=["W"],
    )


def tree_fit(c: float, n: int, seed: int, **settings: Any) -> Any:
    return survival(
        panel(n, c, seed),
        VISITS,
        n_folds=5,
        outcome_learner=DecisionTreeClassifier(random_state=0),
        treatment_learner=KnownClass(lambda x: expit(x[:, 0])),
        **settings,
    )


def risks(result: Any) -> list[float]:
    return [result[f"risk_regimen[{arm} @ t={VISITS}]"].psi for arm in ("treated", "control")]


class TestTheLikelihoodCheck:
    """A hazard driven to one also solves the scores, at a loss far above that of the start."""

    @pytest.mark.parametrize("targeting", ["iterative", "one_step"])
    @pytest.mark.parametrize(("c", "n", "seed"), [(-5.0, 1000, 836), (-7.0, 4000, 116)])
    def test_a_walk_does_not_run_to_a_risk_of_one(
        self, c: float, n: int, seed: int, targeting: str
    ) -> None:
        assert max(risks(tree_fit(c, n, seed, targeting=targeting))) < 0.2

    def test_without_it_a_draw_reports_a_risk_of_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Where one draw's walk ends depends on the last bits of its start, which differ by
        # processor, so the witness reads several draws.
        seeds = (189, 245, 285, 581, 785, 901, 1197, 1477)
        assert max(max(risks(tree_fit(-3.5, 250, seed))) for seed in seeds) < 0.5
        monkeypatch.setattr(hz, "loss_limit", lambda initial, **_: np.inf)
        assert max(max(risks(tree_fit(-3.5, 250, seed))) for seed in seeds) > 0.9

    @pytest.mark.parametrize("seed", [2, 12])
    def test_it_lets_a_later_link_reach_a_root_just_above_its_start(self, seed: int) -> None:
        """A collaborative link starts at a targeted fit, whose loss a nearby root can exceed."""
        rng = np.random.default_rng(seed)
        n = 400
        w = rng.normal(size=(n, 3))
        a = rng.binomial(1, expit(w[:, 0] + 0.6 * w[:, 1]))
        hazard = 0.01 * np.exp(0.8 * w[:, 1] + 0.5 * w[:, 2] + 0.3 * a)
        first = rng.random(n) < hazard
        both = first | (rng.random(n) < hazard)
        frame = pd.DataFrame(w, columns=["W1", "W2", "W3"]).assign(A=a, Y1=first * 1, Y2=both * 1)
        result = SurvivalCTMLE(
            {"a1": 1, "a0": 0},
            reference="a0",
            outcome_learner=LogisticRegression(),
            horizons=[2],
            random_state=0,
            simultaneous=False,
        ).fit(frame, outcome=["Y1", "Y2"], treatment="A", baseline=["W1", "W2", "W3"])
        assert all(fit.hazard.converged for fit in result.fits.values())


class TestTheLikelihoodCheckWithDeclaredBounds:
    """At a bounded node the likelihood can rise a little on the way to the right solution."""

    @staticmethod
    def bounded_fit(seed: int) -> Any:
        """Three visits of a common event, with a bound at visit 2 that most hazards exceed."""
        rng = np.random.default_rng(seed)
        n = 500
        w = rng.normal(size=n)
        a = rng.binomial(1, expit(w))
        alive, y = np.ones(n, dtype=bool), np.zeros(n)
        frame = {"W": w, "A": a.astype(float)}
        for visit in range(1, 4):
            event = alive & (rng.random(n) < expit(-2.3 + 0.8 * w + 0.5 * a + 0.1 * visit))
            y = np.where(event, 1.0, y)
            alive &= ~event
            frame[f"Y{visit}"] = y.copy()
        return survival(
            pd.DataFrame(frame),
            3,
            n_folds=1,
            outcome_learner=LogisticRegression(C=100),
            treatment_learner=LogisticRegression(C=100),
            node_bounds={2: (0.0, 0.12)},
        )

    @staticmethod
    def record(result: Any) -> Any:
        (record,) = {id(fit.hazard): fit.hazard for fit in result.fits.values()}.values()
        return record

    def test_it_accepts_the_right_solution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        checked = [self.bounded_fit(seed) for seed in range(8)]
        assert all(self.record(result).converged for result in checked)
        exact = hz.loss_limit
        with monkeypatch.context() as patch:
            patch.setattr(hz, "loss_limit", lambda initial, **_: np.inf)
            for seed, result in enumerate(checked):
                free = self.bounded_fit(seed)
                assert [e.psi for e in free.estimates.values()] == [
                    e.psi for e in result.estimates.values()
                ]
        # The limit of a fit without bounds refuses some of them.
        monkeypatch.setattr(hz, "loss_limit", lambda initial, **_: exact(initial))
        assert any(not self.record(self.bounded_fit(seed)).converged for seed in range(8))

    @staticmethod
    def capped_fit(seed: int, **settings: Any) -> Any:
        """The law of :meth:`bounded_fit` with the true hazard of visit 2 cut at its bound."""
        rng = np.random.default_rng(seed)
        n = 500
        w = rng.normal(size=n)
        a = rng.binomial(1, expit(w))
        frame = {"W": w, "A": a.astype(float)}
        y = np.zeros(n)
        for visit in range(1, 4):
            hazard = expit(-2.3 + 0.8 * w + 0.5 * a + 0.1 * visit)
            y = np.maximum(y, rng.random(n) < np.minimum(hazard, 0.12 if visit == 2 else 1.0))
            frame[f"Y{visit}"] = y.copy()
        return survival(
            pd.DataFrame(frame),
            3,
            n_folds=1,
            outcome_learner=LogisticRegression(C=100),
            treatment_learner=LogisticRegression(C=100),
            node_bounds={2: (0.0, 0.12)},
            **settings,
        )

    @pytest.mark.parametrize("targeting", ["iterative", "one_step"])
    def test_it_reads_the_likelihood_and_not_the_walk_loss(
        self, targeting: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A draw whose walk loss rises past 5% while its likelihood falls by under 1%."""
        settings: dict[str, Any] = {"targeting": targeting}
        if targeting == "one_step":
            settings["step_size"] = 0.1
        states: list[tuple[Any, Any]] = []
        exact = hz._start_limit

        def spy(state: Any, inputs: Any) -> float:
            states.append((state, inputs))
            return exact(state, inputs)

        with monkeypatch.context() as patch:
            patch.setattr(hz, "_start_limit", spy)
            record = self.record(self.capped_fit(1074, **settings))
        assert record.converged
        ((state, inputs),) = states
        if targeting == "one_step":
            # The trace keeps the walk loss, which the check no longer reads.
            trace = record.walk_loss_trace
            assert trace[0] == pytest.approx(hz.walk_loss(state, inputs))
            assert 0.05 < (trace[-1] - trace[0]) / abs(trace[0]) < 0.5
        monkeypatch.setattr(hz, "event_loss", hz.walk_loss)
        assert not self.record(self.capped_fit(1074, **settings)).converged

    def test_a_one_step_walk_never_passes_the_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without slack, the walk of a draw whose solution lies above the start stops short."""
        ends: list[tuple[float, float]] = []
        exact = hz.walk_curve

        def spy(state: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            end, record = exact(state, inputs, *args, **kwargs)
            ends.append((hz.event_loss(state, inputs), hz.event_loss(end, inputs)))
            return end, record

        monkeypatch.setattr(hz, "walk_curve", spy)
        monkeypatch.setattr(hz, "loss_limit", lambda initial, **_: initial)
        self.capped_fit(1074, targeting="one_step", step_size=0.1)
        ((start, end),) = ends
        assert end <= start

    def test_the_fallback_can_pass_the_limit_at_the_right_solution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The limit reads the Newton step alone: a refused fallback would lose this solution."""
        frame = pd.DataFrame(
            {
                "W": np.tile(np.repeat([0.0, 1.0], 20), 2),
                "A": np.repeat([0.0, 1.0], 40),
                # Fourteen events of 20 in the upper stratum, over its bound of one half.
                "Y1": np.tile(np.r_[np.zeros(26), np.ones(14)], 2),
            }
        )
        losses: list[float] = []
        exact = hz.solve_per_horizon

        def spy(state: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            end, record = exact(state, inputs, *args, **kwargs)
            losses.extend([hz.event_loss(state, inputs), hz.event_loss(end, inputs)])
            return end, record

        monkeypatch.setattr(hz, "solve_per_horizon", spy)
        result = survival(
            frame,
            1,
            n_folds=1,
            outcome_learner=KnownClass(lambda x: 0.08 + 0.38 * x[:, 0]),
            treatment_learner=half(),
            node_bounds={1: (0.0, 0.5)},
        )
        assert self.record(result).converged
        assert losses[1] > 1.05 * losses[0]
        for arm in ("treated", "control"):
            assert result[f"risk_regimen[{arm} @ t=1]"].psi == pytest.approx(14 / 40)

    def test_it_refuses_hazards_driven_to_a_high_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[Any, Any, float]] = []
        exact = hz._start_limit

        def spy(state: Any, inputs: Any) -> float:
            seen.append((state, inputs, exact(state, inputs)))
            return seen[-1][2]

        monkeypatch.setattr(hz, "_start_limit", spy)
        tree_fit(-5.0, 1000, 836, node_bounds=dict.fromkeys((1, 2, 3), (0.0, 0.9)))
        ((state, inputs, limit),) = seen
        # By definition: the likelihood of each person-visit at risk, at the hazard itself.
        rows = np.arange(len(inputs.weights))
        hazard = state.hazards[rows, :, inputs.observed, 0]
        event = inputs.events[:, :, 0]
        term = np.where(event > 0.0, np.log(hazard), np.log1p(-hazard))
        by_hand = -float(np.sum((inputs.weights[:, None] * term)[inputs.at_risk]))
        assert hz.event_loss(state, inputs) == pytest.approx(by_hand)
        assert hz.walk_loss(state, inputs) != pytest.approx(by_hand, rel=1e-3)
        assert limit == pytest.approx(1.05 * by_hand)
        # Every hazard of the first three visits at its bound, and the others as they were.
        move = np.zeros_like(state.logits)
        move[:, :3] = 50.0
        assert hz.event_loss(state.moved(move, inputs.bounds), inputs) > limit


def test_a_fallback_that_stands_still_ends_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every later iteration would repeat it, since the step is a function of the state."""
    calls: list[int] = []

    def still(state: Any, inputs: Any, clever: np.ndarray, tol: float) -> np.ndarray:
        calls.append(1)
        return np.zeros(len(clever))

    monkeypatch.setattr(hz, "loss_limit", lambda initial, **_: initial - 1e9)
    monkeypatch.setattr(hz, "_newton", still)
    result = tree_fit(-3.0, 200, 1)
    (record,) = {id(fit.hazard): fit.hazard for fit in result.fits.values()}.values()
    assert len(calls) == 1 and record.n_iter == 0 and not record.converged


def test_a_risk_near_one_keeps_its_ceiling() -> None:
    rng = np.random.default_rng(0)
    n = 50_000
    w = rng.uniform(-1, 1, n)
    a = rng.binomial(1, expit(w))
    survive = 1.3e-4 * np.exp(0.3 * w)
    frame = pd.DataFrame({"W": w, "A": a, "Y1": (rng.random(n) >= survive).astype(int)})
    learner = KnownClass(lambda x: 1.0 - 1.3e-4 * np.exp(0.3 * x[:, 0]))

    def run(alpha: float | str) -> Any:
        return survival(
            frame, 1, n_folds=1, outcome_learner=learner, treatment_learner=half(), alpha=alpha
        )["risk_regimen[control @ t=1]"]

    rule, tiny, old = run("auto"), run(1.0 - 1e-9), run(0.9995)
    assert abs(rule.psi - tiny.psi) < tiny.plugin_std_error
    assert abs(old.psi - tiny.psi) > 3 * tiny.plugin_std_error


class TestAStateAboveTheStartIsNeverReported:
    """With a limit below the start's loss, every step is uphill, so the walks return the start."""

    @pytest.fixture(autouse=True)
    def _uphill(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for module in (hz, separable):
            monkeypatch.setattr(module, "loss_limit", lambda initial, **_: initial - 1e9)

    @staticmethod
    def _assert_start(result: Any) -> None:
        records = {id(fit.hazard): fit.hazard for fit in result.fits.values()}
        assert records
        for record in records.values():
            assert not record.converged
            np.testing.assert_array_equal(record.score, record.score_initial)

    def test_the_one_step_walk(self) -> None:
        self._assert_start(tree_fit(-3.0, 200, 1, targeting="one_step", step_size=0.1))

    def test_the_separable_walk(self) -> None:
        law = survival_law(causes=2)
        sample = law.frame().sample(400, random_state=0)
        self._assert_start(
            separable_fit(
                LongitudinalData.from_frame(sample, **law.fit_columns()),
                regimens={"a0": 0, "sep": SEPARABLE},
                outcome_learner=KnownClass(lambda x: np.full(len(x), 0.2)),
                competing_learner=KnownClass(lambda x: np.full(len(x), 0.1)),
                step_size=0.1,
                targeting="one_step",
            )
        )
