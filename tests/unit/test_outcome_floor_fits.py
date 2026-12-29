"""``submodel_alpha="auto"`` on whole fits: no bias from a wide declared range, and no label lost.

Each law has a known truth and a declared true outcome model beside a wrong propensity, so the
targeting step should move nothing.  A floor that is large against the outcome moves it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from cleverly._support import FLOOR_OPENING
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.exceptions import CapabilityError, ConvergenceWarning
from cleverly.longitudinal import LTMLE
from cleverly.utils.bounds import OUTCOME_FLOOR_CAP

pytestmark = pytest.mark.filterwarnings("ignore")


class Known(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """An outcome model that is already right."""

    def __init__(self, function: Callable[[np.ndarray], np.ndarray], scale: float = 1.0) -> None:
        self.function = function
        self.scale = scale

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Known:
        return self

    def predict(self, x: Any) -> np.ndarray:
        return np.asarray(self.function(np.asarray(x)) / self.scale, dtype=float)


class KnownClass(ClassifierMixin, Known):  # type: ignore[misc]
    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> KnownClass:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        p = super().predict(x)
        return np.column_stack([1.0 - p, p])

    def predict(self, x: Any) -> np.ndarray:
        return (super().predict(x) > 0.5).astype(int)


def half() -> KnownClass:
    """A propensity of one half, which is wrong on every law here."""
    return KnownClass(lambda x: np.full(len(x), 0.5))


def cost_mean(a: Any, w: Any) -> np.ndarray:
    return np.asarray(40.0 * np.exp(0.3 * w) * (1.0 + 0.5 * a))


def costs(n: int = 3000, seed: int = 0, unit: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-w)))
    y = rng.gamma(4.0, cost_mean(a, w) / 4.0) * unit
    return pd.DataFrame({"y": y, "a": a, "w": w, "s": (w > 0).astype(int)})


def fit(
    frame: pd.DataFrame, cls: type[TMLE] = TMLE, *, fit_with: Any = None, **settings: Any
) -> Any:
    options: dict[str, Any] = {
        "treatment_learner": half(),
        "n_folds": 2,
        "random_state": 0,
        "estimands": ["ate", "ey"],
        **settings,
    }
    return (
        cls(**options)
        .fit(frame, outcome="y", treatment="a", **{"covariates": ["w"], **(fit_with or {})})
        .single()
    )


def cost_fit(frame: pd.DataFrame, upper: float, cls: type[TMLE] = TMLE, **settings: Any) -> Any:
    unit = settings.pop("unit", 1.0)
    return fit(
        frame,
        cls,
        q_bounds=(0.0, upper),
        outcome_learner=Known(lambda x: cost_mean(x[:, 0], x[:, 1]) * unit, upper),
        **settings,
    )


def truth(frame: pd.DataFrame, arm: int) -> float:
    return float(cost_mean(arm, frame["w"].to_numpy()).mean())


class TestAWideDeclaredRange:
    def test_the_estimate_keeps_the_true_model_and_the_old_floor_does_not(self) -> None:
        frame = costs()
        new, old = cost_fit(frame, 1e6), cost_fit(frame, 1e6, alpha=0.9995)
        for arm in (0, 1):
            name = f"ey[{arm}]"
            error = abs(new[name].psi - truth(frame, arm))
            assert error < 2.5 * new[name].std_error
            assert old[name].psi - truth(frame, arm) > 5 * old[name].plugin_std_error
        assert new.fluctuations["mean"].converged

    @pytest.mark.parametrize(
        ("cls", "settings"),
        [
            (TMLE, {}),
            (TMLE, {"targeting": "one_step"}),
            (TMLE, {"stopping": "scaled_var"}),
            (TMLE, {"step_bound": 0.5, "max_iter": 200}),
            (TMLE, {"cv_evaluation": True}),
            (TMLE, {"target_weights": True}),
            (TMLE, {"estimands": ["att", "atc"]}),
            (DRTMLE, {"reduced_outcome_learner": LinearRegression(), "n_folds": 3}),
            (CTMLE, {}),
        ],
        ids=lambda value: "-".join(value) if isinstance(value, dict) else value.__name__,
    )
    def test_the_declared_range_does_not_move_the_estimate(
        self, cls: type[TMLE], settings: dict[str, Any]
    ) -> None:
        frame = costs(1500)
        # A fitted model, so that the targeting step has something to do.
        learner = {"outcome_learner": LinearRegression()}
        fits = [
            fit(frame, cls, q_bounds=(0.0, upper), **{**learner, **settings})
            for upper in (2e4, 4e4)
        ]
        for name in fits[0]:
            first, second = fits[0][name], fits[1][name]
            assert abs(first.psi - second.psi) < 0.01 * first.plugin_std_error, name

    def test_the_unit_of_the_outcome_does_not_matter(self) -> None:
        plain = cost_fit(costs(1500), 1e5)
        cents = cost_fit(costs(1500, unit=100.0), 1e7, unit=100.0)
        for name in plain:
            assert cents[name].psi == pytest.approx(100.0 * plain[name].psi, rel=1e-10)

    def test_a_rare_stratum_keeps_its_own_floor(self) -> None:
        """The floor of the whole arm is 100 times the mean of the small stratum."""
        rng = np.random.default_rng(3)
        n = 6000
        s = rng.uniform(size=n) < 0.1
        a = rng.binomial(1, np.where(s, 0.3, 0.6))

        def mean(a: Any, s: Any) -> np.ndarray:
            return np.asarray(np.where(np.asarray(s) > 0.5, 0.02, 40.0) * (1.0 + 0.5 * a))

        y = rng.gamma(4.0, mean(a, s) / 4.0)
        frame = pd.DataFrame({"y": y, "a": a, "s": s.astype(int), "w": rng.normal(size=n)})
        result = fit(
            frame,
            q_bounds=(0.0, 1e4),
            outcome_learner=Known(lambda x: mean(x[:, 0], x[:, 1]), 1e4),
            fit_with={"covariates": ["s", "w"], "strata": "s"},
            estimands=["ey"],
        )
        low = result["ey[1][s=1]"]
        assert abs(low.psi - 0.03) < 4 * low.std_error
        source = result.fluctuations["mean"].outcome_floor
        arms_only = 30.0 / 1e4 / np.sqrt(1000)
        assert source.lower < arms_only / 100


class TestANearlyFixedOutcome:
    def law(self, noise: float) -> tuple[pd.DataFrame, Callable[[np.ndarray], np.ndarray]]:
        rng = np.random.default_rng(4)
        n = 3000
        w = rng.binomial(1, 0.5, n)
        a = rng.binomial(1, np.where(w == 1, 0.7, 0.3))

        def mean(x: np.ndarray) -> np.ndarray:
            return np.asarray(np.where(x[:, 1] > 0.5, 1.0 - 1e-4, 1e-4))

        y = np.clip(mean(np.column_stack([a, w])) + noise * rng.normal(size=n), 0.0, 1.0)
        return pd.DataFrame({"y": y, "a": a, "w": w}), mean

    def test_without_noise_the_effect_is_zero(self) -> None:
        frame, mean = self.law(0.0)
        result = fit(frame, q_bounds=(0.0, 1.0), outcome_learner=Known(mean), estimands=["ate"])
        assert abs(result["ate"].psi) < 1e-9

    def test_with_little_noise_it_is_within_its_error(self) -> None:
        frame, mean = self.law(5e-5)
        result = fit(frame, q_bounds=(0.0, 1.0), outcome_learner=Known(mean), estimands=["ate"])
        assert abs(result["ate"].psi) < 3 * result["ate"].plugin_std_error
        old = fit(
            frame, q_bounds=(0.0, 1.0), outcome_learner=Known(mean), estimands=["ate"], alpha=0.9995
        )
        assert abs(old["ate"].psi) > 5 * abs(result["ate"].psi)


class TestAMemorizingLearner:
    def test_the_score_is_solved(self) -> None:
        rng = np.random.default_rng(5)
        n = 800
        w = rng.normal(size=n)
        a = rng.binomial(1, 0.5, n)
        y = rng.binomial(1, 0.2 + 0.1 * a)
        frame = pd.DataFrame({"y": y, "a": a, "w": w})
        from sklearn.neighbors import KNeighborsClassifier

        result = fit(frame, outcome_learner=KNeighborsClassifier(1))
        assert result.fluctuations["mean"].relative_score_norm < 1e-9
        assert result.fluctuations["mean"].outcome_floor.lower == OUTCOME_FLOOR_CAP


class TestAnArmWithoutEvents:
    def frame(self, seed: int = 6) -> pd.DataFrame:
        frame = costs(600, seed)
        frame.loc[frame["a"] == 0, "y"] = 0.0
        return frame

    def test_a_cost_of_zero_in_every_row_of_an_arm_withholds_its_interval(self) -> None:
        with pytest.warns(ConvergenceWarning):
            warnings.simplefilter("always")
            result = fit(self.frame(), q_bounds=(0.0, 1e3), outcome_learner=LinearRegression())
        fluctuation = result.fluctuations["mean"]
        assert not fluctuation.converged and not fluctuation.rooted
        assert fluctuation.failure == "separation_suspected"
        assert result["ey[0]"].inference == result["ate"].inference == "constant_arm_cell_plugin"
        for name in ("ey[0]", "ate"):
            with pytest.raises(CapabilityError):
                _ = result[name].std_error
        assert result["ey[1]"].inference == "influence_curve"

    def test_a_bounded_arm_of_an_explicit_number_keeps_its_old_reading(self) -> None:
        result = fit(
            self.frame(), q_bounds=(0.0, 1e3), outcome_learner=LinearRegression(), alpha=0.9995
        )
        assert result.fluctuations["mean"].rooted


class TestTheLabelOfFewEvents:
    def rare(self, events: int) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        n = 20000
        a = rng.binomial(1, 0.5, n)
        y = np.where(a == 1, rng.binomial(1, 0.3, n), 0)
        y[rng.choice(np.flatnonzero(a == 0), events, replace=False)] = 1
        return pd.DataFrame({"y": y, "a": a, "w": rng.normal(size=n)})

    def reasons(self, events: int) -> str:
        rate = events / 10000
        learner = KnownClass(lambda x: np.where(x[:, 0] > 0.5, 0.3, rate))
        result = fit(
            self.rare(events), outcome_learner=learner, cross_fit=False, estimands=["ate", "ey"]
        )
        floor = result.diagnostics.score_equations().to_frame().iloc[0]
        assert floor["effective_events"] == pytest.approx(events, rel=1e-9)
        assert result.fluctuations["mean"].converged
        return str(result["ate"].support.reason)

    def test_a_solved_score_does_not_lift_the_label(self) -> None:
        assert FLOOR_OPENING in self.reasons(4)
        assert FLOOR_OPENING not in self.reasons(40)


def panel(n: int = 3000, seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 1.0 / (1.0 + np.exp(-w)))
    a2 = rng.binomial(1, 1.0 / (1.0 + np.exp(-w + a1)))
    y = rng.gamma(4.0, cost_mean(a1 + a2, w) / 4.0)
    return pd.DataFrame({"y": y, "a1": a1, "a2": a2, "w": w})


class TestTwoVisits:
    def fit(self, frame: pd.DataFrame, upper: float, **settings: Any) -> Any:
        return LTMLE(
            {"always": 1, "never": 0},
            q_bounds=(0.0, upper),
            n_folds=2,
            random_state=0,
            **{
                "treatment_learner": half(),
                "outcome_learner": LinearRegression(),
                **settings,
            },
        ).fit(
            frame,
            outcome="y",
            treatment=["a1", "a2"],
            baseline=["w"],
            time_varying=[[], []],
        )

    def test_the_declared_range_does_not_move_the_estimate(self) -> None:
        frame = panel()
        first, second = self.fit(frame, 2e4), self.fit(frame, 4e4)
        for name in first:
            assert abs(first[name].psi - second[name].psi) < 0.01 * first[name].std_error
        old = self.fit(frame, 1e6, alpha=0.9995)
        name = "ey_regimen[never]"
        assert abs(old[name].psi - first[name].psi) > first[name].std_error

    def test_the_floor_does_not_read_the_propensity(self) -> None:
        frame = panel(1000)
        floors = []
        for p in (0.5, 0.1):
            learner = KnownClass(lambda x, p=p: np.full(len(x), p))
            result = self.fit(frame, 4e4, treatment_learner=learner)
            steps = result.repeats[0].fits
            floors.append(
                [step.fluctuation.outcome_floor.lower for f in steps.values() for step in f.steps][
                    1::2
                ]
            )
        assert floors[0] and floors[0] == floors[1]


def test_the_nearest_neighbour_cost_model_solves_its_score() -> None:
    result = fit(costs(800), q_bounds=(0.0, 1e5), outcome_learner=KNeighborsRegressor(1))
    assert result.fluctuations["mean"].converged


class TestTheRootAndNotTheColumns:
    """A score is refused when no coefficient solves it, and only then."""

    def test_a_one_step_walk_of_an_arm_without_events_is_not_converged(self) -> None:
        frame = costs(600)
        frame.loc[frame["a"] == 0, "y"] = 0.0
        result = fit(
            frame,
            q_bounds=(0.0, 1e3),
            outcome_learner=LinearRegression(),
            targeting="one_step",
            stopping="scaled_var",
        )
        assert not result.fluctuations["mean"].converged
        assert not result.fluctuations["mean"].rooted

    def test_an_att_with_a_stratum_without_events_is_solved(self) -> None:
        frame = costs(800)
        frame.loc[(frame["a"] == 0) & (frame["s"] == 0), "y"] = 0.0
        result = fit(
            frame,
            q_bounds=(0.0, 1e3),
            outcome_learner=LinearRegression(),
            estimands=["att"],
            fit_with={"covariates": ["w", "s"], "strata": "s"},
        )
        assert result.fluctuations["att"].rooted
        assert result.fluctuations["att"].converged


class TestBinaryOutcomes:
    @staticmethod
    def law(low: float, high: float, n: int, seed: int) -> tuple[pd.DataFrame, KnownClass]:
        rng = np.random.default_rng(seed)
        w = rng.normal(size=n)
        a = rng.binomial(1, 1.0 / (1.0 + np.exp(-w)))

        def risk(x: np.ndarray) -> np.ndarray:
            return np.asarray(np.where(x[:, 0] > 0.5, high, low) * np.exp(0.5 * x[:, 1] - 0.125))

        y = rng.uniform(size=n) < risk(np.column_stack([a, w]))
        return pd.DataFrame({"y": y.astype(int), "a": a, "w": w}), KnownClass(risk)

    def test_a_rare_outcome_needs_no_declared_range(self) -> None:
        frame, learner = self.law(2e-4, 4e-4, 100_000, 9)
        settings = {"outcome_learner": learner, "cross_fit": False}
        new, tiny, old = (
            fit(frame, alpha=alpha, **settings) for alpha in ("auto", 1.0 - 1e-9, 0.9995)
        )
        for name in ("ey[0]", "ey[1]"):
            error = tiny[name].plugin_std_error
            assert abs(new[name].psi - tiny[name].psi) < 0.5 * error
            assert abs(old[name].psi - tiny[name].psi) > error

    def test_the_mirrored_outcome_mirrors_the_estimate(self) -> None:
        frame, learner = self.law(2e-3, 0.1, 20_000, 10)
        flipped = frame.assign(y=1 - frame["y"])
        mirror = KnownClass(lambda x: 1.0 - learner.function(x))
        plain = fit(frame, outcome_learner=learner, cross_fit=False)
        other = fit(flipped, outcome_learner=mirror, cross_fit=False)
        assert other["ate"].psi == pytest.approx(-plain["ate"].psi, abs=1e-10)
        one, two = (r.fluctuations["mean"].outcome_floor for r in (plain, other))
        assert one.lower == pytest.approx(1.0 - two.upper, rel=1e-9)

    def test_an_ordinary_fit_keeps_every_bit(self) -> None:
        """Predictions inside ``[.0005, .9995]``: the default does what the fixed number did."""
        frame, learner = self.law(0.2, 0.3, 2_000, 11)
        new = fit(frame, outcome_learner=learner)
        old = fit(frame, outcome_learner=learner, alpha=0.9995)
        for name in new:
            np.testing.assert_array_equal(new[name].influence_curve, old[name].influence_curve)
            assert new[name].psi == old[name].psi

    def test_an_outcome_nearly_fixed_by_a_covariate_reads_few_events(self) -> None:
        rng = np.random.default_rng(12)
        n = 20_000
        w = rng.binomial(1, 0.5, n)
        a = rng.binomial(1, 0.5, n)
        p = np.where(w == 1, 1 - 5e-5, 5e-5)
        frame = pd.DataFrame({"y": (rng.uniform(size=n) < p).astype(int), "a": a, "w": w})
        learner = KnownClass(lambda x: np.where(x[:, 1] > 0.5, 1 - 5e-5, 5e-5))
        result = fit(frame, outcome_learner=learner, cross_fit=False)
        assert result.fluctuations["mean"].outcome_floor.few_events
        assert result["ate"].support.label == "experimental"
        assert FLOOR_OPENING in str(result["ate"].support.reason)
