r"""The truncation curve of an AdaptiveIPTW fit: each point is the fit at that bound.

At a bound pair the curve retargets the cached mechanism fits: every key clips its initial
mechanism to the pair, refits the reduced regression on the clipped index, and runs the whole
targeting loop again, on the fold slabs too, and in every draw of a repeated fit. A point is
therefore a fit, and these tests pin it as one.

* **The fit at that bound.** Every row equals, bit for bit, a fresh fit with ``g_bounds=pair``
  (or ``nuisance_bound=lower`` on the mechanism axis) on the same seed: known and estimated
  arms, a composite fit on both axes, the natural course, regimes, three arms, in sample,
  cross-fitted, and over three draws. ``delta_from_fitted`` is exactly zero at the fitted pair.
* **An active bound (nonzero witness).** On law P a bound of 0.2 clips the fitted mechanism and
  moves the estimate. Three mutations of the retarget each move that point off the fresh fit:
  ignoring the bound, reusing the fitted reduced regression, and reporting the one-step value.
* **A known mechanism.** The default grid omits each pair that moves a declared value, and an
  explicit one is refused. At a pair that touches the declared mechanism the targeting tilt
  crosses the bound, the bounded solver runs, and the interval equals a longhand of the curve
  :math:`D(g^*) - \psi - H (I - g^*)` at the clipped targeted mechanism. The same longhand at
  the raw tilt does not.
* **The natural course**, the columns, persistence, the capability row and the plot.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

import cleverly
from cleverly import plotting
from cleverly.assessment import assessment_capabilities
from cleverly.datasets import (
    make_linear_ate,
    make_missing_outcome_binary,
    make_multi_arm,
)
from cleverly.estimators import AdaptiveIPTW
from cleverly.estimators import iptw as iptw_module
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.interventions import Rule, Static, Stochastic
from cleverly.sensitivity.positivity import truncation_curve
from tests.conftest import linear_in_sample
from tests.unit import _known_mechanism_support as known_mechanism

pytestmark = pytest.mark.filterwarnings("ignore")

#: The columns that hold a row's spread: an interval or the plug-in diagnostic.
SPREAD = (
    "std_err",
    "ci_lower",
    "ci_upper",
    "plugin_std_err",
    "plugin_interval_lower",
    "plugin_interval_upper",
)


def _estimator(**settings: Any) -> AdaptiveIPTW:
    """In-sample linear learners; the reduced regression takes the linear outcome learner."""
    return AdaptiveIPTW(
        **linear_in_sample(missingness_learner=LogisticRegression(max_iter=1000), **settings)
    )


def _known_fit(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "outcome": "Y",
        "treatment": "A",
        "covariates": ["W1", "W2"],
        "treatment_probabilities": frame[["p0", "p1"]].to_numpy(dtype=float),
    }


def _linear() -> pd.DataFrame:
    return make_linear_ate(n=400, seed=2)[0]


def _arms_frame(n: int = 400, seed: int = 2) -> pd.DataFrame:
    """Complete outcomes, with a propensity that reaches past 0.05 and 0.95.

    The default grid's upper bounds then clip some rows and move the estimate.
    """
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    a = rng.binomial(1, expit(1.5 * w1 - 0.5 * w2)).astype(float)
    y = 1.0 + 0.5 * a + w1 + 0.5 * w2 + rng.normal(size=n)
    return pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2})


def _missing(n: int = 400, seed: int = 4) -> pd.DataFrame:
    """Outcomes missing at random given ``(A, W)``, with response probabilities near 0.05.

    The response floor of the default grid then clips some rows on the mechanism axis, as
    the treatment bound does on the other.
    """
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    a = rng.binomial(1, expit(1.2 * w1 - 0.5 * w2)).astype(float)
    delta = rng.binomial(1, expit(0.8 + 1.5 * w2 - 0.6 * a)).astype(float)
    y = 1.0 + 0.5 * a + w1 + 0.5 * w2 + rng.normal(size=n)
    return pd.DataFrame(
        {"Y": np.where(delta == 1.0, y, np.nan), "A": a, "W1": w1, "W2": w2, "Delta": delta}
    )


def _regimes() -> tuple[Any, ...]:
    """A static, a deterministic rule and a known stochastic regime on ``W1``."""
    return (
        Static(0.0, name="never"),
        Rule(
            lambda frame: (np.asarray(frame["W1"], dtype=float) > 0).astype(int),
            name="rule",
            rule_kind="known",
        ),
        Stochastic(
            lambda frame: np.column_stack(
                [
                    1.0 - expit(np.asarray(frame["W1"], dtype=float)),
                    expit(np.asarray(frame["W1"], dtype=float)),
                ]
            ),
            name="tilt",
            density_kind="known",
        ),
    )


@dataclasses.dataclass(frozen=True)
class Case:
    """One fit whose curve is checked against fresh fits at each bound.

    Parameters
    ----------
    frame : callable
        Builds the data.
    fit : callable
        The keywords of ``fit`` for that data.
    settings : mapping
        The estimator keywords beyond :func:`_estimator`'s.
    mechanism : bool or None
        The ``mechanism=`` argument of the curve.
    moves : bool
        Whether some bound of the default grid moves an estimate, which makes the identity a
        check of the retarget and not only of the fitted point.
    """

    frame: Callable[[], pd.DataFrame]
    fit: Callable[[pd.DataFrame], dict[str, Any]]
    settings: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    mechanism: bool | None = None
    moves: bool = True

    def result(self, **settings: Any) -> Any:
        frame = self.frame()
        return _estimator(**{**self.settings, **settings}).fit(frame, **self.fit(frame)).single()

    def at(self, lower: float, upper: float, *, axis: bool) -> Any:
        """A fresh fit at one bound pair of the curve's axis."""
        if axis:
            return self.result(nuisance_bound=lower)
        return self.result(g_bounds=(lower, upper))


def _arms(frame: pd.DataFrame) -> dict[str, Any]:
    return {"outcome": "Y", "treatment": "A"}


def _composite(frame: pd.DataFrame) -> dict[str, Any]:
    return {"outcome": "Y", "treatment": "A", "delta": "Delta"}


def _three_arms() -> pd.DataFrame:
    return make_multi_arm(400, seed=3)[0]


CASES: dict[str, Case] = {
    # A declared mechanism: the default grid admits only the pairs that move no declared
    # value, so every point equals the fit and the identity pins the plumbing.
    "known": Case(known_mechanism.point_frame, _known_fit, moves=False),
    "estimated": Case(_arms_frame, _arms),
    "composite_g": Case(_missing, _composite, mechanism=False),
    "composite_mechanism": Case(_missing, _composite, mechanism=True),
    "natural_course": Case(_missing, _composite, {"estimands": ("ey_obs",)}),
    "regime": Case(_arms_frame, _arms, {"interventions": _regimes()}),
    "three_arms": Case(_three_arms, _arms),
    "crossfit": Case(_arms_frame, _arms, {"cross_fit": True, "n_folds": 3}),
    "composite_crossfit": Case(
        _missing, _composite, {"cross_fit": True, "n_folds": 3}, mechanism=False
    ),
    "repeats": Case(_arms_frame, _arms, {"cross_fit": True, "n_folds": 3, "repeats": 3}),
    "repeats_known": Case(
        known_mechanism.point_frame,
        _known_fit,
        {"cross_fit": True, "n_folds": 3, "repeats": 3},
        moves=False,
    ),
}


def _curve(result: Any, **kwargs: Any) -> pd.DataFrame:
    return result.diagnostics.truncation_curve(**kwargs).frame


def _uncached(result: Any, **kwargs: Any) -> pd.DataFrame:
    """The module function's frame, which the facade's cache cannot answer for a mutant."""
    return truncation_curve(result, **kwargs)


def _same(left: Any, right: Any) -> bool:
    """Bit-for-bit equality of two floats, with ``nan`` equal to ``nan``."""
    left, right = float(left), float(right)
    return (np.isnan(left) and np.isnan(right)) or left == right


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request: pytest.FixtureRequest) -> Iterator[tuple[str, Case, Any, pd.DataFrame]]:
    item = CASES[request.param]
    result = item.result()
    yield request.param, item, result, _curve(result, mechanism=item.mechanism)


class TestEachPointIsTheFitAtThatBound:
    def test_every_row_equals_a_fresh_fit_at_its_pair(
        self, case: tuple[str, Case, Any, pd.DataFrame]
    ) -> None:
        name, item, _, frame = case
        axis = bool((frame["upper_bound"] == 1.0).all())
        if item.mechanism is not None:
            assert axis is item.mechanism
        pairs = sorted(set(zip(frame["bound"], frame["upper_bound"], strict=True)))
        assert len(pairs) >= 5, name
        for lower, upper in pairs:
            fresh = item.at(lower, upper, axis=axis)
            rows = frame[frame["bound"] == lower]
            assert sorted(rows["estimand"]) == sorted(fresh.estimates), (name, lower)
            for row in rows.itertuples(index=False):
                estimate = fresh.estimates[row.estimand]
                assert row.psi == estimate.psi, (name, lower, row.estimand)
                spread = estimate.spread_columns(pvalue=False)
                assert set(spread) <= set(frame.columns)
                for column, value in spread.items():
                    assert _same(getattr(row, column), value), (name, lower, column)

    def test_some_bound_moves_each_estimate(
        self, case: tuple[str, Case, Any, pd.DataFrame]
    ) -> None:
        """The nonzero witness of the identity: a bound that moves each estimand it checks."""
        name, item, _, frame = case
        moved = frame.groupby("estimand")["delta_from_fitted"].agg(lambda d: np.max(np.abs(d)))
        assert len(moved) == frame["estimand"].nunique()
        for estimand, value in moved.items():
            if item.moves:
                assert value > 1e-6, (name, estimand)
            else:
                assert value == 0.0, (name, estimand)

    def test_the_fitted_bound_reproduces_the_fit(
        self, case: tuple[str, Case, Any, pd.DataFrame]
    ) -> None:
        name, _, result, frame = case
        fitted = frame[frame["is_fitted_bound"]]
        assert sorted(fitted["estimand"]) == sorted(result.estimates), name
        assert (fitted["delta_from_fitted"] == 0.0).all(), name
        for row in fitted.itertuples(index=False):
            assert row.psi == result.estimates[row.estimand].psi

    def test_a_repeated_curve_is_the_median_of_the_draws(self) -> None:
        """Each draw is retargeted, and the point is their median, not draw 0's retarget."""
        item = CASES["repeats"]
        result = item.result()
        frame = _curve(result, bounds=[0.2])
        estimator = result.estimator
        draws = [
            estimator.retarget(
                result.data,
                repeat.nuisance,
                estimands=tuple(result.estimates),
                g_bounds=(0.2, 0.8),
                g_bounds_conditional=(0.2, 0.8),
                conditions=result.config.support_conditions,
            )[0]
            for repeat in result.repeats
        ]
        assert len(draws) == 3
        for row in frame.itertuples(index=False):
            values = [draw[row.estimand].psi for draw in draws]
            assert len(set(values)) == 3, row.estimand
            assert row.psi == float(np.median(values)), row.estimand


# ------------------------------------------------------------------------- active bound


def _law_p(n: int = 3_000, seed: int = 11) -> pd.DataFrame:
    """``g(1 | W) = expit(-W1 + 2 W1 W2)``, which reaches 0.12 and 0.88, and a binary ``Y``."""
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-2.0, 2.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    g = expit(-w1 + 2.0 * w1 * w2)
    a = rng.binomial(1, g).astype(float)
    y = rng.binomial(1, expit(0.2 * a + logit(g))).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "W12": w1 * w2, "A": a, "Y": y})


@pytest.fixture(scope="module")
def law_p() -> tuple[Any, float]:
    """The estimated-mechanism fit on law P and its fresh fit's ``ate`` at the bound 0.2."""
    frame = _law_p()

    def fit(**settings: Any) -> Any:
        return (
            _estimator(
                outcome_learner=LogisticRegression(max_iter=1000),
                estimands=("ate", "ey1", "ey0"),
                **settings,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W12"])
            .single()
        )

    return fit(), fit(g_bounds=(0.2, 0.8)).estimates["ate"].psi


class TestAnActiveBound:
    def test_the_bound_moves_the_estimate_and_the_curve_matches_the_fresh_fit(
        self, law_p: tuple[Any, float]
    ) -> None:
        result, fresh = law_p
        point = _uncached(result, bounds=[0.2]).set_index("estimand").loc["ate"]
        assert point["psi"] == fresh
        assert abs(fresh - result.estimates["ate"].psi) > 1e-3
        assert point["truncated_fraction"] > 0.05

    def test_ignoring_the_bound_moves_the_point_off_the_fresh_fit(
        self, law_p: tuple[Any, float], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, fresh = law_p
        original = result.estimator.retarget

        def unbounded(*args: Any, **kwargs: Any) -> Any:
            kwargs.update(g_bounds=None, g_bounds_conditional=None)
            return original(*args, **kwargs)

        monkeypatch.setattr(result.estimator, "retarget", unbounded)
        point = _uncached(result, bounds=[0.2]).set_index("estimand").loc["ate", "psi"]
        assert abs(point - fresh) > 1e-6

    def test_reusing_the_fitted_reduced_regression_moves_the_point_off_the_fresh_fit(
        self, law_p: tuple[Any, float], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation keeps each key's converged reduced regression from the fitted bound."""
        result, fresh = law_p
        original = iptw_module._reduced_column
        fitted: dict[bytes, Any] = {}

        def record(*args: Any, **kwargs: Any) -> Any:
            out = original(*args, **kwargs)
            fitted[np.asarray(kwargs["fit_mask"]).tobytes()] = out
            return out

        monkeypatch.setattr(iptw_module, "_reduced_column", record)
        _uncached(result, bounds=[result.config.g_bounds[0]])
        assert len(fitted) == 2

        def reuse(*args: Any, **kwargs: Any) -> Any:
            return fitted[np.asarray(kwargs["fit_mask"]).tobytes()]

        monkeypatch.setattr(iptw_module, "_reduced_column", reuse)
        point = _uncached(result, bounds=[0.2]).set_index("estimand").loc["ate", "psi"]
        assert abs(point - fresh) > 1e-6

    def test_reporting_the_one_step_value_moves_the_point_off_the_fresh_fit(
        self, law_p: tuple[Any, float], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation skips the targeting loop's answer and reports the one-step correction."""
        result, fresh = law_p
        monkeypatch.setattr(result.estimator, "form", "one_step")
        point = _uncached(result, bounds=[0.2]).set_index("estimand").loc["ate", "psi"]
        assert abs(point - fresh) > 1e-6


# ---------------------------------------------------------------------- known mechanism

#: A declared ``P(A = 1 | W)`` at five levels of ``W``. The ends equal the grid's 0.1, so the
#: pair ``(0.1, 0.9)`` touches the declared mechanism and moves no declared value.
TOUCHING = np.array([0.1, 0.3, 0.5, 0.7, 0.9])


def _touching_frame(n: int = 2_000, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 5, n)
    g = TOUCHING[w]
    a = rng.binomial(1, g).astype(float)
    y = 0.3 * w + 0.5 * a + rng.normal(size=n)
    return pd.DataFrame({"W": w.astype(float), "A": a, "Y": y, "p0": 1.0 - g, "p1": g})


def _touching_fit(**settings: Any) -> Any:
    frame = _touching_frame()
    return (
        _estimator(estimands=("ey1", "ey0", "ate"), **settings)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            treatment_probabilities=frame[["p0", "p1"]].to_numpy(dtype=float),
        )
        .single()
    )


@pytest.fixture(scope="module")
def touching() -> Any:
    return _touching_fit()


class _Spy:
    """Records every ``_solve_key`` solution and every bounded tilt of one curve."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.solved: list[Any] = []
        #: Each solution's bounded tilts, round by round.
        self.rounds: list[list[tuple[Any, ...]]] = []
        self.tilts: list[tuple[Any, ...]] = []
        solve_key = AdaptiveIPTW._solve_key
        bounded = iptw_module.solve_bounded_mechanism

        def spy_key(estimator: Any, *args: Any, **kwargs: Any) -> Any:
            start = len(self.tilts)
            out = solve_key(estimator, *args, **kwargs)
            self.solved.append(out)
            self.rounds.append(self.tilts[start:])
            return out

        def spy_tilt(indicator: Any, g: Any, h: Any, weights: Any, *, bounds: Any) -> Any:
            out = bounded(indicator, g, h, weights, bounds=bounds)
            self.tilts.append((np.asarray(g), np.asarray(h), out, bounds))
            return out

        monkeypatch.setattr(AdaptiveIPTW, "_solve_key", spy_key)
        monkeypatch.setattr(iptw_module, "solve_bounded_mechanism", spy_tilt)


class TestAKnownMechanism:
    def test_the_default_grid_omits_each_pair_that_moves_a_declared_value(
        self, touching: Any
    ) -> None:
        frame = _curve(touching)
        bounds = set(frame["bound"])
        assert 0.1 in bounds
        assert 0.2 not in bounds
        assert (frame["treatment_mechanism"] == "known").all()
        assert frame["ci_lower"].notna().all() and "plugin_std_err" not in frame

    def test_an_explicit_pair_that_moves_a_declared_value_is_refused(self, touching: Any) -> None:
        with pytest.raises(CapabilityError, match="evaluates only the bound pairs that a fit"):
            touching.diagnostics.truncation_curve(bounds=[0.1, 0.2])

    def test_at_the_touching_pair_the_tilt_crosses_the_bound_and_the_row_is_the_fit(
        self, touching: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spy = _Spy(monkeypatch)
        frame = _uncached(touching, bounds=[0.1]).set_index("estimand")
        crossed = False
        for g, h, out, (lower, upper) in spy.tilts:
            raw = expit(logit(g) + h @ np.asarray(out.epsilon, dtype=float))
            clipped = np.asarray(out.propensity, dtype=float)
            if np.any((raw < lower) | (raw > upper)):
                crossed = True
                assert np.any((clipped == lower) | (clipped == upper))
        assert crossed, "the bounded branch never ran at the touching pair"
        monkeypatch.undo()
        fresh = _touching_fit(g_bounds=(0.1, 0.9))
        for name, estimate in fresh.estimates.items():
            assert frame.loc[name, "psi"] == estimate.psi
            for column, value in estimate.spread_columns(pvalue=False).items():
                assert _same(frame.loc[name, column], value), (name, column)

    def test_at_the_touching_pair_the_score_and_the_interval_are_the_clipped_mechanisms(
        self, touching: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The sweep corrects each arm at the leverage counts of its bound (X151-F5); the fit at
        # that bound carries the multiplier.
        fresh = _touching_fit(g_bounds=(0.1, 0.9))
        spy = _Spy(monkeypatch)
        frame = _uncached(touching, bounds=[0.1]).set_index("estimand")
        tol = touching.estimator.tol
        weights = np.asarray(touching.data.weights, dtype=float)
        n = weights.size
        moved = 0
        for item, rounds in zip(spy.solved, spy.rounds, strict=True):
            g, qr = item.mechanism, item.regression
            indicator, target = item.spec.indicator, item.spec.target
            h = qr / g
            score = float(np.mean(weights * h * (indicator - g)))
            assert abs(score) <= tol * float(np.mean(np.abs(weights * h)))
            psi = float(np.sum(weights * indicator * target / g) / np.sum(weights))
            curve = weights * (indicator * target / g - h * (indicator - g) - psi)
            curve = curve / weights.mean()
            name = f"ey{int(item.spec.owner)}"
            assert frame.loc[name, "psi"] == pytest.approx(psi, abs=1e-12, rel=0)
            leverage = fresh[name].leverage
            multiplier = 1.0 if leverage is None else leverage.multiplier
            assert frame.loc[name, "std_err"] == pytest.approx(
                float(np.sqrt(multiplier * np.var(curve, ddof=1) / n)), abs=1e-10, rel=0
            )
            # The mutation: the same rounds with the clip left out of the tilt.
            raw = _raw_path(item.mechanism_initial, rounds)
            if np.array_equal(raw, g):
                continue
            moved += 1
            raw_psi = float(np.sum(weights * indicator * target / raw) / np.sum(weights))
            raw_curve = weights * (
                indicator * target / raw - (qr / raw) * (indicator - raw) - raw_psi
            )
            raw_se = float(np.sqrt(np.var(raw_curve / weights.mean(), ddof=1) / n))
            assert abs(raw_se - frame.loc[name, "std_err"]) > 1e-8
        assert moved >= 1


def _raw_path(initial: np.ndarray, rounds: list[tuple[Any, ...]]) -> np.ndarray:
    """The key's targeting rounds replayed on the unclipped tilt: each round's covariate and
    step, applied without the bound."""
    raw = np.asarray(initial, dtype=float)
    for _, h, out, _ in rounds:
        raw = expit(logit(raw) + h @ np.asarray(out.epsilon, dtype=float))
    return np.asarray(raw, dtype=float)


# ------------------------------------------------------------------------ natural course


def _natural_course(frame: pd.DataFrame, estimands: tuple[str, ...]) -> Any:
    delta = {"delta": "Delta"} if "Delta" in frame else {}
    return _estimator(estimands=estimands).fit(frame, outcome="Y", treatment="A", **delta).single()


class TestTheNaturalCourse:
    def test_the_missing_outcome_mean_alone_sweeps_the_response_bound_only(self) -> None:
        result = _natural_course(_missing(), ("ey_obs",))
        assert result.nuisance.fits_treatment is False
        with pytest.raises(CapabilityError, match="fits no treatment propensity") as raised:
            result.diagnostics.truncation_curve(mechanism=False)
        assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
        default = _curve(result)
        assert (default["upper_bound"] == 1.0).all()
        pd.testing.assert_frame_equal(default, _curve(result, mechanism=True), check_exact=True)

    @pytest.mark.parametrize(
        ("frame", "target"),
        [(_missing, "par"), (lambda: make_missing_outcome_binary(400, seed=4)[0], "paf")],
        ids=["par", "paf"],
    )
    def test_an_attributable_target_reads_g_through_its_reference_key(
        self, frame: Callable[[], pd.DataFrame], target: str
    ) -> None:
        result = _natural_course(frame(), ("ey_obs", "ey0", target))
        assert result.nuisance.fits_treatment
        curve = _curve(result, mechanism=False, bounds=[0.2]).set_index("estimand")
        assert abs(curve.loc[target, "psi"] - result.estimates[target].psi) > 1e-6

    def test_the_complete_data_mean_alone_is_flat_at_the_sample_mean(self) -> None:
        frame = _linear()
        result = _natural_course(frame, ("ey_obs",))
        curve = _curve(result)
        mean = float(frame["Y"].mean())
        assert result.estimates["ey_obs"].psi == pytest.approx(mean, abs=1e-12, rel=0)
        assert len(curve) >= 5
        assert np.allclose(curve["psi"], result.estimates["ey_obs"].psi, rtol=0, atol=1e-12)
        # It reads no key, so the curve refits nothing and is priced as a retarget.
        row = result.diagnostics.capability("truncation_curve")
        assert (row.execution, row.cost) == ("retarget", "moderate")


# ------------------------------------------------------------------------------- columns


class TestTheColumns:
    def test_the_composite_rows_name_the_factor_each_axis_truncates(self) -> None:
        result = CASES["composite_g"].result()
        treatment = _curve(result, mechanism=False, bounds=[0.05])
        observation = _curve(result, mechanism=True, bounds=[0.05])
        assert set(treatment["truncated_factor"]) == {"P(A=a|W)"}
        assert set(observation["truncated_factor"]) == {"P(Delta=1|A=a,W)"}

    def test_the_mechanism_axis_moves_a_composite_estimate(self) -> None:
        result = CASES["composite_g"].result()
        floor = float(np.min(result.nuisance.missingness))
        curve = _curve(result, mechanism=True, bounds=[min(0.49, floor + 0.1)])
        assert float(np.max(np.abs(curve["delta_from_fitted"]))) > 1e-6

    def test_an_estimated_fit_reports_the_plugin_spread_and_no_interval(self) -> None:
        frame = _curve(CASES["estimated"].result(), bounds=[0.05])
        assert frame["plugin_std_err"].notna().all()
        assert "ci_lower" not in frame and "std_err" not in frame
        assert "treatment_mechanism" not in frame


# --------------------------------------------------------- persistence, rows and the plot


def test_a_saved_fit_draws_the_same_curve(tmp_path: Path) -> None:
    result = CASES["estimated"].result()
    before = _curve(result, bounds=[0.05, 0.2])
    path = tmp_path / "fit.cleverly"
    result.save(path)
    restored = cleverly.load(path)
    pd.testing.assert_frame_equal(_curve(restored, bounds=[0.05, 0.2]), before, check_exact=True)


@pytest.mark.parametrize("name", ["estimated", "known", "natural_course", "repeats"])
def test_the_row_prices_the_curve_as_refitting_work_on_both_surfaces(name: str) -> None:
    result = CASES[name].result()
    facade = result.diagnostics.capability("truncation_curve")
    (free,) = [
        row for row in assessment_capabilities(result) if row.operation == "truncation_curve"
    ]
    for row in (facade, free):
        assert row.available, row.refusal
        assert (row.execution, row.cost, row.requires_replay) == (
            "refit",
            "expensive",
            "retarget_cached_nuisances",
        )
        assert "adaptive_iptw" in row.methods
    deferred = result.diagnostics.run_all()["truncation_curve"]
    assert "include_refits=True" in deferred.detail
    ran = result.diagnostics.run_all(include_refits=True)["truncation_curve"]
    assert ran.status.name == "COMPLETED"


def test_truncation_is_no_longer_an_operation_refusal() -> None:
    assert "truncation_curve" not in iptw_module.OPERATION_REFUSALS


@pytest.mark.parametrize("name", ["estimated", "known"])
def test_the_sensitivity_plot_draws_the_curve(name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    curve = CASES[name].result().diagnostics.truncation_curve()
    figure = plotting.sensitivity(curve, estimand="ate")
    assert figure.axes
    import matplotlib.pyplot as plt

    plt.close(figure)
