r"""Repeated cross-fitting splits of AdaptiveIPTW (X81 (a)).

``repeats=R`` runs the whole cross-fitted construction ``R`` times, each on its own fold draw,
and reports the median of the draws with the within-plus-between variance (Chernozhukov et al.
2018, Definition 3.3 and equation 3.14). The checks here are exact or structural:

* ``repeats=1`` reproduces the records captured before ``repeats`` above 1 was admitted;
* each draw is, bit for bit, a ``repeats=1`` fit at that draw's seed, with the reduced
  regression at the estimator's own ``random_state``, and a ``retarget`` reproduces it;
* the median rule, with a nonzero witness for each of its parts, and a deliberate mutation of
  the shipped aggregator that the witnesses catch;
* the inference status, the band preflight, the joint refusals, the record, the in-sample
  refusal, the support key and the cluster floor.

The structure follows ``tests/unit/test_repeated_crossfit.py`` and
``tests/unit/test_longitudinal_repeats.py``.
"""

from __future__ import annotations

import dataclasses
import importlib
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._inference_status import DEFAULT_POINT_INTERVAL_CLUSTERS, supplies_inference
from cleverly._support import point_interval_floor, point_key
from cleverly.estimators import TMLE, AdaptiveIPTW
from cleverly.exceptions import CapabilityError, MethodConfigurationError, RefusalReason
from cleverly.inference import influence
from cleverly.sensitivity.evalue import evalue, evalue_from_rr
from cleverly.validation import refute
from tests.conftest import uncorrected_variance
from tests.studies import adaptive_iptw_laws as laws
from tests.studies import canonical_adaptive_iptw as study
from tests.unit import _adaptive_iptw_repeats_support as support
from tests.unit import _capability_sweep_support as sweep
from tests.unit._adaptive_iptw_repeats_golden import GOLDEN

tmle_module = importlib.import_module("cleverly.estimators.tmle")

RTOL = 1e-12
ATOL = 1e-13

#: The estimator's own seed. Each draw's seed comes from it through the cross-fitting plan.
BASE_SEED = 7
N = 600
FOLDS = 5
COLUMNS: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": list(laws.P_COLUMNS)}


def _estimator(**settings: Any) -> AdaptiveIPTW:
    """The study's construction at five folds: the reduced basis, the bounds, the tolerance."""
    values: dict[str, Any] = {
        "reduced_outcome_learner": laws.DesignBasisGLM(study.DEGREE["pd"]),
        "simultaneous": False,
        "g_bounds": study.G_BOUNDS,
        "tol": study.TOL,
        "max_iter": study.MAX_ITER,
        "random_state": BASE_SEED,
        "cross_fit": True,
        "n_folds": FOLDS,
    }
    values.update(settings)
    return AdaptiveIPTW(**values)


def _quiet(estimator: Any, frame: pd.DataFrame, **arguments: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, **arguments).single()


@pytest.fixture(scope="module")
def pd_frame() -> pd.DataFrame:
    return study.draw_frame("pd", N, 3)


@pytest.fixture(scope="module")
def c_frame() -> pd.DataFrame:
    return study.draw_frame("c_l1", N, 5)


def _known(frame: pd.DataFrame) -> dict[str, Any]:
    return {**COLUMNS, "treatment_probabilities": study.known_mechanism("pd", frame)}


#: name -> (settings, the frame fixture, the fit arguments of that frame)
CASES: dict[str, tuple[dict[str, Any], str]] = {
    "known_arms": ({"estimands": list(study.PD_ARM_KEYS)}, "known"),
    "known_regimes": ({"interventions": study.pd_regimes()}, "known"),
    "estimated_arms": (
        {
            "estimands": list(study.P_KEYS),
            "treatment_learner": laws.p_mechanism("correct", N),
        },
        "estimated",
    ),
    "composite": (
        {
            "estimands": ["ey0", "ey1", "ate"],
            "treatment_learner": laws.CellFrequency(),
            "missingness_learner": laws.CellFrequency(),
            "reduced_outcome_learner": laws.DesignBasisGLM(study.DEGREE["c"]),
        },
        "composite",
    ),
}


def _frame_and_arguments(
    kind: str, pd_frame: pd.DataFrame, c_frame: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if kind == "known":
        return pd_frame, _known(pd_frame)
    if kind == "estimated":
        return pd_frame, dict(COLUMNS)
    return c_frame, {"outcome": "Y", "treatment": "A", "covariates": ["W"], "delta": "Delta"}


def _case(
    name: str, pd_frame: pd.DataFrame, c_frame: pd.DataFrame, **settings: Any
) -> tuple[Any, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    base, kind = CASES[name]
    frame, arguments = _frame_and_arguments(kind, pd_frame, c_frame)
    merged = {**base, **settings}
    return _quiet(_estimator(**merged), frame, **arguments), frame, arguments, merged


def _assert_same_estimates(left: dict[str, Any], right: dict[str, Any]) -> None:
    assert sorted(left) == sorted(right)
    for name, estimate in right.items():
        assert left[name].psi == estimate.psi, name
        assert left[name].plugin_std_error == estimate.plugin_std_error, name
        np.testing.assert_array_equal(left[name].influence_curve, estimate.influence_curve)


def _draw_estimates(result: Any) -> list[dict[str, Any]]:
    """Each draw's own estimates, rebuilt by ``retarget`` from that draw's nuisances."""
    names = tuple(result.repeats[0].psi)
    out = []
    for repeat in result.repeats:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimates, _ = result.estimator.retarget(
                result.data,
                repeat.nuisance,
                estimands=tuple(result.config.estimands),
                g_bounds=result.config.g_bounds,
            )
        assert sorted(estimates) == sorted(names)
        out.append(estimates)
    return out


# ================================================================ 1. repeats=1 is unchanged


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_one_repeat_reproduces_the_record_before_repeats_were_admitted(name: str) -> None:
    result = support.fit(name)
    record = GOLDEN[name]
    numbers = support.numbers(result)
    assert sorted(numbers) == sorted(record["numbers"])
    for key, value in record["numbers"].items():
        np.testing.assert_allclose(numbers[key], value, rtol=RTOL, atol=ATOL, err_msg=key)
    assert support.texts(result) == record["texts"]
    assert result.extra["adaptive_iptw"].draws == 1


def test_the_records_cover_every_fit_of_the_surface_test() -> None:
    from tests.unit import test_adaptive_iptw_surface as surface

    single = {name for name, fit in surface.FITS.items() if fit in support.FITS.values()}
    assert set(GOLDEN) == set(support.FITS) == single


# ================================================================== 2. each draw is one fit


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_draw_is_its_one_repeat_fit(
    name: str, pd_frame: pd.DataFrame, c_frame: pd.DataFrame
) -> None:
    """Draw ``r`` is a ``repeats=1`` fit at its seed: its folds, its learners, its targeting."""
    repeated, frame, arguments, settings = _case(name, pd_frame, c_frame, repeats=3)
    seeds = [repeat.seed for repeat in repeated.repeats]
    assert len(set(seeds)) == 3
    assert seeds == list(repeated.estimator.crossfit_plan(repeated.data).seeds())
    for repeat in repeated.repeats:
        single = {**settings, "repeats": 1, "random_state": repeat.seed}
        one = _quiet(_estimator(**single), frame, **arguments)
        np.testing.assert_array_equal(
            repeat.nuisance.folds.assignment, one.repeats[0].nuisance.folds.assignment
        )
        np.testing.assert_array_equal(
            repeat.nuisance.propensity.values, one.nuisance.propensity.values
        )
        assert repeat.psi == one.repeats[0].psi
        assert repeat.fluctuations.keys() == one.repeats[0].fluctuations.keys()
        for group, fluctuation in repeat.fluctuations.items():
            np.testing.assert_array_equal(
                fluctuation.epsilon, one.repeats[0].fluctuations[group].epsilon
            )


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_retarget_reproduces_each_draw(
    name: str, pd_frame: pd.DataFrame, c_frame: pd.DataFrame
) -> None:
    repeated, *_ = _case(name, pd_frame, c_frame, repeats=3)
    for repeat, estimates in zip(repeated.repeats, _draw_estimates(repeated), strict=True):
        assert {key: value.psi for key, value in estimates.items()} == repeat.psi


class TestTheReducedRegressionSeed:
    """The reduced regression takes the estimator's ``random_state`` in every draw.

    An unseeded forest is the reduced learner, so the resolver's seed decides its fit: the
    resolver seeds only an unset ``random_state`` and keeps an explicit one, so a seeded
    forest would ignore both seeds and the check could not fail.
    """

    @staticmethod
    def _forest(random_state: int | None = None) -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=10, min_samples_leaf=20, random_state=random_state
        )

    @pytest.fixture(scope="class")
    def repeated(self, pd_frame: pd.DataFrame) -> Any:
        learner = self._forest()
        assert learner.random_state is None
        return _quiet(
            _estimator(
                estimands=list(study.PD_ARM_KEYS), reduced_outcome_learner=learner, repeats=3
            ),
            pd_frame,
            **_known(pd_frame),
        )

    def test_each_draw_is_the_fit_whose_reduced_learner_takes_the_base_seed(
        self, repeated: Any, pd_frame: pd.DataFrame
    ) -> None:
        for repeat in repeated.repeats:
            one = _quiet(
                _estimator(
                    estimands=list(study.PD_ARM_KEYS),
                    reduced_outcome_learner=self._forest(BASE_SEED),
                    random_state=repeat.seed,
                ),
                pd_frame,
                **_known(pd_frame),
            )
            assert repeat.psi == one.repeats[0].psi

    def test_it_differs_from_the_fit_whose_reduced_learner_takes_the_draw_seed(
        self, repeated: Any, pd_frame: pd.DataFrame
    ) -> None:
        for repeat in repeated.repeats:
            drawn = _quiet(
                _estimator(
                    estimands=list(study.PD_ARM_KEYS),
                    reduced_outcome_learner=self._forest(),
                    random_state=repeat.seed,
                ),
                pd_frame,
                **_known(pd_frame),
            )
            gap = max(abs(repeat.psi[key] - drawn.repeats[0].psi[key]) for key in repeat.psi)
            assert gap > 1e-8

    def test_a_retarget_reproduces_each_draw_of_the_unseeded_forest(self, repeated: Any) -> None:
        for repeat, estimates in zip(repeated.repeats, _draw_estimates(repeated), strict=True):
            assert {key: value.psi for key, value in estimates.items()} == repeat.psi


# ========================================================== 3. the median rule, with witnesses


def _median_by_hand(values: list[float]) -> float:
    ordered = np.sort(np.asarray(values, dtype=float))
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2.0)


@pytest.fixture(scope="module")
def odd(pd_frame: pd.DataFrame) -> Any:
    return _quiet(
        _estimator(estimands=list(study.PD_ARM_KEYS), repeats=3), pd_frame, **_known(pd_frame)
    )


@pytest.fixture(scope="module")
def even(pd_frame: pd.DataFrame) -> Any:
    return _quiet(
        _estimator(estimands=list(study.PD_ARM_KEYS), repeats=4), pd_frame, **_known(pd_frame)
    )


class TestTheMedianRule:
    def test_the_draws_differ(self, odd: Any, even: Any) -> None:
        for result in (odd, even):
            for name in study.PD_ARM_KEYS:
                values = [repeat.psi[name] for repeat in result.repeats]
                assert max(values) - min(values) > 1e-4, name

    def test_an_odd_count_reports_the_middle_draw(self, odd: Any) -> None:
        for name in ("ey0", "ey1", "ate"):
            values = [repeat.psi[name] for repeat in odd.repeats]
            assert odd.estimates[name].psi == _median_by_hand(values)
            # The witness against a mean of the draws.
            assert abs(odd.estimates[name].psi - float(np.mean(values))) > 1e-6

    def test_an_even_count_takes_a_ratio_median_on_the_log_scale(self, even: Any) -> None:
        values = [repeat.psi["rr"] for repeat in even.repeats]
        on_logs = float(np.exp(_median_by_hand([float(np.log(v)) for v in values])))
        np.testing.assert_allclose(even.estimates["rr"].psi, on_logs, rtol=1e-14)
        # The witness against the median of the raw ratios.
        assert abs(on_logs - _median_by_hand(values)) > 1e-6

    @pytest.mark.parametrize("fixture", ["odd", "even"])
    def test_the_variance_is_the_median_of_within_plus_displacement(
        self, fixture: str, request: pytest.FixtureRequest
    ) -> None:
        """A ratio's standard error and displacement are on the log scale, as its median is."""
        result = request.getfixturevalue(fixture)
        draws = _draw_estimates(result)
        for name in ("ey1", "ate", "rr"):
            parts = [draw[name] for draw in draws]
            point = [float(np.log(p.psi)) if name == "rr" else p.psi for p in parts]
            assert all(p.leverage is not None for p in parts)
            within = [uncorrected_variance(p) for p in parts]
            centre = _median_by_hand(point)
            expected = _median_by_hand(
                [w + (t - centre) ** 2 for w, t in zip(within, point, strict=True)]
            )
            # Compare the median and each public replay before their separate corrections.
            reported = result.estimates[name]
            multiplier = 1.0 if reported.leverage is None else reported.leverage.multiplier
            np.testing.assert_allclose(
                float(reported.std_error) ** 2 / multiplier, expected, rtol=1e-10
            )

    def test_the_displacement_term_is_nonzero(self, even: Any) -> None:
        """At an even count no draw sits at the median, so every displacement adds width."""
        draws = _draw_estimates(even)
        for name in ("ey1", "ate", "rr"):
            parts = [draw[name] for draw in draws]
            within = _median_by_hand([uncorrected_variance(p) for p in parts])
            assert uncorrected_variance(even.estimates[name]) - within > 1e-10, name

    def test_the_coordinatewise_median_keeps_no_contrast_identity(self, odd: Any) -> None:
        gap = odd.estimates["ate"].psi - (odd.estimates["ey1"].psi - odd.estimates["ey0"].psi)
        assert abs(gap) > 1e-6
        for repeat in odd.repeats:
            np.testing.assert_allclose(
                repeat.psi["ate"], repeat.psi["ey1"] - repeat.psi["ey0"], atol=1e-12
            )

    def test_an_odd_count_reports_the_curve_of_the_central_draw(self, odd: Any) -> None:
        draws = _draw_estimates(odd)
        for name in ("ey1", "ate"):
            middle = int(np.argsort([draw[name].psi for draw in draws])[1])
            np.testing.assert_array_equal(
                odd.estimates[name].influence_curve, draws[middle][name].influence_curve
            )

    def test_an_even_count_averages_the_two_central_curves(self, even: Any) -> None:
        draws = _draw_estimates(even)
        for name in ("ey1", "ate"):
            low, high = np.argsort([draw[name].psi for draw in draws])[1:3]
            expected = (draws[low][name].influence_curve + draws[high][name].influence_curve) / 2
            reported = even.estimates[name].influence_curve
            np.testing.assert_allclose(reported, expected, rtol=1e-12, atol=1e-14)
            assert np.max(np.abs(reported - draws[low][name].influence_curve)) > 1e-8


class TestTheAggregatorMutations:
    """Each mutation of the shipped aggregator moves a reported number past its witness."""

    @staticmethod
    def _refit(pd_frame: pd.DataFrame, repeats: int) -> Any:
        return _quiet(
            _estimator(estimands=list(study.PD_ARM_KEYS), repeats=repeats),
            pd_frame,
            **_known(pd_frame),
        )

    def test_a_mean_of_the_draws_is_not_the_reported_point(
        self, odd: Any, pd_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shipped = influence.median_estimates

        def mean_of_draws(per_repeat: Any) -> Any:
            out = shipped(per_repeat)
            if len(per_repeat) == 1:
                return out
            return {
                name: dataclasses.replace(
                    estimate,
                    psi=float(np.mean([report[name].psi for report in per_repeat])),
                )
                for name, estimate in out.items()
            }

        monkeypatch.setattr(tmle_module, "median_estimates", mean_of_draws)
        mutated = self._refit(pd_frame, 3)
        assert abs(mutated.estimates["ate"].psi - odd.estimates["ate"].psi) > 1e-6

    def test_a_variance_without_displacement_is_not_the_reported_one(
        self, even: Any, pd_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shipped = influence.median_estimates

        def no_displacement(per_repeat: Any) -> Any:
            out = shipped(per_repeat)
            if len(per_repeat) == 1:
                return out
            return {
                name: dataclasses.replace(
                    estimate,
                    variance=_median_by_hand(
                        [float(report[name].variance) for report in per_repeat]
                    ),
                )
                for name, estimate in out.items()
            }

        monkeypatch.setattr(tmle_module, "median_estimates", no_displacement)
        mutated = self._refit(pd_frame, 4)
        gap = float(even.estimates["ate"].variance) - float(mutated.estimates["ate"].variance)
        assert gap > 1e-10


# ======================================================================== 4. status


class TestTheStatus:
    def test_a_known_fit_keeps_its_interval(self, odd: Any) -> None:
        assert odd.inference_status == "influence_curve"
        for estimate in odd.estimates.values():
            assert estimate.inference == "influence_curve"
            assert np.isfinite(estimate.std_error)

    def test_an_estimated_fit_reports_points_and_the_median_plugin_spread(
        self, pd_frame: pd.DataFrame, c_frame: pd.DataFrame
    ) -> None:
        result, *_ = _case("estimated_arms", pd_frame, c_frame, repeats=3)
        assert result.inference_status == "estimated_mechanism_plugin"
        with pytest.raises(CapabilityError):
            _ = result.estimates["ate"].std_error
        draws = _draw_estimates(result)
        for name in study.P_KEYS:
            parts = [draw[name] for draw in draws]
            centre = _median_by_hand([p.psi for p in parts])
            expected = _median_by_hand(
                [float(p.plugin_std_error) ** 2 + (p.psi - centre) ** 2 for p in parts]
            )
            np.testing.assert_allclose(
                float(result.estimates[name].plugin_std_error) ** 2, expected, rtol=1e-10
            )

    def test_a_composite_fit_stays_withheld(
        self, pd_frame: pd.DataFrame, c_frame: pd.DataFrame
    ) -> None:
        result, *_ = _case("composite", pd_frame, c_frame, repeats=3)
        assert result.inference_status == "estimated_mechanism_plugin"
        for estimate in result.estimates.values():
            assert not estimate.supplies_inference

    def test_the_evalue_reads_the_median_estimate_and_interval(self, odd: Any) -> None:
        reported = odd.estimates["rr"]
        value = evalue(odd, "rr")
        assert value.risk_ratio == reported.psi
        np.testing.assert_allclose(value.point, evalue_from_rr(reported.psi), rtol=1e-12)
        assert value.risk_ratio_ci == pytest.approx(tuple(reported.ci))
        # The median draw's own ratio is another number, so the witness can fail.
        assert reported.psi != odd.repeats[0].psi["rr"]


# ================================================================== 5. the band preflight


class Counting(LogisticRegression):
    """A logistic regression that counts its ``fit`` calls on a class-level list."""

    calls: list[int] = []  # noqa: RUF012 - shared across clones on purpose

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).calls.append(len(y))
        return super().fit(x, y, sample_weight=sample_weight)


class CountingRegressor(LinearRegression):
    calls: list[int] = []  # noqa: RUF012 - shared across clones on purpose

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).calls.append(len(y))
        return super().fit(x, y, sample_weight=sample_weight)


@pytest.fixture
def counting() -> dict[str, Any]:
    Counting.calls = []
    CountingRegressor.calls = []
    return {
        "treatment_learner": Counting(max_iter=1000),
        "missingness_learner": Counting(max_iter=1000),
        "reduced_outcome_learner": CountingRegressor(),
    }


def _no_fits() -> None:
    assert Counting.calls == []
    assert CountingRegressor.calls == []


def _known_sweep_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = sweep.known_mechanism.point_frame()
    return frame, {
        "outcome": "Y",
        "treatment": "A",
        "covariates": ["W1", "W2"],
        "treatment_probabilities": frame[["p0", "p1"]].to_numpy(dtype=float),
    }


class TestTheBandPreflight:
    def test_a_known_two_estimate_band_is_refused_before_any_learner(
        self, counting: dict[str, Any]
    ) -> None:
        frame, arguments = _known_sweep_frame()
        estimator = AdaptiveIPTW(
            **counting,
            cross_fit=True,
            n_folds=3,
            repeats=3,
            simultaneous=True,
            estimands=["ey0", "ey1"],
            random_state=0,
        )
        with pytest.raises(CapabilityError) as raised:
            estimator.fit(frame, **arguments)
        refusal = raised.value.refusal
        assert refusal.reason is RefusalReason.INFERENCE_GAP
        assert tmle_module._REPEATED_BANDS_TEXT in str(raised.value)
        assert refusal.alternative == tmle_module._REPEATED_BANDS_ALTERNATIVE
        _no_fits()

    def test_the_same_fit_with_an_estimated_mechanism_runs_and_builds_no_band(
        self, counting: dict[str, Any]
    ) -> None:
        estimator = AdaptiveIPTW(
            **counting,
            cross_fit=True,
            n_folds=3,
            repeats=3,
            simultaneous=True,
            estimands=["ey0", "ey1"],
            random_state=0,
        )
        result = _quiet(estimator, sweep._linear_frame(), outcome="Y", treatment="A")
        assert result.simultaneous is None
        assert len(result.repeats) == 3
        assert Counting.calls

    def test_a_known_one_estimate_fit_runs(self, counting: dict[str, Any]) -> None:
        frame, arguments = _known_sweep_frame()
        estimator = AdaptiveIPTW(
            **counting,
            cross_fit=True,
            n_folds=3,
            repeats=3,
            simultaneous=True,
            estimands=["ate"],
            random_state=0,
        )
        result = _quiet(estimator, frame, **arguments)
        assert result.inference_status == "influence_curve"
        assert result.simultaneous is None

    def test_a_hook_that_always_builds_refuses_the_estimated_fit(
        self, counting: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation control: the hook, not the flag alone, lets the estimated fit run."""
        monkeypatch.setattr(AdaptiveIPTW, "_would_build_band", TMLE._would_build_band)
        estimator = AdaptiveIPTW(
            **counting,
            cross_fit=True,
            n_folds=3,
            repeats=3,
            simultaneous=True,
            estimands=["ey0", "ey1"],
            random_state=0,
        )
        with pytest.raises(CapabilityError, match="central draw's curve"):
            estimator.fit(sweep._linear_frame(), outcome="Y", treatment="A")
        _no_fits()

    def test_the_hook_agrees_with_the_band_s_construction_under_estimated_weights(
        self, counting: dict[str, Any]
    ) -> None:
        """``estimated_weight_plugin`` supplies inference, so one split builds the band.

        The hook reads the same status as the construction site, so the repeated fit is refused
        before any learner rather than after every draw.
        """
        frame, arguments = _known_sweep_frame()
        frame = frame.assign(wt=np.random.default_rng(5).uniform(0.5, 1.5, len(frame)))
        arguments = {
            **arguments,
            "weights": "wt",
            "weights_estimated": True,
            "mechanism_law": "target",
        }

        def estimator(repeats: int) -> AdaptiveIPTW:
            return AdaptiveIPTW(
                **counting,
                cross_fit=True,
                n_folds=3,
                repeats=repeats,
                simultaneous=True,
                estimands=["ey0", "ey1"],
                random_state=0,
            )

        one = _quiet(estimator(1), frame, **arguments)
        assert one.inference_status == "estimated_weight_plugin"
        assert supplies_inference(one.inference_status) and one.simultaneous is not None
        assert one.estimator._would_build_band(one.data, ("ey0", "ey1"))
        Counting.calls, CountingRegressor.calls = [], []
        with (
            pytest.raises(CapabilityError, match="central draw's curve"),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            estimator(3).fit(frame, **arguments)
        _no_fits()


# ================================================================ 6. the joint refusals


class TestTheJointObjects:
    """A repeated AdaptiveIPTW fit forms joint objects from its draws, as a repeated TMLE does.

    X148-F7: ``covariance()`` takes the matrix median rule, so its diagonal is each reported
    variance; ``contrast()`` and ``ratio()`` take the median of the draws' own values.
    """

    def test_the_covariance_diagonal_is_each_reported_variance(self, odd: Any) -> None:
        names = ["ey0", "ey1"]
        matrix = odd.covariance(names)
        for k, name in enumerate(names):
            assert matrix[k, k] == pytest.approx(odd[name].variance, rel=1e-12)
        assert matrix[0, 1] == matrix[1, 0]

    def test_a_contrast_and_a_ratio_are_the_medians_of_the_draws(self, odd: Any) -> None:
        draws = [repeat.psi for repeat in odd.repeats]
        differences = [draw["ey1"] - draw["ey0"] for draw in draws]
        ratios = [draw["ey1"] / draw["ey0"] for draw in draws]
        difference = odd.contrast(
            lambda p: p[1] - p[0], ["ey0", "ey1"], gradient=lambda p: np.array([-1.0, 1.0])
        ).psi
        ratio = odd.ratio("ey1", "ey0").psi
        assert difference == pytest.approx(_median_by_hand(differences), rel=1e-12)
        assert ratio == pytest.approx(_median_by_hand(ratios), rel=1e-9)
        # The witness: the function of the medians is another number on these draws.
        assert abs(difference - (odd["ey1"].psi - odd["ey0"].psi)) > 1e-9


# ======================================================================= 7. the record


class TestTheRecord:
    def test_the_result_record_is_draw_zeros(self, odd: Any) -> None:
        record = odd.extra["adaptive_iptw"]
        first = next(iter(odd.repeats[0].fluctuations.values())).record
        assert record.draws == 3
        assert record.epsilon == first.epsilon
        assert record.targeted == first.targeted
        assert first.draws == 1
        assert "the first of 3 cross-fitting draws" in record.describe()
        assert "the first of 3 cross-fitting draws" in str(record.summary(detail="full"))

    def test_each_draw_keeps_its_own_record(self, odd: Any) -> None:
        records = [next(iter(repeat.fluctuations.values())).record for repeat in odd.repeats]
        epsilons = [tuple(np.concatenate(list(r.epsilon.values()))) for r in records]
        assert len(set(epsilons)) == 3
        for record, repeat in zip(records, odd.repeats, strict=True):
            # The arm keys are the arm codes: key "1" is the draw's ``ey1``.
            for key, (point, _) in record.targeted.items():
                assert point == repeat.psi[f"ey{key}"]


# ===================================================================== 8. in-sample


def test_an_in_sample_fit_refuses_repeats_before_any_learner(counting: dict[str, Any]) -> None:
    with pytest.raises(MethodConfigurationError) as raised:
        AdaptiveIPTW(**counting, cross_fit=False, repeats=2, random_state=0)
    assert "cross_fit=False makes no split to draw or repeat" in str(raised.value)
    _no_fits()


# ============================================================= 9. support and 10. clusters


class TestTheSupportKey:
    def test_the_key_carries_the_repeated_splitting(self, odd: Any) -> None:
        key, _ = point_key(odd.estimator, odd.data, tuple(odd.estimates))
        assert key.splitting == ("stacked", "repeated")

    def test_a_known_arm_repeated_fit_is_supported_by_its_study(
        self, pd_frame: pd.DataFrame
    ) -> None:
        """``adaptive-iptw-repeats`` measures the median of draws of the known-mechanism arm fit."""
        # The study's ten folds and an odd number of draws: the row covers no other fold count.
        measured = _quiet(
            _estimator(estimands=list(study.PD_ARM_KEYS), n_folds=10, repeats=5),
            pd_frame,
            **_known(pd_frame),
        )
        for estimate in measured.estimates.values():
            assert estimate.support.label == "supported"
            assert estimate.support.row == "AI.known_arms.targeted.repeated"
            assert estimate.support.evidence == ("adaptive-iptw-repeats",)

    def test_a_weighted_repeated_fit_is_experimental(self) -> None:
        frame = study.draw_frame("wt", 800, 2)
        result = _quiet(
            _estimator(
                estimands=list(study.P_KEYS),
                reduced_outcome_learner=laws.DesignBasisGLM(study.DEGREE["wt"]),
                repeats=3,
            ),
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            weights="obs_weight",
            treatment_probabilities=study.known_mechanism("wt", frame),
            mechanism_law="target",
        )
        for estimate in result.estimates.values():
            assert estimate.support.label == "experimental"


class TestTheClusterFloor:
    """A repeated fit has no measured floor family, so it reads the default floor."""

    @staticmethod
    def _fit(clusters: int) -> Any:
        frame = study.draw_frame("cl", clusters, 1)
        return _quiet(
            _estimator(
                estimands=list(study.P_KEYS),
                reduced_outcome_learner=laws.DesignBasisGLM(study.DEGREE["cl"]),
                n_folds=3,
                repeats=3,
            ),
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            id="cluster",
            treatment_probabilities=study.known_mechanism("cl", frame),
        )

    def test_the_floor_is_the_default(self) -> None:
        result = self._fit(40)
        assert point_interval_floor(result.estimator, result.data) == (
            DEFAULT_POINT_INTERVAL_CLUSTERS
        )
        assert result.inference_status == "influence_curve"


# ============================================================================= refute


def test_a_random_common_cause_refit_repeats_every_draw() -> None:
    """The refit draws the same three splits: a declared mechanism reads no noise column."""
    result = sweep.fit_iptw_repeats_known()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        test = refute(result, estimand="ate", tests=("random_common_cause",)).tests[0]
    assert test.statistic is not None and abs(test.statistic) < 1e-12
    np.testing.assert_allclose(test.values, result["ate"].psi, rtol=0, atol=1e-12)


@pytest.mark.parametrize("rep", [1, 5])
def test_shared_follower_difference(rep: int) -> None:
    from cleverly.inference.influence import _DROPPED_REASON
    from cleverly.interventions import Rule, Static

    i, n, risk, form = 4, 4000, 0.1, "targeted"
    r = np.random.default_rng([3533, n, i])
    S = r.binomial(1, 0.05, n)
    A = r.binomial(1, 0.1, n)
    Y = r.binomial(1, np.where(S, risk, 0.2))
    d = pd.DataFrame({"Y": Y, "A": A, "S": S, "X": r.normal(size=n)})
    g = np.tile([0.9, 0.1], (n, 1))
    kw: dict[str, Any] = {
        "reduced_outcome_learner": laws.DesignBasisGLM(1),
        "simultaneous": False,
        "form": form,
        "random_state": i,
        "cross_fit": True,
        "n_folds": 5,
        "interventions": [
            Static(0, name="never"),
            Rule(lambda w: np.asarray(w["S"]).astype(int), name="d", rule_kind="known"),
            Rule(
                lambda w: (np.asarray(w["S"]) * (np.asarray(w["X"]) > 0)).astype(int),
                name="h",
                rule_kind="known",
            ),
        ],
    }

    f = _quiet(
        AdaptiveIPTW(**kw, repeats=rep),
        d,
        outcome="Y",
        treatment="A",
        covariates=["S", "X"],
        treatment_probabilities=g,
    )

    def difference(fit: Any, prefix: str, reverse: bool = False) -> Any:
        keys = [k for k in fit.estimates if k.startswith(prefix)][-2:]
        return fit.contrast(lambda v: v[0] - v[1], keys[::-1] if reverse else keys)

    a, b = difference(f, "ate"), difference(f, "ey")
    assert a.psi == pytest.approx(b.psi, abs=1e-13, rel=1e-10)
    assert _DROPPED_REASON in a.support.reason and not a._added
    from cleverly.inference import interval_reference
    from cleverly.inference.results import _input_reason

    assert b.reads_skew_t
    assert _input_reason([b]) == _DROPPED_REASON
    assert all(x._added or x._split_added for k, x in f.estimates.items() if k.startswith("ate"))
    assert b.to_dict()["variance_source"] == (
        "hidden_variance" if rep == 1 else "split_hidden_variance"
    )
    for limit in b.ci:
        assert b.wald_test(null=limit).pvalue == pytest.approx(0.05, abs=1e-10)
    if rep == 1:
        end = interval_reference(b, psi=0.04, std_error=0.001)
        assert end.std_error**2 == pytest.approx(1e-6 + b._added, rel=1e-10)
    assert difference(f, "ey", True).std_error == pytest.approx(b.std_error, rel=1e-10)
    if rep == 1:
        assert b._added == pytest.approx(2.3105435402051242e-5, rel=1e-10, abs=1e-13)
    else:
        assert b._split_added and not b._added
        for prefix, item in [("ate", a), ("ey", b)]:
            parts = [
                difference(dataclasses.replace(f, _repeats=(), estimates=draw.estimates), prefix)
                for draw in f._repeats
            ]
            base = np.median([p.variance + (p.psi - item.psi) ** 2 for p in parts])
            complete = np.median([p.variance + p._added + (p.psi - item.psi) ** 2 for p in parts])
            assert item.variance == pytest.approx(
                complete + base * (item.leverage.multiplier - 1 if item.leverage else 0.0),
                rel=1e-10,
                abs=1e-13,
            )

        # T can coincide after the prediction ties merge. Check the records too.
        from unittest.mock import patch

        from cleverly.inference import results

        with patch.object(results, "median_estimates", wraps=results.median_estimates) as pool:
            difference(f, "ey")
        levels = [k for k in f.estimates if k.startswith("ey")][-2:]
        pooled = pool.call_args.args[0]
        for draw, report in zip(f._repeats, pooled, strict=True):
            pair = next(iter(report.values()))._adaptive_pair
            for key, record in zip(levels, pair, strict=True):
                assert record is draw.estimates[key]._adaptive
