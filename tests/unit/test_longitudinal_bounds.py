"""The longitudinal cumulative bound ``g_bounds="auto"`` and the status it can withhold.

``"auto"`` resolves to ``(min(0.01, 5 / (sqrt(n) log n)), 1)`` at the Kish effective size of
the whole panel, once per fit, and every later use reads that pair. An ``LTMLE`` or ``SDR``
estimate whose bound clips more than 5% of a scored node's rows, or which under ``"auto"``
admits a cumulative probability below 0.01 while a few rows carry its influence curve, takes
``"truncated_cumulative_plugin"``.

Exact-law checks cannot see a bound that moves nothing at the truth, so each witness below
runs beside the mutants it must catch: each mutant is applied to the library (or fed to the
witness in place of the real value) and the witness must then fail.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._support import truncation_reason
from cleverly.exceptions import CapabilityError, PositivityWarning
from cleverly.longitudinal import LTMLE, SDR
from cleverly.longitudinal import estimator as longitudinal_estimator
from cleverly.msm import MSM
from cleverly.utils.bounds import CUMULATIVE_BOUND_CAP, resolve_cumulative_g_bounds

TRUNCATED = "truncated_cumulative_plugin"
ALWAYS, NEVER = "ey_regimen[always]", "ey_regimen[never]"
CONTRAST = "ate_regimen[never vs always]"
COLUMNS = {"outcome": "Y", "treatment": ["A1"], "baseline": ["W"]}


def _rate(n: float) -> float:
    return 5.0 / (math.sqrt(n) * math.log(n))


def _law(
    n: int,
    *,
    share: float,
    treated: tuple[float, float],
    mean: tuple[float, float] = (0.6, 0.4),
    seed: int = 0,
) -> pd.DataFrame:
    """One baseline cell indicator ``W``, one treatment node and a binary outcome.

    ``treated`` is ``P(A = 1 | W = 1)`` and ``P(A = 1 | W = 0)``, so the cumulative
    probability of ``always`` is the first on the ``W = 1`` cell. ``mean`` is
    ``P(Y = 1 | A = 1, W)`` on the two cells; ``P(Y = 1 | A = 0) = 0.3``.
    """
    rng = np.random.default_rng(seed)
    w = rng.binomial(1, share, n)
    a = rng.binomial(1, np.where(w == 1, treated[0], treated[1]))
    y = rng.binomial(1, np.where(a == 1, np.where(w == 1, mean[0], mean[1]), 0.3))
    return pd.DataFrame({"W": w.astype(float), "A1": a, "Y": y})


def _fit(
    frame: pd.DataFrame,
    g_bounds: Any = "auto",
    *,
    method: type = LTMLE,
    outcome_learner: Any = None,
    fit_kwargs: dict[str, Any] | None = None,
    **settings: Any,
) -> Any:
    settings.setdefault("n_folds", 1)
    estimator = method(
        {"always": 1, "never": 0},
        random_state=0,
        g_bounds=g_bounds,
        outcome_learner=outcome_learner or LogisticRegression(C=1e6, max_iter=1000),
        treatment_learner=LogisticRegression(C=1e6, max_iter=1000),
        **settings,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, **COLUMNS, **(fit_kwargs or {}))


def _statuses(result: Any) -> dict[str, str]:
    return {name: estimate.inference for name, estimate in result.estimates.items()}


@pytest.fixture
def mutate(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str, Any], None]]:
    """Set an attribute of the longitudinal estimator module for one test."""

    def apply(name: str, value: Any) -> None:
        monkeypatch.setattr(longitudinal_estimator, name, value)

    yield apply


def _resolver(lower: Callable[[float], float]) -> Callable[..., tuple[float, float]]:
    """A mutant of :func:`resolve_cumulative_g_bounds` whose ``"auto"`` lower limit is ``lower``."""

    def resolve(spec: Any, n: float | None = None) -> tuple[float, float]:
        if isinstance(spec, str):
            assert n is not None
            return (lower(n), 1.0)
        return resolve_cumulative_g_bounds(spec, n)

    return resolve


# ---------------------------------------------------------------- the rule itself


def _check_rate_at_32000(resolve: Callable[..., tuple[float, float]]) -> None:
    lower, upper = resolve("auto", 32_000)
    assert lower == pytest.approx(_rate(32_000), rel=1e-12)
    assert lower < CUMULATIVE_BOUND_CAP
    assert upper == 1.0


def _check_capped_to_3702(resolve: Callable[..., tuple[float, float]]) -> None:
    for n in (500, 2_000, 3_702):
        assert resolve("auto", n) == (0.01, 1.0)


RATE_MUTANTS = {
    "the cap alone": lambda n: 0.01,
    "log10 for the natural log": lambda n: min(0.01, 5.0 / (math.sqrt(n) * math.log10(n))),
}

CAP_MUTANTS = {"max for min": lambda n: max(0.01, _rate(n))}


class TestRule:
    def test_the_rate_applies_above_the_cap(self) -> None:
        """at 32,000 units the bound is the rate, below the studied 0.01."""
        _check_rate_at_32000(resolve_cumulative_g_bounds)

    @pytest.mark.parametrize("mutant", list(RATE_MUTANTS))
    def test_the_rate_witness_catches(self, mutant: str) -> None:
        with pytest.raises(AssertionError):
            _check_rate_at_32000(_resolver(RATE_MUTANTS[mutant]))

    def test_the_cap_binds_up_to_3702(self) -> None:
        """below the crossing the rule is exactly R ``ltmle``'s ``c(0.01, 1)``."""
        _check_capped_to_3702(resolve_cumulative_g_bounds)
        assert _rate(3_702) > 0.01 > _rate(3_703)

    @pytest.mark.parametrize("mutant", list(CAP_MUTANTS))
    def test_the_cap_witness_catches(self, mutant: str) -> None:
        with pytest.raises(AssertionError):
            _check_capped_to_3702(_resolver(CAP_MUTANTS[mutant]))

    def test_a_default_fit_below_the_crossing_is_the_fixed_fit(self) -> None:
        """at 2,000 units ``"auto"`` and ``(0.01, 1)`` give one estimate, SE and status."""
        frame = _law(2_000, share=0.5, treated=(0.05, 0.5), seed=4)
        auto, fixed = _fit(frame), _fit(frame, (0.01, 1.0))
        assert auto.config.g_bounds == fixed.config.g_bounds == (0.01, 1.0)
        assert auto.config.g_bounds_spec == "auto"
        for name, estimate in auto.estimates.items():
            other = fixed.estimates[name]
            assert estimate.psi == other.psi
            assert estimate.plugin_std_error == other.plugin_std_error
            assert estimate.inference == other.inference


# ------------------------------------------------- the bound moves the estimate

#: ``P(A = 1 | W = 1)`` on the one-node law, above the rate at 20,000 units (0.00357) and below
#: the cap, so ``"auto"`` clips nothing and ``(0.01, 1)`` clips the whole ``W = 1`` cell.
SMALL_G = 0.006
GAP_MEAN = (0.95, 0.05)


def _w3_gap(bound: float) -> float:
    """``psi(g_b) - psi_0`` on the one-node law, from the population score of the targeted fit.

    The outcome learner is intercept-only, so ``Q^*`` is ``expit(c + eps)`` on every row and
    the logistic step solves ``E[g_0 / g_b (m - expit(c + eps))] = 0`` with weight
    ``A / g_b``. A bound that moves no ``g_0`` returns ``psi_0`` exactly.
    """
    g0 = np.array([SMALL_G, 0.5])
    gb = np.maximum(g0, bound)
    m = np.array(GAP_MEAN)
    c = logit(0.5 * (SMALL_G * m[0] + 0.994 * 0.3) + 0.5 * (0.5 * m[1] + 0.5 * 0.3))

    def score(eps: float) -> float:
        return float(np.sum(0.5 * g0 / gb * (m - expit(c + eps))))

    eps = brentq(score, -20.0, 20.0)
    return float(expit(c + eps)) - float(np.mean(m))


@pytest.fixture(scope="module")
def w3_frame() -> pd.DataFrame:
    return _law(20_000, share=0.5, treated=(SMALL_G, 0.5), mean=GAP_MEAN, seed=1)


def _w3(frame: pd.DataFrame, g_bounds: Any) -> Any:
    return _fit(frame, g_bounds, outcome_learner=DummyClassifier(strategy="prior"))


def _check_w3(auto: Any, unbounded: Any, fixed: Any) -> None:
    assert auto.config.g_bounds[0] == pytest.approx(_rate(20_000))
    assert abs(auto.psi(ALWAYS) - unbounded.psi(ALWAYS)) < 1e-10
    gap = _w3_gap(0.01)
    se = fixed.estimates[ALWAYS].plugin_std_error
    assert abs((fixed.psi(ALWAYS) - auto.psi(ALWAYS)) - gap) < 4.0 * se


GAP_MUTANTS = {
    "the cap alone": lambda n: 0.01,
    "max for min": lambda n: max(0.01, _rate(n)),
}


class TestBoundMovesTheEstimate:
    def test_the_rate_removes_the_gap_the_fixed_bound_leaves(self, w3_frame: pd.DataFrame) -> None:
        """``"auto"`` clips nothing; ``(0.01, 1)`` moves the estimate by the analytic gap."""
        assert abs(_w3_gap(0.01)) > 0.1
        assert _w3_gap(_rate(20_000)) == pytest.approx(0.0, abs=1e-12)
        _check_w3(_w3(w3_frame, "auto"), _w3(w3_frame, (1e-8, 1.0)), _w3(w3_frame, (0.01, 1.0)))

    @pytest.mark.parametrize("mutant", list(GAP_MUTANTS))
    def test_the_gap_witness_catches(
        self, w3_frame: pd.DataFrame, mutate: Callable[[str, Any], None], mutant: str
    ) -> None:
        unbounded, fixed = _w3(w3_frame, (1e-8, 1.0)), _w3(w3_frame, (0.01, 1.0))
        mutate("resolve_cumulative_g_bounds", _resolver(GAP_MUTANTS[mutant]))
        with pytest.raises(AssertionError):
            _check_w3(_w3(w3_frame, "auto"), unbounded, fixed)


# ------------------------------------------------------- which n the rule reads


def _weighted(n: int, seed: int) -> pd.DataFrame:
    frame = _law(n, share=0.5, treated=(0.4, 0.5), seed=seed)
    frame["w"] = np.random.default_rng(seed + 100).lognormal(0.0, 1.0, n)
    return frame


def _check_kish(bound: tuple[float, float], effective_n: float, rows: int) -> None:
    assert effective_n < 0.5 * rows
    assert bound == resolve_cumulative_g_bounds("auto", effective_n)
    assert bound[0] > _rate(rows)


def _check_full_n(bound: tuple[float, float], rows: int) -> None:
    assert bound == resolve_cumulative_g_bounds("auto", rows)


def _resolve_at(size: Callable[[Any, Any], float]) -> Callable[[Any, Any], tuple[float, float]]:
    """A mutant of ``_SequentialEstimator._cumulative_bounds`` that resolves at ``size``."""

    def bounds(self: Any, data: Any) -> tuple[float, float]:
        return longitudinal_estimator.resolve_cumulative_g_bounds(self.g_bounds, size(self, data))

    return bounds


class TestEffectiveSize:
    @pytest.fixture(scope="class")
    def weighted(self) -> Any:
        return _fit(_weighted(20_000, 6), fit_kwargs={"weights": "w"})

    def test_a_weighted_fit_resolves_at_the_kish_size(self, weighted: Any) -> None:
        _check_kish(weighted.config.g_bounds, weighted.data.effective_n, weighted.n)

    def test_the_kish_witness_catches_the_row_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The mutant: the library resolves ``"auto"`` at the row count."""
        monkeypatch.setattr(
            longitudinal_estimator._SequentialEstimator,
            "_cumulative_bounds",
            _resolve_at(lambda self, data: float(data.n)),
        )
        result = _fit(_weighted(20_000, 6), fit_kwargs={"weights": "w"})
        with pytest.raises(AssertionError):
            _check_kish(result.config.g_bounds, result.data.effective_n, result.n)

    @pytest.fixture(scope="class")
    def crossfit_frame(self) -> pd.DataFrame:
        return _law(20_000, share=0.5, treated=(0.4, 0.5), seed=7)

    def test_a_cross_fitted_fit_resolves_at_the_full_size(
        self, crossfit_frame: pd.DataFrame
    ) -> None:
        result = _fit(crossfit_frame, n_folds=5)
        _check_full_n(result.config.g_bounds, 20_000)

    def test_the_full_size_witness_catches_a_fold_size(
        self, crossfit_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutant: the library resolves at the training size of one of the five folds."""
        monkeypatch.setattr(
            longitudinal_estimator._SequentialEstimator,
            "_cumulative_bounds",
            _resolve_at(lambda self, data: data.n * (self.n_folds - 1) / self.n_folds),
        )
        result = _fit(crossfit_frame, n_folds=5)
        with pytest.raises(AssertionError):
            _check_full_n(result.config.g_bounds, 20_000)


# ------------------------------------------------------------- the frozen pair


def _ignore_the_frozen_pair(self: Any, data: Any) -> tuple[float, float]:
    """The mutant: every fit resolves ``"auto"`` again at its own effective size."""
    return longitudinal_estimator.resolve_cumulative_g_bounds(self.g_bounds, data.effective_n)


class TestFrozenPair:
    @pytest.fixture(scope="class")
    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame = _law(8_000, share=0.5, treated=(0.4, 0.5), seed=8)
        return frame, frame.iloc[:5_000].reset_index(drop=True)

    def _check_refit(self, frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
        parent = _fit(frames[0])
        subsample = _fit(frames[1], (0.5, 1.0)).data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = parent.estimator.refit(subsample)
        assert parent.config.g_bounds == resolve_cumulative_g_bounds("auto", 8_000)
        assert refit.config.g_bounds == parent.config.g_bounds
        assert refit.config.g_bounds_spec == "auto"

    def test_a_refit_reads_the_parent_pair(self, frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
        # The two sizes resolve to different pairs, so a re-resolution would show.
        assert _rate(5_000) != _rate(8_000)
        self._check_refit(frames)

    def test_the_refit_witness_catches_a_re_resolution(
        self, frames: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            longitudinal_estimator._SequentialEstimator,
            "_cumulative_bounds",
            _ignore_the_frozen_pair,
        )
        with pytest.raises(AssertionError):
            self._check_refit(frames)

    def _check_bootstrap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sizes: list[float | None] = []

        def spy(spec: Any, n: float | None = None) -> tuple[float, float]:
            if isinstance(spec, str):
                sizes.append(n)
            return resolve_cumulative_g_bounds(spec, n)

        monkeypatch.setattr(longitudinal_estimator, "resolve_cumulative_g_bounds", spy)
        result = _fit(
            _weighted(3_000, 9),
            n_bootstrap=3,
            bootstrap_resampling="iid",
            fit_kwargs={"weights": "w"},
        )
        assert result.bootstrap is not None
        assert sizes
        assert set(sizes) == {result.data.effective_n}

    def test_bootstrap_replicates_read_the_parent_pair(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A weighted iid resample changes the Kish size, so a replicate that resolved shows."""
        self._check_bootstrap(monkeypatch)

    def test_the_bootstrap_witness_catches_a_re_resolution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            longitudinal_estimator._SequentialEstimator,
            "_cumulative_bounds",
            _ignore_the_frozen_pair,
        )
        with pytest.raises(AssertionError):
            self._check_bootstrap(monkeypatch)

    @staticmethod
    def _check_curve(result: Any) -> None:
        """The template holds the fitted pair, and a grid ``"auto"`` replays as the fit."""
        assert result.estimator._frozen_g_bounds == result.config.g_bounds
        assert result.estimator.g_bounds == "auto"
        curve = result.diagnostics.truncation_curve(["auto", 0.05]).to_frame()
        fitted = curve[curve["is_fitted_bound"]]
        assert len(fitted) == len(result.estimates)
        assert (fitted["delta_from_fitted"] == 0.0).all()

    def test_the_truncation_curve_replays_the_fitted_pair(
        self, frames: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """The curve's preflight reproduces every estimate at the frozen pair before its grid."""
        self._check_curve(_fit(frames[0]))

    def test_the_curve_witness_catches_a_template_without_the_pair(
        self, frames: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            longitudinal_estimator._SequentialEstimator,
            "_frozen_template",
            lambda self, bounds: self._refit_template(),
        )
        with pytest.raises(AssertionError):
            self._check_curve(_fit(frames[0]))

    def test_a_refit_curve_reads_auto_as_the_kept_pair(
        self, frames: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """On a refit at 5,000 units that kept the 8,000-unit pair, grid ``"auto"`` is that pair."""
        parent = _fit(frames[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = parent.estimator.refit(_fit(frames[1], (0.5, 1.0)).data)
        assert refit.config.g_bounds == parent.config.g_bounds
        assert refit.data.effective_n == 5_000
        self._check_curve(refit)

    @staticmethod
    def _check_fresh_fit(frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
        parent = _fit(frames[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fresh = parent.estimator.fit(frames[1], **COLUMNS)
            refit = parent.estimator.refit(fresh.data)
        assert fresh.config.g_bounds == resolve_cumulative_g_bounds("auto", 5_000)
        assert refit.config.g_bounds == parent.config.g_bounds

    def test_a_fresh_fit_of_the_template_resolves_again(
        self, frames: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """``result.estimator.fit`` on new rows resolves there, and leaves the template's pair."""
        self._check_fresh_fit(frames)

    def test_the_fresh_fit_witness_catches_a_template_that_keeps_the_pair(
        self, frames: tuple[pd.DataFrame, pd.DataFrame], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def keeping(self: Any, bounds: tuple[float, float]) -> Any:
            template = self._refit_template()
            template._frozen_g_bounds, template._keeps_frozen_g_bounds = bounds, True
            return template

        monkeypatch.setattr(
            longitudinal_estimator._SequentialEstimator, "_frozen_template", keeping
        )
        with pytest.raises(AssertionError):
            self._check_fresh_fit(frames)


# ------------------------------------------------------------------- the status


def _clip_frame(share: float) -> pd.DataFrame:
    """``never`` has cumulative probability 0.15 on the ``W = 1`` cell, below a 0.25 bound."""
    return _law(4_000, share=share, treated=(0.85, 0.5), seed=3)


#: The ``W = 1`` share that puts about 10% and about 1% of ``never``'s followers on that cell.
TEN_PERCENT, ONE_PERCENT = 0.27, 0.033


def _check_clip(ten: dict[str, str], one: dict[str, str]) -> None:
    assert ten == {ALWAYS: "influence_curve", NEVER: TRUNCATED, CONTRAST: TRUNCATED}
    assert set(one.values()) == {"influence_curve"}


class TestClippedShare:
    @pytest.fixture(scope="class")
    def shares(self) -> dict[float, Any]:
        return {share: _clip_frame(share) for share in (TEN_PERCENT, ONE_PERCENT)}

    @pytest.mark.parametrize("method", [LTMLE, SDR])
    def test_a_bound_that_clips_withholds_the_interval(
        self, shares: dict[float, Any], method: type
    ) -> None:
        """a 10% clip share withholds ``never`` and the contrast; 1% withholds none."""
        ten = _fit(shares[TEN_PERCENT], (0.25, 1.0), method=method)
        one = _fit(shares[ONE_PERCENT], (0.25, 1.0), method=method)
        frame = ten.diagnostics.support().to_frame().set_index("regimen")["share_truncated"]
        assert 0.05 < frame["never"] < 0.2
        assert frame["always"] == 0.0
        _check_clip(_statuses(ten), _statuses(one))
        derived = ten.contrast(lambda x: x[0] - x[1], [NEVER, ALWAYS], name="d")
        assert derived.inference == TRUNCATED
        assert ten.estimates[NEVER].plugin_std_error > 0.0

    @pytest.mark.parametrize("threshold", [0.0, 1.0])
    def test_the_clip_witness_catches_a_moved_threshold(
        self,
        shares: dict[float, Any],
        mutate: Callable[[str, Any], None],
        threshold: float,
    ) -> None:
        mutate("_TRUNCATION_WARN_FRACTION", threshold)
        ten = _fit(shares[TEN_PERCENT], (0.25, 1.0))
        one = _fit(shares[ONE_PERCENT], (0.25, 1.0))
        with pytest.raises(AssertionError):
            _check_clip(_statuses(ten), _statuses(one))


def _msm_truncation_warnings(frame: pd.DataFrame) -> list[str]:
    """The truncation warnings of an ``LTMLE`` working-model fit at a bound that clips."""
    estimator = LTMLE(
        {"always": 1, "never": 0},
        msm=MSM(
            lambda label, horizon, base: np.column_stack(
                [np.ones(len(base)), np.full(len(base), float(label == "always"))]
            ),
            terms=("(intercept)", "always"),
            design_kind="known",
        ),
        n_folds=1,
        random_state=0,
        g_bounds=(0.25, 1.0),
        outcome_learner=LogisticRegression(C=1e6, max_iter=1000),
        treatment_learner=LogisticRegression(C=1e6, max_iter=1000),
        simultaneous=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = estimator.fit(frame, **COLUMNS)
    assert TRUNCATED not in _statuses(result).values()
    return [
        str(item.message)
        for item in caught
        if issubclass(item.category, PositivityWarning)
        and str(item.message).startswith("Cumulative mechanism truncation")
    ]


def _check_msm_warning(messages: list[str]) -> None:
    assert len(messages) == 1
    assert "never at t=1" in messages[0]
    assert TRUNCATED not in messages[0]


def _mode_ignoring_msm(self: Any) -> str:
    """The mutant: the truncation mode before an MSM fit was taken out of the status."""
    engine = getattr(self, "_support_engine", (self._estimator,))[0]
    if engine not in longitudinal_estimator._TRUNCATION_ESTIMATORS:
        return "off"
    return "auto" if isinstance(self.g_bounds, str) else "fixed"


class TestWorkingModel:
    """A working-model fit takes no truncation status, so its warning announces none."""

    def test_an_msm_fit_that_clips_warns_without_the_status(self) -> None:
        _check_msm_warning(_msm_truncation_warnings(_clip_frame(TEN_PERCENT)))

    def test_the_msm_witness_catches_a_mode_that_ignores_the_msm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            longitudinal_estimator._SequentialEstimator, "_truncation_mode", _mode_ignoring_msm
        )
        with pytest.raises(AssertionError):
            _check_msm_warning(_msm_truncation_warnings(_clip_frame(TEN_PERCENT)))


def _outlier_frame() -> pd.DataFrame:
    """Every cumulative probability near one half, and three outcomes that carry the curve."""
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {
            "W": rng.binomial(1, 0.5, 4_000).astype(float),
            "A1": rng.binomial(1, 0.5, 4_000),
            "Y": rng.normal(size=4_000),
        }
    )
    frame.loc[:2, "Y"] += 400.0
    return frame


def _outlier_fit() -> Any:
    return _fit(_outlier_frame(), outcome_learner=LinearRegression(), q_bounds=(-10.0, 410.0))


class TestSparseAdmittedWeights:
    @pytest.fixture(scope="class")
    def sparse(self, w3_frame: pd.DataFrame) -> pd.DataFrame:
        return w3_frame

    def test_auto_withholds_a_sparse_curve_that_admits_a_small_probability(
        self, sparse: pd.DataFrame
    ) -> None:
        """``"auto"`` admits 0.006 on 60 rows, and those rows carry the curve."""
        result = _fit(sparse)
        assert result.config.g_bounds[0] < SMALL_G
        assert _statuses(result) == {
            ALWAYS: TRUNCATED,
            NEVER: "influence_curve",
            CONTRAST: TRUNCATED,
        }

    def test_sdr_withholds_the_same_sparse_curve(self, sparse: pd.DataFrame) -> None:
        result = _fit(sparse, method=SDR)
        assert _statuses(result) == {
            ALWAYS: TRUNCATED,
            NEVER: "influence_curve",
            CONTRAST: TRUNCATED,
        }

    def test_an_explicit_bound_does_not_read_the_sparse_condition(
        self, sparse: pd.DataFrame
    ) -> None:
        """The same weights under an explicit bound that clips nothing keep the interval."""
        assert set(_statuses(_fit(sparse, (1e-8, 1.0))).values()) == {"influence_curve"}

    def test_the_explicit_bound_witness_catches_fixed_read_as_auto(
        self, sparse: pd.DataFrame, mutate: Callable[[str, Any], None]
    ) -> None:
        shipped = longitudinal_estimator._truncation_status

        def as_auto(*args: Any, truncation: str, **kwargs: Any) -> Any:
            mode = "auto" if truncation == "fixed" else truncation
            return shipped(*args, truncation=mode, **kwargs)

        mutate("_truncation_status", as_auto)
        with pytest.raises(AssertionError):
            assert set(_statuses(_fit(sparse, (1e-8, 1.0))).values()) == {"influence_curve"}

    def test_auto_keeps_a_curve_many_rows_carry(self) -> None:
        """Admitted 0.009 on about 270 rows: the curve's variance is not sparse."""
        frame = _law(60_000, share=0.5, treated=(0.009, 0.5), seed=2)
        result = _fit(frame)
        assert result.config.g_bounds[0] < 0.009
        assert set(_statuses(result).values()) == {"influence_curve"}

    def test_the_sparse_witness_catches_a_dropped_sparse_condition(
        self, mutate: Callable[[str, Any], None]
    ) -> None:
        mutate("SPARSE_INFLUENCE_THRESHOLD", 0.0)
        frame = _law(60_000, share=0.5, treated=(0.009, 0.5), seed=2)
        assert TRUNCATED in _statuses(_fit(frame)).values()

    def test_auto_keeps_a_sparse_curve_that_admits_no_small_probability(self) -> None:
        """Three outliers carry the curve, but every admitted probability is near one half."""
        assert set(_statuses(_outlier_fit()).values()) == {"influence_curve"}

    def test_the_scope_witness_catches_a_dropped_admitted_scope(
        self, mutate: Callable[[str, Any], None]
    ) -> None:
        mutate("CUMULATIVE_BOUND_CAP", 1.0)
        with pytest.raises(AssertionError):
            assert set(_statuses(_outlier_fit()).values()) == {"influence_curve"}

    def test_a_truncation_curve_replays_the_sparse_status_at_the_fitted_pair(
        self, sparse: pd.DataFrame
    ) -> None:
        """The replay at the fitted pair reads the condition, so it reproduces the status."""
        result = _fit(sparse)
        lower = result.config.g_bounds[0]
        curve = result.diagnostics.truncation_curve([lower, 0.01]).to_frame()
        fitted = curve[curve["is_fitted_bound"]]
        assert len(fitted) == len(result.estimates)
        assert (fitted["delta_from_fitted"] == 0.0).all()

    def test_the_replay_witness_catches_a_replay_read_as_fixed(
        self, sparse: pd.DataFrame, mutate: Callable[[str, Any], None]
    ) -> None:
        result = _fit(sparse)
        mutate("_replay_truncation_mode", lambda *_: "fixed")
        with pytest.raises(CapabilityError, match="fitted_bound_mismatch"):
            result.diagnostics.truncation_curve([0.01])


# ------------------------------------------------------------ the support label


class TestSupportLabel:
    def test_the_default_is_never_narrower_than_the_studied_bound(self) -> None:
        """At 32,000 units ``"auto"`` is wider than the studied ``(0.01, 1)``; ``(0.02, 1)`` not."""
        auto = resolve_cumulative_g_bounds("auto", 32_000)
        assert truncation_reason([(auto, False)], None, longitudinal=True) is None
        assert truncation_reason([((0.02, 1.0), False)], None, longitudinal=True) is not None

    def test_the_estimator_resolves_the_label_bound_at_the_panel_size(self) -> None:
        data = _fit(_law(32_000, share=0.5, treated=(0.4, 0.5), seed=10), (0.5, 1.0)).data
        bound = LTMLE({"always": 1})._cumulative_bounds(data)
        assert bound == resolve_cumulative_g_bounds("auto", 32_000)
        assert truncation_reason([(bound, False)], None, longitudinal=True) is None
