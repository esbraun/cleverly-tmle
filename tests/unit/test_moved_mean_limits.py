r"""The limits of an omitted-variable bound of a bounded mean.

The end of such a bound is :math:`\hat\psi \mp \hat b`, a mean moved by a bias term, so its
sampling error does not shrink near the edge of ``(0, 1)`` and it can lie past that edge. The
limit joins the estimate's own range-logit limit with a log-scale limit of the bias term
(:func:`~cleverly.sensitivity._limits.moved_mean_half_width`). A read of the logit scale at the
moved end covered 0.87 where 0.95 is stated.

:func:`by_hand` writes the rule again from its parts, with one switch for each part, and never
calls the package. Each mutation control flips a switch and must miss the package's value.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit, logit
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.sensitivity._limits as limits_module
import cleverly.sensitivity.omitted_variable as ov
from cleverly.estimators import TMLE
from cleverly.inference import make_estimate
from cleverly.inference.cluster import influence_variance
from cleverly.sensitivity._limits import bound_limits, moved_mean_half_width
from tests.unit import test_omitted_variable_fold_limits as fold_fits
from tests.unit import test_rule_widened_interval as widened_fits

LEVEL = 0.95
ROWS = 400
OWN, UNIT = 0.021, 0.034


def _curves(correlation: float, n: int = ROWS) -> tuple[np.ndarray, np.ndarray]:
    """Two centred curves with mean-square ``n`` times 1 and this exact correlation."""
    first = np.tile([1.0, -1.0], n // 2)
    second = np.repeat([1.0, -1.0], n // 2)
    return (
        first * math.sqrt(n),
        (correlation * first + math.sqrt(1.0 - correlation**2) * second) * math.sqrt(n),
    )


def _estimate(psi: float, std_error: float = OWN, n: int = ROWS) -> Any:
    curve = _curves(0.0, n)[0] * std_error
    estimate = make_estimate(
        "ey1",
        psi,
        curve,
        n=n,
        rule_widened=False,
        scale="level",
        bounds=(0.0, 1.0),
        outcome_family="binomial",
    )
    assert estimate.interval_scale == "range_logit"
    return estimate


def by_hand(
    psi: float,
    bias: float,
    correlation: float,
    end: int,
    side: int,
    *,
    own: float = OWN,
    unit: float = UNIT,
    level: float = LEVEL,
    margin: float = 0.0,
    sign: float = 1.0,
    logit_at_end: bool = False,
    swap_own: bool = False,
    symmetric: bool = False,
    swap_bias: bool = False,
    margin_inside: bool = False,
) -> float:
    """The half-width, written from section 2 of the X326 plan."""
    z = stats.norm.ppf(level)
    at = psi + end * bias if logit_at_end else psi
    toward = -side if swap_own else side
    slope = 1.0 / (at * (1.0 - at))

    def distance(extra: float) -> float:
        return abs(float(expit(logit(at) + toward * (z * own + extra) * slope)) - at)

    d = distance(0.0)
    allowance = distance(margin) - d
    if margin_inside:
        d, allowance = d + allowance, 0.0
    outer = (side == end) != swap_bias
    q = bias * (math.exp(z * unit / bias) - 1) if outer else bias * (1 - math.exp(-z * unit / bias))
    if symmetric:
        q = z * unit
    # The end is psi + end * b, so the correlation of the two parts is that of psi and -end * b.
    r = sign * -end * correlation
    return math.sqrt(max(0.0, d**2 + q**2 - 2 * r * d * q)) + allowance


def shipped(
    psi: float, bias: float, correlation: float, end: int, side: int, margin: float = 0.0
) -> float:
    variance = OWN**2 + UNIT**2 + 2 * end * correlation * OWN * UNIT
    return moved_mean_half_width(
        _estimate(psi),
        level=LEVEL,
        std_error=OWN,
        bias=bias,
        bias_std_error=UNIT,
        end_std_error=math.sqrt(variance),
        end=float(end),
        side=float(side),
        margin=margin,
    )


#: The estimate, the bias and the end: ends at 0.5, 0.95, 1.05 and -0.02.
ENDS = ((0.62, 0.12, -1), (0.70, 0.25, 1), (0.70, 0.35, 1), (0.18, 0.20, -1))
CORRELATION = 0.4


class TestTheClosedForm:
    @pytest.mark.parametrize(("psi", "bias", "end"), ENDS)
    @pytest.mark.parametrize("outward", [1, -1])
    @pytest.mark.parametrize("correlation", [CORRELATION, -0.6, 0.0])
    def test_the_half_width_is_the_rule(
        self, psi: float, bias: float, end: int, outward: int, correlation: float
    ) -> None:
        side = outward * end
        assert shipped(psi, bias, correlation, end, side) == pytest.approx(
            by_hand(psi, bias, correlation, end, side), rel=1e-10
        )

    def test_two_values_worked_by_hand(self) -> None:
        """The numbers of the first end, so that ``by_hand`` is not its own witness.

        ``z = 1.644854``. ``logit(0.62) = 0.489548`` and the slope is ``4.244482``, so the lower
        limit of the estimate is ``expit(0.342937) = 0.584904`` and ``d = 0.035096``. The bias term
        gives ``q = 0.12 (exp(0.466042) - 1) = 0.071241``. With ``r = 0.4`` the root is
        ``sqrt(0.0012317 + 0.0050753 - 0.0020002) = 0.065626``.
        """
        assert shipped(0.62, 0.12, 0.4, -1, -1) == pytest.approx(0.065626, abs=2e-6)
        z = 1.6448536
        assert 0.62 - 1 / (1 + math.exp(-(0.489548 - z * 0.021 * 4.244482))) == pytest.approx(
            0.035096, abs=2e-6
        )

    @pytest.mark.parametrize(
        "mutation",
        [
            {"sign": 0.0},
            {"sign": -1.0},
            {"swap_own": True},
            {"symmetric": True},
            {"swap_bias": True},
        ],
        ids=lambda options: next(iter(options)) + str(next(iter(options.values()))),
    )
    @pytest.mark.parametrize(("psi", "bias", "end"), ENDS)
    @pytest.mark.parametrize("outward", [1, -1])
    def test_each_mutation_misses_it(
        self, psi: float, bias: float, end: int, outward: int, mutation: dict[str, Any]
    ) -> None:
        side = outward * end
        mutated = by_hand(psi, bias, CORRELATION, end, side, **mutation)
        assert abs(shipped(psi, bias, CORRELATION, end, side) - mutated) > 1e-4

    @pytest.mark.parametrize(("psi", "bias", "end"), [(0.70, 0.25, 1), (0.25, 0.20, -1)])
    def test_the_logit_at_the_end_misses_it(self, psi: float, bias: float, end: int) -> None:
        mutated = by_hand(psi, bias, CORRELATION, end, end, logit_at_end=True)
        assert abs(shipped(psi, bias, CORRELATION, end, end) - mutated) > 1e-4

    @pytest.mark.parametrize(("psi", "bias", "end"), ENDS)
    def test_the_margin_is_added_outside_the_root(self, psi: float, bias: float, end: int) -> None:
        margin = 0.004
        with_margin = shipped(psi, bias, CORRELATION, end, end, margin)
        plain = shipped(psi, bias, CORRELATION, end, end)
        read = [
            bound_limits(_estimate(psi), level=LEVEL, sided="one", std_error=OWN, margin=extra)
            for extra in (0.0, margin)
        ]
        widths = [r.lower_half_width if end < 0 else r.upper_half_width for r in read]
        assert widths[1] - widths[0] > 1e-3
        assert with_margin - plain == pytest.approx(widths[1] - widths[0], abs=1e-12)
        assert with_margin == pytest.approx(
            by_hand(psi, bias, CORRELATION, end, end, margin=margin), rel=1e-10
        )
        inside = by_hand(psi, bias, CORRELATION, end, end, margin=margin, margin_inside=True)
        assert abs(with_margin - inside) > 1e-4

    @pytest.mark.parametrize(("bias", "bias_std_error"), [(0.0, 0.0), (0.0, 0.01), (0.2, 0.0)])
    @pytest.mark.parametrize("side", [-1.0, 1.0])
    def test_no_bias_term_or_no_error_in_it_gives_the_estimates_own_limit(
        self, bias: float, bias_std_error: float, side: float
    ) -> None:
        estimate = _estimate(0.08)
        own = bound_limits(estimate, level=LEVEL, sided="one", std_error=OWN)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            half = moved_mean_half_width(
                estimate,
                level=LEVEL,
                std_error=OWN,
                bias=bias,
                bias_std_error=bias_std_error,
                end_std_error=OWN,
                end=-1.0,
                side=side,
            )
        assert half == (own.lower_half_width if side < 0 else own.upper_half_width)

    @pytest.mark.parametrize("relative", [0.3, 0.6, 0.62, 3.6, 300.0, 1e6])
    @pytest.mark.parametrize("bias", [1e-3, 0.02])
    def test_a_poorly_estimated_bias_term_does_not_blow_up_the_limit(
        self, relative: float, bias: float
    ) -> None:
        """Past ``z`` relative errors of 1 the log-scale distance goes on along its tangent.

        Its exponential does not depend on the strength, so a bias scale near zero with a large
        error put a limit of a mean near .35 at -9.4 at the default strengths.
        """
        z, error = stats.norm.ppf(LEVEL), relative * bias
        half = moved_mean_half_width(
            _estimate(0.4),
            level=LEVEL,
            std_error=OWN,
            bias=bias,
            bias_std_error=error,
            end_std_error=math.hypot(OWN, error),
            end=-1.0,
            side=-1.0,
        )
        d = bound_limits(_estimate(0.4), level=LEVEL, sided="one", std_error=OWN).lower_half_width
        scaled = z * relative
        q = bias * (math.expm1(scaled) if scaled <= 1.0 else math.e * scaled - 1.0)
        assert half == pytest.approx(math.hypot(d, q), rel=1e-12)
        assert half <= math.hypot(d, math.e * z * error)

    def test_the_tangent_meets_the_exponential(self) -> None:
        below, at, above = (
            limits_module._log_scale_distance(x) for x in (1.0 - 1e-6, 1.0, 1.0 + 1e-6)
        )
        assert at == math.expm1(1.0)
        assert (at - below) / 1e-6 == pytest.approx(math.e, rel=1e-5)
        assert (above - at) / 1e-6 == pytest.approx(math.e, rel=1e-5)

    def test_the_t_reference_of_a_curve_reaches_both_parts(self) -> None:
        # A skewed curve: its t has few degrees of freedom.
        curve = np.array([5.0, *([-1.0] * 5), 3.0, *([-0.6] * 5)]) * 0.1
        estimate = make_estimate(
            "ey1",
            0.4,
            curve,
            n=12,
            rule_widened=False,
            scale="level",
            bounds=(0.0, 1.0),
            outcome_family="binomial",
            curve_t_reference=True,
        )
        read = bound_limits(estimate, level=LEVEL, sided="one", std_error=0.05)
        assert read.df is not None and estimate.interval_scale == "range_logit"
        t = stats.t.ppf(LEVEL, read.df)
        d, q = read.lower_half_width, 0.2 * math.expm1(t * 0.03 / 0.2)
        half = moved_mean_half_width(
            estimate,
            level=LEVEL,
            std_error=0.05,
            bias=0.2,
            bias_std_error=0.03,
            end_std_error=math.hypot(0.05, 0.03),
            end=-1.0,
            side=-1.0,
        )
        assert half == pytest.approx(math.hypot(d, q), rel=1e-12)
        normal = 0.2 * math.expm1(stats.norm.ppf(LEVEL) * 0.03 / 0.2)
        assert abs(half - math.hypot(d, normal)) > 1e-3


class TestTheLimitIsTheoremFours:
    """To first order the limit is ``z`` standard errors of the end, wherever the end lies."""

    PSI, BIAS, END = 0.70, 0.28, 1

    def _scaled_gap(self, n: int, *, old: bool) -> float:
        """``sqrt(n)`` times the distance from the normal limit, with errors of order 1/sqrt(n)."""
        own, unit = 0.45 / math.sqrt(n), 0.7 / math.sqrt(n)
        se = math.sqrt(own**2 + unit**2 + 2 * CORRELATION * own * unit)
        normal = stats.norm.ppf(LEVEL) * se
        if old:
            end = self.PSI + self.BIAS
            half = bound_limits(
                _estimate(self.PSI), level=LEVEL, sided="one", psi=end, std_error=se
            ).upper_half_width
        else:
            half = moved_mean_half_width(
                _estimate(self.PSI),
                level=LEVEL,
                std_error=own,
                bias=self.BIAS,
                bias_std_error=unit,
                end_std_error=se,
                end=1.0,
                side=1.0,
            )
        return abs(half - normal) * math.sqrt(n)

    def test_the_gap_vanishes_faster_than_the_standard_error(self) -> None:
        gaps = [self._scaled_gap(n, old=False) for n in (500, 5_000, 50_000)]
        assert gaps[0] > gaps[1] > gaps[2]
        assert gaps[2] < 0.12 * gaps[0]

    def test_the_logit_at_the_end_is_far_from_it_at_these_sizes(self) -> None:
        """At an end of .98 the old rule's gap is many times the new one's at every size."""
        for n in (500, 5_000, 50_000):
            assert self._scaled_gap(n, old=True) > 4.0 * self._scaled_gap(n, old=False)


# --------------------------------------------------------------------------- the shipped bound


def _frame(rng: np.random.Generator, n: int, intercept: float, binary: bool) -> pd.DataFrame:
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, expit(0.5 * w[:, 0] - 0.3 * w[:, 1]))
    index = intercept + 0.8 * a + 0.5 * w[:, 0] + 0.4 * w[:, 1]
    y = rng.binomial(1, expit(index)) if binary else index + rng.normal(size=n)
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y.astype(float)})


def _fit(intercept: float, *, binary: bool = True, n: int = 900, **options: Any) -> Any:
    learner = LogisticRegression(C=np.inf, max_iter=2000)
    settings = {"cross_fit": False, "simultaneous": False, "random_state": 0, **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                outcome_learner=learner if binary else LinearRegression(),
                treatment_learner=learner,
                estimands=("ey1", "ey0", "ate", "att", "atc"),
                **settings,
            )
            .fit(
                _frame(np.random.default_rng([326, n]), n, intercept, binary),
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2"],
            )
            .single()
        )


@pytest.fixture(scope="module")
def fits() -> dict[float, Any]:
    """Binary outcomes whose arm means run from about .02 to about .98."""
    return {intercept: _fit(intercept) for intercept in (-4.2, -2.0, 0.0, 1.6, 3.8)}


@pytest.fixture(scope="module")
def continuous() -> Any:
    return _fit(0.0, binary=False)


@pytest.fixture(scope="module")
def ruled() -> Any:
    return _fit(0.0, stopping="scaled_var")


@pytest.fixture(scope="module")
def repeated() -> Any:
    return _fit(-0.5, cross_fit=True, n_folds=3, repeats=5, n=500)


def _limits(result: Any, name: str, strength: float, level: float = LEVEL) -> tuple[float, float]:
    draws = ov._bound_draws(result, name, "auto", consistent=False, mechanism_learner=None)
    return tuple(  # type: ignore[return-value]
        ov._limit(draws, result, strength, side, result[name], level) for side in (-1.0, 1.0)
    )


def assert_zero_strength(result: Any, name: str) -> None:
    estimate = result[name]
    bounds = ov.omitted_variable_bounds(result, name, cf_y=0.0, cf_d=0.0, level=0.975)
    assert (bounds.ci_lower, bounds.ci_upper) == pytest.approx(estimate.ci, rel=1e-12)


class TestTheShippedLimits:
    def test_the_means_span_the_range(self, fits: dict[float, Any]) -> None:
        means = [fit[name].psi for fit in fits.values() for name in ("ey1", "ey0")]
        assert min(means) < 0.03 and max(means) > 0.97
        assert all(
            fit[name].interval_scale == "range_logit"
            for fit in fits.values()
            for name in ("ey1", "ey0")
        )

    @pytest.mark.parametrize("name", ["ey1", "ey0"])
    def test_at_zero_strength_the_limits_are_the_interval(
        self, fits: dict[float, Any], ruled: Any, repeated: Any, name: str
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for result in (*fits.values(), ruled, repeated):
                assert_zero_strength(result, name)

    def test_the_witnesses_have_a_leverage_factor(self, fits: dict[float, Any]) -> None:
        assert all(fit["ey1"].leverage.multiplier > 1.0 for fit in fits.values())

    @pytest.mark.parametrize("fold_evaluated", [False, True])
    def test_the_limits_keep_the_margin_of_a_stopping_rule(
        self, fold_evaluated: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stopping rule leaves a residual here, and the limits lose ``ci`` without it."""
        if fold_evaluated:
            result = fold_fits._fit("ey1", design="unequal", stopping=True)
        else:
            result = widened_fits.ruled()
        assert result["ey1"].interval_scale == "range_logit"
        assert (result["ey1"].covariance_rule == "fold_evaluated") is fold_evaluated
        assert result["ey1"].residual_margin > 1e-3
        assert_zero_strength(result, "ey1")

        def dropped(estimate: Any, **options: Any) -> float:
            return moved_mean_half_width(estimate, **{**options, "margin": 0.0})

        monkeypatch.setattr(ov, "moved_mean_half_width", dropped)
        with pytest.raises(AssertionError):
            assert_zero_strength(result, "ey1")

    def test_repeated_splits_keep_the_largest_margin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result = _fit(
            -0.5,
            cross_fit=True,
            n_folds=3,
            repeats=3,
            n=500,
            targeting="one_step",
            stopping="scaled_var",
        )
        draws = ov._bound_draws(result, "ey1", "auto", consistent=False, mechanism_learner=None)
        largest = max(abs(float(np.mean(draw.curve))) for draw in draws)
        assert len(draws) == 3 and largest > 1e-3
        margins: list[float] = []

        def record(target: Any, **options: Any) -> float:
            margins.append(options["margin"])
            return moved_mean_half_width(target, **options)

        monkeypatch.setattr(ov, "moved_mean_half_width", record)
        _limits(result, "ey1", 0.4)
        assert margins == pytest.approx([largest, largest], rel=1e-12)

    def test_a_fold_evaluated_mean_takes_one_variance_rule_for_every_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each error is the uncentred one of its own curve, the rule of the estimate (X325)."""
        result = fold_fits._fit("ey1", design="unequal")
        estimate = result["ey1"]
        assert estimate.covariance_rule == "fold_evaluated"
        seen: dict[float, dict[str, Any]] = {}

        def record(target: Any, **options: Any) -> float:
            seen[options["end"]] = options
            return moved_mean_half_width(target, **options)

        monkeypatch.setattr(ov, "moved_mean_half_width", record)
        strength = 0.4
        _limits(result, "ey1", strength)
        own = np.asarray(estimate.influence_curve)
        unit = strength * np.asarray(ov.sensitivity_elements(result, "ey1").psi_max_bias)
        leverage = estimate.leverage
        scaled = leverage is not None and leverage.scales_variance
        factor = math.sqrt(leverage.multiplier) if scaled else 1.0
        assert set(seen) == {-1.0, 1.0}
        for end, options in seen.items():
            curves = {
                "std_error": own,
                "bias_std_error": end * unit,
                "end_std_error": own + end * unit,
            }
            for name, curve in curves.items():
                expected = factor * float(np.linalg.norm(curve)) / len(own)
                assert options[name] == pytest.approx(expected, rel=1e-12), (end, name)
                # The centred rule of a stacked fit gives another number.
                centred = factor * math.sqrt(influence_variance(curve, None))
                assert abs(centred / expected - 1.0) > 1e-3

    def test_dropping_the_leverage_factor_of_one_error_fails(
        self, fits: dict[float, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The factor reaches all three errors; without it in the estimate's own, ``ci`` is lost."""
        result = fits[0.0]
        factor = math.sqrt(result["ey1"].leverage.multiplier)

        def dropped(estimate: Any, **options: Any) -> float:
            options["std_error"] /= factor
            return moved_mean_half_width(estimate, **options)

        monkeypatch.setattr(ov, "moved_mean_half_width", dropped)
        with pytest.raises(AssertionError):
            assert_zero_strength(result, "ey1")

    @pytest.mark.parametrize("name", ["std_error", "bias_std_error", "end_std_error"])
    def test_each_error_is_that_of_its_own_curve(
        self, fits: dict[float, Any], name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, strength = fits[0.0], 0.4
        estimate = result["ey1"]
        elements = ov.sensitivity_elements(result, "ey1")
        own = np.asarray(estimate.influence_curve)
        moved = -strength * np.asarray(elements.psi_max_bias)
        curve = {"std_error": own, "bias_std_error": moved, "end_std_error": own + moved}[name]
        seen: list[dict[str, Any]] = []

        def record(target: Any, **options: Any) -> float:
            seen.append(options)
            return moved_mean_half_width(target, **options)

        monkeypatch.setattr(ov, "moved_mean_half_width", record)
        _limits(result, "ey1", strength)
        expected = math.sqrt(np.var(curve, ddof=1) / len(own) * estimate.leverage.multiplier)
        assert seen[0]["end"] == seen[0]["side"] == -1.0
        # The package's variance rule divides by n or n - 1; either is within 1/n of this.
        assert seen[0][name] == pytest.approx(expected, rel=2.0 / len(own))

    @pytest.mark.parametrize("name", ["ey1", "ey0"])
    def test_the_limits_widen_with_the_level_and_move_out_with_the_strength(
        self, fits: dict[float, Any], name: str
    ) -> None:
        for result in fits.values():
            for strength in (0.0, 0.2, 0.7):
                grid = np.array(
                    [_limits(result, name, strength, level) for level in (0.8, 0.9, 0.95, 0.99)]
                )
                assert np.all(np.diff(grid[:, 0]) < 0) and np.all(np.diff(grid[:, 1]) > 0)
            grid = np.array(
                [_limits(result, name, strength) for strength in np.linspace(0.0, 1.5, 31)]
            )
            assert np.all(np.diff(grid[:, 0]) < 0) and np.all(np.diff(grid[:, 1]) > 0)


def _largest_step(result: Any) -> float:
    """The largest step of the upper limit past the slope of its own grid, over the edge at 1."""
    elements, psi = ov.sensitivity_elements(result, "ey1"), result["ey1"].psi
    edge = (1.0 - psi) / elements.max_bias
    grid = np.linspace(edge - 0.01, edge + 0.01, 41)
    steps = np.diff([_limits(result, "ey1", strength)[1] for strength in grid])
    return float(np.max(np.abs(steps)) / np.median(np.abs(steps)))


class TestTheLimitIsContinuousPastTheEdge:
    def test_the_limit_has_no_jump_where_the_end_leaves_the_range(
        self, fits: dict[float, Any]
    ) -> None:
        assert _largest_step(fits[0.0]) < 1.05

    def test_the_old_rule_jumps(
        self, fits: dict[float, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation control: the logit at the end, with the identity scale past the edge."""

        def old(estimate: Any, **options: Any) -> float:
            read = bound_limits(
                estimate,
                level=options["level"],
                sided="one",
                psi=estimate.psi + options["end"] * options["bias"],
                std_error=options["end_std_error"],
            )
            return read.lower_half_width if options["side"] < 0 else read.upper_half_width

        monkeypatch.setattr(ov, "moved_mean_half_width", old)
        assert _largest_step(fits[0.0]) > 5.0

    @pytest.mark.parametrize("null", [1.05, 0.98, 0.3, -0.03])
    def test_the_robustness_value_solves_its_equation(
        self, fits: dict[float, Any], null: float
    ) -> None:
        """On both sides of the edge, with nulls that the limit reaches past it."""
        result = fits[0.0]
        value = ov.omitted_variable_bounds(result, "ey1", null_hypothesis=null).robustness_value_ci
        assert value is not None and 0.0 < value < 1.0
        at = ov.omitted_variable_bounds(result, "ey1", cf_y=value, cf_d=value)
        assert (at.ci_lower if null < result["ey1"].psi else at.ci_upper) == pytest.approx(
            null, abs=1e-9
        )


class TestSeveralSplits:
    """The median rule obeys no triangle inequality, so ``r`` can leave [-1, 1]."""

    #: One-sided parts whose combined error at the end exceeds the sum of the two.
    WIDE = SimpleNamespace(own=0.02, unit=0.03, end=0.06)

    def test_a_correlation_below_minus_one_is_kept(self) -> None:
        z, bias = stats.norm.ppf(LEVEL), 0.3
        case = self.WIDE
        implied = (case.own**2 + case.unit**2 - case.end**2) / (2 * case.own * case.unit)
        assert implied < -1.0
        half = moved_mean_half_width(
            _estimate(0.5),
            level=LEVEL,
            std_error=case.own,
            bias=bias,
            bias_std_error=case.unit,
            end_std_error=case.end,
            end=-1.0,
            side=-1.0,
        )
        read = bound_limits(_estimate(0.5), level=LEVEL, sided="one", std_error=case.own)
        d, q = read.lower_half_width, bias * math.expm1(z * case.unit / bias)
        assert half == pytest.approx(math.sqrt(d**2 + q**2 - 2 * implied * d * q), rel=1e-12)
        # Mutation control: a cut at -1 shortens the limit.
        assert half > d + q + 1e-3

    def test_the_rule_at_first_order_is_the_median_rules_error(self) -> None:
        """With ``d`` and ``q`` at their leading terms the root is ``z`` times the end's error."""
        case, z, scale = self.WIDE, stats.norm.ppf(LEVEL), 1e-4
        half = moved_mean_half_width(
            _estimate(0.5),
            level=LEVEL,
            std_error=case.own * scale,
            bias=0.3,
            bias_std_error=case.unit * scale,
            end_std_error=case.end * scale,
            end=1.0,
            side=1.0,
        )
        assert half == pytest.approx(z * case.end * scale, rel=1e-3)

    @pytest.mark.parametrize("name", ["ey1", "ey0"])
    def test_the_limit_starts_from_the_median_end(self, repeated: Any, name: str) -> None:
        strength = 0.4
        draws = ov._bound_draws(repeated, name, "auto", consistent=False, mechanism_learner=None)
        assert len(draws) == 5
        points = np.array([draw.psi for draw in draws])
        scales = np.array([draw.elements.max_bias for draw in draws])
        factor = math.sqrt(repeated[name].leverage.multiplier)

        def median_rule(values: np.ndarray, curves: list[np.ndarray]) -> tuple[float, float]:
            errors = np.array([influence_variance(curve, None) for curve in curves])
            center = float(np.median(values))
            return center, factor * math.sqrt(np.median(errors + (values - center) ** 2))

        own = [np.asarray(draw.curve) for draw in draws]
        moved = [strength * np.asarray(draw.elements.psi_max_bias) for draw in draws]
        for side, limit in zip((-1, 1), _limits(repeated, name, strength), strict=True):
            end, end_error = median_rule(
                points + side * strength * scales,
                [a + side * b for a, b in zip(own, moved, strict=True)],
            )
            bias, bias_error = median_rule(strength * scales, moved)
            half = moved_mean_half_width(
                repeated[name],
                level=LEVEL,
                std_error=median_rule(points, own)[1],
                bias=bias,
                bias_std_error=bias_error,
                end_std_error=end_error,
                end=float(side),
                side=float(side),
            )
            assert limit == pytest.approx(end + side * half, rel=1e-10)
            # Mutation control: the medians of the parts do not add up to the median end.
            assert abs(end - (repeated[name].psi + side * bias)) > 1e-7


class TestTheOtherLimitsKeepTheirRule:
    @pytest.mark.parametrize("status", ["constant_arm_cell_plugin", "out_of_range_plugin"])
    def test_a_withheld_interval_keeps_its_diagnostic_limits(
        self, fits: dict[float, Any], status: str
    ) -> None:
        """An estimate that withholds its interval has none to join: identity limits stay."""
        result, strength = fits[0.0], 0.4
        estimate = replace(result["ey1"], inference=status)
        draws = ov._bound_draws(result, "ey1", "auto", consistent=False, mechanism_learner=None)
        elements = draws[0].elements
        for side, joined in zip((-1.0, 1.0), _limits(result, "ey1", strength), strict=True):
            moved = side * strength * np.asarray(elements.psi_max_bias)
            variance = influence_variance(np.asarray(estimate.influence_curve) + moved, None)
            error = math.sqrt(variance * estimate.leverage.multiplier)
            end = estimate.psi + side * strength * elements.max_bias
            limit = ov._limit(draws, result, strength, side, estimate, LEVEL)
            assert limit == pytest.approx(end + side * stats.norm.ppf(LEVEL) * error, abs=2e-4)
            read = bound_limits(estimate, level=LEVEL, sided="one", psi=end, std_error=error)
            assert limit == pytest.approx(read.lower if side < 0 else read.upper, rel=1e-12)
            assert limit != joined

    @pytest.mark.parametrize("name", ["ate", "att", "atc", "ey1", "ey0"])
    def test_a_continuous_outcome_reads_its_rule_at_the_end(
        self, continuous: Any, name: str
    ) -> None:
        self._reads_the_rule(continuous, name)

    @pytest.mark.parametrize("name", ["ate", "att", "atc"])
    def test_a_difference_of_a_binary_outcome_reads_its_rule_at_the_end(
        self, fits: dict[float, Any], name: str
    ) -> None:
        self._reads_the_rule(fits[0.0], name)

    @staticmethod
    def _reads_the_rule(result: Any, name: str, strength: float = 0.3) -> None:
        estimate, elements = result[name], ov.sensitivity_elements(result, name)
        for side, limit in zip((-1.0, 1.0), _limits(result, name, strength), strict=True):
            curve = np.asarray(estimate.influence_curve) + side * strength * elements.psi_max_bias
            error = math.sqrt(influence_variance(curve, None) * estimate.leverage.multiplier)
            read = bound_limits(
                estimate,
                level=LEVEL,
                sided="one",
                psi=estimate.psi + side * strength * elements.max_bias,
                std_error=error,
                influence_curve=curve,
            )
            assert limit == pytest.approx(read.lower if side < 0 else read.upper, rel=1e-12)
