r"""The limits of an omitted-variable bound of a bounded mean.

The end of such a bound is :math:`\hat\psi \mp \hat b`, a mean moved by a bias term, so its
sampling error does not shrink near the edge of ``(0, 1)`` and it can lie past that edge. The
limit moves the estimate on its own range-logit scale and the bias term on the log scale
(:func:`~cleverly.sensitivity._limits.moved_mean_half_width`). A read of the logit scale at the
moved end covered as little as 0.85 where 0.95 is stated.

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
from tests.unit._moved_mean_support import farthest_move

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
    margin_inside: bool = False,
    **mutation: Any,
) -> float:
    """The half-width, from section 2 of the X326 plan; ``mutation`` as in ``farthest_move``."""
    z = float(stats.norm.ppf(level))
    whole = math.sqrt(own**2 + unit**2 + 2 * end * correlation * own * unit)
    slope = 1.0 / (psi * (1.0 - psi))

    def distance(extra: float) -> float:
        return abs(float(expit(logit(psi) + side * (z * own + extra) * slope)) - psi)

    if margin_inside:
        inflated = (z * own + margin) / z
        return farthest_move(psi, bias, (inflated, unit, whole), end, side, z, **mutation)
    far = farthest_move(psi, bias, (own, unit, whole), end, side, z, **mutation)
    return far + distance(margin) - distance(0.0)


def shipped(
    psi: float,
    bias: float,
    correlation: float,
    end: int,
    side: int,
    margin: float = 0.0,
    *,
    own: float = OWN,
    unit: float = UNIT,
    level: float = LEVEL,
) -> float:
    variance = own**2 + unit**2 + 2 * end * correlation * own * unit
    return moved_mean_half_width(
        _estimate(psi, own),
        level=level,
        std_error=own,
        bias=bias,
        bias_std_error=unit,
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
            by_hand(psi, bias, correlation, end, side), rel=1e-9
        )

    def test_a_value_worked_by_hand(self) -> None:
        """An independent bias term at its symmetric point, so ``by_hand`` has a witness too.

        ``z = 1.644854``. ``logit(0.62) = 0.489548`` and the slope is ``4.244482``, so the reach of
        the mean is ``z 0.021 4.244482 = 0.146613`` and that of the bias term
        ``z 0.034 / 0.12 = 0.466042``. At the point ``(cos t, sin t)`` of the circle the lower
        limit moves by ``0.62 - expit(0.489548 - 0.146613 cos t) + 0.12 (exp(0.466042 sin t) - 1)``.
        At ``t = 1.15``: ``0.62 - expit(0.429660) + 0.12 (exp(0.425388) - 1) = 0.014204 + 0.063629``.
        The farthest point is near, at a distance of at least that.
        """
        half = shipped(0.62, 0.12, 0.0, -1, -1)
        assert 0.0 < half - (0.014204 + 0.063629) < 5e-4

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
    @pytest.mark.parametrize("outward", [1, -1])
    def test_each_mutation_misses_it(self, outward: int, mutation: dict[str, Any]) -> None:
        gaps = []
        for psi, bias, end in ENDS:
            case = (psi, bias, CORRELATION, end, outward * end)
            assert shipped(*case) == pytest.approx(by_hand(*case), rel=1e-9)
            gaps.append(abs(shipped(*case) - by_hand(*case, **mutation)))
        assert max(gaps) > 5e-4

    @pytest.mark.parametrize("psi", [0.03, 0.97])
    def test_a_part_that_offsets_the_end_is_capped(self, psi: float) -> None:
        """The control offsets by the long side of a skewed mean, and gives a shorter limit."""
        end = -1 if psi < 0.5 else 1
        parts = {"own": 0.01, "unit": 0.03}
        # The bias term rises with the count of the rarer outcome, so both ends draw nearer.
        case = (psi, 0.05, 0.95 * -end, end, end)
        capped, free = (by_hand(*case, **parts, carried=False, capped=c) for c in (True, False))
        assert free < capped - 1e-5
        assert shipped(*case, **parts) == pytest.approx(by_hand(*case, **parts), rel=1e-9)

    @pytest.mark.parametrize("end", [-1, 1])
    def test_a_bias_term_that_offsets_the_end_is_capped(self, end: int) -> None:
        """On the inner side the bias term moves inward on its long side; the control takes it."""
        case, parts = (0.5, 0.05, -0.9 * end, end, -end), {"own": 0.04, "unit": 0.03}
        free = by_hand(*case, **parts, carried=False, capped=False)
        assert shipped(*case, **parts) == pytest.approx(by_hand(*case, **parts), rel=1e-9)
        assert shipped(*case, **parts) > free + 5e-3

    def test_a_rescaled_outcome_rescales_the_limit(self) -> None:
        estimate = _estimate(0.3)
        wide = replace(estimate, psi=10.0 + 20.0 * 0.3, bounds=(10.0, 30.0))
        parts = {"std_error": OWN, "bias": 0.1, "bias_std_error": UNIT, "end_std_error": 0.03}
        sides = {"level": LEVEL, "end": -1.0, "side": -1.0}
        scaled = {name: 20.0 * value for name, value in parts.items()}
        assert moved_mean_half_width(wide, **sides, **scaled) == pytest.approx(
            20.0 * moved_mean_half_width(estimate, **sides, **parts), rel=1e-9
        )

    def test_the_carried_distance_holds_where_the_end_hardly_moves(self) -> None:
        """The upper limit of a rare mean, whose own limit is long: the control is shorter."""
        case, parts = (0.02, 0.02, 0.3, 1, 1), {"own": 0.015, "unit": 0.009}
        carried, free = by_hand(*case, **parts), by_hand(*case, **parts, carried=False)
        assert free < carried - 1e-4
        assert shipped(*case, **parts) == pytest.approx(carried, rel=1e-9)

    @pytest.mark.parametrize(("psi", "bias", "end"), ENDS)
    def test_the_margin_is_added_to_the_distance(self, psi: float, bias: float, end: int) -> None:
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
            by_hand(psi, bias, CORRELATION, end, end, margin=margin), rel=1e-9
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
        errors = (OWN, error, math.hypot(OWN, error))
        assert half == pytest.approx(farthest_move(0.4, bias, errors, -1, -1, z), rel=1e-9)
        d = bound_limits(_estimate(0.4), level=LEVEL, sided="one", std_error=OWN).lower_half_width
        assert half <= math.hypot(d, math.e * z * error) * (1.0 + 1e-9)
        if z * relative > 1.1 and relative < 10.0:
            assert farthest_move(0.4, bias, errors, -1, -1, z, tangent=False) > half + 1e-6

    def test_the_tangent_meets_the_exponential(self) -> None:
        below, at, above = limits_module._bias_distance(np.array([1.0 - 1e-6, 1.0, 1.0 + 1e-6]))
        assert at == pytest.approx(math.expm1(1.0), rel=1e-15)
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
        t = float(stats.t.ppf(LEVEL, read.df))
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
        errors = (0.05, 0.03, math.hypot(0.05, 0.03))
        assert half == pytest.approx(farthest_move(0.4, 0.2, errors, -1, -1, t), rel=1e-9)
        normal = farthest_move(0.4, 0.2, errors, -1, -1, float(stats.norm.ppf(LEVEL)))
        assert abs(half - normal) > 1e-3


def _limit_grid(
    psi: float, own: float, bias: float, relative: float, r: float, end: int, levels: Any
) -> np.ndarray:
    """The half-widths of the outer limits at ``levels``, with ``r`` the move that cancels."""
    unit = relative * bias
    return np.array(
        [shipped(psi, bias, -end * r, end, end, own=own, unit=unit, level=x) for x in levels]
    )


class TestTheLimitsAreNested:
    """A higher level and a stronger confounder move a limit outward, also where the parts cancel.

    With ``r`` near 1 the mean and the bias term move together and nearly cancel at the end.
    That happens when nearly all outcomes fall in one arm.
    """

    LEVELS = (0.8, 0.9, 0.95, 0.975, 0.99, 0.995)

    def test_a_higher_level_widens_a_limit_where_the_parts_cancel(self) -> None:
        # The independent review's input: a joined root gave .0052 at .95 and .0002 at .99.
        half = _limit_grid(0.02, 0.00626, 0.024, 0.00368 / 0.024, 0.9999, -1, self.LEVELS)
        assert np.all(np.diff(half) > 1e-5)

    @pytest.mark.parametrize(("psi", "end"), [(0.02, -1), (0.98, 1)])
    def test_two_farthest_points_that_nearly_tie_keep_the_order(self, psi: float, end: int) -> None:
        """A search that refines one peak returns the smaller one here, and the limit steps in."""

        def half(bias: float, z: float) -> float:
            return shipped(
                psi, bias, -0.9 * end, end, end, own=0.014, unit=0.4 * bias, level=stats.norm.cdf(z)
            )

        z = 1.644853627
        weak, strong = 0.02224688, 0.02224689
        assert strong + half(strong, z) > weak + half(weak, z)
        assert half(strong, 1.644854) > half(strong, z)
        for bias in (weak, strong):
            assert half(bias, z) == pytest.approx(
                by_hand(psi, bias, -0.9 * end, end, end, own=0.014, unit=0.4 * bias, level=LEVEL),
                rel=1e-7,
            )

    def test_a_higher_level_widens_every_limit(self) -> None:
        rng = np.random.default_rng(326)
        for _ in range(300):
            psi, end = float(expit(rng.normal(0, 2))), int(rng.choice([-1, 1]))
            own = min(psi, 1 - psi) * float(np.exp(rng.uniform(-4, -0.1)))
            relative = float(np.exp(rng.uniform(-4, 0.3)))
            bias = own * float(np.exp(rng.uniform(-3, 3))) / relative
            r = 1.0 - float(np.exp(rng.uniform(-11, 0.69)))
            half = _limit_grid(psi, own, bias, relative, r, end, self.LEVELS)
            assert np.all(np.diff(half) > 0.0), (psi, own, bias, relative, r, end)

    @pytest.mark.parametrize("r", [0.999, 0.7, 0.0, -0.9])
    @pytest.mark.parametrize("relative", [0.1, 0.5, 2.0])
    @pytest.mark.parametrize(("psi", "end"), [(0.002, -1), (0.998, 1), (0.3, -1)])
    def test_a_stronger_confounder_moves_a_limit_out(
        self, psi: float, end: int, relative: float, r: float
    ) -> None:
        """And its distance from the estimate is convex in the strength, so it meets a null once."""
        own = 0.95 * min(psi, 1 - psi)
        strengths = np.linspace(0.0, 4.0, 81)[1:] * own / relative
        out = [
            b + shipped(psi, b, -end * r, end, end, own=own, unit=relative * b) for b in strengths
        ]
        steps = np.diff(out)
        assert np.all(steps > -1e-12)
        assert np.all(np.diff(steps) > -1e-9 * own)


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
    """The median rule obeys no triangle inequality, so the correlation can leave [-1, 1]."""

    #: One-sided parts whose combined error at the end exceeds the sum of the two.
    WIDE = SimpleNamespace(own=0.02, unit=0.03, end=0.06)

    @pytest.mark.parametrize("whole", [0.0, 0.004, 0.0099])
    def test_an_end_error_below_the_difference_is_cut(self, whole: float) -> None:
        """The control reads the cut correlation, at -1, as no correlation."""
        z, case = float(stats.norm.ppf(LEVEL)), self.WIDE

        def half(end_error: float) -> float:
            return moved_mean_half_width(
                _estimate(0.5),
                level=LEVEL,
                std_error=case.own,
                bias=0.3,
                bias_std_error=case.unit,
                end_std_error=end_error,
                end=-1.0,
                side=-1.0,
            )

        errors = (case.own, case.unit, whole)
        assert half(whole) == pytest.approx(half(case.unit - case.own), rel=1e-6)
        assert half(whole) == pytest.approx(farthest_move(0.5, 0.3, errors, -1, -1, z), rel=1e-9)
        control = farthest_move(0.5, 0.3, errors, -1, -1, z, sign=0.0)
        assert control > 1.5 * half(whole)

    def test_an_end_error_above_the_sum_lengthens_the_limit(self) -> None:
        z, bias = stats.norm.ppf(LEVEL), 0.3
        case = self.WIDE
        assert case.end > case.own + case.unit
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
        ratio = case.end / (case.own + case.unit)
        assert half == pytest.approx(max((d + q) * ratio, d * case.end / case.own), rel=1e-9)
        # Mutation control: a cut of the correlation alone shortens the limit.
        assert half > d + q + 1e-3

    def test_a_tiny_error_of_the_bias_term_does_not_cancel(self) -> None:
        """Five splits can give a bias term with almost no error and an end with a large one."""
        half = moved_mean_half_width(
            _estimate(0.5),
            level=LEVEL,
            std_error=0.015625,
            bias=0.1,
            bias_std_error=2.0**-40,
            end_std_error=0.046875,
            end=-1.0,
            side=-1.0,
        )
        assert half == pytest.approx(stats.norm.ppf(LEVEL) * 0.046875, rel=0.01)

    def test_no_error_of_the_bias_term_keeps_the_carried_distance(self) -> None:
        """Five splits whose median bias error is 0 can still have an end error above the mean's."""

        def half(bias_std_error: float) -> float:
            return moved_mean_half_width(
                _estimate(0.5),
                level=LEVEL,
                std_error=0.01,
                bias=0.1,
                bias_std_error=bias_std_error,
                end_std_error=0.03,
                end=-1.0,
                side=-1.0,
            )

        own = bound_limits(_estimate(0.5), level=LEVEL, sided="one", std_error=0.01)
        assert half(0.0) == pytest.approx(3.0 * own.lower_half_width, rel=1e-12)
        assert half(0.0) == pytest.approx(half(1e-12), rel=1e-6)

    def test_the_rule_at_first_order_is_the_median_rules_error(self) -> None:
        """To first order the half-width is ``z`` times the end's error."""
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
        """An estimate that withholds its interval has no scale to move on: identity limits stay."""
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
