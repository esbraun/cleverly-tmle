"""The tipping search finds what the dense grid found, at a fraction of the cost (X176-F4).

``tipping_gamma`` used to evaluate the tilt at 1,025 gammas and root-find every sign change.
It now evaluates a coarse grid and bisects only where a crossing can hide.  The reference
here is a test-local copy of the dense search, built on the public tilt, so a refinement
rule that skips an interval it should have bisected disagrees with it.  The witnesses put
two crossings inside one coarse interval whose ends share a sign, which the coarse grid
alone cannot see.
"""

from __future__ import annotations

import warnings
from typing import Any

import narwhals as nw
import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from sklearn.linear_model import LogisticRegression

import cleverly.sensitivity.missingness as missingness_module
from cleverly.estimators import TMLE
from cleverly.sensitivity import missingness_tilt, tipping_gamma
from cleverly.sensitivity._tilt_targeting import TiltPoint
from cleverly.sensitivity.missingness import (
    _COARSE_PROBES,
    _first_crossing,
    _probe_grid,
    _tilt_direction,
    _tilt_points,
    _tilt_targets,
)


def _expit(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-x))


def _fit(seed: int, n: int = 1000) -> Any:
    """A binary outcome with about a quarter missing, fitted with GLMs."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, 2))
    a = rng.binomial(1, _expit(0.5 * w[:, 0]))
    y = rng.binomial(1, _expit(-0.5 + 0.6 * a + 0.5 * w[:, 1])).astype(float)
    r = rng.binomial(1, _expit(1.0 + 0.4 * w[:, 0]))
    frame = pd.DataFrame(
        {"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": np.where(r == 1, y, np.nan), "R": r}
    )
    learner = LogisticRegression()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                outcome_learner=learner,
                treatment_learner=learner,
                missingness_learner=learner,
                random_state=0,
                estimands=("ate", "rr", "ey1"),
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"], delta="R")
            .single()
        )


def _curve(result: Any, estimand: str, gammas: Any, field: str = "psi", **kwargs: Any) -> Any:
    frame = missingness_tilt(result, list(map(float, gammas)), estimands=[estimand], **kwargs)
    return np.asarray(nw.from_native(frame.to_frame(), eager_only=True)[field], dtype=float)


def _dense_reference(
    result: Any,
    estimand: str,
    null: float,
    *,
    use_ci: bool = False,
    arm_gamma: Any = None,
    search: tuple[float, float] = (-8.0, 8.0),
) -> float | None:
    """The search as cleverly-tmle ``4e57880a`` ran it: every point of the dense grid."""
    kwargs = {} if arm_gamma is None else {"arm_gamma": arm_gamma}
    field = "psi"
    if use_ci:
        low, high = (
            _curve(result, estimand, [0.0], f, **kwargs)[0] for f in ("ci_lower", "ci_upper")
        )
        if low <= null <= high:
            return 0.0
        field = "ci_lower" if null < low else "ci_upper"
    direction = _tilt_direction(result.data, arm_gamma)
    magnitudes = sorted({abs(v) for v in direction.values() if v != 0.0})
    lower, upper = search
    parts = [np.linspace(lower, upper, 257), np.asarray([0.0])]
    for magnitude in magnitudes:
        left, right = max(lower, -40.0 / magnitude), min(upper, 40.0 / magnitude)
        if left < right:
            parts.append(np.linspace(left, right, 1025))
    probes = np.unique(np.concatenate(parts))
    deviations = _curve(result, estimand, probes, field, **kwargs) - null

    def deviation(value: float) -> float:
        return float(_curve(result, estimand, [value], field, **kwargs)[0]) - null

    roots = [float(v) for v, d in zip(probes, deviations, strict=True) if d == 0.0]
    for i in range(probes.size - 1):
        if np.sign(deviations[i]) != np.sign(deviations[i + 1]):
            roots.append(optimize.brentq(deviation, probes[i], probes[i + 1], xtol=1e-4))
    return min(roots, key=abs) if roots else None


#: Six laws: seed, estimand, keyword arguments of the call.
LAWS = [
    (3, "ate", {"arm_gamma": {1: -1.0, 0: 1.0}}),
    (5, "rr", {"arm_gamma": {1: -1.0, 0: 1.0}}),
    (7, "ey1", {"null_hypothesis": 0.3, "arm_gamma": {1: 1.0, 0: 1.0}}),
    (3, "ate", {"arm_gamma": {1: 3.0, 0: 0.5}, "null_hypothesis": 0.05}),
    (5, "ate", {"arm_gamma": {1: 3.0, 0: 1.0}, "null_hypothesis": 0.1}),
    (7, "ate", {"arm_gamma": {1: -1.0, 0: 1.0}, "use_ci": True}),
]


@pytest.fixture(scope="module")
def fits() -> dict[int, Any]:
    return {seed: _fit(seed) for seed in {law[0] for law in LAWS}}


@pytest.mark.parametrize(("seed", "estimand", "kwargs"), LAWS)
def test_the_search_matches_the_dense_grid(
    fits: dict[int, Any], seed: int, estimand: str, kwargs: dict[str, Any]
) -> None:
    result = fits[seed]
    null = kwargs.get("null_hypothesis", 1.0 if estimand == "rr" else 0.0)
    expected = _dense_reference(
        result,
        estimand,
        null,
        use_ci=kwargs.get("use_ci", False),
        arm_gamma=kwargs.get("arm_gamma"),
    )
    found = tipping_gamma(result, estimand, **kwargs)
    if expected is None:
        assert found is None
    else:
        assert found == pytest.approx(expected, abs=2e-4)


def test_the_laws_are_informative(fits: dict[int, Any]) -> None:
    """At least two laws are nonmonotone over the search, so the equivalence above reads
    more than a monotone curve with one crossing."""
    nonmonotone = 0
    grid = np.linspace(-8.0, 8.0, 129)
    for seed, estimand, kwargs in LAWS:
        arm_gamma = kwargs.get("arm_gamma")
        curve = _curve(fits[seed], estimand, grid, arm_gamma=arm_gamma)
        steps = np.sign(np.diff(curve))
        nonmonotone += bool(np.any(steps[1:] * steps[:-1] < 0))
    assert nonmonotone >= 2


#: The direction under which the ``ate`` of seed 3 rises to a local maximum near gamma = 1
#: and falls again: mixed magnitudes make the contrast nonmonotone.
PEAK = {1: 3.0, 0: 0.5}


def _peak(
    result: Any, width: float, field: str = "psi"
) -> tuple[float, float, float, float, float, tuple[float, float]]:
    """A null just below the local maximum, whose two crossings lie about ``width`` either
    side of it; the crossings; the coarse interval that holds them; and the search, shifted
    so that the maximum sits mid-interval rather than on a grid point."""

    def curve(value: float) -> float:
        return float(_curve(result, "ate", [value], field, arm_gamma=PEAK)[0])

    peak = optimize.minimize_scalar(
        lambda g: -curve(g), bounds=(0.25, 1.75), method="bounded", options={"xatol": 1e-6}
    )
    top, step = -float(peak.fun), 0.05
    bend = -(curve(peak.x + step) + curve(peak.x - step) - 2.0 * top) / step**2
    null = top - bend * width**2 / 2.0
    left = optimize.brentq(lambda g: curve(g) - null, 0.0, peak.x, xtol=1e-8)
    right = optimize.brentq(lambda g: curve(g) - null, peak.x, 1.75, xtol=1e-8)
    shift = (peak.x + 8.0 - 0.125) % 0.25
    search = (-8.0 + shift, 8.0 + shift)
    direction = _tilt_direction(result.data, PEAK)
    magnitudes = sorted({abs(v) for v in direction.values()})
    coarse = _probe_grid(*search, magnitudes, _COARSE_PROBES)
    i = int(np.searchsorted(coarse, peak.x)) - 1
    return null, left, right, float(coarse[i]), float(coarse[i + 1]), search


def _search(
    result: Any, null: float, search: tuple[float, float], use_ci: bool = False
) -> float | None:
    return tipping_gamma(
        result, "ate", null_hypothesis=null, arm_gamma=PEAK, search=search, use_ci=use_ci
    )


@pytest.mark.parametrize("width", [0.08, 0.02], ids=["dip", "near-touch"])
class TestTwoCrossingsInOneCoarseInterval:
    def test_the_search_finds_the_nearer_one(self, fits: dict[int, Any], width: float) -> None:
        result = fits[3]
        null, left, right, low, high, search = _peak(result, width)
        # Preconditions: both crossings inside one coarse interval whose ends do not cross,
        # farther apart than the dense grid's spacing, so the dense search saw them too.
        assert low < left < right < high
        assert right - left > 16.0 / 1024
        ends = _curve(result, "ate", [low, high], arm_gamma=PEAK) - null
        assert ends[0] < 0.0 and ends[1] < 0.0
        assert _search(result, null, search) == pytest.approx(left, abs=2e-4)

    def test_the_curvature_floor_alone_finds_it(
        self, fits: dict[int, Any], width: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The curvature floor works on its own: with the secant rule off it still
        refines the interval."""
        result = fits[3]
        null, left, *_, search = _peak(result, width)
        monkeypatch.setattr(missingness_module, "_SECANT_WIDTHS", 0.0)
        assert _search(result, null, search) == pytest.approx(left, abs=2e-4)

    def test_the_secant_rule_alone_finds_it(
        self, fits: dict[int, Any], width: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The secant rule works on its own: with the curvature floor off it still
        refines the interval."""
        result = fits[3]
        null, left, *_, search = _peak(result, width)
        monkeypatch.setattr(missingness_module, "_curvature_bound", lambda *_: None)
        assert _search(result, null, search) == pytest.approx(left, abs=2e-4)

    def test_the_interval_search_finds_it(self, fits: dict[int, Any], width: float) -> None:
        """The interval search, which has the secant rule alone, follows the upper limit
        over its own local maximum."""
        result = fits[3]
        null, left, right, low, high, search = _peak(result, width, "ci_upper")
        assert low < left < right < high
        upper = _curve(result, "ate", [0.0, low, high], "ci_upper", arm_gamma=PEAK) - null
        assert np.all(upper < 0.0)
        assert _search(result, null, search, use_ci=True) == pytest.approx(left, abs=2e-4)

    def test_the_interval_search_without_the_secant_rule_misses_it(
        self, fits: dict[int, Any], width: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation control: the interval search has no curvature floor to fall back on."""
        result = fits[3]
        null, *_, search = _peak(result, width, "ci_upper")
        monkeypatch.setattr(missingness_module, "_SECANT_WIDTHS", 0.0)
        assert _search(result, null, search, use_ci=True) is None

    def test_without_refinement_it_is_missed(
        self, fits: dict[int, Any], width: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation control: the coarse grid alone sees no crossing."""
        result = fits[3]
        null, *_, search = _peak(result, width)
        monkeypatch.setattr(missingness_module, "_finest_spacing", lambda *_: np.inf)
        assert _search(result, null, search) is None

    def test_without_either_rule_it_is_missed(
        self, fits: dict[int, Any], width: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation control: neither the curvature floor nor the secant rule, no refinement."""
        result = fits[3]
        null, *_, search = _peak(result, width)
        monkeypatch.setattr(missingness_module, "_SECANT_WIDTHS", 0.0)
        monkeypatch.setattr(missingness_module, "_curvature_bound", lambda *_: None)
        assert _search(result, null, search) is None


@pytest.mark.parametrize("estimand", ["ate", "rr", "ey1"])
def test_the_point_path_is_the_full_paths_point(fits: dict[int, Any], estimand: str) -> None:
    result = fits[5]
    gammas = (-3.0, -0.5, 0.0, 0.7, 2.5)
    direction = _tilt_direction(result.data, PEAK)
    target = _tilt_targets(result)[estimand]
    points = _tilt_points(result, target, gammas, direction, PEAK, {})
    full = _curve(result, estimand, gammas, arm_gamma=PEAK)
    np.testing.assert_allclose([point.psi for point in points], full, rtol=0, atol=1e-12)


def _synthetic(curve: Any) -> Any:
    def evaluate(values: Any) -> list[TiltPoint]:
        return [TiltPoint(float(curve(value))) for value in values]

    return evaluate


def _dip(g: float) -> float:
    """A symmetric dip in the middle of the coarse interval [1, 1.25], with steep sides
    outside it: the interval's own secant is flat."""
    return 0.2 + 3.0 * abs(g - 1.125) - 0.6 * np.exp(-(((g - 1.125) / 0.03) ** 2))


def test_the_neighbour_slopes_find_a_symmetric_dip(monkeypatch: pytest.MonkeyPatch) -> None:
    left = optimize.brentq(_dip, 1.0, 1.125, xtol=1e-12)
    assert _first_crossing(_synthetic(_dip), 0.0, -8.0, 8.0, [], None) == pytest.approx(
        left, abs=2e-4
    )
    # Mutation control: the interval's own secant alone sees no movement.
    monkeypatch.setattr(missingness_module, "_nearby_slopes", lambda secants: secants)
    assert _first_crossing(_synthetic(_dip), 0.0, -8.0, 8.0, [], None) is None


def _three(g: float) -> float:
    """Ends of opposite sign on the coarse interval [1, 1.25], with a bump that crosses
    twice before the crossing near 1.2."""
    return (g - 1.2) + 0.3 * np.exp(-(((g - 1.045) / 0.02) ** 2))


def test_a_bracket_with_three_crossings_returns_the_nearest() -> None:
    nearest = optimize.brentq(_three, 1.0, 1.045, xtol=1e-12)
    others = optimize.brentq(_three, 1.045, 1.1, xtol=1e-12), 1.2
    assert _three(1.0) < 0.0 < _three(1.25)
    assert others[0] - nearest > 16.0 / 1024
    # Mutation control: ``brentq`` on the coarse bracket, the old rule, finds the farthest.
    assert optimize.brentq(_three, 1.0, 1.25, xtol=1e-4) == pytest.approx(others[1], abs=2e-4)
    assert _first_crossing(_synthetic(_three), 0.0, -8.0, 8.0, [], None) == pytest.approx(
        nearest, abs=2e-4
    )
