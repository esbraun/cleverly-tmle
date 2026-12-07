"""``tipping_gamma`` searches each parameter for a crossing of its own null (X176-F3, F7).

A difference is null at 0 and a ratio at 1, and a level has no null of its own.  Before
X176-F3 every search looked for 0, which a positive ratio never reaches, so ``rr`` and
``or`` answered "no crossing" exactly where they tipped.  The witnesses here are nonzero
by construction: a ratio that crosses 1 inside the search, a level that would be searched
against an arbitrary 0, and an explicit null that has to be honoured as given.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CapabilityError
from cleverly.datasets import make_missing_outcome_binary
from cleverly.estimators import TMLE
from cleverly.interventions import Rule, Static
from cleverly.msm import MSM
from cleverly.sensitivity import tipping_gamma
from cleverly.sensitivity.missingness import tipping_null, tipping_null_refusal

COVARIATES = ("W1", "W2", "W3")
#: Lowers arm 1 and raises arm 0, so the ratio falls through 1 inside the default search.
DIRECTION = {1: -1.0, 0: 1.0}


def _learners() -> dict[str, Any]:
    return {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "missingness_learner": LogisticRegression(max_iter=1000),
    }


def _fit(**settings: Any) -> Any:
    frame, _ = make_missing_outcome_binary(n=600, seed=82)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(**_learners(), cross_fit=False, simultaneous=False, random_state=0, **settings)
            .fit(frame, outcome="Y", treatment="A", covariates=COVARIATES, delta="Delta")
            .single()
        )


@pytest.fixture(scope="module")
def tipping_law() -> Any:
    """The X176 probe p11 law: the ATE crosses 0 near gamma 1 under :data:`DIRECTION`."""
    expit = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
    rng = np.random.default_rng(3)
    n = 3000
    w = rng.standard_normal((n, 2))
    a = rng.binomial(1, expit(0.5 * w[:, 0]))
    y = rng.binomial(1, expit(-0.5 + 0.6 * a + 0.5 * w[:, 1])).astype(float)
    r = rng.binomial(1, expit(1.0 + 0.4 * w[:, 0]))
    frame = pd.DataFrame(
        {"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": np.where(r == 1, y, np.nan), "R": r}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(**_learners(), random_state=0, estimands=("ate", "rr"))
            .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"], delta="R")
            .single()
        )


class TestARatioTipsAtOne:
    def test_the_ratio_tips_where_the_difference_does(self, tipping_law: Any) -> None:
        """``rr`` crosses 1 exactly where ``ate`` crosses 0, since both compare one pair of
        tilted arm means."""
        difference = tipping_gamma(tipping_law, "ate", arm_gamma=DIRECTION)
        ratio = tipping_gamma(tipping_law, "rr", arm_gamma=DIRECTION)
        assert difference is not None
        assert 0.5 < difference < 2.0
        assert ratio == pytest.approx(difference, abs=1e-3)

    def test_an_explicit_null_is_honoured(self, tipping_law: Any) -> None:
        """The deliberate mutation: searched against 0, a positive ratio never tips.

        This is what every ratio answered before X176-F3, and it also fails a resolver that
        replaced an explicit value with the parameter's default.
        """
        assert tipping_gamma(tipping_law, "rr", null_hypothesis=0.0, arm_gamma=DIRECTION) is None

    def test_the_interval_search_follows_the_same_null(self, tipping_law: Any) -> None:
        default = tipping_gamma(tipping_law, "rr", use_ci=True, arm_gamma=DIRECTION)
        assert default is not None
        assert default == tipping_gamma(
            tipping_law, "rr", use_ci=True, null_hypothesis=1.0, arm_gamma=DIRECTION
        )

    def test_the_report_names_the_null_it_searched(self, tipping_law: Any) -> None:
        report = tipping_law.sensitivity.run_all(
            include_retargets=True,
            arguments={"tipping_gamma": {"estimand": "rr", "arm_gamma": DIRECTION}},
        )
        item = report["tipping_gamma"]
        assert item.status == "completed"
        assert "(null 1)" in item.detail
        tipping_law.assessment_cache.clear()


def _rule() -> Rule:
    return Rule(lambda w: np.where(w["W1"] >= 0, 1, 0), name="rule", rule_kind="known")


@dataclass(frozen=True)
class _KnownDesign:
    """A design the user wrote, whose second term happens to be named ``a``."""

    def __call__(self, a: Any, w: Any) -> np.ndarray:
        return np.column_stack([np.ones(len(w)), np.full(len(w), float(a == 1))])


#: Each composition, its fit settings, and the null of every parameter it reports.
NULLS: dict[str, tuple[dict[str, Any], dict[str, float | None]]] = {
    "arms": (
        {"estimands": ("ey1", "ey0", "ate", "att", "atc", "rr", "or")},
        {
            "ey1": None,
            "ey0": None,
            "ate": 0.0,
            # A contrast by its ArmParameter; ``_TiltTarget.versus`` is never set for an arm
            # target, so reading it would make these levels.
            "att": 0.0,
            "atc": 0.0,
            "rr": 1.0,
            "or": 1.0,
        },
    ),
    "natural_course": (
        {"estimands": ("ey_obs", "ey0", "par", "paf")},
        {"ey_obs": None, "ey0": None, "par": 0.0, "paf": 0.0},
    ),
    "regime": (
        {
            "interventions": [Static(0, name="ref"), _rule()],
            "estimands": ("ey_regime", "ate_regime"),
        },
        {"ey_regime[ref]": None, "ey_regime[rule]": None, "ate_regime[rule vs ref]": 0.0},
    ),
    "linear_msm": (
        {"msm": MSM.linear(modifiers=("W1",)), "estimands": ("msm",)},
        {"msm[(intercept)]": None, "msm[a]": 0.0, "msm[W1]": None, "msm[a:W1]": 0.0},
    ),
    "known_msm": (
        {
            "msm": MSM(design=_KnownDesign(), terms=("(intercept)", "a"), design_kind="known"),
            "estimands": ("msm",),
        },
        # The user's ``a`` may be anything, so it needs an explicit null.
        {"msm[(intercept)]": None, "msm[a]": None},
    ),
}


@pytest.fixture(scope="module", params=list(NULLS))
def composition(request: pytest.FixtureRequest) -> tuple[Any, dict[str, float | None]]:
    settings, nulls = NULLS[request.param]
    return _fit(**settings), nulls


class TestEachParameterHasItsOwnNull:
    def test_the_resolver_table(self, composition: tuple[Any, dict[str, float | None]]) -> None:
        result, nulls = composition
        assert set(nulls) <= set(result.estimates)
        for name, null in nulls.items():
            assert tipping_null(result, name, None) == null, name
            refusal = tipping_null_refusal(result, name)
            assert (refusal is None) == (null is not None), name
            # An explicit value is always returned as given, a level's included.
            assert tipping_null(result, name, 0.25) == 0.25

    def test_a_level_is_refused_until_its_threshold_is_named(
        self, composition: tuple[Any, dict[str, float | None]]
    ) -> None:
        result, nulls = composition
        level = next(name for name, null in nulls.items() if null is None)
        with pytest.raises(CapabilityError, match="null_hypothesis"):
            tipping_gamma(result, level)
        threshold = float(result.psi(level))
        # Searched against its own estimate, the level tips at gamma = 0.
        assert tipping_gamma(result, level, null_hypothesis=threshold) == 0.0

    def test_a_name_the_tilt_does_not_remix_falls_through(
        self, composition: tuple[Any, dict[str, float | None]]
    ) -> None:
        result, _ = composition
        assert tipping_null(result, "not-a-parameter", None) is None
        assert tipping_null_refusal(result, "not-a-parameter") is None


#: Fits that report one tiltable parameter, so a bare call names it.
SOLE = {"rr": 1.0, "ey1": None, "ey_obs": None, "par": 0.0}


@pytest.mark.parametrize("name", list(SOLE))
def test_the_free_function_and_the_facade_agree_on_a_bare_call(name: str) -> None:
    result = _fit(estimands=(name,))
    if SOLE[name] is None:
        with pytest.raises(CapabilityError, match="null_hypothesis") as free:
            tipping_gamma(result)
        with pytest.raises(CapabilityError, match="null_hypothesis") as facade:
            result.sensitivity.tipping_gamma()
        assert free.value.refusal.reason is facade.value.refusal.reason
        assert result.sensitivity.capability("tipping_gamma").available
        item = result.sensitivity.run_all(include_retargets=True)["tipping_gamma"]
        assert item.status == "deferred"
        assert any("null_hypothesis" in step for step in item.next_steps)
        named = result.sensitivity.run_all(
            include_retargets=True,
            arguments={"tipping_gamma": {"null_hypothesis": float(result.psi(name))}},
        )["tipping_gamma"]
        assert named.status == "completed"
        assert result.sensitivity.tipping_gamma(null_hypothesis=0.5) == tipping_gamma(
            result, null_hypothesis=0.5
        )
    else:
        assert result.sensitivity.tipping_gamma() == tipping_gamma(result)
        assert tipping_gamma(result) == tipping_gamma(result, name, null_hypothesis=SOLE[name])
    result.assessment_cache.clear()


def test_several_candidates_leave_the_choice_to_the_caller() -> None:
    result = _fit(estimands=("ey1", "rr"))
    with pytest.raises(CapabilityError, match="several parameters"):
        tipping_gamma(result)
    item = result.sensitivity.run_all(include_retargets=True)["tipping_gamma"]
    assert item.status == "deferred"
    assert "choose an explicit estimand" in item.detail


def test_a_reported_ate_settles_the_bare_call() -> None:
    """X176-F7: the free function resolves a bare call as the facade does, so a reported
    ``ate`` wins beside other tiltable parameters on both paths."""
    result = _fit(estimands=("ey1", "ey0", "ate", "rr"))
    assert result.sensitivity.capability("tipping_gamma").available
    expected = tipping_gamma(result, "ate")
    assert tipping_gamma(result) == expected
    assert result.sensitivity.tipping_gamma() == expected
