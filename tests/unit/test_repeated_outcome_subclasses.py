"""Every sequential estimator fits a repeated outcome by the reduction, or refuses it.

A subclass shares :meth:`LTMLE.fit`, so it would fit a repeated outcome by inheritance
whether or not its own estimator reduces per horizon.  ``LTMLE.fit`` refuses a repeated
container for any estimator kind outside ``REPEATED_OUTCOME_KINDS``, and the refusal names
the kinds that fit one.  ``SDR`` and ``IPSI`` subclass ``_SequentialEstimator`` and not
``LTMLE``, so this test enumerates ``_SequentialEstimator`` and every concrete subclass the
package defines.  For each one it requires either the refusal before any learner runs or, for
a kind in the allowlist, the reduction: the estimate and influence curve at each horizon equal
those of the same class fitted on the end-of-study panel truncated after that horizon.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.interventions import Incremental
from cleverly.longitudinal import LTMLE, Repeated
from cleverly.longitudinal import estimator as sequential
from cleverly.longitudinal.estimator import _SequentialEstimator
from cleverly.riesz import _refusals as riesz_records

from .test_repeated_outcome import panel

ROLES: dict[str, Any] = {
    "outcome": Repeated(["Y1", "Y2", "Y3"]),
    "treatment": ["A1", "A2", "A3"],
    "baseline": ["W"],
    "time_varying": [["L1"], ["L2"], ["L3"]],
    "censoring": ["C1", "C2", "C3"],
}

#: The message every refusal shares: it names the missing piece and the kinds that fit one.
REFUSAL = "has no per-horizon reduction for a repeated outcome"


def _every_subclass() -> list[type[_SequentialEstimator]]:
    """Every concrete subclass the reduction-or-gate contract covers."""
    return [
        kind
        for kind in _concrete_subclasses()
        if kind.__name__ not in _SURVIVAL_ONLY and kind.__name__ not in _OWN_REFUSAL
    ]


def _concrete_subclasses() -> list[type[_SequentialEstimator]]:
    """Every concrete subclass of ``_SequentialEstimator``, after importing the package."""
    for module in pkgutil.walk_packages(cleverly.__path__, prefix="cleverly."):
        try:
            importlib.import_module(module.name)
        except ImportError:  # pragma: no cover - an optional extra is absent
            continue
    found: list[type[_SequentialEstimator]] = [_SequentialEstimator]
    index = 0
    while index < len(found):
        found.extend(
            child
            for child in found[index].__subclasses__()
            if child.__module__.startswith("cleverly") and child not in found
        )
        index += 1
    return [kind for kind in found if not inspect.isabstract(kind) and kind is not found[0]]


#: Subclasses that fit a survival design only and take no mechanism learner, so neither the
#: reduction nor the allowlist refusal applies: their own design check refuses the panel
#: before any learner, which ``test_a_survival_only_estimator_refuses_the_panel`` checks.
#: Subclasses that share an allowlisted kind's machinery but whose own catalog refuses a
#: repeated outcome, by class name to the record. ``RieszLTMLE`` runs ``LTMLE``'s recursion
#: (kind ``"tmle"``) with each node targeted by its Riesz representer; the Riesz catalog has no
#: at-risk audit of a per-horizon stage (R-X4), so it refuses the panel before any learner
#: rather than reduce. ``test_a_kind_with_its_own_refusal_refuses_before_any_learner`` checks it.
_OWN_REFUSAL: dict[str, Any] = {"RieszLTMLE": riesz_records.R_X4}

_SURVIVAL_ONLY = {
    "SurvivalCTMLE": "one baseline treatment held over every node (X91 part B)",
    "SurvivalDRTMLE": "one baseline treatment held over every node (X91 part F)",
}


class _Untouchable(LogisticRegression):
    """A learner that fails the test if a refusing estimator ever fits it."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner ran before the repeated-outcome refusal")


def _truncated_roles(horizon: int) -> dict[str, Any]:
    """The end-of-study roles of the panel truncated after ``horizon``."""
    nodes = range(1, horizon + 1)
    blocks = [[f"L{t}"] if t == 1 else [f"Y{t - 1}", f"L{t}"] for t in nodes]
    return {
        "outcome": f"Y{horizon}",
        "treatment": [f"A{t}" for t in nodes],
        "baseline": ["W"],
        "time_varying": blocks,
        "censoring": [f"C{t}" for t in nodes],
    }


def _plans(kind: type[_SequentialEstimator]) -> tuple[Any, str | None]:
    """The regimens a kind is handed, and its reference: tilts for ``IPSI``."""
    if getattr(kind, "_estimator", "tmle") == "ipsi":
        return [Incremental(0.5), Incremental(2.0)], None
    return {"never": 0, "always": 1}, "never"


def _fit(
    kind: type[_SequentialEstimator], learner: Any, roles: dict[str, Any] | None = None
) -> Any:
    regimens, reference = _plans(kind)
    # IPW fits no outcome regression and refuses an outcome learner when it is built.  The
    # parametric g-formula fits no pseudo-outcome regression and refuses that learner.
    estimator = getattr(kind, "_estimator", "tmle")
    outcomes = (
        {}
        if estimator == "ipw"
        else {"outcome_learner": learner}
        if estimator == "parametric_gformula"
        else {"outcome_learner": learner, "pseudo_learner": LinearRegression()}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return kind(
            regimens,
            reference=reference,
            **outcomes,
            treatment_learner=learner,
            censoring_learner=learner,
            n_folds=1,
            simultaneous=False,
            random_state=0,
        ).fit(panel(), **(ROLES if roles is None else roles))


def _assert_reduces(kind: type[_SequentialEstimator]) -> None:
    """W1 at one composition: each horizon equals the truncated end-of-study fit."""
    result = _fit(kind, LogisticRegression())
    labels = sorted(
        name[len("ey_regimen[") : -len(" @ t=1]")]
        for name in result
        if name.startswith("ey_regimen[") and name.endswith(" @ t=1]")
    )
    assert labels
    for horizon in (1, 2, 3):
        truncated = _fit(kind, LogisticRegression(), _truncated_roles(horizon))
        for label in labels:
            name = f"ey_regimen[{label} @ t={horizon}]"
            assert result.psi(name) == pytest.approx(
                truncated.psi(f"ey_regimen[{label}]"), rel=1e-10, abs=1e-12
            )
            np.testing.assert_allclose(
                result.influence_curves[name],
                truncated.influence_curves[f"ey_regimen[{label}]"],
                rtol=1e-10,
                atol=1e-12,
            )


def test_the_enumeration_reaches_every_sequential_estimator() -> None:
    """``SDR`` and ``IPSI`` are not ``LTMLE`` subclasses, so the walk starts above ``LTMLE``."""
    names = {kind.__name__ for kind in _every_subclass()}
    assert {"LTMLE", "SDR", "IPSI"} <= names
    assert not issubclass(cleverly.longitudinal.SDR, LTMLE)
    assert not issubclass(cleverly.longitudinal.IPSI, LTMLE)


@pytest.mark.parametrize("kind", _every_subclass(), ids=lambda kind: kind.__qualname__)
def test_each_estimator_reduces_or_refuses(kind: type[_SequentialEstimator]) -> None:
    if getattr(kind, "_estimator", "tmle") in sequential.REPEATED_OUTCOME_KINDS:
        _assert_reduces(kind)
        return
    with pytest.raises(CapabilityError, match=REFUSAL) as raised:
        _fit(kind, _Untouchable())
    assert str(raised.value).startswith(kind.__name__)
    for allowed in sequential.REPEATED_OUTCOME_KINDS:
        assert sequential._REPEATED_OUTCOME_NAMES[allowed] in str(raised.value)


#: The estimators whose reduction is not built.  Each is refused by the allowlist gate, which
#: ``test_each_estimator_reduces_or_refuses`` checks.  The strict xfail flips to a failure if the
#: reduction ever lands.  No roadmap item plans it: the owner removed the non-TMLE baseline
#: items on 2026-11-14, and ``LTMLE``, ``SDR`` and ``IPSI`` fit a repeated outcome.
_NO_REDUCTION_YET = {
    "parametric_gformula": "no per-horizon simulation of the truncated panel is built"
}


def _reduction_cases() -> list[Any]:
    return [
        pytest.param(
            kind,
            marks=pytest.mark.xfail(
                strict=True, reason=_NO_REDUCTION_YET[getattr(kind, "_estimator", "tmle")]
            ),
        )
        if getattr(kind, "_estimator", "tmle") in _NO_REDUCTION_YET
        else kind
        for kind in _every_subclass()
    ]


@pytest.mark.parametrize("kind", _reduction_cases(), ids=lambda kind: kind.__qualname__)
def test_an_allowlisted_kind_reduces(kind: type[_SequentialEstimator], monkeypatch: Any) -> None:
    """The allowlist is the only gate: add a kind to it and the fit reduces.

    This holds for every kind, which is why a later change that ships ``SDR`` or ``IPSI``
    edits that one line.  K1 (the fit key) is what lets the horizons of ``SDR`` and ``IPSI``
    stay apart.
    """
    monkeypatch.setattr(
        sequential,
        "REPEATED_OUTCOME_KINDS",
        frozenset({"tmle", getattr(kind, "_estimator", "tmle")}),
    )
    _assert_reduces(kind)


@pytest.mark.parametrize("name", sorted(_OWN_REFUSAL))
def test_a_kind_with_its_own_refusal_refuses_before_any_learner(name: str) -> None:
    """The kinds the enumeration sets aside refuse the panel with their own record."""
    kind = next(child for child in _concrete_subclasses() if child.__name__ == name)
    with pytest.raises(CapabilityError) as raised:
        _fit(kind, _Untouchable())
    assert raised.value.refusal == _OWN_REFUSAL[name]
    # Cross-fitted, the refusal still comes first: it is the design, not the split.
    with pytest.raises(CapabilityError) as raised, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kind(
            {"never": 0, "always": 1},
            reference="never",
            outcome_learner=_Untouchable(),
            pseudo_learner=LinearRegression(),
            treatment_learner=_Untouchable(),
            censoring_learner=_Untouchable(),
            n_folds=2,
            simultaneous=False,
            random_state=0,
        ).fit(panel(), **ROLES)
    assert raised.value.refusal == _OWN_REFUSAL[name]


def test_the_refusal_bites_on_a_subclass_of_another_kind() -> None:
    """A control: a subclass declaring a kind outside the allowlist is refused first."""

    class _Other(LTMLE):
        _estimator = "x"

    with pytest.raises(CapabilityError, match=REFUSAL):
        _fit(_Other, _Untouchable())


def test_an_allowlist_that_accepts_every_kind_lets_a_foreign_kind_through(
    monkeypatch: Any,
) -> None:
    """The mutation control N2 in miniature: refusing nothing means the learner runs."""

    class _Other(LTMLE):
        _estimator = "x"

    class _Everything:
        def __contains__(self, kind: object) -> bool:
            return True

    monkeypatch.setattr(sequential, "REPEATED_OUTCOME_KINDS", _Everything())
    with pytest.raises(AssertionError, match="a learner ran before"):
        _fit(_Other, _Untouchable())


def test_the_refusal_names_the_kinds_of_the_allowlist(monkeypatch: Any) -> None:
    monkeypatch.setattr(sequential, "REPEATED_OUTCOME_KINDS", frozenset({"tmle"}))
    refusal = sequential.repeated_outcome_refusal("SDR")
    assert refusal.reason is RefusalReason.API_REDIRECTION
    assert refusal.roadmap is None
    assert refusal.message() == (
        "SDR has no per-horizon reduction for a repeated outcome (outcome=Repeated([...])). "
        "LTMLE fits one. Each horizon is the end-of-study fit of the panel truncated after it."
    )
    monkeypatch.setattr(sequential, "REPEATED_OUTCOME_KINDS", frozenset({"tmle", "ipsi"}))
    assert "IPSI and LTMLE fit one." in sequential.repeated_outcome_refusal("SDR").message()
    monkeypatch.setattr(sequential, "REPEATED_OUTCOME_KINDS", frozenset({"tmle", "ipsi", "sdr"}))
    assert "IPSI, LTMLE and SDR fit one." in sequential.repeated_outcome_refusal("X").message()


@pytest.mark.parametrize("name", ["SurvivalCTMLE", "SurvivalDRTMLE"])
def test_a_survival_only_estimator_refuses_the_panel(name: str) -> None:
    """A survival-only estimator refuses the repeated-outcome panel before its learner runs."""
    from cleverly import longitudinal

    assert set(_SURVIVAL_ONLY) == {"SurvivalCTMLE", "SurvivalDRTMLE"}
    kind = getattr(longitudinal, name)
    with pytest.raises(CapabilityError, match=rf"^{name}"):
        kind({"a1": 1, "a0": 0}, reference="a0", outcome_learner=_Untouchable(), n_folds=1).fit(
            panel(), **ROLES
        )
