"""The catalog of the Riesz engine: which identified effects it fits, and every refusal.

:data:`CATALOG` is an ordered table of rows. :func:`availability` reads it top to bottom and
returns the record of the first row whose predicate matches the identified effect: a refusal
for a refused row, and available for a shipping row whose adapter is built (:data:`BUILT`). A
shipping row that is not built yet refuses with :data:`~cleverly.riesz._refusals.ENGINE_PENDING`.
An effect that no row matches is refused by default (R-G0), so a new estimand or design is
never fitted by an adapter that was not written for it.

The module imports :mod:`cleverly.study`, so it is imported inside the functions that call it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from .._refusal import Refusal
from ..data.causal_data import CausalData
from ..effect_modification import no_projection_target
from ..estimators._tuned_policies import declares_tuned
from ..interventions.base import Stochastic
from ..interventions.policy import JointPolicy, ModifiedPolicy, Piecewise, Scale, Shift
from ..longitudinal.data import LongitudinalData
from ..longitudinal.regimen import (
    declares_mtp,
    declares_policy,
    declares_separable,
    declares_tilt,
)
from ..methods import MethodAvailability
from ..study import (
    ATC,
    ATE,
    ATT,
    TRIAL_METHOD_REFUSAL,
    ControlledDirectEffect,
    CounterfactualMean,
    IncrementalEffect,
    IncrementalMean,
    ModifiedTreatmentPolicy,
    ModifiedTreatmentPolicyEffect,
    MSMProjection,
    NaturalCourseMean,
    OddsRatio,
    PopulationAttributableFraction,
    PopulationAttributableRisk,
    RegimeContrast,
    RegimeMean,
    RiskRatio,
)
from ..survival.data import CONTINUOUS_METHOD_REFUSAL, ContinuousSurvivalData
from ._refusals import (
    ENGINE_PENDING,
    R_G1,
    R_G2,
    R_G3,
    R_G4,
    R_G5,
    R_G6,
    R_G7,
    R_G8,
    R_L1,
    R_O4,
    R_X1,
    R_X2,
    R_X4,
    R_X5,
    no_adapter_refusal,
    strategy_pending_refusal,
)

if TYPE_CHECKING:
    from ..methods import RieszTMLEMethod
    from ..study import IdentifiedEffect

__all__ = [
    "BUILT",
    "BUILT_STRATEGIES",
    "CATALOG",
    "DEFAULT_DENY",
    "CatalogRow",
    "availability",
    "catalog_row",
    "configuration_refusal",
]

#: The id of the default-deny record, which no row of :data:`CATALOG` carries.
DEFAULT_DENY: Final[str] = "R-G0"

#: The ids of the shipping rows whose adapter is built. A shipping row outside it refuses with
#: :data:`~cleverly.riesz._refusals.ENGINE_PENDING` until its commit adds it here.
BUILT: frozenset[str] = frozenset(
    {"point-arm", "point-arm-mar", "point-mtp", "point-mtp-mar", "longitudinal-regimen"}
)

#: The representer strategies the built rows fit. A built row refuses another strategy before
#: any learner (:func:`~cleverly.riesz._refusals.strategy_pending_refusal`) until its commit
#: adds it here.
BUILT_STRATEGIES: frozenset[str] = frozenset({"analytic", "direct"})


@dataclass(frozen=True)
class CatalogRow:
    """One row of the catalog: a predicate on an identified effect and what it gets.

    Parameters
    ----------
    id : str
        The row's id: a refusal id of the plan, an unchanged shipped record, or a shipping
        cell.
    matches : callable
        Takes the identified effect and returns whether the row covers it.
    refusal : Refusal or callable or None
        The record of a refused row, or a callable of the effect that builds it. ``None`` for
        a shipping row.
    """

    id: str
    matches: Callable[[IdentifiedEffect], bool]
    refusal: Refusal | Callable[[IdentifiedEffect], Refusal] | None = None

    @property
    def ships(self) -> bool:
        """Whether the row is a shipping cell of the catalog."""
        return self.refusal is None

    def record(self, effect: IdentifiedEffect) -> Refusal | None:
        """The row's refusal for ``effect``, or ``None`` for a shipping row.

        Parameters
        ----------
        effect : IdentifiedEffect
            The identified effect the row matched.

        Returns
        -------
        Refusal or None
            The record.
        """
        if self.refusal is None or isinstance(self.refusal, Refusal):
            return self.refusal
        return self.refusal(effect)


# ------------------------------------------------------------------ what the predicates read


def _data(effect: IdentifiedEffect) -> Any:
    return getattr(effect._study, "data", None)


def _design(effect: IdentifiedEffect) -> Any:
    return getattr(effect._study, "design", None)


def _items(interventions: Any) -> tuple[Any, ...]:
    """The declared interventions as a tuple: a mapping's values, or the sequence itself."""
    if isinstance(interventions, Mapping):
        return tuple(interventions.values())
    if isinstance(interventions, (tuple, list)):
        return tuple(interventions)
    return (interventions,)


def _point(effect: IdentifiedEffect) -> bool:
    return isinstance(_data(effect), CausalData) and not effect.functional.longitudinal


def _point_discrete(effect: IdentifiedEffect) -> bool:
    """A point effect on a treatment with arms (a scalar or an all-categorical vector)."""
    data = _data(effect)
    return _point(effect) and bool(getattr(data, "has_arms", False))


def _scalar_dose(effect: IdentifiedEffect) -> bool:
    """A point effect on one continuous dose with no declared atom."""
    data = _data(effect)
    return (
        _point(effect)
        and getattr(data, "treatment_kind", None) == "continuous"
        and not getattr(data, "dose_atoms", ())
    )


def _plain_point(effect: IdentifiedEffect) -> bool:
    """A point design the shipping rows cover: no recorded-treatment indicator, no strata."""
    data = _data(effect)
    return (
        effect.functional.treatment_missingness is None
        and effect.functional.intermediate is None
        and not getattr(data, "has_strata", False)
    )


def _policies(effect: IdentifiedEffect) -> tuple[Any, ...]:
    return _items(effect.functional.interventions)


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _shipped_arithmetic(policy: Any) -> bool:
    """``Shift`` or ``Scale``, uncapped or with a declared numeric cap, or a ``Piecewise``."""
    if isinstance(policy, (Shift, Scale)):
        return policy.cap is None or _numeric(policy.cap)
    return isinstance(policy, Piecewise)


def _shipped_pieces(policy: Any) -> bool:
    """A deterministic ``ModifiedPolicy`` of pieces, none of which sends its interval to an atom."""
    return (
        isinstance(policy, ModifiedPolicy)
        and policy.randomizer is None
        and policy.apply is None
        and isinstance(policy.pieces, tuple)
        and all(piece.to_atom is None for piece in policy.pieces)
    )


def _uncatalogued_policy(policy: Any) -> bool:
    """A policy form R-G6 names: an atom-valued piece, a tuned cap, a joint or randomized policy."""
    if isinstance(policy, JointPolicy):
        return True
    if isinstance(policy, ModifiedPolicy):
        if policy.randomizer is not None or policy.apply is not None:
            return True
        pieces = policy.pieces if isinstance(policy.pieces, tuple) else ()
        return any(piece.to_atom is not None for piece in pieces)
    return bool(declares_tuned((policy,)))


def _is_mtp(effect: IdentifiedEffect) -> bool:
    return isinstance(effect.estimand, (ModifiedTreatmentPolicy, ModifiedTreatmentPolicyEffect))


def _point_mtp_outside(effect: IdentifiedEffect) -> bool:
    """R-G6: a policy outside the two shipped point rows, of a form the record names."""
    functional = effect.functional
    if functional.longitudinal:
        return _is_mtp(effect) or declares_mtp(functional.interventions)
    if not _is_mtp(effect):
        return False
    data = _data(effect)
    if getattr(data, "treatment_kind", None) == "vector":
        return True
    if not getattr(data, "is_continuous_treatment", False):
        # A label map, pieces on numeric labels, or arithmetic on a categorical node.
        return True
    return any(_uncatalogued_policy(policy) for policy in _policies(effect))


def _stochastic(effect: IdentifiedEffect) -> bool:
    """R-G3: a stochastic regime of a point treatment, or a regimen with a stochastic node."""
    functional = effect.functional
    if not isinstance(effect.estimand, (RegimeMean, RegimeContrast)):
        return False
    if functional.longitudinal:
        return declares_policy(functional.interventions)
    return any(isinstance(item, Stochastic) for item in _items(functional.interventions))


def _learned(effect: IdentifiedEffect) -> bool:
    """R-G7: a learned or optimal rule, or a learned longitudinal regimen."""
    functional = effect.functional
    if functional.axis == "learned_rule":
        return True
    return functional.longitudinal and any(
        getattr(item, "learned", False) is True for item in _items(functional.interventions)
    )


def _tilt(effect: IdentifiedEffect) -> bool:
    """R-X1: an incremental or risk-ratio tilt, point or longitudinal."""
    functional = effect.functional
    return (
        isinstance(effect.estimand, (IncrementalMean, IncrementalEffect))
        or functional.axis in ("ipsi", "rr_tilt")
        or (functional.longitudinal and declares_tilt(functional.interventions))
    )


def _horizon_or_survival(effect: IdentifiedEffect) -> bool:
    """R-X4: binned survival data, horizons, restricted means, a repeated outcome, separable."""
    functional = effect.functional
    data = _data(effect)
    if isinstance(data, LongitudinalData) and (
        data.is_survival or data.is_competing or data.is_repeated
    ):
        return True
    if functional.horizons or functional.restricted_horizons:
        return True
    return functional.longitudinal and declares_separable(functional.interventions)


def _point_arm(effect: IdentifiedEffect) -> bool:
    return isinstance(effect.estimand, (CounterfactualMean, ATE, RiskRatio, OddsRatio)) and (
        _point_discrete(effect) and _plain_point(effect) and effect.functional.axis == "arm"
    )


def _point_mtp(effect: IdentifiedEffect) -> bool:
    return (
        _is_mtp(effect)
        and _scalar_dose(effect)
        and _plain_point(effect)
        and all(
            _shipped_arithmetic(policy) or _shipped_pieces(policy) for policy in _policies(effect)
        )
    )


def _regimen(effect: IdentifiedEffect) -> bool:
    """Static or deterministic dynamic regimens, end-of-study outcome, categorical nodes.

    The predicate does not lean on the rows before it: it excludes every regimen form and
    outcome they refuse, so dropping a refused row can never make its effects available.
    """
    data = _data(effect)
    functional = effect.functional
    regimens = functional.interventions
    return (
        isinstance(effect.estimand, (RegimeMean, RegimeContrast))
        and isinstance(data, LongitudinalData)
        and functional.longitudinal
        and functional.msm is None
        and not _horizon_or_survival(effect)
        and not _learned(effect)
        and not data.has_continuous_node
        and not data.has_mixed_node
        and not declares_policy(regimens)
        and not declares_mtp(regimens)
        and not declares_tilt(regimens)
    )


def _missing_outcome(effect: IdentifiedEffect) -> bool:
    return effect.functional.missingness is not None


#: The rows, in the order :func:`availability` reads them. The first four are the shipped
#: records of the branches that return before the Riesz record (trial, dose response,
#: continuous-time survival, the effect-modification rewrite), R-X5 now among them.
CATALOG: Final[tuple[CatalogRow, ...]] = (
    CatalogRow("trial", lambda effect: effect.functional.axis == "trial", TRIAL_METHOD_REFUSAL),
    CatalogRow("R-X5", lambda effect: effect.functional.axis == "dose_response", R_X5),
    CatalogRow(
        "continuous-survival",
        lambda effect: isinstance(_data(effect), ContinuousSurvivalData),
        CONTINUOUS_METHOD_REFUSAL,
    ),
    CatalogRow(
        "effect-modification",
        lambda effect: effect.functional.axis == "effect_modification",
        no_projection_target("riesz_tmle"),
    ),
    CatalogRow(
        "R-X2",
        lambda effect: (
            isinstance(effect.estimand, ControlledDirectEffect)
            or effect.functional.intermediate is not None
        ),
        R_X2,
    ),
    CatalogRow("R-G7", _learned, R_G7),
    CatalogRow("R-X1", _tilt, R_X1),
    CatalogRow(
        "R-G4",
        lambda effect: (
            isinstance(effect.estimand, MSMProjection) or effect.functional.msm is not None
        ),
        R_G4,
    ),
    CatalogRow("R-X4", _horizon_or_survival, R_X4),
    CatalogRow("R-G1", lambda effect: isinstance(effect.estimand, (ATT, ATC)), R_G1),
    CatalogRow(
        "R-G2",
        lambda effect: isinstance(
            effect.estimand,
            (NaturalCourseMean, PopulationAttributableRisk, PopulationAttributableFraction),
        ),
        R_G2,
    ),
    CatalogRow("R-G3", _stochastic, R_G3),
    CatalogRow(
        "R-G5",
        lambda effect: (
            isinstance(effect.estimand, (RegimeMean, RegimeContrast))
            and not effect.functional.longitudinal
        ),
        R_G5,
    ),
    CatalogRow("R-G6", _point_mtp_outside, R_G6),
    CatalogRow(
        "R-G8",
        lambda effect: _point(effect) and effect.functional.treatment_missingness is not None,
        R_G8,
    ),
    CatalogRow("point-arm", lambda effect: _point_arm(effect) and not _missing_outcome(effect)),
    CatalogRow("point-arm-mar", lambda effect: _point_arm(effect) and _missing_outcome(effect)),
    CatalogRow("point-mtp", lambda effect: _point_mtp(effect) and not _missing_outcome(effect)),
    CatalogRow("point-mtp-mar", lambda effect: _point_mtp(effect) and _missing_outcome(effect)),
    CatalogRow("longitudinal-regimen", _regimen),
)


def catalog_row(effect: IdentifiedEffect) -> CatalogRow | None:
    """The first row of :data:`CATALOG` that matches ``effect``, or ``None``.

    Parameters
    ----------
    effect : IdentifiedEffect
        An identified effect bound to its study.

    Returns
    -------
    CatalogRow or None
        ``None`` when no row matches, which :func:`availability` refuses by default (R-G0).
    """
    return next((row for row in CATALOG if row.matches(effect)), None)


def availability(effect: IdentifiedEffect) -> MethodAvailability:
    """The ``riesz_tmle`` record of ``effect``.

    Parameters
    ----------
    effect : IdentifiedEffect
        An identified effect bound to its study.

    Returns
    -------
    MethodAvailability
        Available for a built shipping row; :data:`~cleverly.riesz._refusals.ENGINE_PENDING`
        for a shipping row not built yet; the row's record for a refused row; R-G0 when no row
        matches.
    """
    row = catalog_row(effect)
    if row is None:
        return MethodAvailability(
            "riesz_tmle", False, no_adapter_refusal(type(effect.estimand).__name__)
        )
    if row.ships:
        if row.id in BUILT:
            return MethodAvailability("riesz_tmle", True, None)
        return MethodAvailability("riesz_tmle", False, ENGINE_PENDING)
    return MethodAvailability("riesz_tmle", False, row.record(effect))


def configuration_refusal(method: RieszTMLEMethod, effect: IdentifiedEffect) -> Refusal | None:
    """Why an available effect refuses this configuration before any learner, or ``None``.

    The method object refuses what it can decide alone at construction. This reads the
    design: a longitudinal fit without cross-fitting (R-L1), a weighted submodel beside
    several policies, whose clever-covariate columns overlap on every row (R-O4), and a
    representer strategy the effect's built row does not fit yet.

    Parameters
    ----------
    method : RieszTMLEMethod
        The normalized method.
    effect : IdentifiedEffect
        The identified effect the method would fit.

    Returns
    -------
    Refusal or None
        The first refusal that applies.
    """
    if effect.functional.longitudinal and not method.cross_fitting.enabled:
        return R_L1
    if method.targeting.submodel == "weighted" and _is_mtp(effect) and len(_policies(effect)) > 1:
        return R_O4
    if method.representer.kind not in BUILT_STRATEGIES:
        return strategy_pending_refusal(method.representer.kind)
    return None
