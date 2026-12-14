"""Which arms a reported parameter name refers to.

Two sensitivity analyses -- the omitted-variable bound and the MNAR tilt -- are
functionals of *one* estimand rather than of the whole report, so each has to get from
the name a caller passed in (``"ate"``, or ``"ate[medium vs low]"``) back to the arms
that name is about.  With two arms the answer was a constant; with ``K`` it is a
statement about arm codes, and both modules would otherwise make it separately.

The map is **composed forward** through :func:`~cleverly.targets.parameter_name`, the
one place the naming convention lives, rather than parsed back out of the reported name
-- the rule :mod:`cleverly.longitudinal` follows for the same reason.  A label is the
user's own level, so ``"a vs b"`` is a perfectly legal label and a split on ``" vs "``
would file it under a contrast that does not exist instead of failing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .._refusal import Refusal, RefusalReason
from ..targets.base import arm_alias, parameter_name, stratum_alias

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators.base import TMLEResult
    from ..fluctuation.submodel import TargetGroup

__all__ = [
    "ArmParameter",
    "arm_parameter_keys",
    "arm_parameters",
    "conditional_stratum",
    "reported_arm_parameters",
    "stratum_parameter",
    "stratum_refusal",
]


@dataclass(frozen=True)
class ArmParameter:
    """One reported parameter, and the arms it is a functional of.

    Attributes
    ----------
    name:
        The reported name -- what indexes ``result.estimates``.
    stem:
        The target it came from, for messages.
    group:
        Which fluctuation carries its score equation, so a caller can reach the
        submodel the parameter was targeted with.
    arm:
        The arm the parameter is *about*: the one whose mean a level reports, and the
        non-reference arm of a contrast.
    versus:
        The arm a contrast is taken against, or ``None`` for a level.  For ``att`` and
        ``atc`` this is also the reference the propensity odds are formed against.
    stratum:
        The code of the baseline stratum the parameter conditions on, an index into
        ``data.strata_levels``, or ``None`` for a marginal parameter.  Only
        :func:`stratum_parameter` sets it, so :func:`arm_parameters` stays marginal.
    """

    name: str
    stem: str
    group: TargetGroup
    arm: float
    versus: float | None = None
    stratum: int | None = None

    def key(self, label: Callable[[float], Any]) -> Any:
        """This parameter as a :class:`~cleverly.ParameterKey`, in the reported labels.

        The forward map's own view of itself.  :func:`arm_parameter_keys` used to restate
        which field of an ``ArmParameter`` becomes which field of a key, which is the
        translation this class is for.

        Parameters
        ----------
        label : callable
            Maps an arm code to the level the fit reports it under, normally
            ``result.data.arm_label``.

        Returns
        -------
        ParameterKey
            The structured identity of this reported parameter.
        """
        from ..study import ParameterKey

        return ParameterKey(
            self.name,
            self.stem,
            value=label(self.arm),
            reference=None if self.versus is None else label(self.versus),
        )

    @property
    def conditions_on(self) -> float | None:
        """The arm this parameter conditions on, or ``None`` when it conditions on none.

        The contrast arm for ``att`` and the reference for ``atc`` -- the same rule
        :func:`~cleverly.inference.influence._conditional_effects` applies, since these
        are the same parameters seen from the sensitivity side.
        """
        if self.group == "att":
            return self.arm
        if self.group == "atc":
            return self.versus
        return None


def conditional_stratum(result: TMLEResult, estimand: str) -> tuple[Any, ...] | None:
    """The baseline stratum a reported alias conditions on, or ``None`` if it is marginal.

    Read off the structured key rather than the name: ``"a vs b"`` is a legal arm label,
    so a bracket in an alias does not by itself mean a stratum.
    """
    keys = getattr(result, "parameter_keys", None)
    key = keys.get(estimand) if keys else None
    return None if key is None else key.stratum


def stratum_refusal(result: TMLEResult, estimand: str, analysis: str) -> Refusal | None:
    """Why *analysis* cannot answer for a stratum-conditional alias, or ``None``.

    The fit really did report this parameter, so "not requested in this fit" would be a
    false statement about the sample rather than about coverage.  What is missing is the
    derivation: conditioning on a stratum changes the functional, and with it the Riesz
    representer the bound squares and the weights the tilt re-mixes.  Neither is obtained
    by relabelling the marginal one.
    """
    stratum = conditional_stratum(result, estimand)
    if stratum is None:
        return None
    marginal = estimand.rsplit("[", 1)[0]
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"estimand {estimand!r} is conditional on a baseline stratum, and {analysis} is "
        f"derived here for the marginal functional only. Conditioning changes the "
        f"parameter, so its representer is not the marginal one under another name.",
        alternative=(
            f"Ask for {marginal!r} to assess the marginal parameter, or fit the stratum as "
            f"its own study."
        ),
        roadmap="X82",
    )


def arm_parameters(result: TMLEResult) -> dict[str, ArmParameter]:
    """Every arm-indexed *linear* parameter this fit could have reported, by name.

    Linear in the outcome regression, which is what the omitted-variable bound needs and
    what the MNAR tilt can re-mix: the counterfactual means, their contrasts against the
    reference, and the two conditional effects.  Ratios are excluded here rather than
    filtered by each caller -- ``rr`` and ``or`` are not linear functionals, and the
    reason is the same one in both modules.

    Names are generated for every arm whether or not the fit reported them; callers
    intersect with ``result.estimates``.  Returns an empty mapping for a fit with no
    arms at all, so a continuous dose is refused by whatever the caller says rather than
    by an index error here.  A longitudinal fit has regimens, not arms, so it gets an
    empty mapping too, and the capability row of the analysis gives its refusal.
    """
    if result.assessment_family != "point":
        return {}
    data = result.data
    # A longitudinal result has nodes, not arms, and its data has no arm reader at all.
    if result.assessment_family != "point" or not data.has_arms:
        return {}
    if result.parameter_keys:
        structured: dict[str, ArmParameter] = {}
        for alias, key in result.parameter_keys.items():
            # A stratum-conditional alias is minted by copying the marginal key and
            # changing only ``alias`` and ``stratum`` (``CausalStudy._point_parameter_keys``),
            # so every field this map reads is the *marginal* one.  Admitting it here would
            # hand back an ``ArmParameter`` indistinguishable from the marginal parameter,
            # and the bound and the tilt would report the marginal quantity under the
            # stratum's name.  The conditional parameter is a different functional with its
            # own representer: :func:`stratum_parameter` builds it for the bound, and the
            # tilt refuses it by name.
            if key.stratum is not None:
                continue
            parameter = _structured_parameter(result, alias, key)
            if parameter is not None:
                structured[alias] = parameter
        return structured

    reference = result.config.reference_arm
    label = data.arm_label
    binary = data.is_binary_treatment
    out: dict[str, ArmParameter] = {}

    for arm in data.arm_codes:
        # ``ey`` labels its arms even on a two-armed fit -- see ``targets.builtin._ey``,
        # which says why -- so this name is the same at every arm count.
        name = parameter_name("ey", arm=label(arm))
        out[name] = ArmParameter(name, "ey", "mean", arm)
    if binary:
        # The two targets that name one of exactly two arms, and so exist only here.
        out["ey1"] = ArmParameter("ey1", "ey1", "mean", 1.0)
        out["ey0"] = ArmParameter("ey0", "ey0", "mean", 0.0)

    for arm in data.arm_codes:
        if arm == reference:
            continue
        for stem, group in (("ate", "mean"), ("att", "att"), ("atc", "atc")):
            # The two-armed report keeps the bare stems, exactly as
            # ``TargetContext.name_for`` collapses them.
            name = arm_alias(stem, arm=label(arm), versus=label(reference), collapse=binary)
            out[name] = ArmParameter(name, stem, group, arm, reference)
    return out


def _level_code(result: TMLEResult, value: object) -> float:
    """The arm code of a treatment level that structured metadata names."""
    levels = tuple(result.data.treatment_levels)
    try:
        return float(levels.index(value))
    except ValueError as error:
        raise ValueError(
            f"structured parameter metadata names treatment level {value!r}, "
            f"which is absent from the fitted levels {list(levels)}"
        ) from error


def _structured_parameter(
    result: TMLEResult, alias: str, key: Any, stratum: int | None = None
) -> ArmParameter | None:
    """The arm parameter a structured key names, or ``None`` when the key is not linear."""
    from ..targets import TARGETS

    if key.axis != "arm" or key.estimand not in {"ey", "ey1", "ey0", "ate", "att", "atc"}:
        return None
    if key.value is None:
        return None
    return ArmParameter(
        alias,
        key.estimand,
        TARGETS[key.estimand].group,
        _level_code(result, key.value),
        None if key.reference is None else _level_code(result, key.reference),
        stratum,
    )


def stratum_parameter(result: TMLEResult, estimand: str) -> ArmParameter | None:
    """The stratum-conditional arm parameter a reported alias names, or ``None``.

    The omitted-variable bound reads this function, and the missingness tilt does not.
    The parameter keeps the marginal key's arms and group and adds the stratum code, so
    the bound can restrict the marginal representer to the stratum's rows.

    Parameters
    ----------
    result : TMLEResult
        A fitted point-treatment result.
    estimand : str
        A reported alias.

    Returns
    -------
    ArmParameter or None
        The parameter with its ``stratum`` code, or ``None`` when the alias is marginal,
        not reported, or not a linear arm parameter.
    """
    if estimand not in result.estimates:
        return None
    keys = getattr(result, "parameter_keys", None)
    key = keys.get(estimand) if keys else None
    if key is None or key.stratum is None:
        return None
    code = list(result.data.strata_levels).index(tuple(key.stratum))
    return _structured_parameter(result, estimand, key, code)


def reported_arm_parameters(result: TMLEResult) -> dict[str, ArmParameter]:
    """The parameters of :func:`arm_parameters` that this fit reported, by name.

    The one eligibility rule of the omitted-variable bound and the MNAR tilt.  Each
    refuses a fit for which this mapping is empty, both in its fit-wide rule table and in
    the call, so a row and a call cannot disagree about which fit has nothing to assess.
    A natural-course, attributable, ratio-only, regime, shift, or MSM fit reports none.
    """
    return {
        name: parameter
        for name, parameter in arm_parameters(result).items()
        if name in result.estimates
    }


def arm_parameter_keys(result: TMLEResult) -> dict[str, Any]:
    """Resolve reported arm identities forward, respecting explicit metadata."""
    if result.parameter_keys:
        return result.parameter_keys
    if result.assessment_family != "point" or not result.data.has_arms:
        return {}
    from ..study import ParameterKey

    data = result.data
    keys = {
        name: parameter.key(data.arm_label)
        for name, parameter in reported_arm_parameters(result).items()
    }
    reference = result.config.reference_arm
    for arm in data.arm_codes:
        if arm == reference:
            continue
        for target in ("rr", "or"):
            alias = arm_alias(
                target,
                arm=data.arm_label(arm),
                versus=data.arm_label(reference),
                collapse=data.is_binary_treatment,
            )
            if alias in result.estimates:
                keys[alias] = ParameterKey(
                    alias, target, value=data.arm_label(arm), reference=data.arm_label(reference)
                )
    # A direct estimator fit lacks CausalStudy's structured keys. Reconstruct the
    # reported conditional aliases in the same direction as _point_parameter_keys.
    if data.has_strata:
        marginal = dict(keys)
        for code, level in enumerate(data.strata_levels):
            label = data.stratum_label(code)
            for alias, key in marginal.items():
                conditional = stratum_alias(alias, label)
                if conditional in result.estimates:
                    keys[conditional] = replace(key, alias=conditional, stratum=level)
    return keys
