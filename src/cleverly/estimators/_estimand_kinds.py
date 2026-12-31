"""The estimate kind of each point-treatment estimate, which keys its few-cluster floor (X54 (l)).

A kind is one interval floor, and it covers only estimates that a study measures together
(:data:`~cleverly._inference_status.POINT_ESTIMAND_KINDS`). :func:`point_estimand_kind` reads
the estimate's name, the treatment's arm count, the working model's link and term count, the
evaluated model's arms, weights and design (:class:`PointModelScope`), the declared regime and
its treated share, an IPSI or tilt magnitude, a shift's size and route, and the stratum a name
carries. It reads no learner: a kind keys on the estimand and the declared
intervention, never on how a nuisance was fitted. A name it cannot place reads ``None`` with
the reason (:data:`~cleverly._inference_status.UNMEASURED_REASONS`), and the estimate is then
unmeasured below 40 clusters.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from .._inference_status import KIND_RANGES, MEASURED_SHIFT_BOUNDS
from .._model_scope import between_cluster_direction, cluster_shares, equal_weights
from ..inference.cluster import follow_share
from ..targets.base import _check_parameter_names, arm_alias, parameter_name, stratum_alias

if TYPE_CHECKING:
    from ..inference.influence import ArmsRead

__all__ = ["PointModelScope", "point_arms_read", "point_estimand_kind", "point_model_scope"]

#: The kinds a name's stem reads on a binary treatment, with no magnitude.
_BINARY_STEMS: Final[dict[str, str]] = {
    "ey0": "arm_mean",
    "ey1": "arm_mean",
    "att": "att",
    "atc": "atc",
    "rr": "rr",
    "or": "or",
    "ey_obs": "ey_obs",
    "par": "par",
    "paf": "paf",
}
#: The stratum kinds, by the kind of the name without its stratum.
_STRATUM_KINDS: Final[frozenset[str]] = frozenset(
    {"arm_mean", "ate", "att", "atc", "rr", "or", "ey_obs", "par", "paf"}
)
#: The three-arm kinds, by stem.
_ARMS3_STEMS: Final[dict[str, str]] = {
    "ey": "arms3_mean",
    "ate": "arms3_contrast",
    "rr": "arms3_rr",
    "or": "arms3_or",
}
OUTSIDE: Final[str] = "outside the measured magnitudes"
NO_STUDY: Final[str] = "no floor study"

Kind = tuple[str | None, str | None, float | None]


def _point_aliases(
    axis: str,
    target: str,
    labels: Sequence[Any],
    reference: float,
    natural: str | None = None,
    flip: bool = False,
) -> Iterator[tuple[str, Any, Any]]:
    """Yield each marginal alias, its level or term, and its comparator in report order."""
    if axis == "arm":
        binary = len(labels) == 2
        if target in ("ey0", "ey1"):
            yield target, labels[int(target == "ey1")], None
        elif target == "ey_obs":
            yield target, None, None
        elif target in ("par", "paf"):
            ref = labels[int(reference)]
            yield arm_alias(target, arm=ref, collapse=binary), ref, None
        elif target == "ey":
            for value in labels:
                yield parameter_name(target, arm=value), value, None
        else:
            ref = labels[int(reference)]
            for i, value in enumerate(labels):
                if i != reference:
                    yield arm_alias(target, arm=value, versus=ref, collapse=binary), value, ref
    elif axis == "learned_rule":
        rule = labels[0]
        if target.startswith("ate_"):
            for comparator in labels[1:]:
                a, b = (comparator, rule) if reference == 0 else (rule, comparator)
                yield parameter_name(target, arm=a, versus=b), a, b
            if natural is not None:
                a, b = (natural, rule) if flip else (rule, natural)
                yield parameter_name(target, arm=a, versus=b), a, b
        elif target == "ey_known_regime":
            for value in labels[1:]:
                yield parameter_name(target, arm=value), value, None
        elif target == "ey_natural_course":
            if natural is not None:
                yield parameter_name(target, arm=natural), natural, None
        else:
            yield parameter_name(target, arm=rule), rule, None
    elif target.startswith("ate_"):
        for i, value in enumerate(labels):
            if i != reference:
                ref = labels[int(reference)]
                yield parameter_name(target, arm=value, versus=ref), value, ref
    else:
        for value in labels:
            yield parameter_name(target, arm=value), value, None


def _point_labels(estimator: Any, data: Any, nuisance: Any = None) -> Sequence[Any]:
    """Use the retained axis on a retarget and the declared axis before fitting."""
    axis = estimator._axis
    if axis == "arm":
        return tuple(data.arm_label(code) for code in data.arm_codes)
    if axis in ("msm", "effect_modification"):
        return tuple(getattr(estimator if nuisance is None else nuisance, axis).terms)
    if axis in ("policy", "rr_tilt"):
        if nuisance is not None:
            return tuple(nuisance.policies.names)
        from ._tuned_policies import _policy_label

        return tuple(_policy_label(policy, data.has_strata) for policy in estimator.policies)
    if axis == "ipsi":
        if nuisance is not None:
            return tuple(nuisance.incremental.names)
        return tuple(item.name for item in estimator.incremental)
    if nuisance is not None:
        return tuple(nuisance.regimes.names)
    names = tuple(item.name for item in estimator.interventions)
    return (estimator.learned_rule.name, *names) if axis == "learned_rule" else names


def _check_point_names(
    estimator: Any, data: Any, targets: Sequence[str], reference: float, nuisance: Any = None
) -> None:
    """Check only requested built-ins. Custom builders own their own names."""
    from ..targets import TARGETS
    from ..targets.builtin import BUILTIN_TARGETS

    labels = _point_labels(estimator, data, nuisance)
    axis = estimator._axis
    natural = getattr(estimator.natural_course, "name", None)
    marginal = [
        (
            alias,
            f"{target} level {value!r}"
            if other is None
            else f"{target} {value!r} against {other!r}",
        )
        for target in targets
        if any(TARGETS.get(target) is item for item in BUILTIN_TARGETS)
        for alias, value, other in _point_aliases(
            axis, target, labels, reference, natural, estimator._natural_course_flip()
        )
    ]

    def entries() -> Iterator[tuple[str, str]]:
        yield from marginal
        for code in range(data.n_strata):
            label = data.stratum_label(code)
            for alias, owner in marginal:
                yield stratum_alias(alias, label), f"{owner} in stratum {code} ({label!r})"

    _check_parameter_names(entries())


def _split(name: str) -> tuple[str, str | None]:
    """The stem and bracket content of a name: ``("ate_regime", "a vs b")``."""
    if not name.endswith("]") or "[" not in name:
        return name, None
    stem, _, inside = name[:-1].partition("[")
    return stem, inside


def _stratum(name: str, data: Any) -> str | None:
    """The name without its stratum suffix, when the last bracket is one of the fit's strata."""
    if getattr(data, "strata", None) is None or not name.endswith("]"):
        return None
    base, _, label = name[:-1].rpartition("[")
    labels = {data.stratum_label(code) for code in range(data.n_strata)}
    return base if base and label in labels else None


def _weights(data: Any) -> np.ndarray | None:
    return np.asarray(data.weights, dtype=float) if data.is_weighted else None


def _n_arms(data: Any) -> int | None:
    try:
        return int(data.n_arms)
    except Exception:  # a continuous or vector treatment has no arms
        return None


def _interventions(estimator: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for attribute in ("interventions", "incremental", "policies"):
        for item in getattr(estimator, attribute, None) or ():
            out[str(getattr(item, "name", ""))] = item
    return out


def _regime_shares(label: str, data: Any, regimes: Any) -> tuple[float, float] | None:
    """The treated share and the follow share of a regime column, or ``None`` when absent."""
    if regimes is None or label not in regimes.names:
        return None
    density = np.asarray(regimes.values[:, :, regimes.names.index(label)], dtype=float)
    weights = _weights(data)
    w = np.ones(density.shape[0]) if weights is None else weights
    treated = float(np.sum(w * density[:, -1]) / np.sum(w))
    codes = np.asarray(data.treatment, dtype=float)
    rows = np.arange(density.shape[0])
    valid = np.isfinite(codes)
    taken = np.full(density.shape[0], np.nan)
    taken[valid] = density[rows[valid], codes[valid].astype(int)]
    observed = np.asarray(data.observed, dtype=bool) & valid
    follow = follow_share(np.where(valid, taken, 0.0), weights=weights, counted=observed)
    return treated, follow


def _regime(label: str, objects: dict[str, Any], data: Any, regimes: Any) -> Kind:
    """``("static", None, None)``, ``("regime", None, follow)`` or ``None`` with a reason."""
    from ..interventions import Rule, Static, Stochastic

    item = objects.get(label)
    if isinstance(item, Static):
        return "static", None, None
    known = (isinstance(item, Rule) and item.rule_kind == "known") or (
        isinstance(item, Stochastic) and item.density_kind == "known"
    )
    if not known:
        return None, NO_STUDY, None
    shares = _regime_shares(label, data, regimes)
    if shares is None:
        return None, NO_STUDY, None
    treated, follow = shares
    low, high = _bounds("regime_treated_share")
    if not low <= treated <= high:
        return None, OUTSIDE, None
    return "regime", None, follow


def _scalar(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bounds(key: str) -> tuple[float, float]:
    """The ``(low, high)`` range ``KIND_RANGES`` records under ``key``."""
    low, high = cast("tuple[float, float]", KIND_RANGES[key])
    return float(low), float(high)


def _in_range(value: float | None, key: str) -> bool:
    low, high = _bounds(key)
    return value is not None and low <= value <= high


def _shift(item: Any, data: Any, estimator: Any, family: str | None, kind: str) -> str | None:
    """``None`` when a shift policy is inside its measured range, else the reason."""
    from ..interventions import Shift
    from ..interventions.tuning import is_tuner

    if not isinstance(item, Shift):
        return OUTSIDE
    if is_tuner(item.cap):
        return "data-tuned policy"
    if estimator.ratio_route(data).route != KIND_RANGES["shift_route"]:
        return OUTSIDE
    bound = MEASURED_SHIFT_BOUNDS.get((family, kind))
    if bound is not None:
        dose = np.asarray(data.treatment, dtype=float)
        sd = float(np.std(dose[np.isfinite(dose)], ddof=1))
        if not abs(float(item.delta)) / sd <= bound:
            return OUTSIDE
    return None


#: The stems that read every arm of a categorical treatment: the natural-course family and the
#: working models, whose projection pools the arms.
_ALL_ARM_STEMS: Final[frozenset[str]] = frozenset(
    {"ey_obs", "par", "paf", "msm", "cate_projection", "log_crr_projection"}
)
_CONTRAST_STEMS: Final[frozenset[str]] = frozenset({"ate", "rr", "or", "att", "atc"})


def _codes_read(
    name: str, data: Any, objects: dict[str, Any], reference: float = 0.0
) -> tuple[float, ...] | None:
    """The arm codes one estimate of a categorical treatment reads, ``None`` when not known."""
    from ..interventions import Static

    codes = tuple(data.arm_codes)
    stem, inside = _split(_stratum(name, data) or name)
    if stem in _ALL_ARM_STEMS:
        # A projection of one arm contrast on three or more arms does not say which arms.
        return codes if len(codes) == 2 or not stem.endswith("_projection") else None
    if inside is None:
        if len(codes) != 2:
            return None
        if stem in _CONTRAST_STEMS:
            return codes
        return {"ey0": codes[:1], "ey1": codes[1:]}.get(stem)
    by_label: dict[str, float] = {}
    if stem in ("ey_regime", "ate_regime"):
        levels = {data.arm_label(code): code for code in codes}
        by_label = {
            label: levels[item.level]
            for label, item in objects.items()
            if isinstance(item, Static) and item.level in levels
        }
    elif stem == "ey" or stem in _CONTRAST_STEMS:
        by_label = {str(data.arm_label(code)): code for code in codes}
    if stem in ("ey", "ey_regime"):
        return (by_label[inside],) if inside in by_label else None
    # Compose each pair forward: a label may hold the separator itself.
    if stem == "ate_regime":
        labels = tuple(objects)
        if not 0 <= reference < len(labels):
            return None
        ref = labels[int(reference)]
    elif stem in _CONTRAST_STEMS and reference in codes:
        ref = str(data.arm_label(int(reference)))
    else:
        return None
    if ref in by_label:
        for label, code in by_label.items():
            if label != ref and f"{label} vs {ref}" == inside:
                return code, by_label[ref]
    return None


def point_arms_read(
    names: Iterable[str], data: Any, estimator: Any, reference: float = 0.0
) -> dict[str, ArmsRead]:
    """The arms each point-treatment estimate reads, for its count of sampled clusters.

    Parameters
    ----------
    names : iterable of str
        The reported names.
    data : CausalData
        The prepared data.
    estimator : TMLE, DRTMLE or AdaptiveIPTW
        The fitted estimator, read for its declared interventions.
    reference : float, default 0
        The resolved arm code or intervention position.

    Returns
    -------
    dict of str to tuple
        The ``reads`` of :class:`~cleverly.inference.influence.ClusterReference`. A continuous
        treatment has no arms by design, so its estimates count every cluster. A cluster with
        no observed outcome in an arm cannot show how it responds, so each arm holds only the
        rows whose outcome is observed. An estimate whose arms are not known, such as a
        stochastic or learned regime's, is left out.
    """
    if data.treatment_kind == "vector":
        return {}
    observed = np.asarray(data.observed, dtype=bool).reshape(-1)
    if data.is_continuous_treatment:
        return dict.fromkeys(names, ("all", (observed,)))
    treatment = np.asarray(data.treatment, dtype=float).reshape(-1)
    objects = _interventions(estimator)
    out: dict[str, ArmsRead] = {}
    for name in names:
        codes = _codes_read(name, data, objects, reference)
        if codes is not None:
            out[name] = (
                "arm" if len(codes) == 1 else "smallest_arm",
                tuple((treatment == code) & observed for code in codes),
            )
    return out


@dataclass(frozen=True)
class PointModelScope:
    """Why the coefficients of a fit's working model or projection have no measured kind.

    Parameters
    ----------
    reasons : Mapping or None, default None
        For each term of the evaluated model, the reason its coefficient has no kind, or ``None``
        inside the measured scope. ``None`` for a model that was not read (:meth:`unread`).
    """

    reasons: Mapping[str, str | None] | None = None

    @classmethod
    def unread(cls) -> PointModelScope:
        """The scope of a model whose floor needs no reading.

        A fit outside the floor families reads one default floor for every estimate, and a fit
        without clusters reads none, so neither asks about its model.

        Returns
        -------
        PointModelScope
            A scope that gives no reason for any term.
        """
        return cls()

    def reason(self, term: str) -> str | None:
        """Why the coefficient of ``term`` has no kind.

        Parameters
        ----------
        term : str
            A term of the evaluated model.

        Returns
        -------
        str or None
            A member of :data:`~cleverly._inference_status.UNMEASURED_REASONS`, or ``None`` when
            the study's scope covers the coefficient.
        """
        return None if self.reasons is None else self.reasons[term]


def point_model_scope(nuisance: Any, data: Any) -> PointModelScope | None:
    """Read a fit's evaluated working model or projection against what the floor study ran.

    ``few-cluster-point-estimands`` ran one model of four terms and one projection of two, on two
    arms, with equal projection weights and a covariate that varies within clusters. The whole
    model is outside that scope with another number of terms, with another treatment, with unequal
    weights on rows that count, or with a combination of its terms, taken over both arms together,
    that varies only between clusters. One coefficient is outside it when too few of the clusters
    decide it. Another choice of four or two terms is not checked, so it reads the entry as an
    extrapolation.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The fit's nuisances, which hold the evaluated arrays.
    data : CausalData
        The prepared data those arrays were evaluated on.

    Returns
    -------
    PointModelScope or None
        The reason of every term, or ``None`` when the fit has no working model or projection.
    """
    model = nuisance.msm
    measured = KIND_RANGES["point_msm_terms"]
    if model is None:
        model = nuisance.effect_modification
        measured = KIND_RANGES["projection_terms"]
    if model is None:
        return None
    outside = PointModelScope(dict.fromkeys(model.terms, OUTSIDE))
    # The arm count comes before the arrays: a dose stores one row for every unit.
    if len(model.terms) != measured or _n_arms(data) != 2:
        return outside
    design = np.asarray(model.design, dtype=float)
    if nuisance.msm is None:
        # A projection averages one contrast over the rows: one cell, with equal weights.
        design = design[:, None, :]
        weights = np.ones(design.shape[:2])
    else:
        weights = np.asarray(model.weights, dtype=float)
    observation = np.asarray(data.weights, dtype=float)
    if not equal_weights(weights, observation > 0):
        return outside
    # Both arms side by side: a difference between them can vary only between clusters while each
    # arm varies within them.
    if between_cluster_direction(design.reshape(len(design), -1), data.cluster, observation):
        return outside
    shares = cluster_shares(design, weights, data.cluster, observation)
    # A share of exactly the bound, which arithmetic can round down, meets it.
    least = cast(float, KIND_RANGES["msm_cluster_share"]) * (1.0 - 1e-12)
    return PointModelScope(
        {
            term: OUTSIDE if share < least else None
            for term, share in zip(model.terms, shares, strict=True)
        }
    )


def _model_reason(name: str, term: str, scope: PointModelScope | None) -> str | None:
    """The reason of one coefficient, from the scope that its fit must have built."""
    if scope is None:
        raise RuntimeError(
            f"internal error: {name!r} is a coefficient of a fit that holds no evaluated model"
        )
    return scope.reason(term)


def _contrast_sides(
    name: str, stem: str, estimator: Any, data: Any, regimes: Any, objects: dict[str, Any]
) -> tuple[str, str]:
    """Read the reported sides, including labels containing the contrast separator."""
    if not hasattr(estimator, "_axis"):
        # A classification from declarations alone has no fitted reference.
        left = [a for a in objects if name.startswith(f"{stem}[{a} vs ")]
        right = [b for b in objects if name.endswith(f" vs {b}]")]
        if (
            len(left) == len(right) == 1
            and parameter_name(stem, arm=left[0], versus=right[0]) == name
        ):
            return left[0], right[0]
        return "", ""
    labels = regimes.names if regimes is not None else _point_labels(estimator, data)
    reference = regimes.reference if regimes is not None else estimator._reference_arm(data)
    for alias, first, second in _point_aliases(
        estimator._axis,
        stem,
        labels,
        reference,
        getattr(estimator.natural_course, "name", None),
        estimator._natural_course_flip(),
    ):
        if alias == name:
            return first, second
    return "", ""


def point_estimand_kind(
    name: str,
    *,
    estimator: Any,
    data: Any,
    regimes: Any,
    names: Sequence[str],
    scope: PointModelScope | None,
    family: str | None = None,
) -> Kind:
    """The kind of one point-treatment estimate, the reason it has none, and its follow share.

    Parameters
    ----------
    name : str
        The estimate's reported name.
    estimator : TMLE or DRTMLE
        The fitted estimator, read for its declared interventions, working model and route.
    data : CausalData
        The prepared data, read for the arm count, the strata, the weights and the treatment.
    regimes : RegimeSet or None
        The fit's evaluated regime densities, read for a regime's treated and follow shares.
    names : sequence of str
        Every name the fit reports, read for a working model's or projection's term count.
    scope : PointModelScope or None
        What the fit's evaluated model says about its coefficients (:func:`point_model_scope`),
        ``None`` only for a fit without a working model or projection.
    family : str or None, default None
        The fit's floor family, read for a declared shift bound.

    Returns
    -------
    tuple of (str or None, str or None, float or None)
        The kind (a member of :data:`~cleverly._inference_status.POINT_ESTIMAND_KINDS`, or
        ``"ate"`` for the ATE), the reason when the kind is ``None``, and the follow share of a
        non-static regime or learned rule (``None`` for every other kind).

    Raises
    ------
    RuntimeError
        If a coefficient comes without the scope of its model, which is an internal error.
    """
    base = _stratum(name, data)
    if base is not None:
        kind, reason, follow = point_estimand_kind(
            base,
            estimator=estimator,
            data=data,
            regimes=regimes,
            names=names,
            scope=scope,
            family=family,
        )
        if kind is None:
            return None, reason, None
        if kind not in _STRATUM_KINDS:
            return None, NO_STUDY, None
        return f"stratum_{kind}", None, None
    stem, inside = _split(name)
    arms = _n_arms(data)
    if inside is None:
        if stem == "ate":
            return "ate", None, None
        if stem in _BINARY_STEMS and arms == 2:
            return _BINARY_STEMS[stem], None, None
        return None, NO_STUDY, None
    if stem in _ARMS3_STEMS or stem in ("att", "atc"):
        if arms is not None and arms >= 4:
            return None, "four or more arms", None
        if arms == 3 and stem in _ARMS3_STEMS:
            return _ARMS3_STEMS[stem], None, None
        if arms == 2 and stem == "ey":
            return "arm_mean", None, None
        return None, NO_STUDY, None
    if stem == "msm":
        link = getattr(getattr(estimator, "msm", None), "link", None)
        terms = sum(1 for other in names if other.startswith("msm["))
        if link is None or terms != KIND_RANGES["point_msm_terms"]:
            return None, OUTSIDE, None
        reason = _model_reason(name, inside, scope)
        return (f"msm_{link}" if reason is None else None), reason, None
    if stem in ("cate_projection", "log_crr_projection"):
        terms = sum(1 for other in names if other.startswith(f"{stem}["))
        if terms != KIND_RANGES["projection_terms"]:
            return None, OUTSIDE, None
        reason = _model_reason(name, inside, scope)
        return (stem if reason is None else None), reason, None
    if stem in ("ey_optimal_rule", "ate_optimal_rule"):
        return None, "optimal target needs C3", None
    objects = _interventions(estimator)
    first, reference = inside, ""
    if stem in ("ate_regime", "ate_ipsi", "ate_rr_tilt", "ate_policy", "ate_learned_rule"):
        first, reference = _contrast_sides(name, stem, estimator, data, regimes, objects)
    if stem == "ey_regime":
        kind, reason, follow = _regime(inside, objects, data, regimes)
        if kind is None:
            return None, reason, None
        return "regime_mean", None, follow
    if stem == "ate_regime":
        side, side_reason, follow = _regime(first, objects, data, regimes)
        ref, _, _ = _regime(reference, objects, data, regimes)
        if ref != "static":
            if side not in (None, "static"):
                return None, "two non-static regimens", None
            return None, NO_STUDY, None
        if side is None:
            return None, side_reason, None
        return "regime_contrast", None, follow
    if stem in ("ey_ipsi", "ate_ipsi"):
        value = _scalar(getattr(objects.get(first), "delta", None))
        if not _in_range(value, "ipsi_delta"):
            return None, OUTSIDE, None
        if stem == "ey_ipsi":
            return "ipsi_mean", None, None
        if _scalar(getattr(objects.get(reference), "delta", None)) != 1.0:
            return None, OUTSIDE, None
        return "ipsi_contrast", None, None
    if stem in ("ey_rr_tilt", "ate_rr_tilt"):
        value = _scalar(getattr(objects.get(first), "delta", None))
        if not _in_range(value, "tilt_ratio"):
            return None, OUTSIDE, None
        if stem == "ey_rr_tilt":
            return "tilt_mean", None, None
        if _scalar(getattr(objects.get(reference), "delta", None)) != 1.0:
            return None, OUTSIDE, None
        return "tilt_contrast", None, None
    if stem in ("ey_policy", "ate_policy"):
        kind = "shift_mean" if stem == "ey_policy" else "shift_contrast"
        reason = _shift(objects.get(first), data, estimator, family, kind)
        if reason is not None:
            return None, reason, None
        if stem == "ate_policy":
            natural = objects.get(reference)
            if _shift(natural, data, estimator, family, kind) is not None or (
                _scalar(getattr(natural, "delta", None)) != 0.0
            ):
                return None, OUTSIDE, None
        return kind, None, None
    if stem in ("ey_learned_rule", "ate_learned_rule"):
        shares = _regime_shares(first, data, regimes)
        follow = None if shares is None else shares[1]
        if stem == "ey_learned_rule":
            return "learned_rule_mean", None, follow
        from ..interventions import NaturalCourse, Static

        other = objects.get(reference)
        if isinstance(other, Static):
            return "learned_rule_contrast_static", None, follow
        if isinstance(other, NaturalCourse) or reference == "natural course":
            return "learned_rule_contrast_natural", None, follow
        return None, NO_STUDY, None
    if stem == "ey_known_regime":
        return "known_regime_mean", None, None
    if stem == "ey_natural_course":
        return "natural_course_mean", None, None
    return None, NO_STUDY, None
