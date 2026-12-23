"""The estimate kind of each point-treatment estimate, which keys its few-cluster floor (X54 (l)).

A kind is one interval floor, and it covers only estimates that a study measures together
(:data:`~cleverly._inference_status.POINT_ESTIMAND_KINDS`). :func:`point_estimand_kind` reads
the estimate's name, the treatment's arm count, the working model's link and term count, the
declared regime and its treated share, an IPSI or tilt magnitude, a shift's size and route, and
the stratum a name carries. It reads no learner: a kind keys on the estimand and the declared
intervention, never on how a nuisance was fitted. A name it cannot place reads ``None`` with
the reason (:data:`~cleverly._inference_status.UNMEASURED_REASONS`), and the estimate is then
unmeasured below 40 clusters.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from .._inference_status import KIND_RANGES, MEASURED_SHIFT_BOUNDS
from ..inference.cluster import follow_share

if TYPE_CHECKING:
    from ..inference.influence import ArmsRead

__all__ = ["point_arms_read", "point_estimand_kind"]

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


def _codes_read(name: str, data: Any, objects: dict[str, Any]) -> tuple[float, ...] | None:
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
    pairs = {f"{a} vs {b}": (by_label[a], by_label[b]) for a in by_label for b in by_label}
    return pairs.get(inside)


def point_arms_read(names: Iterable[str], data: Any, estimator: Any) -> dict[str, ArmsRead]:
    """The arms each point-treatment estimate reads, for its count of sampled clusters.

    Parameters
    ----------
    names : iterable of str
        The reported names.
    data : CausalData
        The prepared data.
    estimator : TMLE, DRTMLE or AdaptiveIPTW
        The fitted estimator, read for its declared interventions.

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
        codes = _codes_read(name, data, objects)
        if codes is not None:
            out[name] = (
                "arm" if len(codes) == 1 else "smallest_arm",
                tuple((treatment == code) & observed for code in codes),
            )
    return out


def point_estimand_kind(
    name: str,
    *,
    estimator: Any,
    data: Any,
    regimes: Any,
    names: Sequence[str],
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
    family : str or None, default None
        The fit's floor family, read for a declared shift bound.

    Returns
    -------
    tuple of (str or None, str or None, float or None)
        The kind (a member of :data:`~cleverly._inference_status.POINT_ESTIMAND_KINDS`, or
        ``"ate"`` for the ATE), the reason when the kind is ``None``, and the follow share of a
        non-static regime or learned rule (``None`` for every other kind).
    """
    base = _stratum(name, data)
    if base is not None:
        kind, reason, follow = point_estimand_kind(
            base, estimator=estimator, data=data, regimes=regimes, names=names, family=family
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
        return f"msm_{link}", None, None
    if stem in ("cate_projection", "log_crr_projection"):
        terms = sum(1 for other in names if other.startswith(f"{stem}["))
        if terms != KIND_RANGES["projection_terms"]:
            return None, OUTSIDE, None
        return stem, None, None
    if stem in ("ey_optimal_rule", "ate_optimal_rule"):
        return None, "optimal target needs C3", None
    objects = _interventions(estimator)
    if stem == "ey_regime":
        kind, reason, follow = _regime(inside, objects, data, regimes)
        if kind is None:
            return None, reason, None
        return "regime_mean", None, follow
    if stem == "ate_regime":
        first, _, reference = inside.partition(" vs ")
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
        first, _, reference = inside.partition(" vs ")
        value = _scalar(getattr(objects.get(first), "delta", None))
        if not _in_range(value, "ipsi_delta"):
            return None, OUTSIDE, None
        if stem == "ey_ipsi":
            return "ipsi_mean", None, None
        if _scalar(getattr(objects.get(reference), "delta", None)) != 1.0:
            return None, OUTSIDE, None
        return "ipsi_contrast", None, None
    if stem in ("ey_rr_tilt", "ate_rr_tilt"):
        first, _, reference = inside.partition(" vs ")
        value = _scalar(getattr(objects.get(first), "delta", None))
        if not _in_range(value, "tilt_ratio"):
            return None, OUTSIDE, None
        if stem == "ey_rr_tilt":
            return "tilt_mean", None, None
        if _scalar(getattr(objects.get(reference), "delta", None)) != 1.0:
            return None, OUTSIDE, None
        return "tilt_contrast", None, None
    if stem in ("ey_policy", "ate_policy"):
        first, _, reference = inside.partition(" vs ")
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
        first, _, reference = inside.partition(" vs ")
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
