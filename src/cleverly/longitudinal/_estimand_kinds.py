"""The panel design and regimen kind each ``LTMLE`` estimate's few-cluster floor is keyed on.

X54 (l): an ``LTMLE`` estimate's floor is the entry of
:data:`~cleverly._inference_status.LONGITUDINAL_ESTIMAND_FLOORS` at its fit's family, its panel
design (:func:`panel_design`) and its kind, which the regimen or the pair of regimens it reads
decides (:func:`regimen_kind`, :func:`contrast_kind`). Neither reads a learner.
:class:`FloorScope` holds what the fit itself decides: its family, its design, its policy-ratio
route, whether the study of its design fitted its recursion, and whether a study ran its bound.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np

from .. import _inference_status
from .._inference_status import KIND_RANGES, MEASURED_DESIGNS, PanelDesign
from ..data.known_mechanism import divided_censoring_at, divided_treatment_at
from ..data.weighting import MIN_EFFECTIVE_SAMPLE_SIZE
from ..inference.cluster import follow_share
from ..utils.bounds import resolve_cumulative_g_bounds
from .regimen import DynamicRegimen, Regimen

__all__ = [
    "FloorScope",
    "contrast_kind",
    "level_kind",
    "measured_cumulative_bounds",
    "panel_design",
    "policy_magnitude",
    "regimen_kind",
]

RegimenClass = Literal["always", "never", "static", "rule", "stochastic", "policy"]
OUTSIDE: Final[str] = "outside the measured magnitudes"
NO_STUDY: Final[str] = "no floor study"
DESIGNS: Final[str] = "outside the measured designs"
TWO_NON_STATIC: Final[str] = "two non-static regimens"
#: The relative size below which a variance share or a projection weight is rounding error.
_FLAT: Final[float] = 1e-9

#: The largest assigned probability a stochastic kind admits, past rounding.
_PROBABILITY_CAP: Final[float] = cast(float, KIND_RANGES["stochastic_probability"]) + 1e-9

#: The kind of a level, by its regimen class.
_LEVEL_KINDS: Final[dict[str, str]] = {
    "always": "arm_mean_always_never",
    "never": "arm_mean_always_never",
    "static": "arm_mean_static",
    "rule": "rule_mean",
    "stochastic": "stochastic_mean",
    "policy": "policy_mean",
}
_STATIC: Final[frozenset[str]] = frozenset({"always", "never", "static"})


def panel_design(data: Any) -> PanelDesign | None:
    """The fit's panel design, or ``None`` outside the measured designs.

    ``levels`` is :math:`L` when every node is categorical and every node observing more than one
    value observes exactly :math:`\\{0, \\dots, L-1\\}`. A node observed at one value is a
    constant node, which the fit already labels, and sets no level. ``levels`` is
    ``"continuous"`` for one uncensored continuous node or two censored ones. ``censoring`` is
    ``"censored"`` when the panel holds a realized censoring event (``has_censoring``). A fit with
    ``eliminate=`` has no design: its panel holds the prevented causes' events as censoring, and its
    weights carry a factor for them that no floor study fitted.

    Parameters
    ----------
    data : LongitudinalData
        The fit's prepared panel.

    Returns
    -------
    PanelDesign or None
        A member of :data:`~cleverly._inference_status.MEASURED_DESIGNS`, or ``None``.
    """
    nodes = int(data.n_times)
    if nodes > 3 or data.treatment_held or data.is_repeated or data.eliminated:
        return None
    censoring: Literal["none", "censored"] = "censored" if data.has_censoring else "none"
    outcome: Literal["end", "survival", "competing"] = (
        "competing" if data.is_competing else "survival" if data.is_survival else "end"
    )
    kinds = {data.node_kind(time) for time in range(1, nodes + 1)}
    if kinds == {"continuous"}:
        design = PanelDesign(nodes, "continuous", censoring, outcome)
        return design if design in MEASURED_DESIGNS else None
    if kinds != {"categorical"}:
        return None
    sets = set()
    for time in range(1, nodes + 1):
        values = np.asarray(data.treatment[:, time - 1], dtype=float)
        observed = frozenset(np.unique(values[np.isfinite(values)]).tolist())
        if len(observed) > 1:
            sets.add(observed)
    if len(sets) != 1:
        return None
    (observed,) = sets
    levels = len(observed)
    if observed != frozenset(float(code) for code in range(levels)) or levels not in (2, 3):
        return None
    design = PanelDesign(nodes, levels, censoring, outcome)
    return design if design in MEASURED_DESIGNS else None


@dataclass(frozen=True)
class FloorScope:
    """What a fit decides about its estimates' floors, before any one of them is named.

    Parameters
    ----------
    family : str or None, default None
        The fit's floor family (:func:`~cleverly._inference_status.longitudinal_floor_family`).
    design : PanelDesign or None, default None
        The fit's panel design (:func:`panel_design`), ``None`` outside the measured designs.
    policy_route : str or None, default None
        The route of the fit's policy ratios (``LTMLE.ratio_route``), ``None`` when no node
        holds a dose.
    measured_curve : bool, default True
        Whether a curve outcome was fitted by the recursion the floor studies fitted: one
        iterated-mean recursion per horizon, with no projection onto a monotone curve. A hazard
        fit and an isotonic one are other estimators, so their curves read ``"no floor study"``.
    measured_bounds : bool, default True
        Whether the fit's cumulative bound lies where the floor studies ran
        (:func:`measured_cumulative_bounds`).
    """

    family: str | None = None
    design: PanelDesign | None = None
    policy_route: str | None = None
    measured_curve: bool = True
    measured_bounds: bool = True

    def read(
        self, kind: str | None, reason: str | None, data: Any, *regimens: Any
    ) -> tuple[str | None, str | None]:
        """The kind and reason of an estimate of ``regimens`` on this fit.

        No kind keeps its name on a fit whose cumulative bound no study ran.
        A policy kind keeps its name only on the measured ratio route and within its key's shift
        bound (:data:`~cleverly._inference_status.MEASURED_SHIFT_BOUNDS`). A policy key without a
        bound is outside the measured magnitudes.

        Parameters
        ----------
        kind : str or None
            The kind :func:`level_kind` or :func:`contrast_kind` read.
        reason : str or None
            Its reason when it is ``None``.
        data : LongitudinalData
            The fit's prepared panel.
        *regimens : Regimen or DynamicRegimen
            The regimens the estimate reads.

        Returns
        -------
        tuple of (str or None, str or None)
            The kind and the reason, unchanged inside the measured scope.
        """
        if kind is None or self.design is None:
            return kind, reason
        if self.design.outcome != "end" and not self.measured_curve:
            return None, NO_STUDY
        if not self.measured_bounds:
            return None, OUTSIDE
        if kind in ("policy_mean", "policy_contrast"):
            if self.policy_route != KIND_RANGES["policy_route"]:
                return None, OUTSIDE
            bound = _inference_status.MEASURED_SHIFT_BOUNDS.get((self.family, self.design, kind))
            if bound is None or not policy_magnitude(regimens, data) <= bound:
                return None, OUTSIDE
        return kind, reason

    def read_model(
        self, kind: str, model: Any, fits: Sequence[Any], data: Any
    ) -> list[tuple[str | None, str | None]]:
        """The kind and reason of each coefficient of a working model on this fit.

        Every coefficient pools every plan of the model, so the kind keeps its name only when the
        study covers each of them: a static plan, a known rule or density followed at least as often
        as the measured one, or a ``Shift`` on the measured route within the measured size
        (:data:`~cleverly._inference_status.MEASURED_MODEL_PLANS`). Each plan is read as the fit ran
        it (:func:`regimen_kind`). The study gave every plan and row the same projection weight, and
        its covariates vary within clusters, so a model with unequal weights or a term that varies
        only between clusters (:func:`_between_cluster_term`) is outside the measured magnitudes.
        So is a coefficient that too few of the clusters decide (:func:`_cluster_shares`).
        A coefficient that reads two rules or densities and no static plan is their contrast, which
        has no kind of its own (:func:`contrast_kind`), so it has none here.

        Parameters
        ----------
        kind : str
            ``msm_<link>``, for a model with the measured term count.
        model : RegimenMSM
            The evaluated working model.
        fits : sequence of RegimenFit
            The fit of each cell of the model.
        data : LongitudinalData
            The fit's prepared panel.

        Returns
        -------
        list of tuple of (str or None, str or None)
            For each term in order, the kind and no reason, or no kind and its reason.
        """
        terms = len(model.terms)
        measured, reason = self.read(kind, None, data)
        if measured is None or self.design is None:
            return [(measured, reason)] * terms
        outside: list[tuple[str | None, str | None]] = [(None, OUTSIDE)] * terms
        weights = np.asarray(model.weights, dtype=float)
        if not np.allclose(weights, weights.flat[0], rtol=1e-12, atol=0.0):
            return outside
        if _between_cluster_term(model.design, data):
            return outside
        static: set[str] = set()
        moving: set[str] = set()
        # A curve's plan has one cell per horizon, and every cell holds the same plan.
        for fit in {fit.regimen.label: fit for fit in fits}.values():
            klass, why, follow = regimen_kind(fit.regimen, self.design, data, fit)
            if klass is None:
                return [(None, why)] * terms
            if klass in _STATIC:
                static.add(fit.regimen.label)
                continue
            if klass != "policy":
                moving.add(fit.regimen.label)
            bound = _inference_status.MEASURED_MODEL_PLANS.get(
                (cast(str, self.family), self.design, klass)
            )
            if bound is None:
                return outside
            if klass == "policy":
                inside = (
                    self.policy_route == KIND_RANGES["policy_route"]
                    and policy_magnitude((fit.regimen,), data) <= bound
                )
            else:
                inside = follow is not None and follow >= bound
            if not inside:
                return outside
        reads = cells_read(model, data)
        labels = np.array([cell.label for cell in model.cells], dtype=object)
        shares = _cluster_shares(model, data)
        out: list[tuple[str | None, str | None]] = []
        for term in range(terms):
            plans = set(labels[reads[:, term]])
            if not plans & static and len(plans & moving) > 1:
                out.append((None, TWO_NON_STATIC))
            elif shares[term] < cast(float, KIND_RANGES["msm_cluster_share"]):
                out.append((None, OUTSIDE))
            else:
                out.append((kind, None))
        return out


def _between_cluster_term(design: Any, data: Any) -> bool:
    """Whether some combination of a working model's terms varies only between clusters.

    Such a term, like a site's size, has one value per cluster, so its coefficient is learned
    from as many points as there are clusters. The floor study's covariates vary within clusters.

    Parameters
    ----------
    design : ndarray
        ``(n, cells, terms)``, the evaluated working model.
    data : LongitudinalData
        The fit's prepared panel.

    Returns
    -------
    bool
        ``True`` when, in some cell, the terms span fewer directions within clusters than over
        the rows.
    """
    if data.cluster is None:
        return False
    rows = np.asarray(data.weights, dtype=float) > 0
    cluster = np.unique(np.asarray(data.cluster)[rows], return_inverse=True)[1]
    size = np.bincount(cluster).astype(float)
    for cell in range(design.shape[1]):
        values = np.asarray(design[rows, cell, :], dtype=float)
        centred = values - values.mean(axis=0)
        spread = np.sqrt(np.mean(centred**2, axis=0))
        varies = spread > _FLAT * np.maximum(1.0, np.abs(values).max(axis=0))
        if not varies.any():
            continue
        centred = centred[:, varies] / spread[varies]
        # The share of each direction's variance that lies within clusters.
        total = centred.T @ centred
        sums = np.stack([np.bincount(cluster, weights=column) for column in centred.T], axis=1)
        within = total - (sums / size[:, None]).T @ sums
        roots, axes = np.linalg.eigh(total)
        kept = roots > _FLAT * roots[-1]
        white = axes[:, kept] / np.sqrt(roots[kept])
        if np.linalg.eigvalsh(white.T @ within @ white)[0] < _FLAT:
            return True
    return False


def _loadings(model: Any, data: Any) -> np.ndarray:
    """The ``(n, cells, terms)`` weight of each row and plan in each least-squares coefficient.

    A least-squares coefficient is a sum over cells and rows of the plan's mean times
    :math:`(X^\\top W X)^{-1} w_{c,i} x_{c,i}`. Each column is scaled to a largest entry of one,
    which changes no comparison inside a coefficient.
    """
    design = np.asarray(model.design, dtype=float)
    design = design / np.maximum(np.abs(design).max(axis=(0, 1)), np.finfo(float).tiny)
    weights = np.asarray(data.weights, dtype=float)[:, None] * np.asarray(model.weights, float)
    gram = np.einsum("ic,icp,icq->pq", weights, design, design, optimize=True)
    return np.asarray(weights[:, :, None] * (design @ np.linalg.pinv(gram)), dtype=float)


def cells_read(model: Any, data: Any) -> np.ndarray:
    """The cells of a working model that each coefficient reads.

    Parameters
    ----------
    model : RegimenMSM
        The evaluated working model.
    data : LongitudinalData
        The fit's prepared panel.

    Returns
    -------
    ndarray of bool
        ``(cells, terms)``. A cell whose every weight (:func:`_loadings`) is zero does not move the
        coefficient.
    """
    loads = np.abs(_loadings(model, data)).max(axis=0)
    return np.asarray(loads > _FLAT * loads.max(axis=0), dtype=bool)


def _cluster_shares(model: Any, data: Any) -> np.ndarray:
    """The clusters that decide each coefficient, as a share of the fit's effective count.

    A cluster's part in a coefficient is the sum of its squared weights (:func:`_loadings`), and
    the effective number of the parts is :math:`(\\sum_g p_g)^2 / \\sum_g p_g^2`. The intercept of
    an intercept-only model reads the fit's own count, a share of one. The interaction of a plan
    with a subgroup that two of ten clusters hold reads about 0.2.
    """
    loads = _loadings(model, data)
    if data.cluster is None:
        return np.ones(loads.shape[2])
    weights = np.asarray(data.weights, dtype=float)
    codes = np.unique(np.asarray(data.cluster), return_inverse=True)[1]

    def count(parts: np.ndarray) -> float:
        by_cluster = np.bincount(codes, weights=parts)
        return float(by_cluster.sum() ** 2 / np.sum(by_cluster**2))

    fit = count(weights**2)
    return np.array([count(part) / fit for part in np.sum(loads**2, axis=1).T])


def measured_cumulative_bounds(data: Any, g_bounds: tuple[float, float]) -> bool:
    """Whether the floor studies cover a fit's lower bound on the cumulative probability.

    The studies estimated every mechanism under ``g_bounds="auto"``. A smaller fixed bound admits
    weights they never met, and on an estimated mechanism one cluster with a fitted probability
    near zero can then carry the whole standard error. A larger bound clips more rows, which
    :data:`~cleverly._inference_status.TRUNCATED_CUMULATIVE_STATUS` reads for a mean or a
    contrast, and which takes a working-model coefficient off its entry. They also ran the true
    mechanism without truncation, so a fit whose every node factor is declared known is covered
    at any bound.

    Parameters
    ----------
    data : LongitudinalData
        The fit's prepared panel.
    g_bounds : tuple of float
        The ``(lower, upper)`` pair the fit or the replay ran, resolved. A refit can hold the pair
        its parent resolved on a larger panel, which is smaller than its own default.

    Returns
    -------
    bool
        ``True`` for a lower bound of at least the one ``"auto"`` resolves to on this panel, and
        for a panel whose every treatment and censoring factor the fit divides by is declared. A
        ``mechanism_law="sample"`` declaration beside weights has an estimated tilt and does not
        count, and neither does a retention declared beside an estimated treatment. ``False`` on
        a panel too small for ``"auto"``, declared or not.
    """
    size = data.effective_n
    if size < MIN_EFFECTIVE_SAMPLE_SIZE:
        return False
    known = data.known_mechanisms
    if known is not None:
        # An undeclared mechanism is ``()``, and a held treatment has one entry. The retention of
        # a panel that lost no row is one, whatever was declared.
        factors = [[divided_treatment_at(data, k + 1) for k in range(len(known.treatment))]]
        if data.has_censoring:
            factors.append([divided_censoring_at(data, k + 1) for k in range(len(known.censoring))])
        if all(nodes and all(values is not None for values in nodes) for nodes in factors):
            return True
    return g_bounds[0] >= resolve_cumulative_g_bounds("auto", size)[0]


def policy_magnitude(regimens: tuple[Any, ...], data: Any) -> float:
    r"""The largest :math:`|\delta_k| / \mathrm{sd}(A_k)` over the nodes and shift regimens.

    The standard deviation is over the rows that reach node :math:`k`, unweighted.

    Parameters
    ----------
    regimens : tuple of DynamicRegimen
        Regimens whose every node is a ``Shift``.
    data : LongitudinalData
        The fit's prepared panel.

    Returns
    -------
    float
        The magnitude the policy kinds are measured over.
    """
    treatment = np.asarray(data.treatment, dtype=float)
    reached, _ = _reached(data)
    spread = [np.std(treatment[reached[:, k], k], ddof=1) for k in range(treatment.shape[1])]
    return max(
        abs(float(node.delta)) / float(sd)
        for regimen in regimens
        for node, sd in zip(regimen.plan, spread, strict=True)
    )


def _code(data: Any, time: int, value: object) -> int | None:
    try:
        return list(data.treatment_levels[time - 1]).index(value)
    except (ValueError, IndexError):
        return None


def _static_class(regimen: Any, design: PanelDesign | None, data: Any) -> RegimenClass:
    """``"always"``, ``"never"`` or ``"static"`` for a plan of constants."""
    if design is None or design.levels == "continuous":
        # A panel outside the measured designs, a mixed node included, reads no level set.
        return "static"
    values = regimen.values if isinstance(regimen, Regimen) else regimen.plan
    return _codes_class([_code(data, time, value) for time, value in enumerate(values, 1)], design)


def _codes_class(codes: Sequence[int | None], design: PanelDesign | None) -> RegimenClass:
    """The class of the plan that sets one level code per node (a dose has no code)."""
    if design is None or design.levels == "continuous" or None in codes:
        return "static"
    top = int(design.levels) - 1
    if all(code == top for code in codes):
        return "always"
    if all(code == 0 for code in codes):
        return "never"
    return "static"


def _reached(data: Any) -> tuple[np.ndarray, np.ndarray]:
    """The ``(n, T)`` nodes each row reaches, and whether each row is under observation there."""
    treatment = np.asarray(data.treatment, dtype=float)
    reached = np.isfinite(treatment)
    event = getattr(data, "event", None)
    if event is not None:
        before = np.zeros_like(reached)
        before[:, 1:] = np.asarray(event, dtype=bool)[:, :-1]
        reached &= ~before
    nodes = reached.shape[1]
    last = np.where(reached.any(axis=1), nodes - 1 - np.argmax(reached[:, ::-1], axis=1), 0)
    uncensored = np.asarray(data.uncensored, dtype=bool)
    counted = uncensored[np.arange(uncensored.shape[0]), last]
    return reached, counted


def _follow(fit: Any, data: Any) -> float:
    """The follow share of a rule or stochastic regimen on the fit's rows."""
    treatment = np.asarray(data.treatment, dtype=float)
    reached, counted = _reached(data)
    nodes = treatment.shape[1]
    q = np.full(treatment.shape, np.nan)
    assignment = np.asarray(fit.assignment, dtype=float)
    policy = tuple(fit.policy) if fit.policy else (None,) * nodes
    for k in range(nodes):
        rows = reached[:, k]
        density = policy[k] if k < len(policy) else None
        if density is not None:
            values = np.asarray(density, dtype=float)
            codes = np.where(rows, treatment[:, k], 0).astype(int)
            q[rows, k] = values[np.arange(values.shape[0]), codes][rows]
        else:
            q[rows, k] = (treatment[rows, k] == assignment[rows, k]).astype(float)
    weights = np.asarray(data.weights, dtype=float) if data.is_weighted else None
    return follow_share(q, weights=weights, counted=counted)


def _largest_probability(fit: Any, data: Any) -> float:
    """The largest probability a stochastic plan assigns at a node, over the rows that reach it.

    A node the fit ran without a density has a level assigned with probability one.
    """
    if any(density is None for density in fit.policy):
        return 1.0
    reached, _ = _reached(data)
    return max(
        float(np.max(np.asarray(density, dtype=float)[reached[:, k]], initial=0.0))
        for k, density in enumerate(fit.policy)
    )


def _constant_plan(fit: Any, data: Any) -> tuple[int, ...] | None:
    """The one level code per node that a fit assigned every row it reaches, or ``None``.

    On a dose node the entry is the truncated dose, which :func:`_codes_class` does not read.
    A constant rule and a point-mass density are then the static plan of those codes: the fit
    collapsed the density (``Plan.collapsed``), so its estimate and interval are the static plan's.
    """
    if fit is None or any(density is not None for density in fit.policy or ()):
        return None
    assignment = np.asarray(fit.assignment, dtype=float)
    reached, _ = _reached(data)
    codes = [np.unique(assignment[reached[:, k], k]) for k in range(assignment.shape[1])]
    if any(node.size != 1 or not np.isfinite(node[0]) for node in codes):
        return None
    return tuple(int(node[0]) for node in codes)


def regimen_kind(
    regimen: Any, design: PanelDesign | None, data: Any, fit: Any = None
) -> tuple[RegimenClass | None, str | None, float | None]:
    """The class of one regimen, the reason it has none, and its follow share.

    With ``fit`` the class is the one of the plan the fit ran, so a plan reads one class however
    it was written. A rule or density that gives every row it reaches the same level is the static
    plan of those levels, and a density with only zeros and ones is a rule. A density keeps the
    class ``"stochastic"`` only while no probability it assigns exceeds the measured density's
    largest (``KIND_RANGES["stochastic_probability"]``): the variance of the weights grows towards
    a deterministic plan, which the follow share does not show.

    Parameters
    ----------
    regimen : Regimen or DynamicRegimen
        The plan.
    design : PanelDesign or None
        The fit's design (:func:`panel_design`).
    data : LongitudinalData
        The fit's prepared panel.
    fit : RegimenFit or None, default None
        The plan's fit, read for the arms a rule assigned this sample and a stochastic node's
        densities; ``None`` leaves the follow share unset.

    Returns
    -------
    tuple of (str or None, str or None, float or None)
        ``"always"``, ``"never"``, ``"static"``, ``"rule"``, ``"stochastic"`` or ``"policy"``;
        the reason when the class is ``None``; the follow share of a rule or stochastic plan.
    """
    from ..interventions import Shift, Stochastic
    from ..interventions.tuning import is_tuner

    if isinstance(regimen, Regimen):
        return _static_class(regimen, design, data), None, None
    if not isinstance(regimen, DynamicRegimen):
        return None, NO_STUDY, None
    from ..interventions import Incremental

    plan = regimen.plan
    if any(isinstance(node, Incremental) for node in plan):
        return None, NO_STUDY, None
    if not any(callable(node) or isinstance(node, Stochastic) for node in plan) and not any(
        regimen.is_mtp(time) for time in range(1, len(plan) + 1)
    ):
        return _static_class(regimen, design, data), None, None
    mtp = [regimen.is_mtp(time) for time in range(1, len(plan) + 1)]
    if any(mtp):
        shifts = [node for node in plan if isinstance(node, Shift)]
        if not all(mtp) or len(shifts) != len(plan):
            return None, OUTSIDE, None
        if any(is_tuner(node.cap) for node in shifts):
            return None, "data-tuned policy", None
        if fit is not None and getattr(fit, "ratio_trim", None) is not None:
            return None, OUTSIDE, None
        return "policy", None, None
    densities = [node for node in plan if isinstance(node, Stochastic)]
    if any(node.density_kind != "known" for node in densities):
        return None, NO_STUDY, None
    if any(callable(node) and not isinstance(node, Stochastic) for node in plan) and (
        regimen.rule_kind != "known"
    ):
        return None, NO_STUDY, None
    constant = _constant_plan(fit, data)
    if constant is not None:
        return _codes_class(constant, design), None, None
    follow = None if fit is None else _follow(fit, data)
    # The fit runs a one-hot density as the rule it equals, so only a kept density is stochastic.
    kept = fit is None or any(density is not None for density in fit.policy or ())
    if not (densities and kept):
        return "rule", None, follow
    if fit is not None and not _largest_probability(fit, data) <= _PROBABILITY_CAP:
        return None, OUTSIDE, None
    return "stochastic", None, follow


def level_kind(
    regimen: Any, design: PanelDesign | None, data: Any, fit: Any = None
) -> tuple[str | None, str | None, float | None]:
    """The kind of a regimen's level (mean, risk or incidence), its reason and follow share."""
    klass, reason, follow = regimen_kind(regimen, design, data, fit)
    if klass is None:
        return None, reason, None
    return _LEVEL_KINDS[klass], None, follow


def _natural(regimen: Any) -> bool:
    from ..interventions import Shift

    plan = getattr(regimen, "plan", ())
    return bool(plan) and all(isinstance(node, Shift) and float(node.delta) == 0.0 for node in plan)


def contrast_kind(
    first: Any,
    second: Any,
    design: PanelDesign | None,
    data: Any,
    fits: tuple[Any, Any] = (None, None),
) -> tuple[str | None, str | None, float | None]:
    """The kind of the contrast of two regimens, its reason, and the non-static side's follow share.

    Parameters
    ----------
    first, second : Regimen or DynamicRegimen
        The regimen and the reference.
    design : PanelDesign or None
        The fit's design.
    data : LongitudinalData
        The fit's prepared panel.
    fits : tuple of (RegimenFit or None, RegimenFit or None), default (None, None)
        The two plans' fits, read for the follow share.

    Returns
    -------
    tuple of (str or None, str or None, float or None)
        The kind, the reason when it is ``None``, and the follow share of a rule or stochastic
        side.
    """
    one, one_reason, one_follow = regimen_kind(first, design, data, fits[0])
    two, two_reason, two_follow = regimen_kind(second, design, data, fits[1])
    if one is None or two is None:
        return None, one_reason if one is None else two_reason, None
    if {one, two} == {"always", "never"}:
        return "contrast_always_never", None, None
    if one in _STATIC and two in _STATIC:
        return "contrast_static", None, None
    if one == "policy" and two == "policy":
        if _natural(second) or _natural(first):
            return "policy_contrast", None, None
        return None, TWO_NON_STATIC, None
    if one in _STATIC or two in _STATIC:
        other, follow = (two, two_follow) if one in _STATIC else (one, one_follow)
        if other == "rule":
            return "rule_contrast", None, follow
        if other == "stochastic":
            return "stochastic_contrast", None, follow
        return None, NO_STUDY, None
    return None, TWO_NON_STATIC, None
