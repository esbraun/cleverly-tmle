r"""History-dependent treatment effects: the projection of each node's blip.

:class:`BlipProjection` reports, for each declared node :math:`t` and each non-reference level
:math:`a` of :math:`A_t`, the coefficients of the :math:`w`-weighted least-squares projection of
the node-:math:`t` blip

.. math::

    \gamma_t(h, a) = E\big[Y(\bar A_{t-1}, a, \underline r) - Y(\bar A_{t-1}, r_t, \underline r)
        \mid H_t = h\big]

onto declared features :math:`\varphi_t(H_t)`:
:math:`\beta_{t,a} = M_t^{-1} E^\ast[w_t\varphi_t\gamma_t(\cdot, a)]` with
:math:`M_t = E^\ast[w_t\varphi_t\varphi_t^\top]`.  Treatment before :math:`t` is natural,
every later node is held at its reference level, and censoring is prevented.  The target is
defined whether or not the blip is linear in the features; where it is, it is the coefficient
vector of the linear structural nested mean model, for every weight.

**The estimator.**  Van der Laan, Petersen and Joffe (2005, Appendix 1, Theorem 1) reduce the
history-adjusted parameter at node :math:`t` to an ordinary longitudinal working model with
:math:`H_t` as its baseline.  The fit builds that panel
(:meth:`~cleverly.longitudinal.LongitudinalData.from_node`) and runs the shipped pooled
working-model TMLE of :mod:`cleverly.longitudinal.msm` on it: one cell per level of
:math:`A_t`, each the regimen "that level at :math:`t`, the reference after", and the
identity-link design :math:`\alpha^\top\varphi_t + \sum_{a \ne r_t} 1\{c = a\}\beta_a^\top
\varphi_t` with the same weight :math:`w_t` in every cell.  Its normal equations decouple, so
:math:`\beta_a` is the projection of the blip.  The regressions condition on the whole
history, not on the features (Petersen et al. 2014, Section 3.4).  The coefficients are read
from the targeted first-node values and the per-cell residual sums
(:func:`~cleverly.longitudinal.msm.cell_terms`), and the influence curve is

.. math::

    M_t^{-1} w_t\varphi_t\big[\gamma^*_t - \varphi_t^\top\beta_{t,a}
        + D^a_{\mathrm{post}} - D^{r_t}_{\mathrm{post}}\big],

each node's residual weighted by the indicators and probabilities through that node.  The
nodes share one outer split, so the stacked coefficients have one joint covariance.

**Censoring before a node.**  A unit censored before node :math:`t` leaves part of
:math:`H_t` unobserved, and the projection is taken over the law of :math:`H_t` with that
censoring prevented.  The pre-node stage (``cleverly.longitudinal._prefix``) estimates the
means of :math:`F = (w\varphi\gamma_t, \mathrm{vech}(w\varphi\varphi^\top))` under that
law by a TMLE of the censoring-only g-formula over the earlier nodes, starting from the
targeted node-:math:`t` values, and its curve joins the post-node terms weighted by
:math:`1/\hat{\bar\pi}_{t-1}`.  The estimated retention reaches only the fluctuation loss
weights and the curve, never a learner.

**Curve outcomes.**  On a survival, competing-risk or repeated outcome a cell is a (level,
horizon) pair, and the design is :math:`\varphi_t \otimes 1\{\text{horizon} = h\}` in both
blocks, so each declared horizon :math:`h \ge t` (and each cause) has its own coefficients:
the projection of the blip on the risk (or the mean) at :math:`h`.  On a survival outcome the
projection weight carries :math:`1\{\text{at risk at } t\}`, so the projection is over the
histories of the units still at risk at the node.  An eliminated competing cause
(``eliminate=``) is prevented with the censoring before the node: the pre-node retention is
the product of the censoring and the competing factors.

``docs/technical-reference/blip-projections.md`` gives the derivation, the remainder, the
refusals and the validation.
"""

from __future__ import annotations

import copy
import warnings
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast, overload

import numpy as np

from .._assessment_cache import AssessmentCache
from .._cost_check import cost_checked, fit_threads, nested
from .._inference_status import (
    DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
    FEW_DECIDING_UNITS_STATUS,
    MINIMUM_T_REFERENCE_CLUSTERS,
    TRUNCATED_CUMULATIVE_STATUS,
    InferenceStatus,
    display_status,
    precedent_status,
    supplies_inference,
)
from .._interval import IntervalCheckMixin
from .._summary import Detail, Summary, check_detail
from .._support import (
    Classification,
    SupportKey,
    band_shape,
    band_support,
    classify_blip_fit,
    few_event_reason,
    record_fit,
    support_for,
    with_floor_condition,
)
from .._typing import BoolArray, CumulativeGBounds, FloatArray, Learner
from .._warnings import FitWarning, records_fit
from .._warnings import suppressed as _suppressed
from .._warnings import warn as _warn
from ..estimators._arm_leverage import label_sparse_rows
from ..exceptions import CapabilityError, DataError, PositivityWarning, Refusal, RefusalReason
from ..inference._projection_leverage import (
    Corrected,
    ScorePiece,
    Unread,
    constant_cells,
    correct_working_model,
    in_block,
    working_model_piece,
)
from ..inference.delta import Transform
from ..inference.influence import (
    ParameterEstimate,
    Scale,
    bars_default_band,
    family_of,
    make_estimate,
    restamp_cluster_reference,
)
from ..inference.multiplier import (
    DEFAULT_BAND_REFERENCE,
    DEFAULT_BAND_SCALE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
    SimultaneousBands,
    band_columns,
    band_member,
    check_band_draws,
    check_band_reference,
    simultaneous_bands,
)
from ..inference.replicate import replicate_estimates
from ..inference.results import (
    _DEFAULT_DIFFERENCE,
    SplitPoint,
    estimate_covariance,
    estimate_curves,
    reported_status,
    smooth_contrast,
    sole_estimate,
    split_points,
)
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit
from ..learners.crossfit import Folds, _fresh_seed, check_integrity, few_folds, random_partition
from ..learners.library import _validate_learner
from ..learners.super_learner import resolve_learner
from ..msm import (
    _WEIGHTS_DECLARATION,
    MSM,
    _check_rank,
    _projection_lengths,
    _refine_projection,
    check_projection_rank,
)
from ..provenance import Provenance, design_fingerprint, fingerprint_array
from ..provenance import build as provenance_build
from ..targets.base import _check_parameter_names
from ..utils.bounds import OutcomeFloor, OutcomeScaler, resolve_cumulative_g_bounds
from ..utils.frames import columns_of
from ..utils.memory import check_max_memory_bytes
from . import _blip_memory, _memory_guard
from ._blip_features import _Node, _parse_blip_features, _phi
from ._omission import _clear, _sizes, omission_error
from ._prefix import (
    PrefixFit,
    PrefixRetention,
    _at_risk,
    fit_prefix_retention,
    prefix_omission,
    target_prefix,
)
from .data import LongitudinalData, Repeated
from .estimator import (
    LTMLE,
    LongitudinalResult,
    _cluster_reference,
    _coefficient_reading,
    _coefficient_status,
    _fit_key,
    _index,
    _omission_text,
    _reference_df,
    refuse_unsupported,
)
from .msm import cell_outcomes, cell_terms, node_pieces, outcome_rows
from .regimen import _same_label
from .sequential import RegimenFit, omitted_curve

if TYPE_CHECKING:
    from .._planned_fits import PlannedFits

__all__ = [
    "BLIP_LABEL",
    "BlipConfig",
    "BlipNode",
    "BlipProjection",
    "BlipProjectionResult",
    "blip_projection",
]

#: What every estimate of a fit is valid for, beside its inference status.
BLIP_LABEL = (
    "the weighted least-squares projection of each node's blip onto the declared features, "
    "with treatment natural before the node and every later node at its reference"
)

# ---------------------------------------------------------------------------- refusals

_LINK_REFUSAL = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "a logit or log working model over the two arm means is not a projection of the blip: "
    "the arm-mean contrast of a nonlinear link is a contrast of two projections, each on its "
    "own scale. BlipProjection fits the identity-link projection, whose contrast is the "
    "projection of the blip (docs/technical-reference/blip-projections.md).",
    alternative=(
        "For a working model of the arm means on a link scale, fit LTMLE(regimens, "
        "msm=MSM(..., link='logit')) on the cells you want."
    ),
)
_MSM_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "BlipProjection builds its own two-cell working model at each node, with the same "
    "features and the same weight in both cells, so it takes no working model and no "
    "regimens.",
    alternative=(
        "Declare features= and weights=; for a working model over regimens fit "
        "LTMLE(regimens, msm=MSM(...))."
    ),
)
_HELD_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a held design has one decision at node 1 and no later decision to hold at the reference, "
    "so its only blip is the effect of the baseline decision given the baseline.",
    alternative=(
        "Fit LTMLE({'treat': 1, 'control': 0}, msm=MSM(design=..., design_kind='known')) with "
        "the modifiers in the design."
    ),
)
_END_OF_STUDY_HORIZONS = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "horizons= applies to a survival, competing-risk or repeated outcome, and this fit has one "
    "end-of-study outcome, whose only horizon is the end of the study.",
    alternative=(
        "Pass one event column per time point, outcome=[...], or a repeated outcome, "
        "outcome=Repeated([...]), to report the blip at each horizon."
    ),
)


def _horizon_refusal(time: int, horizon: int) -> CapabilityError:
    """The refusal of a horizon before a declared node."""
    return _invalid(
        f"the blip at node {time} is an effect on an outcome after node {time}; horizon "
        f"{horizon} is measured before the treatment it would measure."
    )


def _dose_refusal(time: int, node: int) -> Refusal:
    """The refusal of a continuous or mixed node at or after a declared node."""
    return Refusal(
        RefusalReason.DIFFERENT_ESTIMAND,
        f"the blip at node {time} holds node {node} at a fixed dose, and a static dose on a "
        "continuous treatment is not pathwise differentiable (Díaz et al. 2023, Section 4), so "
        "no regular estimator of the projection exists.",
        alternative="Fit a modified treatment policy with LTMLE, or declare the node categorical.",
    )


def _invalid(condition: str, *, alternative: str | None = None) -> CapabilityError:
    """An :attr:`~cleverly.exceptions.RefusalReason.INVALID_DECLARATION` refusal."""
    return CapabilityError(
        condition, reason=RefusalReason.INVALID_DECLARATION, alternative=alternative
    )


# ------------------------------------------------------------------- the declaration


#: Why a node fit's report in :meth:`BlipProjectionResult.nuisance_report` carries no
#: inverse-weight reading of its own.
BLIP_NODE_WEIGHTS = (
    "the node fit's inverse-weight members are tested with the projection's other members in "
    "one family: inverse_weight_calibration(result) or the calibration check of "
    "diagnostics.learners() reads them"
)


@dataclass(frozen=True)
class BlipNode:
    """The layout of one declared node.

    Parameters
    ----------
    time : int
        The node, counted from one.
    treatment : str
        The node's treatment column.
    levels : tuple
        The node's level labels in code order.
    reference : object
        The reference level :math:`r_t`.
    features : tuple of str
        The feature names of :math:`\\varphi_t`, the intercept first.
    slots : tuple of tuple
        The ``(cause, horizon)`` outcomes the node reports, cause-outer: ``((None, None),)``
        on an end-of-study outcome; on a curve outcome one per declared horizon at or after
        the node (counted on the full panel), with the cause ``None`` unless several causes
        compete.
    """

    time: int
    treatment: str
    levels: tuple[object, ...]
    reference: object
    features: tuple[str, ...]
    slots: tuple[tuple[str | None, int | None], ...] = ((None, None),)

    @property
    def horizons(self) -> tuple[int, ...]:
        """The node's horizons on the full panel, in order; empty on an end-of-study outcome."""
        return tuple(sorted({horizon for _, horizon in self.slots if horizon is not None}))

    @property
    def contrasts(self) -> tuple[object, ...]:
        """The non-reference levels, in code order."""
        return tuple(level for level in self.levels if not _same_label(level, self.reference))

    @property
    def p(self) -> int:
        """The number of features."""
        return len(self.features)


@dataclass(frozen=True)
class BlipConfig:
    """The settings a fit ran with.

    Parameters
    ----------
    nodes : tuple of BlipNode
        The declared nodes, in time order.
    references : tuple
        The reference level of every node, in time order; ``None`` at a node before the
        first declared one, which is history.
    weights_kind : str or None
        ``"known"`` with a declared projection weight, ``None`` with uniform weights.
    n_folds : int
        The number of outer folds.
    g_bounds : tuple of float
        The bounds of each cumulative mechanism probability.
    q_bounds : tuple of float or None
        The declared support of a continuous outcome.
    alpha_sig : float
        The significance level of the intervals.
    family : str
        The outcome family.
    reads_covariates : bool
        Whether a feature reads a time-varying covariate.
    support_key : SupportKey or None
        The support key the fit was classified under, read before any learner ran.
    fit_seed : int or None
        The seed of the outer split and of the default learners.
    """

    nodes: tuple[BlipNode, ...]
    references: tuple[object, ...]
    weights_kind: str | None
    n_folds: int
    g_bounds: tuple[float, float]
    q_bounds: tuple[float, float] | None
    alpha_sig: float
    family: str
    reads_covariates: bool
    support_key: SupportKey | None = None
    fit_seed: int | None = None


def blip_name(
    node: BlipNode,
    level: object,
    feature: str,
    slot: tuple[str | None, int | None] = (None, None),
) -> str:
    """The reported name of one coefficient.

    Parameters
    ----------
    node : BlipNode
        The node.
    level : object
        A non-reference level label.
    feature : str
        The feature name, ``"intercept"`` for the constant.
    slot : tuple, default=(None, None)
        The ``(cause, horizon)`` of a curve outcome; ``(None, None)`` on an end-of-study one.

    Returns
    -------
    str
        ``blip_projection[<treatment>:<level>:<feature>]``, with the shipped infixes of a
        curve outcome after it: ``, <cause>`` when causes compete and `` @ t=<horizon>``.
    """
    stem = f"{node.treatment}:{level}:{feature}"
    cause, horizon = slot
    if horizon is None:
        return f"blip_projection[{stem}]"
    return f"blip_projection[{_index(stem, cause, horizon, True)}]"


def _resolve_nodes(data: LongitudinalData, nodes: Any) -> tuple[int, ...]:
    """The declared nodes, counted from one, in time order."""
    if nodes is None:
        return tuple(range(1, data.n_times + 1))
    if isinstance(nodes, (str, int, np.integer)):
        nodes = [nodes]
    times: list[int] = []
    for key in nodes:
        if isinstance(key, str):
            if key not in data.treatment_names:
                raise _invalid(
                    f"nodes= names {key!r}, which is not a treatment column; the treatment "
                    f"columns are {list(data.treatment_names)}"
                )
            times.append(data.treatment_names.index(key) + 1)
        elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            if not 1 <= int(key) <= data.n_times:
                raise _invalid(f"nodes= names node {int(key)}; the nodes are 1 to {data.n_times}")
            times.append(int(key))
        else:
            raise _invalid(
                f"a nodes= entry is a node counted from one or a treatment column; got {key!r}"
            )
    if len(set(times)) != len(times):
        raise _invalid(f"nodes= names a node more than once: {list(nodes)}")
    if not times:
        raise _invalid("nodes= declares no node")
    return tuple(sorted(times))


def _resolve_references(
    data: LongitudinalData, declared: Mapping[Any, Any] | None, first: int
) -> list[object]:
    """The reference level of every node from ``first`` on: the first level, or the declared one.

    A node before ``first``, the first declared node, is history and has no reference
    (``None``), so a ``reference=`` key for it is refused rather than ignored.  Such a node
    may be a dose or a mixed node, which has no levels.
    """
    references: list[object] = [
        data.treatment_levels[time - 1][0] if time >= first else None
        for time in range(1, data.n_times + 1)
    ]
    for key, label in (declared or {}).items():
        if isinstance(key, str) and key in data.treatment_names:
            time = data.treatment_names.index(key) + 1
        elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            time = int(key)
            if not 1 <= time <= data.n_times:
                raise _invalid(f"reference= names node {time}; the nodes are 1 to {data.n_times}")
        else:
            raise _invalid(
                f"a reference= key is a node counted from one or a treatment column; got {key!r}"
            )
        if time < first:
            raise _invalid(
                f"reference= names node {key!r}, which comes before the first declared node "
                f"{first}; a node before it is history, held as observed, and has no reference",
                alternative="Declare a reference only for a declared node or a later one.",
            )
        levels = data.treatment_levels[time - 1]
        match = [level for level in levels if _same_label(label, level)]
        if not match:
            raise _invalid(
                f"reference= names level {label!r} at node {time}, which is not one of its "
                f"levels {list(levels)}"
            )
        references[time - 1] = match[0]
    return references


def _check_weights(values: Any, time: int, n: int) -> FloatArray:
    """A declared weight's values at one node, refused unless finite and non-negative."""
    if hasattr(values, "to_numpy"):
        values = values.to_numpy()
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.shape[0] != n:
        raise _invalid(
            f"weights(node, frame) returned {array.shape[0]} value(s) at node {time}; it must "
            f"return one per row of the frame ({n})"
        )
    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise _invalid(
            f"weights(node, frame) returned a negative or non-finite value at node {time}; "
            "w_t(H_t) is a weight in a projection"
        )
    return array


# --------------------------------------------------------------------- one node's fit


@dataclass(frozen=True)
class _NodePieces:
    """What one node's fit gives the report.

    ``curve`` is on every row of the full panel, zero on a row not in the study at the node
    after the pre-node part, with the observation weight multiplied in.  It is the first-order
    curve.  ``corrected`` holds the leverage-corrected curves, one record for each cause, whose
    columns are the cause's slots, then levels, then features.
    """

    beta: FloatArray
    alpha: FloatArray
    curve: FloatArray
    gram: FloatArray
    omissions: tuple[tuple[FloatArray | None, float], ...] = ()
    corrected: tuple[Corrected, ...] = ()
    prefix: PrefixFit | None = None


def _node_terms(node: BlipNode) -> Iterator[tuple[str, str]]:
    for feature in node.features:
        yield f"reference:{feature}", f"node {node.time} reference feature {feature!r}"
    for level in node.contrasts:
        for feature in node.features:
            yield f"{level}:{feature}", f"node {node.time} level {level!r}, feature {feature!r}"


def _node_design(
    node: BlipNode, phi: FloatArray
) -> tuple[tuple[str, ...], dict[tuple[str, int | None], FloatArray]]:
    """The two-block design of one node: the reference projection, then one block per level.

    Cell :math:`c` reads :math:`\\varphi` in the first block and in the block of its own level,
    and zeros in every other level's block.  The reference cell reads the first block alone.
    On a curve outcome the design is :math:`\\varphi \\otimes 1\\{\\text{horizon} = h\\}`: each
    horizon has its own reference and level blocks, and a cell at horizon :math:`h` reads only
    the blocks of :math:`h`, so no coefficient pools horizons.  The designs are keyed by the
    cell's label and its horizon on the node's sub-panel (``None`` on an end-of-study outcome).
    """
    contrasts = node.contrasts
    names = tuple(name for name, _ in _node_terms(node))
    single: dict[str, FloatArray] = {}
    for level in node.levels:
        blocks = [phi]
        for other in contrasts:
            blocks.append(phi if _same_label(level, other) else np.zeros_like(phi))
        single[str(level)] = np.hstack(blocks)
    horizons = node.horizons
    if not horizons:
        return names, {(label, None): design for label, design in single.items()}
    terms = tuple(f"{name} @ t={horizon}" for horizon in horizons for name in names)
    width = len(names)
    designs: dict[tuple[str, int | None], FloatArray] = {}
    for label, design in single.items():
        for position, horizon in enumerate(horizons):
            full = np.zeros((design.shape[0], width * len(horizons)))
            full[:, position * width : (position + 1) * width] = design
            designs[(label, horizon - node.time + 1)] = full
    return terms, designs


def _vech(matrices: FloatArray) -> FloatArray:
    """``(m, p, p)`` symmetric matrices as their ``(m, p (p + 1) / 2)`` upper triangles."""
    p = matrices.shape[-1]
    upper = np.triu_indices(p)
    return matrices[:, upper[0], upper[1]]


def _unvech(vectors: FloatArray, p: int) -> FloatArray:
    """The ``(m, p, p)`` symmetric matrices of ``(m, p (p + 1) / 2)`` upper triangles."""
    upper = np.triu_indices(p)
    out = np.zeros((vectors.shape[0], p, p))
    out[:, upper[0], upper[1]] = vectors
    out[:, upper[1], upper[0]] = vectors
    return out


def _slot_label(level: object, feature: str, slot: tuple[str | None, int | None]) -> str:
    """``level:feature``, with the cause and horizon infixes of a curve slot."""
    stem = f"{level}:{feature}"
    cause, horizon = slot
    return stem if horizon is None else _index(stem, cause, horizon, True)


def _components(node: BlipNode) -> tuple[str, ...]:
    """The names of the pre-node stage's components: :math:`b` per slot and level, then vech(M)."""
    upper = np.triu_indices(node.p)
    return (
        *(
            f"b[{_slot_label(level, feature, slot)}]"
            for slot in node.slots
            for level in node.contrasts
            for feature in node.features
        ),
        *(f"M[{node.features[i]},{node.features[j]}]" for i, j in zip(*upper, strict=True)),
    )


def _targets(
    node: BlipNode,
    phi: FloatArray,
    weight: FloatArray,
    slots: Sequence[FloatArray],
) -> FloatArray:
    """``(n_t, q)`` :math:`F`: :math:`w\\varphi(Q^a - Q^r)` per slot and level, then vech.

    ``slots`` holds one ``(n_t, J)`` array of the node's cell values per slot, the levels in
    code order.  The vech part is the upper triangle of :math:`w\\varphi\\varphi^\\top`, row
    by row.
    """
    reference = _level_index(node, node.reference)
    scaled = phi * weight[:, None]
    blocks = [
        scaled * (values[:, _level_index(node, level)] - values[:, reference])[:, None]
        for values in slots
        for level in node.contrasts
    ]
    blocks.append(_vech(scaled[:, :, None] * phi[:, None, :]))
    return np.hstack(blocks)


def _level_index(node: BlipNode, level: object) -> int:
    """The position of ``level`` among the node's levels."""
    return next(k for k, other in enumerate(node.levels) if _same_label(level, other))


@dataclass(frozen=True)
class _SlotValues:
    """One node's stage-A pieces at one slot, each ``(n_t, J)`` with the levels in code order.

    ``raw`` is the targeted first-node value, ``residual`` the summed residual terms,
    ``untargeted`` the untargeted first-node value, and ``fold_first`` each fold's
    ``(K, n_t, J)`` untargeted first-node value (``None`` in sample).  ``observed`` marks the rows
    that showed each level its outcome, and ``outcomes`` holds those outcomes.
    """

    raw: FloatArray
    residual: FloatArray
    untargeted: FloatArray
    fold_first: FloatArray | None
    observed: BoolArray
    outcomes: FloatArray
    cells: tuple[RegimenFit, ...] = ()


def _slot_values(node: BlipNode, fit: LongitudinalResult) -> list[_SlotValues]:
    """Each slot's stage-A pieces, read from the working-model fit of its cause."""
    sub = fit.data
    by_cause = {msm_fit.cause: msm_fit for msm_fit in fit.msm_fits}
    cache: dict[str | None, tuple[FloatArray, FloatArray, FloatArray, BoolArray, FloatArray]] = {}
    out: list[_SlotValues] = []
    for cause, horizon in node.slots:
        msm_fit = by_cause[cause]
        if cause not in cache:
            raw, residual = cell_terms(sub, [cell.steps for cell in msm_fit.fits], fit.scaler)
            untargeted = fit.scaler.unscale_levels(
                np.column_stack([cell.steps[0].initial for cell in msm_fit.fits])
            )
            cache[cause] = (raw, residual, untargeted, *cell_outcomes(sub, msm_fit.fits))
        raw, residual, untargeted, observed, outcomes = cache[cause]
        wanted = None if horizon is None else horizon - node.time + 1
        cells = msm_fit.model.cells
        columns = [
            next(
                k
                for k, cell in enumerate(cells)
                if cell.label == str(level) and (wanted is None or cell.horizon == wanted)
            )
            for level in node.levels
        ]
        out.append(
            _SlotValues(
                cells=tuple(msm_fit.fits[i] for i in columns),
                raw=raw[:, columns],
                residual=residual[:, columns],
                untargeted=untargeted[:, columns],
                fold_first=None if msm_fit.fold_first is None else msm_fit.fold_first[..., columns],
                observed=observed[:, columns],
                outcomes=outcomes[:, columns],
            )
        )
    return out


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def _blip_omissions(
    node: BlipNode,
    data: LongitudinalData,
    rows: BoolArray,
    fit: LongitudinalResult,
    slots: Sequence[_SlotValues],
    phi: FloatArray,
    weight: FloatArray,
    kappa: FloatArray,
    gram: FloatArray,
    betas: Sequence[FloatArray],
    stage: PrefixFit | None,
    retention: PrefixRetention | None,
) -> tuple[tuple[FloatArray | None, float], ...]:
    """Read both arms of each fitted slot on the original panel's measure."""
    draw = fit._repeats[0]
    plans = {plan.label: plan for plan in draw.replay_recipe.plans}
    w = data.weights[rows] * kappa
    ratio = np.ones_like(w)
    zero = np.zeros_like(w, dtype=bool)
    if stage is not None:
        assert retention is not None
        raw = np.prod(retention.factors[rows, : node.time - 1], axis=1)
        zero = (raw <= 0) | ~np.isfinite(raw)
        np.divide(retention.through(node.time - 1)[rows], raw, out=ratio, where=~zero)
    load = np.linalg.solve(gram, (phi * weight[:, None]).T).T
    ref = _level_index(node, node.reference)
    result: list[tuple[FloatArray | None, float]] = []
    p = node.p
    for block, beta in enumerate(betas):
        values = slots[block // len(node.contrasts)]
        active = _level_index(node, node.contrasts[block % len(node.contrasts)])
        for j in range(p):
            loading = _clear(load[:, j])
            read = (w > 0) & (loading != 0)
            unknown = read & zero
            extra = np.zeros_like(w)
            later = error = 0.0
            changed = bool(np.any(read & (ratio != 1)))
            for arm, sign in ((active, 1.0), (ref, -1.0)):
                cell = values.cells[arm]
                scale = fit.scaler.range
                error += scale * omission_error(
                    fit.data,
                    cell,
                    plans.get(cell.regimen.label),
                    draw.mechanism,
                    fit.config.g_bounds,
                    masses=w * abs(loading),
                    denominator=data.n,
                )
                if stage is not None:
                    later += scale * _sizes(cell, w, loading)
                part = omitted_curve(
                    cell.steps, cell.cumulative_unbounded, cell.cumulative, np.ones_like(w)
                )
                if part is not None:
                    unknown |= read & ~np.isfinite(part)
                    keep = read & ~unknown
                    extra[keep] += sign * scale * part[keep]
                    changed |= any(
                        np.any(
                            read
                            & step.trained_on
                            & (step.clever != 0)
                            & (
                                cell.cumulative[:, step.time - 1]
                                != cell.cumulative_unbounded[:, step.time - 1]
                            )
                        )
                        for step in cell.steps
                    )
            total = np.zeros(data.n)
            if stage is not None:
                assert retention is not None
                # One row of G^-1(db - dG beta). Each off-diagonal moment enters twice.
                inverse = np.linalg.solve(gram.T, np.eye(p)[j])
                mapping = np.zeros_like(stage.means)
                mapping[block * p : (block + 1) * p] = inverse
                left, right = np.triu_indices(p)
                mapping[len(betas) * p :] = -(
                    inverse[left] * beta[right] + (left != right) * inverse[right] * beta[left]
                )
                # A coefficient of the map counts by what it adds, so no unit of a feature hides it.
                sizes = np.where(stage.constant, 0.0, stage.upper - stage.lower)
                linear = np.where(_clear(mapping * sizes) == 0, 0.0, mapping)
                before, reach = prefix_omission(data, stage, retention, linear, later)
                error += reach
                if before is not None:
                    total = before
                    changed = True
            keep = read & ~unknown
            difference = values.residual[:, active] - values.residual[:, ref]
            extra[keep] = (
                w[keep]
                * loading[keep]
                * ((ratio[keep] - 1) * difference[keep] + ratio[keep] * extra[keep])
            )
            extra[unknown] = np.inf
            total[rows] += extra
            result.append(
                (
                    np.where(np.isfinite(total), total, np.inf)
                    if changed or unknown.any()
                    else None,
                    float(error),
                )
            )
    return tuple(result)


def _restore_prefix(
    stage: PrefixFit, data: LongitudinalData, rows: BoolArray, factors: FloatArray
) -> PrefixFit:
    """Undo feature scaling only where the stage put a value in the record."""
    target = stage.target.copy()
    target[rows] *= factors
    targeted = []
    for time, values in enumerate(stage.targeted, 1):
        mask = _at_risk(data, time)[:, None] | stage.constant
        targeted.append(np.multiply(values, factors, where=mask, out=values.copy()))
    return replace(
        stage,
        target=target,
        targeted=tuple(targeted),
        means=stage.means * factors,
        curve=stage.curve * factors,
        initial=tuple(values * factors for values in stage.initial),
        fold_initial=tuple(values * factors for values in stage.fold_initial),
        lower=stage.lower * factors,
        upper=stage.upper * factors,
    )


def _read_node(
    node: BlipNode,
    data: LongitudinalData,
    rows: BoolArray,
    fit: LongitudinalResult,
    phi: FloatArray,
    weight: FloatArray,
    kappa: FloatArray,
    prefix: Callable[[FloatArray, FloatArray], PrefixFit] | None = None,
    *,
    cross_fitted: bool,
    retention: PrefixRetention | None = None,
) -> _NodePieces:
    """The coefficients, the reference projection and the curve of one node.

    Without the pre-node stage, :math:`b = P_n w^{obs} w\\varphi\\gamma^*` and
    :math:`M = P_n w^{obs} w\\varphi\\varphi^\\top` over the ``n`` rows of the full panel
    (zero off the rows at risk), and the curve is
    :math:`M^{-1} w^{obs} w\\varphi(\\gamma^* - \\varphi^\\top\\beta + D^a - D^{r})`.
    With it, ``prefix(targeted, fold_targets)`` runs the stage on :math:`F` and its means give
    :math:`b` and :math:`M`; the curve is
    :math:`M^{-1} w^{obs}[D_{pre}(F_\\beta) + \\kappa\\, w\\varphi(D^a - D^r)]` with
    :math:`\\kappa = 1/\\hat{\\bar\\pi}_{t-1}`.  The observation weights are the full panel's: the
    sub-panel's renormalisation to mean one over its rows is undone here.  Each slot (a cause
    and horizon of a curve outcome) is read the same way, and they share :math:`M`.

    If the observed Gram fails the raw check, the pre-node stage forms products
    from features divided by their weighted root mean squares. Restore the moments
    before checking the estimated matrix and solving in the declared units.
    """
    slots = _slot_values(node, fit)
    reference = _level_index(node, node.reference)
    observation = np.asarray(data.weights, dtype=float)
    n, p = data.n, node.p
    contrasts = node.contrasts
    differences = [
        [
            values.residual[:, _level_index(node, level)] - values.residual[:, reference]
            for level in contrasts
        ]
        for values in slots
    ]

    def regress(matrix: FloatArray, weighted: FloatArray, target: FloatArray) -> FloatArray:
        coef = np.linalg.solve(matrix, weighted.T @ target / n)
        _refine_projection(matrix, coef, lambda b: weighted.T @ (target - phi @ b) / n)
        return coef

    observed = observation[rows] * weight
    scaled = phi * observed[:, None]
    gram = scaled.T @ phi / n
    if prefix is None:
        alphas, betas, curves = [], [], []
        for values, slot_differences in zip(slots, differences, strict=True):
            raw = values.raw
            alphas.append(regress(gram, scaled, raw[:, reference]))
            for level, difference in zip(contrasts, slot_differences, strict=True):
                effect = raw[:, _level_index(node, level)] - raw[:, reference]
                beta = regress(gram, scaled, effect)
                bracket = effect - phi @ beta + difference
                curve = np.zeros((n, p))
                curve[rows] = np.linalg.solve(gram, (scaled * bracket[:, None]).T).T
                curves.append(curve)
                betas.append(beta)
        curve = np.concatenate(curves, axis=1)
        return _NodePieces(
            omissions=_blip_omissions(
                node, data, rows, fit, slots, phi, weight, kappa, gram, betas, None, retention
            ),
            beta=np.column_stack(betas),
            alpha=np.column_stack(alphas),
            curve=curve,
            gram=gram,
            corrected=_corrected(
                node, data, rows, fit, phi, weight, slots, betas, gram, cross_fitted=cross_fitted
            ),
        )
    lengths = None
    features = phi
    if _projection_lengths(gram) is not None:
        lengths = np.sqrt(np.average(phi**2, weights=observed, axis=0))
        features = phi / lengths
    targeted = _targets(node, features, weight, [values.raw for values in slots])
    stacked = [np.asarray(values.fold_first) for values in slots if values.fold_first is not None]
    if len(stacked) == len(slots):
        per_fold = [[values[k] for values in stacked] for k in range(stacked[0].shape[0])]
        fold_targets = np.stack([_targets(node, features, weight, chosen) for chosen in per_fold])
    else:
        fold_targets = _targets(node, features, weight, [values.untargeted for values in slots])[
            None
        ]
    stage = prefix(targeted, fold_targets)
    blocks = len(contrasts) * len(slots)
    if lengths is not None:
        products = np.outer(lengths, lengths)[np.triu_indices(p)]
        stage = _restore_prefix(
            stage, data, rows, np.concatenate([np.tile(lengths, blocks), products])
        )
    b = stage.means[: blocks * p].reshape(blocks, p)
    gram = _unvech(stage.means[None, blocks * p :], p)[0]
    # The matrix inverted is the pre-node estimate of M_t, not the sub-panel's, so it takes
    # the same rank rule.
    try:
        _check_rank(
            gram,
            node.features,
            f"histories at node {node.time} with censoring prevented",
            DataError,
            estimated=True,
        )
    except DataError as error:
        raise _invalid(
            f"at node {node.time} ({node.treatment}), the pre-node estimate of the features' "
            f"Gram matrix is singular: {error}",
            alternative="Drop a feature, or check that the weight is not zero on every row "
            "where a feature varies.",
        ) from error
    spread = _unvech(stage.curve[:, blocks * p :], p)
    # The reference projection is a point value with no interval: here the projection of the
    # targeted reference arm weighted by the inverse retention before the node.
    scaled = phi * (observation[rows] * weight * kappa)[:, None]
    alpha = np.column_stack(
        [regress(scaled.T @ phi / n, scaled, values.raw[:, reference]) for values in slots]
    )
    betas, curves, brackets = [], [], []
    flat = [difference for slot_differences in differences for difference in slot_differences]
    for l, difference in enumerate(flat):
        beta = np.linalg.solve(gram, b[l])
        pre = stage.curve[:, l * p : (l + 1) * p] - spread @ beta
        post = np.zeros((n, p))
        post[rows] = phi * (weight * kappa * difference)[:, None]
        bracket = observation[:, None] * (pre + post)
        brackets.append(observation[:, None] * pre)
        curves.append(np.linalg.solve(gram, bracket.T).T)
        betas.append(beta)
    return _NodePieces(
        omissions=_blip_omissions(
            node, data, rows, fit, slots, phi, weight, kappa, gram, betas, stage, retention
        ),
        beta=np.column_stack(betas),
        alpha=alpha,
        curve=np.concatenate(curves, axis=1),
        gram=gram,
        prefix=stage,
        corrected=_corrected(
            node,
            data,
            rows,
            fit,
            phi,
            weight * kappa,
            slots,
            betas,
            gram,
            before=np.concatenate(brackets, axis=1),
            cross_fitted=cross_fitted,
        ),
    )


def _corrected(
    node: BlipNode,
    data: LongitudinalData,
    rows: BoolArray,
    fit: LongitudinalResult,
    phi: FloatArray,
    weight: FloatArray,
    slots: Sequence[_SlotValues],
    betas: Sequence[FloatArray],
    gram: FloatArray,
    *,
    before: FloatArray | None = None,
    cross_fitted: bool,
) -> tuple[Corrected, ...]:
    r"""The leverage-corrected curves of a node's coefficients, one record for each cause.

    The stage-A fit solved the stacked scores of the reference block and of the level blocks.  The
    curve of level :math:`a` reads :math:`\varphi (D^a - D^r)`.  The score of the reference block
    is the sum over every cell, so :math:`\varphi D^r` is that sum less every level's score.

    Parameters
    ----------
    node : BlipNode
        The declared node.
    data : LongitudinalData
        The full panel.
    rows : BoolArray
        ``(n,)`` the rows in the study at the node.
    fit : LongitudinalResult
        The node's stage-A fit.
    phi, weight : FloatArray
        The features and the projection weight on ``rows``, the inverse retention included.
    slots : sequence of _SlotValues
        The stage-A pieces of each slot.
    betas : sequence of FloatArray
        The coefficients of each slot and level.
    gram : FloatArray
        The matrix the projection inverted.
    before : FloatArray or None, default None
        ``(n, q)`` the pre-node part of the bracket of every coefficient, on a node with a
        pre-node stage.  On the rows at the node it takes the correction of the projection.  The
        rows that left before it solved no projection score, so their part enters as it stands.
    cross_fitted : bool
        Whether the regressions are out of fold.
    """
    contrasts, p = node.contrasts, node.p
    place = np.flatnonzero(rows)
    observation = np.asarray(data.weights, dtype=float)[rows]
    reference = _level_index(node, node.reference)
    width = p * (1 + len(contrasts))
    # The sub-panel's weights average one over its rows, and the curve reads the full panel's.
    restored = float(observation.sum() / np.sum(np.asarray(fit.data.weights, dtype=float)))
    causes = list(dict.fromkeys(cause for cause, _ in node.slots))
    by_cause = {msm_fit.cause: msm_fit for msm_fit in fit.msm_fits}
    out = []
    for cause in causes:
        own = [k for k, slot in enumerate(node.slots) if slot[0] == cause]
        count = len(own) * len(contrasts)
        loading = np.zeros((count * p, width * max(len(node.horizons), 1)))
        for block, (k, level) in enumerate((k, l) for k in own for l in range(len(contrasts))):
            horizon = node.slots[k][1]
            first = 0 if horizon is None else node.horizons.index(horizon) * width
            at = slice(block * p, (block + 1) * p)
            loading[at, first : first + p] = -np.eye(p)
            for other in range(len(contrasts)):
                start = first + (1 + other) * p
                loading[at, start : start + p] = np.eye(p) * (1.0 + (other == level))
        msm_fit = by_cause[cause]
        pieces = [
            replace(piece, loading=restored * loading, rows=place)
            for piece in node_pieces(
                fit.data, msm_fit.model, [cell.steps for cell in msm_fit.fits], fit.scaler
            )
        ]
        residual = np.column_stack(
            [
                slots[k].raw[:, _level_index(node, level)]
                - slots[k].raw[:, reference]
                - phi @ betas[k * len(contrasts) + l]
                for k in own
                for l, level in enumerate(contrasts)
            ]
        )
        projection: ScorePiece = replace(
            working_model_piece(
                phi[:, None, :],
                weight[:, None],
                observation,
                lambda at: np.ones((at.size, 1)),
                residual,
                causes=count,
            ),
            rows=place,
        )
        gone = None
        if before is not None:
            columns = slice(own[0] * len(contrasts) * p, (own[-1] + 1) * len(contrasts) * p)
            bracket = before[:, columns]
            plain = (residual[:, :, None] * phi[:, None, :]).reshape(place.size, -1)
            plain *= (observation * weight)[:, None]
            projection = replace(projection, offset=bracket[rows] - plain)
            left = np.where(rows[:, None], 0.0, bracket).reshape(data.n, count, p)
            gone = np.linalg.solve(gram, left.reshape(-1, p).T).T.reshape(data.n, -1)
        # Stage A fits the levels as regimens of one model, whose scores the loading maps.
        outcomes = tuple(
            block.mapped(restored * loading)
            for block in outcome_rows(fit.data, msm_fit.model, msm_fit.fits, fit.scaler)
        )
        out.append(
            correct_working_model(
                [*pieces, projection],
                np.asarray(np.kron(np.eye(count), gram), dtype=float),
                data,
                fixed=gone,
                unread=_constant_levels(node, phi, observation * weight, [slots[k] for k in own]),
                outcomes=outcomes,
                cross_fitted=cross_fitted,
            )
        )
    return tuple(out)


def _constant_levels(
    node: BlipNode, phi: FloatArray, weight: FloatArray, slots: Sequence[_SlotValues]
) -> tuple[Unread, ...]:
    """What the coefficients of one cause's slots read from cells of constant outcomes.

    A slot's coefficients are the level blocks of the working model that holds the features and
    their products with each level, so :func:`constant_cells` reads that model, and the block of
    the reference level is dropped.
    """
    p, levels = node.p, len(node.levels)
    design = np.zeros((phi.shape[0], levels, p * levels))
    design[:, :, :p] = phi[:, None, :]
    for block, level in enumerate(node.contrasts):
        design[:, _level_index(node, level), p * (block + 1) : p * (block + 2)] = phi
    out: list[Unread] = []
    for k, slot in enumerate(slots):
        found = constant_cells(
            design, np.repeat(weight[:, None], levels, axis=1), slot.observed, slot.outcomes
        )
        kept = [item._replace(read=item.read[p:], whole=item.whole[p:]) for item in found]
        out.extend(in_block(kept, k, len(slots)))
    return tuple(out)


def _relayed(time: int, treatment: str, run: Callable[[], Any]) -> Any:
    """Run one node's inner fit, and raise each warning it raised once, naming the node."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run()
    seen: set[tuple[type[Warning], str]] = set()
    for item in caught:
        key = (item.category, str(item.message))
        if key in seen:
            continue
        seen.add(key)
        _warn(f"node {time} ({treatment}) of BlipProjection: {item.message}", item.category)
    return result


# ----------------------------------------------------------------------- the estimator


class BlipProjection:
    """The projection of each node's blip onto declared history features, by TMLE.

    For each declared node :math:`t` and each non-reference level :math:`a` of its
    treatment, the estimator reports the coefficients :math:`\\beta_{t,a}` of the
    :math:`w`-weighted least-squares projection of the blip
    :math:`E[Y(\\bar A_{t-1}, a, \\underline r) - Y(\\bar A_{t-1}, r_t, \\underline r) \\mid
    H_t]` onto the features :math:`\\varphi_t(H_t)`.  Treatment before :math:`t` is natural
    and every later node is held at its reference level.  The target needs no blip model;
    where the blip is linear in the features it is the structural nested mean model's
    coefficient vector, for every weight.  A coefficient that few rows or clusters decide gets
    a wider interval on a Student t reference, and none when fewer than 3 do.

    Parameters
    ----------
    nodes : sequence of int or str, or None, default=None
        The nodes to report, counted from one or named by treatment column.  ``None``
        reports every decision node.
    features : mapping or None, default=None
        The features :math:`\\varphi_t` of each declared node, in the grammar of
        :class:`~cleverly.longitudinal.StructuralNestedMean`'s ``blip_features``: a key is a
        node or a treatment column, a value lists terms, and a term is a column name or a
        tuple of names for a product.  A feature reads the baseline columns, the covariates
        through its node and the treatments before it.  The intercept is always included.
        Each treatment, level and feature must give a distinct coefficient name.
        A nonreference level named ``reference`` duplicates the reference terms.
    weights : callable or None, default=None
        The projection weight ``weights(node, frame) -> (n_t,)``, called once per declared
        node with the node counted from one and ``frame`` the
        :meth:`~cleverly.longitudinal.LongitudinalData.policy_frame` of the rows at risk at
        the node: the baseline columns, the covariates through the node and the earlier
        treatments, with no column of the node's own treatment or a later one.  ``None`` is
        the uniform weight.  The same weight serves every cell of a node, which is what makes
        the coefficient a projection of the blip.
    weights_kind : {"known"} or None, default=None
        The declaration of ``weights``.  A callable needs ``"known"``: a fixed function of
        the history, chosen without reading the data.
    reference : mapping or None, default=None
        The reference level of a node, keyed by node or treatment column.  A node with no
        key takes its first level.  Every node after a declared one is held at its reference.
        A node before the first declared node is history and takes no key.
    horizons : sequence of int or None, default=None
        On a survival, competing-risk or repeated outcome, the horizons the blip is taken
        at, nodes counted from one.  Each declared
        node reports one coefficient block per horizon, which must not come before it.
        ``None`` takes every horizon from the node on.  Refused on an end-of-study outcome.
    outcome_learner : learner or None, default=None
        The regression at the last node of each sub-panel.  ``None`` fits a Super Learner.
    pseudo_learner : learner or None, default=None
        The regression of every earlier pseudo-outcome, and of the pre-node stage's components
        through the nodes before a declared node, which it fits as real-valued targets on
        their scaled range.  ``None`` takes ``outcome_learner``.
    treatment_learner : learner or None, default=None
        The treatment mechanism at each node after a declared one.
    censoring_learner : learner or None, default=None
        The censoring mechanism, after a declared node and, on the full panel, before it.
        ``None`` takes ``treatment_learner``.
    competing_learner : learner or None, default=None
        The mechanism of the causes ``eliminate=`` prevents: after a declared node as
        :class:`~cleverly.longitudinal.LTMLE` reads it and, on the full panel, before it, where
        it fits the competing factor of the retention.  Before the node ``None`` takes
        ``censoring_learner``, then ``treatment_learner``.
    n_folds : int, default=10
        The outer folds, drawn once over the full panel and shared by every node.  ``1``
        fits in sample.
    learner_folds : int, default=5
        The inner folds of a default Super Learner.
    g_bounds : "auto", float or tuple of float, default="auto"
        The bounds of each cumulative treatment-and-censoring probability. ``"auto"``
        resolves once, at the Kish effective size of the sampling weights (the projection
        weights do not enter), to ``(min(0.01, 5 / (sqrt(n) log n)), 1)``
        (:func:`~cleverly.utils.bounds.resolve_cumulative_g_bounds`); every node's inner fit
        and a refit use that pair. Each coefficient includes earlier retention in its
        bound diagnostic. A ratio below 0.95 with reach at least 0.65 withholds inference.
        Each inner coefficient has a separate decision on its own subpanel.
    q_bounds : tuple of float or None, default=None
        The known support of a continuous outcome.
    alpha : float or "auto", default="auto"
        The interval that each fluctuation keeps its predictions in.  ``"auto"`` resolves it
        at each node from the followers' own outcomes
        (:func:`~cleverly.utils.bounds.resolve_outcome_floor`).  A number clips into
        ``[1 - alpha, alpha]`` after every step.
    max_iter : int, default=20
        The targeting iterations of each node's stacked fluctuation.
    tol : float, default=1e-10
        The targeting tolerance of each node's stacked fluctuation.
    alpha_sig : float, default=0.05
        The significance level of the intervals.
    simultaneous : bool, default=True
        Whether to report simultaneous multiplier bands over every coefficient.  A fit with
        fewer than 40 clusters of positive weight reads a Student t reference and reports
        no band.
    n_multiplier : int, default=10_000
        The multiplier draws of the bands.
    multiplier_kind : str, default="mammen"
        The multiplier law.
    band_scale : str, default="logit"
        The scale of the band of a bounded estimate
        (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : str, default="normal"
        ``"t"`` bands each estimate on its own Student t reference.
    random_state : int or None, default=None
        The seed of the split, the default learners and the bands.
    run_id : str or None, default=None
        A label for the provenance record.
    n_jobs : int, default=1
        Workers for the outer folds.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    max_memory_bytes : int or None, default=None
        The memory budget of one fit, in bytes.  Before any learner the fit predicts its peak
        from the counts it fixes (units, declared nodes, history columns, levels, slots and
        features of each node, folds, workers and the band) and raises
        :class:`~cleverly.longitudinal.LongitudinalMemoryError` when the prediction exceeds the
        budget.  ``None`` reads the memory available when the fit starts.  The prediction does
        not count a learner's own working memory beyond its design and predictions.
    **refused : Any
        ``link``, ``msm`` and ``regimens`` are refused with their reasons; any other
        keyword is refused by name.

    Raises
    ------
    CapabilityError
        When a refused setting is passed, with the reason code of the refusal.

    See Also
    --------
    blip_projection : The one-call form.
    StructuralNestedMean : The linear structural nested mean model of the same blip.
    LongitudinalData.from_node : The sub-panel each node is fitted on.

    Notes
    -----
    A node's sub-panel holds the node's full-history design as its baseline.  The fit keeps
    one node's sub-panel alive at a time, and the result keeps none: reading
    ``result.node_fits[k]`` rebuilds that node's sub-panel from the parent panel, which costs
    one full-history design's time and memory on each read the caller does not hold.  The fit
    itself is not slower for it: at 100,000 rows and 100 covariates it took about 110 s, where
    holding every sub-panel took about 270 s.  The reports that read a sub-panel pay the
    rebuilds instead: the nuisance report rebuilds each node once, and one ``assess()`` call
    rebuilds each node about seven times (its learner checks and weight readings read them in
    turn).  The score report and the fold count read the fits without their sub-panels.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.learners import GLM
    >>> from cleverly.longitudinal import BlipProjection
    >>> frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    >>> result = BlipProjection(
    ...     features={2: ["L2"]},
    ...     outcome_learner=GLM(family="binomial"),
    ...     treatment_learner=GLM(family="binomial"),
    ...     n_folds=2,
    ...     random_state=0,
    ... ).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ... )
    >>> list(result)  # doctest: +NORMALIZE_WHITESPACE
    ['blip_projection[A1:1.0:intercept]', 'blip_projection[A2:1.0:intercept]',
     'blip_projection[A2:1.0:L2]']
    """

    #: The outer split that a refit uses instead of drawing one (:meth:`refit`).
    _frozen_folds: Folds | None = None
    #: The seed of a refit's split and default learners, in place of ``random_state``.
    _frozen_seed: int | None = None
    #: The cumulative bound a parent fit resolved ``g_bounds="auto"`` to, which a refit
    #: keeps instead of resolving at its own effective size.
    _frozen_g_bounds: tuple[float, float] | None = None
    #: Whether :meth:`fit` keeps :attr:`_frozen_g_bounds`: set on the copy :meth:`refit`
    #: runs, so ``result.estimator.fit(other_data)`` resolves ``"auto"`` again.
    _keeps_frozen_g_bounds: bool = False
    #: Run the pre-node stage at every node after the first, censored before it or not.
    _prefix_always: bool = False

    def __init__(
        self,
        nodes: Sequence[int | str] | None = None,
        *,
        features: Mapping[Any, Any] | None = None,
        weights: Callable[[int, Any], Any] | None = None,
        weights_kind: str | None = None,
        reference: Mapping[Any, Any] | None = None,
        horizons: Any = None,
        outcome_learner: Learner | None = None,
        pseudo_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        censoring_learner: Learner | None = None,
        competing_learner: Learner | None = None,
        n_folds: int = 10,
        learner_folds: int = 5,
        g_bounds: CumulativeGBounds = "auto",
        q_bounds: tuple[float, float] | None = None,
        alpha: float | str = "auto",
        max_iter: int = 20,
        tol: float = 1e-10,
        alpha_sig: float = 0.05,
        simultaneous: bool = True,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        max_memory_bytes: int | None = None,
        **refused: Any,
    ) -> None:
        link = refused.pop("link", None)
        if link is not None and link != "identity":
            raise CapabilityError.from_refusal(_LINK_REFUSAL)
        if refused.pop("msm", None) is not None or refused.pop("regimens", None) is not None:
            raise CapabilityError.from_refusal(_MSM_REFUSAL)
        refuse_unsupported(refused, where="BlipProjection")
        if weights is not None:
            if not callable(weights):
                raise _invalid(
                    "weights= is a callable weights(node, frame) -> (n,) of the history at the "
                    f"node; got {type(weights).__name__}"
                )
            _WEIGHTS_DECLARATION.check(weights_kind)
            _WEIGHTS_DECLARATION.refuse(weights_kind)
        elif weights_kind is not None:
            raise _invalid(
                f"weights_kind={weights_kind!r} declares a weights= callable; none given"
            )
        for name, learner in (
            ("outcome_learner", outcome_learner),
            ("pseudo_learner", pseudo_learner),
            ("treatment_learner", treatment_learner),
            ("censoring_learner", censoring_learner),
            ("competing_learner", competing_learner),
        ):
            _validate_learner(learner, name)
        if not 0.0 < alpha_sig < 0.5:
            raise ValueError(f"alpha_sig must lie in (0, 0.5); got {alpha_sig}")
        check_band_draws(n_multiplier, alpha_sig, draws="n_multiplier", level="alpha_sig")
        if n_folds < 1:
            raise ValueError(f"n_folds must be at least 1; got {n_folds}")
        check_band_reference(band_reference)
        self.nodes = nodes
        self.features = features
        self.weights = weights
        self.weights_kind = weights_kind
        self.reference = reference
        self.horizons = horizons
        self.outcome_learner = outcome_learner
        self.pseudo_learner = pseudo_learner
        self.treatment_learner = treatment_learner
        self.censoring_learner = censoring_learner
        self.competing_learner = competing_learner
        self.n_folds = n_folds
        self.learner_folds = learner_folds
        self.g_bounds = g_bounds
        self.q_bounds = q_bounds
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_sig = alpha_sig
        self.simultaneous = simultaneous
        self.n_multiplier = n_multiplier
        self.multiplier_kind = multiplier_kind
        self.band_scale = band_scale
        self.band_reference = band_reference
        self.random_state = random_state
        self.run_id = run_id
        self.n_jobs = n_jobs
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)

    # ------------------------------------------------------------------ fit

    @fits_a_copy
    @records_fit
    @carries_threads
    @cost_checked()
    def fit(
        self,
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None = None,
        treatment: str | Sequence[str] | None = None,
        baseline: Sequence[str] | None = None,
        time_varying: Sequence[Sequence[str]] | None = None,
        censoring: Sequence[str] | None = None,
        id: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        family: str = "auto",
        continuous_treatment: Sequence[str] = (),
        treatment_probabilities: Any = None,
        censoring_probabilities: Any = None,
        mechanism_law: Any = None,
        eliminate: Sequence[str] = (),
        **refused: Any,
    ) -> BlipProjectionResult:
        """Fit on a wide dataframe, or on an already-built :class:`LongitudinalData`.

        The columns are read as :meth:`cleverly.longitudinal.LTMLE.fit` reads them.  Each
        declared node is fitted on its sub-panel
        (:meth:`~cleverly.longitudinal.LongitudinalData.from_node`) by the pooled
        working-model TMLE, with every node's split the full split restricted to the rows
        it holds.  Every refusal but one fires before any learner: a node whose cell's
        followers all hold one outcome value is refused inside its backward pass.

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            One wide frame, or a container that has already read the columns.
        outcome : str, sequence of str, mapping, Repeated or None
            The end-of-study outcome column; one event column per node for a survival
            outcome; a mapping from cause to its event columns for competing risks; or
            ``Repeated([...])`` for an outcome measured at every node.
        treatment : sequence of str or None
            The treatment column of each node, in time order.
        baseline : sequence of str or None
            The covariates measured before any treatment.
        time_varying : sequence of sequence of str or None
            The covariates measured before the treatment of each node.
        censoring : sequence of str or None
            The censoring column of each node.
        id : str or None
            A cluster column: the folds hold whole clusters and the variance sums the curve
            within a cluster.
        weights : str or None
            A column of known observation weights.
        weights_type : str
            How to read ``weights``.
        weights_estimated : bool
            Declare that the observation weights came out of a fitted model.
        family : {"auto", "binomial", "gaussian"}
            The outcome family.
        continuous_treatment : sequence of str
            The treatment columns that hold a dose.  A dose is history before the first
            declared node and refused at or after it.
        treatment_probabilities : Any
            Declared treatment factors, as :meth:`LTMLE.fit` reads them.
        censoring_probabilities : Any
            Declared censoring factors, as :meth:`LTMLE.fit` reads them.
        mechanism_law : {"target", "sample"} or None
            How a declared factor is read beside non-constant observation weights.
        eliminate : sequence of str
            Competing causes to prevent, as :meth:`LTMLE.fit` reads them: the prevented law
            removes them before each node with the censoring, and the risk of each remaining
            cause is reported.
        **refused : Any
            A point-treatment keyword, refused by name.

        Returns
        -------
        BlipProjectionResult
            The coefficients of every declared node, with their joint covariance.
        """
        refuse_unsupported(refused, where="BlipProjection.fit")
        from .estimator import _SequentialEstimator

        prepared = _SequentialEstimator._prepare(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
            treatment_probabilities=treatment_probabilities,
            censoring_probabilities=censoring_probabilities,
            mechanism_law=mechanism_law,
        ).eliminating(eliminate)
        nodes, layouts, references = self._declare(prepared)
        reads_covariates = any(
            factor.kind == "covariate"
            for layout in layouts
            for feature in layout.features
            for factor in feature.factors
        )
        phis, node_weights = self._evaluate(prepared, nodes, layouts)
        fit_seed = self._fit_seed()
        folds = self._folds(prepared, fit_seed)
        check_integrity(folds, cluster=prepared.cluster)
        g_bounds = self._cumulative_bounds(prepared)
        prefixed = self._prefixed(prepared, nodes)
        classification = classify_blip_fit(
            self,
            prepared,
            source="BlipProjection.fit",
            outer_folds=folds.n_folds,
            nodes=tuple(node.time for node in nodes),
            covariate_features=reads_covariates,
            pre_node_censoring=any(_censored_before(prepared, node.time) for node in nodes),
        )
        q_bounds = self._inner_q_bounds(prepared, folds)
        # Before any learner, and after every refusal: each node's stage-A checks, whose counts
        # the memory guard reads, then the predicted peak of the whole call against the budget
        # (X141 part 3).
        node_counts = [
            self._stage_a_counts(
                prepared, node, references, phi, weight, folds, fit_seed, q_bounds, prefixed
            )
            for node, phi, weight in zip(nodes, phis, node_weights, strict=True)
        ]
        _blip_memory.check_blip(
            self.max_memory_bytes, self._memory_counts(prepared, node_counts, folds)
        )
        retention = (
            fit_prefix_retention(
                prepared,
                folds,
                max(prefixed) - 1,
                learner=resolve_learner(
                    self.censoring_learner,
                    task="classification",
                    n_folds=self.learner_folds,
                    random_state=fit_seed,
                    fallback=self.treatment_learner,
                ),
                g_bounds=g_bounds,
                n_jobs=self.n_jobs,
                competing_learner=resolve_learner(
                    self.competing_learner,
                    task="classification",
                    n_folds=self.learner_folds,
                    random_state=fit_seed,
                    fallback=self.censoring_learner
                    if self.censoring_learner is not None
                    else self.treatment_learner,
                ),
            )
            if prefixed
            else None
        )
        node_fits: list[LongitudinalResult] = []
        floors: list[OutcomeFloor | None] = []
        pieces: list[_NodePieces] = []
        for node, phi, weight in zip(nodes, phis, node_weights, strict=True):
            rows = _rows_at(prepared, node.time)
            kappa = (
                1.0 / retention.through(node.time - 1)[rows]
                if retention is not None and node.time in prefixed
                else np.ones(int(rows.sum()))
            )
            pair = (
                (
                    np.prod(retention.factors[rows, : node.time - 1], axis=1),
                    retention.through(node.time - 1)[rows],
                )
                if retention is not None and node.time in prefixed
                else (kappa, kappa)
            )
            fit = self._fit_node(
                prepared, node, references, phi, weight * kappa, folds, fit_seed, q_bounds, pair
            )
            node_fits.append(fit)
            floors += [row.outcome_floor for row in fit.diagnostics.score_equations().rows]
            stage = (
                self._prefix_stage(prepared, folds, retention, rows, node, fit_seed)
                if retention is not None and node.time in prefixed
                else None
            )
            pieces.append(
                _read_node(
                    node,
                    prepared,
                    rows,
                    fit,
                    phi,
                    weight,
                    kappa,
                    stage,
                    retention=retention,
                    cross_fitted=not folds.is_single,
                )
            )
            # The sub-panel's baseline is a full-history design; the result rebuilds it on
            # access, so only one node's is alive while the next node fits.
            node_fits[-1] = _slim(fit)
            del fit, stage
        status = precedent_status(
            tuple(fit._node_inference or _node_status(fit) for fit in node_fits)
        )
        if classification is not None:
            classification = with_floor_condition(classification, few_event_reason(floors))
        estimates = self._estimates(prepared, nodes, pieces, status, classification)
        groups = []
        for node, inner in zip(nodes, node_fits, strict=True):
            for kind, items in (
                (
                    "outer",
                    {
                        blip_name(node, level, feature, slot): estimates[
                            blip_name(node, level, feature, slot)
                        ]
                        for slot, level in _blocks(node)
                        for feature in node.features
                    },
                ),
                ("inner", inner.estimates),
            ):
                hidden = [
                    f"{item.name} ({_omission_text(item)})"
                    for item in items.values()
                    if item.inference == TRUNCATED_CUMULATIVE_STATUS
                ]
                if hidden:
                    clipped = (
                        retention is not None
                        and node.time in prefixed
                        and np.any(
                            np.cumprod(retention.factors[:, : node.time - 1], axis=1)
                            != retention.cumulative[:, : node.time - 1]
                        )
                    )
                    groups.append(
                        f"visit {node.time} {kind}, {len(hidden)} withheld"
                        + (" (retention clipped)" if clipped else "")
                        + ": "
                        + ", ".join(hidden[:3])
                    )
        if groups:
            _warn("Cumulative bound: " + "; ".join(groups), PositivityWarning)
        config = BlipConfig(
            nodes=nodes,
            references=references,
            weights_kind=self.weights_kind,
            n_folds=folds.n_folds,
            g_bounds=g_bounds,
            q_bounds=self.q_bounds,
            alpha_sig=self.alpha_sig,
            family=prepared.family,
            reads_covariates=reads_covariates,
            support_key=None if classification is None else classification.key,
            fit_seed=fit_seed,
        )
        result = BlipProjectionResult(
            estimates=estimates,
            data=prepared,
            config=config,
            folds=folds,
            _node_fits=NodeFits(prepared, tuple(node.time for node in nodes), tuple(node_fits)),
            coefficients=tuple(piece.beta for piece in pieces),
            reference_projection=tuple(piece.alpha for piece in pieces),
            prefix_fits=tuple(piece.prefix for piece in pieces),
            retention=retention,
            provenance=self._provenance(prepared, folds),
            simultaneous=self._bands(estimates, prepared, status, classification),
            estimator=self._template(g_bounds),
            label=BLIP_LABEL,
        )
        record_fit(classification, result, source="BlipProjection.fit")
        return result

    # -------------------------------------------------------------- internals

    def _declare(
        self, data: LongitudinalData
    ) -> tuple[tuple[BlipNode, ...], tuple[_Node, ...], tuple[object, ...]]:
        """Run every declaration refusal of :meth:`fit` on the prepared panel, fitting nothing.

        Returns the declared nodes, their feature layouts and the reference level of every
        node (``None`` before the first declared node).
        """
        if data.treatment_held:
            raise CapabilityError.from_refusal(_HELD_REFUSAL)
        times = _resolve_nodes(data, self.nodes)
        horizons = self._horizons(data, times)
        for later in range(times[0], data.n_times + 1):
            if data.node_kind(later) != "categorical":
                raise CapabilityError.from_refusal(_dose_refusal(times[0], later))
        for key in self.features or {}:
            time = data.treatment_names.index(key) + 1 if key in data.treatment_names else key
            if time not in times:
                raise _invalid(
                    f"features= declares node {key!r}, which nodes= does not report; the "
                    f"reported nodes are {list(times)}"
                )
        parsed = _parse_blip_features(data, self.features)
        layouts = tuple(parsed[time - 1] for time in times)
        references = tuple(_resolve_references(data, self.reference, times[0]))
        nodes = tuple(
            BlipNode(
                time=time,
                treatment=data.treatment_names[time - 1],
                levels=tuple(data.treatment_levels[time - 1]),
                reference=references[time - 1],
                features=tuple(feature.name for feature in layout.features),
                slots=_slots(data, time, horizons),
            )
            for time, layout in zip(times, layouts, strict=True)
        )
        for node in nodes:
            if len({str(level) for level in node.levels}) != len(node.levels):
                raise _invalid(
                    f"two levels of node {node.time} print alike ({list(node.levels)}), so "
                    "their cells cannot be named apart"
                )
            _check_parameter_names(_node_terms(node))
        _check_parameter_names(
            (
                blip_name(node, level, feature, slot),
                f"node {node.time} ({node.treatment!r}), level {level!r}, "
                f"feature {feature!r}, slot {slot!r}",
            )
            for node in nodes
            for slot, level in _blocks(node)
            for feature in node.features
        )
        return nodes, layouts, references

    def _horizons(self, data: LongitudinalData, times: Sequence[int]) -> tuple[int, ...] | None:
        """The declared horizons as full-panel nodes, refused before a declared node.

        ``None`` on an end-of-study outcome, and on a curve outcome with no declaration, where
        each node takes every horizon from itself on.
        """
        if not data.reports_curve:
            if self.horizons is not None:
                raise CapabilityError.from_refusal(_END_OF_STUDY_HORIZONS)
            return None
        if self.horizons is None:
            return None
        declared = (
            [self.horizons] if isinstance(self.horizons, (int, float, np.number)) else self.horizons
        )
        # Only a time-to-event panel carries a time grid, and it is a held design, refused
        # before this runs, so a horizon is always a node counted from one.
        wanted: list[int] = []
        for horizon in declared:
            if isinstance(horizon, bool):
                raise _invalid(f"a horizons= entry is a time point; got {horizon!r}")
            if not isinstance(horizon, (int, np.integer)) or not 1 <= int(horizon) <= data.n_times:
                raise _invalid(
                    f"horizons= names {horizon!r}; a horizon is a node from 1 to {data.n_times}"
                )
            wanted.append(int(horizon))
        if not wanted:
            raise _invalid("horizons= is empty; a fit reporting no parameter is not one")
        if len(set(wanted)) != len(wanted):
            raise _invalid(f"horizons= repeats a time point: {list(declared)}")
        for time in times:
            early = [h for h in sorted(wanted) if h < time]
            if early:
                raise _horizon_refusal(time, early[0])
        return tuple(sorted(wanted))

    def _evaluate(
        self,
        data: LongitudinalData,
        nodes: Sequence[BlipNode],
        layouts: Sequence[_Node],
    ) -> tuple[list[FloatArray], list[FloatArray]]:
        """Each node's features and weight on its rows, with the rank check of :math:`M_t`."""
        phis, weights = [], []
        for node, layout in zip(nodes, layouts, strict=True):
            rows = _rows_at(data, node.time)
            phi = _phi(data, layout)[rows]
            if self.weights is None:
                weight = np.ones(int(rows.sum()))
            else:
                frame = data.policy_frame(node.time, rows=rows)
                weight = _check_weights(self.weights(node.time, frame), node.time, int(rows.sum()))
            observation = np.asarray(data.weights, dtype=float)[rows]
            gram = (phi * (observation * weight)[:, None]).T @ phi / phi.shape[0]
            try:
                check_projection_rank(gram, node.features, axis=f"histories at node {node.time}")
            except DataError as error:
                raise _invalid(
                    f"at node {node.time} ({node.treatment}), {error}",
                    alternative="Drop a feature, or check that the weight is not zero on "
                    "every row where a feature varies.",
                ) from error
            phis.append(phi)
            weights.append(weight)
        return phis, weights

    def _fit_node(
        self,
        data: LongitudinalData,
        node: BlipNode,
        references: tuple[object, ...],
        phi: FloatArray,
        weight: FloatArray,
        folds: Folds,
        seed: int,
        q_bounds: tuple[float, float] | None,
        pair: tuple[FloatArray, FloatArray],
    ) -> LongitudinalResult:
        """Stage A of one node: the pooled working-model TMLE on the node's sub-panel.

        ``weight`` is the working model's cell weight, :math:`w_t\\kappa`: it reaches the
        stacked fluctuation's loss weight and no learner.  ``q_bounds`` is the full panel's
        outcome scale (:meth:`_inner_q_bounds`).
        """
        inner, sub = self._node_estimator(
            data, node, references, phi, weight, folds, seed, q_bounds
        )
        # The blip projection's own guard has checked the whole call (:meth:`_stage_a_counts`);
        # the node fit's kept estimator guards its own later fits again.
        inner._prefix_pair = pair
        inner._defer_inner_warning = True
        inner._check_memory = False
        fit = _at_node(node, lambda: inner.fit(sub))
        kept = getattr(fit, "estimator", None)
        if kept is not None:
            vars(kept).pop("_check_memory", None)
        return fit

    def _stage_a_counts(
        self,
        data: LongitudinalData,
        node: BlipNode,
        references: tuple[object, ...],
        phi: FloatArray,
        weight: FloatArray,
        folds: Folds,
        seed: int,
        q_bounds: tuple[float, float] | None,
        prefixed: Sequence[int],
    ) -> _blip_memory.NodeCounts:
        """Run node ``node``'s stage-A checks before any learner, and read its counts.

        The stage-A fit's own guard reads its counts and is not applied: the blip projection
        checks the whole call (:func:`~cleverly.longitudinal._blip_memory.check_blip`).
        """
        inner, sub = self._node_estimator(
            data, node, references, phi, weight, folds, seed, q_bounds
        )
        captured: dict[str, Any] = {}
        inner._memory_check = partial(_capture, captured)  # type: ignore[method-assign]
        _at_node(node, lambda: inner._preflight(sub, **_INNER_DEFAULTS))
        if not captured:
            raise RuntimeError(
                f"node {node.time}'s stage-A checks read no memory counts; the blip projection's "
                "memory guard needs them"
            )
        return _node_counts(node, sub, inner, captured, prefixed)

    def _memory_counts(
        self, data: LongitudinalData, nodes: Sequence[_blip_memory.NodeCounts], folds: Folds
    ) -> _blip_memory.BlipCounts:
        """The counts the memory guard and the planned-fit preview read."""
        return _blip_memory.blip_counts(
            data,
            nodes,
            folds=folds.n_folds,
            jobs=_memory_guard.effective_jobs(self.n_jobs),
            simultaneous=self.simultaneous,
            n_multiplier=self.n_multiplier,
        )

    def _node_estimator(
        self,
        data: LongitudinalData,
        node: BlipNode,
        references: tuple[object, ...],
        phi: FloatArray,
        weight: FloatArray,
        folds: Folds,
        seed: int,
        q_bounds: tuple[float, float] | None,
    ) -> tuple[LTMLE, LongitudinalData]:
        """The configured stage-A estimator of one node and the sub-panel it fits.

        Its split is the full split restricted to the sub-panel's rows, frozen with ``seed``.
        :meth:`_fit_node` fits it and :meth:`_plan_prepared` previews it.
        """
        sub, rows = data.from_node(node.time)
        later = references[node.time :]
        regimens = {str(level): [level, *later] for level in node.levels}
        terms, designs = _node_design(node, phi)
        curve = bool(node.horizons)
        inner_horizons: list[Any] | None = None
        if curve:
            inner_horizons = [horizon - node.time + 1 for horizon in node.horizons]

        def design(label: str, horizon: int, frame: Any) -> FloatArray:
            del frame
            return designs[(label, horizon if curve else None)]

        def projection_weight(label: str, horizon: int, frame: Any) -> FloatArray:
            del label, horizon, frame
            return weight

        inner = LTMLE(
            regimens,
            horizons=inner_horizons,
            msm=MSM(
                design=design,
                terms=terms,
                weights=projection_weight,
                design_kind="known",
                weights_kind="known",
            ),
            outcome_learner=self.outcome_learner,
            pseudo_learner=self.pseudo_learner,
            treatment_learner=self.treatment_learner,
            censoring_learner=self.censoring_learner,
            competing_learner=self.competing_learner,
            n_folds=folds.n_folds,
            learner_folds=self.learner_folds,
            g_bounds=self.g_bounds,
            q_bounds=q_bounds,
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=self.tol,
            alpha_sig=self.alpha_sig,
            simultaneous=False,
            random_state=seed,
            n_jobs=self.n_jobs,
        )
        restricted = (
            Folds.single(sub.n)
            if folds.is_single
            else Folds(np.asarray(folds.assignment)[rows], folds.n_folds)
        )
        inner._frozen_folds = (restricted,)
        inner._frozen_seeds = (seed,)
        inner._exempt_fold_floor = True  # the projection's fold rule is its own
        # The sub-panel is smaller than the panel: "auto" resolves at the panel's size.
        inner._frozen_g_bounds = self._cumulative_bounds(data)
        inner._keeps_frozen_g_bounds = True
        inner._fold_first = True
        inner._record_support = False
        inner._q_bounds_observed = self.q_bounds is None and q_bounds is not None
        return inner, sub

    def _prefixed(self, data: LongitudinalData, nodes: Sequence[BlipNode]) -> tuple[int, ...]:
        """The declared nodes that run the pre-node stage: those with a unit censored before.

        ``_prefix_always`` runs it at every node after the first, which the reductions of the
        exact-law tests read: with no censoring before the node it returns the sample means.
        """
        return tuple(
            node.time
            for node in nodes
            if node.time > 1 and (self._prefix_always or _censored_before(data, node.time))
        )

    def _inner_q_bounds(self, data: LongitudinalData, folds: Folds) -> tuple[float, float] | None:
        """The outcome scale every node's fit runs on: the full panel's.

        A declared ``q_bounds`` passes through.  In sample, a continuous outcome's scale is the
        full panel's padded observed range, so that every sub-panel, its fold values and the
        pre-node stage read one scale.  Cross-fitted with no declaration it stays ``None``, and
        each node's fit refuses as :class:`~cleverly.longitudinal.LTMLE` does.
        """
        if self.q_bounds is not None or data.family == "binomial" or not folds.is_single:
            return self.q_bounds
        scaler = OutcomeScaler.from_outcome(data.observed_outcomes(), None)
        return (float(scaler.lower), float(scaler.upper))

    def _prefix_stage(
        self,
        data: LongitudinalData,
        folds: Folds,
        retention: PrefixRetention,
        rows: BoolArray,
        node: BlipNode,
        seed: int,
    ) -> Callable[[FloatArray, FloatArray], PrefixFit]:
        """The pre-node stage of ``node``, as a function of :math:`F_n` and the fold targets."""
        learner = resolve_learner(
            self.pseudo_learner,
            task="regression",
            n_folds=self.learner_folds,
            random_state=seed,
            fallback=self.outcome_learner,
        )

        def run(targeted: FloatArray, fold_targets: FloatArray) -> PrefixFit:
            return target_prefix(
                data,
                folds,
                retention,
                targeted,
                fold_targets,
                rows,
                node.time,
                components=_components(node),
                learner=learner,
                alpha=self.alpha,
                max_iter=self.max_iter,
                tol=self.tol,
                n_jobs=self.n_jobs,
            )

        return run

    def _estimates(
        self,
        data: LongitudinalData,
        nodes: Sequence[BlipNode],
        pieces: Sequence[_NodePieces],
        status: InferenceStatus,
        classification: Classification | None,
    ) -> dict[str, ParameterEstimate]:
        estimates: dict[str, ParameterEstimate] = {}
        # A replicate variance does not read the cluster count.
        corrected = data.replicates is not None or supplies_inference(status)
        for node, piece in zip(nodes, pieces, strict=True):
            blocks = _blocks(node)
            causes = list(dict.fromkeys(cause for cause, _ in node.slots))
            each = len(blocks) // len(causes)
            for l, (slot, level) in enumerate(blocks):
                record = piece.corrected[l // each] if corrected and piece.corrected else None
                for k, feature in enumerate(node.features):
                    name = blip_name(node, level, feature, slot)
                    first_order = np.array(piece.curve[:, l * node.p + k])
                    reading = _coefficient_reading(
                        data, first_order, piece.omissions[l * node.p + k]
                    )
                    own = _coefficient_status(status, first_order, reading, name, data)
                    df = _reference_df(data, own)
                    support = support_for(classification, own, df)
                    position = (l % each) * node.p + k
                    estimate = make_estimate(
                        name,
                        float(piece.beta[k, l]),
                        first_order
                        if record is None
                        else np.ascontiguousarray(record.curve[:, position]),
                        n=data.n,
                        positive_count=int(np.count_nonzero(data.weights)),
                        cluster=data.cluster,
                        scale="difference",
                        alpha=self.alpha_sig,
                        inference=own,
                        first_order_curve=first_order if reading.bound_ratio is not None else None,
                        omission_centring=data.weights
                        if reading.bound_ratio is not None
                        and data.is_weighted
                        and data.cluster is not None
                        else None,
                        **reading._asdict(),
                        reference_df=df,
                        support=support,
                        outcome_family=family_of(data),
                        rule_widened=False,
                    )
                    estimates[name] = (
                        estimate
                        if record is None
                        else replace(estimate, **record.coefficient(position, first_order))
                    )
        if data.replicates is not None:
            estimates = replicate_estimates(
                estimates,
                data.replicates,
                support_of=lambda _, own, own_df: support_for(
                    classification, cast(InferenceStatus, own), own_df
                ),
                weights=np.asarray(data.weights, dtype=float),
                psu_floor=DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
            )
        else:
            # The status is the strictest of the node fits', each at its own floor on its
            # sub-panel, so the restamp adds no floor of its own: it withholds a coefficient below
            # three effective clusters and labels one whose dominance condition fails.
            estimates = restamp_cluster_reference(
                estimates,
                _cluster_reference(data),
                lambda own, own_df: support_for(classification, own, own_df),
                minimum=MINIMUM_T_REFERENCE_CLUSTERS,
            )
        from ..inference._readings import design

        labelled = label_sparse_rows(estimates, classification)
        return {
            key: design(item, data.cluster, item.outcome_family == "binomial", longitudinal=True)
            for key, item in labelled.items()
        }

    def _bands(
        self,
        estimates: Mapping[str, ParameterEstimate],
        data: LongitudinalData,
        status: InferenceStatus,
        classification: Classification | None,
    ) -> SimultaneousBands | None:
        """Joint multiplier bands over every reported coefficient."""
        chosen = {name: estimate for name, estimate in estimates.items() if band_member(estimate)}
        # An estimate with a Student t reference is one that the multiplier band does not
        # cover (X165-F2): the fit reports no band, as the structural nested mean does.
        if (
            not self.simultaneous
            or len(chosen) < 2
            or bars_default_band(chosen, self.band_reference)
        ):
            return None
        bands = simultaneous_bands(
            chosen,
            alpha=self.alpha_sig,
            n_replicates=self.n_multiplier,
            kind=self.multiplier_kind,  # type: ignore[arg-type]
            random_state=self.random_state,
            cluster=data.cluster,
            band_scale=self.band_scale,  # type: ignore[arg-type]
            band_reference=self.band_reference,  # type: ignore[arg-type]
        )
        return replace(
            bands,
            support=band_support(
                classification,
                status,
                (estimate.support for estimate in chosen.values()),
                options=(self.multiplier_kind, self.band_scale, self.band_reference),
                draws=int(self.n_multiplier),
                shape=band_shape(weighted=data.is_weighted, cluster=data.cluster),
            ),
        )

    def _template(self, g_bounds: tuple[float, float]) -> BlipProjection:
        """The settings a result keeps: no frozen split or seed, and the resolved bound."""
        template = copy.copy(self)
        template._frozen_folds = None
        template._frozen_seed = None
        template._frozen_g_bounds = g_bounds
        template._keeps_frozen_g_bounds = False
        return template

    def _cumulative_bounds(self, data: LongitudinalData) -> tuple[float, float]:
        """The cumulative bound pair this projection fits ``data`` with.

        ``"auto"`` resolves at the Kish effective size of ``data``'s sampling weights, unless
        a parent fit froze its pair on the copy :meth:`refit` runs; an explicit bound is
        validated as given.
        """
        if (
            self._keeps_frozen_g_bounds
            and self._frozen_g_bounds is not None
            and isinstance(self.g_bounds, str)
        ):
            return self._frozen_g_bounds
        return resolve_cumulative_g_bounds(self.g_bounds, data.effective_n)

    def _fit_seed(self) -> int:
        """The seed of the split and of the default learners of one fit."""
        if self._frozen_seed is not None:
            return int(self._frozen_seed)
        return _fresh_seed() if self.random_state is None else int(self.random_state)

    def _folds(self, data: LongitudinalData, seed: int) -> Folds:
        if self._frozen_folds is not None:
            if self._frozen_folds.n != data.n:
                raise ValueError(
                    f"a frozen split labels {self._frozen_folds.n} rows and the refit has {data.n}"
                )
            return self._frozen_folds
        if self.n_folds <= 1:
            return Folds.single(data.n)
        return random_partition(data.n, self.n_folds, cluster=data.cluster, seed=seed)

    @carries_threads
    @nested
    def refit(
        self,
        data: LongitudinalData,
        *,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int | None] | None = None,
        g_bounds: tuple[float, float] | None = None,
    ) -> BlipProjectionResult:
        """Run the whole fit again on a prepared container, every node included.

        The estimator is not modified: every setting applies to a copy, and the copy builds
        no simultaneous band.

        Parameters
        ----------
        data : LongitudinalData
            The prepared container to fit, usually ``result.data``.
        random_state : int or None
            Seed of the refit's split and default learners.  ``None`` keeps this estimator's
            own.
        frozen_folds : sequence of Folds or None
            The realized outer split, one entry.  ``None`` draws the split as usual.
        frozen_seeds : sequence of int or None
            One seed for the split and the learners, in place of ``random_state``.  Given the
            original fit's :attr:`BlipConfig.fit_seed`, a refit draws the original split.
        g_bounds : tuple of float or None
            The cumulative mechanism bounds of the refit.  ``None`` keeps this estimator's.

        Returns
        -------
        BlipProjectionResult
            The result of the whole fit on ``data``.

        Raises
        ------
        ValueError
            When ``frozen_folds`` or ``frozen_seeds`` holds other than one entry.
        """
        settings = self._refit_settings(random_state, frozen_folds, frozen_seeds, g_bounds)
        with _suppressed():
            return settings.fit(data)

    def _refit_settings(
        self,
        random_state: int | None,
        frozen_folds: Sequence[Folds] | None,
        frozen_seeds: Sequence[int | None] | None,
        g_bounds: tuple[float, float] | None,
    ) -> BlipProjection:
        """The configured copy :meth:`refit` fits, after its argument checks."""
        settings = copy.copy(self)
        settings.simultaneous = False
        settings._keeps_frozen_g_bounds = True
        if random_state is not None:
            settings.random_state = int(random_state)
        if g_bounds is not None:
            settings.g_bounds = tuple(g_bounds)  # type: ignore[assignment]
        if frozen_folds is not None:
            given = tuple(frozen_folds)
            if len(given) != 1:
                raise ValueError(
                    f"a blip projection draws one split; frozen_folds holds {len(given)}"
                )
            settings._frozen_folds = given[0]
        if frozen_seeds is not None:
            seeds = tuple(frozen_seeds)
            if len(seeds) != 1:
                raise ValueError(
                    f"a blip projection draws one split; frozen_seeds holds {len(seeds)}"
                )
            settings._frozen_seed = None if seeds[0] is None else int(seeds[0])
        return settings

    def _planned_fits(
        self,
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None = None,
        treatment: str | Sequence[str] | None = None,
        baseline: Sequence[str] | None = None,
        time_varying: Sequence[Sequence[str]] | None = None,
        censoring: Sequence[str] | None = None,
        id: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        family: str = "auto",
        continuous_treatment: Sequence[str] = (),
        treatment_probabilities: Any = None,
        censoring_probabilities: Any = None,
        mechanism_law: Any = None,
        eliminate: Sequence[str] = (),
        nominal: bool = False,
        **refused: Any,
    ) -> PlannedFits:
        """The learner fits :meth:`fit` would make on the same arguments, counted unfitted.

        Runs :meth:`fit`'s checks before the first learner, then counts the retention before
        the last pre-node stage, each node's stage-A working-model fit (the preview of its
        :class:`~cleverly.longitudinal.LTMLE` on the node's sub-panel), and the stage-B
        regressions of each node with censoring before it.  The stage-B rows are an upper
        bound: a component that the stage-A values hold constant is fitted at no node.

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            As :meth:`fit`.
        outcome : str, sequence, mapping, Repeated or None
            As :meth:`fit`.
        treatment : str, sequence of str, or None
            As :meth:`fit`.
        baseline : sequence of str or None
            As :meth:`fit`.
        time_varying : sequence of sequence of str or None
            As :meth:`fit`.
        censoring : sequence of str or None
            As :meth:`fit`.
        id : str or None
            As :meth:`fit`.
        weights : str or None
            As :meth:`fit`.
        weights_type : str
            As :meth:`fit`.
        weights_estimated : bool
            As :meth:`fit`.
        family : {"auto", "binomial", "gaussian"}
            As :meth:`fit`.
        continuous_treatment : sequence of str
            As :meth:`fit`.
        treatment_probabilities : Any
            As :meth:`fit`.
        censoring_probabilities : Any
            As :meth:`fit`.
        mechanism_law : {"target", "sample"} or None
            As :meth:`fit`.
        eliminate : sequence of str
            As :meth:`fit`.
        nominal : bool
            Count every regression at its learner's nominal counts with no constant-fold
            skip, so the record bounds a fit of any panel drawn like ``data``.
        **refused : Any
            As :meth:`fit`.

        Returns
        -------
        PlannedFits
            The record.
        """
        refuse_unsupported(refused, where="BlipProjection.fit")
        from .estimator import _SequentialEstimator

        prepared = _SequentialEstimator._prepare(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
            treatment_probabilities=treatment_probabilities,
            censoring_probabilities=censoring_probabilities,
            mechanism_law=mechanism_law,
        ).eliminating(eliminate)
        return self._plan_prepared(prepared, nominal=nominal)

    @carries_threads
    def _planned_refit(
        self,
        data: LongitudinalData,
        *,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int | None] | None = None,
        g_bounds: tuple[float, float] | None = None,
        nominal: bool = False,
    ) -> PlannedFits:
        """The learner fits :meth:`refit` would make on the same arguments, counted unfitted.

        :func:`cleverly._planned_fits.refit_plan` reads it.  ``nominal`` counts at the
        learners' nominal counts, as :meth:`_planned_fits` does.
        """
        settings = self._refit_settings(random_state, frozen_folds, frozen_seeds, g_bounds)
        return settings._plan_prepared(data, nominal=nominal)

    def _plan_prepared(self, prepared: LongitudinalData, *, nominal: bool) -> PlannedFits:
        """The record of :meth:`_planned_fits` on a prepared panel."""
        from .._planned_fits import FitCounter, PlanBuilder, history_shapes
        from .._summary._learners import learner_name
        from ._prefix import plan_prefix_retention, plan_target_prefix

        nodes, layouts, references = self._declare(prepared)
        phis, node_weights = self._evaluate(prepared, nodes, layouts)
        # The seed fixes the split and every learner; frozen folds alone fix only the split.
        known = self._frozen_seed is not None or self.random_state is not None
        if known:
            fold_state: Literal["realized", "outer realized", "one draw"] = "realized"
        elif self._frozen_folds is not None:
            fold_state = "outer realized"
        else:
            fold_state = "realized" if self.n_folds <= 1 else "one draw"
        # An unseeded fit draws its seed when it runs, so the preview counts one draw.
        seed = self._fit_seed()
        folds = self._folds(prepared, seed)
        check_integrity(folds, cluster=prepared.cluster)
        prefixed = self._prefixed(prepared, nodes)
        counter = FitCounter(
            weights=prepared.weights,
            groups=prepared.cluster,
            seed_fixed=known and not nominal,
            nominal=nominal,
        )
        builder = PlanBuilder()
        if prefixed:
            censoring = resolve_learner(
                self.censoring_learner,
                task="classification",
                n_folds=self.learner_folds,
                random_state=seed,
                fallback=self.treatment_learner,
            )
            competing_spec = (
                self.competing_learner
                if self.competing_learner is not None
                else self.censoring_learner
                if self.censoring_learner is not None
                else self.treatment_learner
            )
            competing = resolve_learner(
                self.competing_learner,
                task="classification",
                n_folds=self.learner_folds,
                random_state=seed,
                fallback=self.censoring_learner
                if self.censoring_learner is not None
                else self.treatment_learner,
            )
            names = {
                "censoring": (
                    "censoring_learner",
                    learner_name(
                        self.censoring_learner
                        if self.censoring_learner is not None
                        else self.treatment_learner
                        if self.treatment_learner is not None
                        else censoring
                    ),
                ),
                "competing": (
                    "competing_learner",
                    learner_name(competing_spec if competing_spec is not None else competing),
                ),
            }
            for factor, count in plan_prefix_retention(
                prepared,
                folds,
                max(prefixed) - 1,
                learner=censoring,
                competing_learner=competing,
                counter=counter,
            ):
                role, name = names[factor]
                builder.add(role, f"pre-node {factor} retention, per node and fold", name, count)
        q_bounds = self._inner_q_bounds(prepared, folds)
        node_counts: list[_blip_memory.NodeCounts] = []
        for node, phi, weight in zip(nodes, phis, node_weights, strict=True):
            # The retention weight kappa reaches the working model's loss weight alone, never
            # a learner, so the stage-A preview reads the declared weight.
            inner, sub = self._node_estimator(
                prepared, node, references, phi, weight, folds, seed, q_bounds
            )
            # The stage-A preview's memory check reads the node's counts and adds no note: the
            # blip projection's own note follows (a preview inside a fit runs no check).
            captured: dict[str, Any] = {}
            inner._memory_check = partial(_capture, captured)  # type: ignore[method-assign]
            plan = _at_node(node, partial(inner._planned_fits, sub, nominal=nominal))
            builder.absorb(plan, partial(_stage_a_scope, node.time))
            if captured:
                node_counts.append(_node_counts(node, sub, inner, captured, prefixed))
            # One node's sub-panel at a time: the next node's is built after this one is freed.
            del inner, sub, plan
            if node.time in prefixed:
                learner = resolve_learner(
                    self.pseudo_learner,
                    task="regression",
                    n_folds=self.learner_folds,
                    random_state=seed,
                    fallback=self.outcome_learner,
                )
                spec = (
                    self.pseudo_learner if self.pseudo_learner is not None else self.outcome_learner
                )
                builder.add(
                    "pseudo_learner",
                    f"node {node.time} pre-node regression, per component, earlier node and fold",
                    learner_name(spec if spec is not None else learner),
                    plan_target_prefix(
                        prepared,
                        folds,
                        node.time,
                        len(_components(node)),
                        learner=learner,
                        counter=counter,
                    ),
                    upper=(
                        "a pre-node component that the stage-A values hold constant over a "
                        "fold's training rows is fitted at no node"
                    ),
                    min_fits=0,
                )
        if len(node_counts) == len(nodes):
            builder.note(
                _blip_memory.blip_note(
                    _blip_memory.blip_prediction(self._memory_counts(prepared, node_counts, folds))
                )
            )
        return builder.build(fold_state, shape=history_shapes(prepared), threads=fit_threads(self))

    def _provenance(self, data: LongitudinalData, folds: Folds) -> Provenance:
        return provenance_build(
            n=data.n,
            n_covariates=len(data.baseline_names)
            + sum(len(names) for names in data.time_varying_names),
            n_clusters=None if data.cluster is None else data.n_clusters,
            data_fingerprint=fingerprint_array(
                data.outcome,
                data.treatment,
                data.uncensored.astype(float),
                data.baseline,
                data.weights,
                *data.time_varying,
            ),
            fold_fingerprint=fingerprint_array(folds.assignment),
            design_fingerprint=design_fingerprint(data),
            learners=(self,),
            random_state=self.random_state,
            run_id=self.run_id,
        )


def _blocks(node: BlipNode) -> list[tuple[tuple[str | None, int | None], object]]:
    """The node's ``(slot, level)`` coefficient blocks in report order: slot, then level."""
    return [(slot, level) for slot in node.slots for level in node.contrasts]


def _slots(
    data: LongitudinalData, time: int, horizons: tuple[int, ...] | None
) -> tuple[tuple[str | None, int | None], ...]:
    """The ``(cause, horizon)`` slots of node ``time``: cause-outer, then horizon."""
    if not data.reports_curve:
        return ((None, None),)
    chosen = range(time, data.n_times + 1) if horizons is None else horizons
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    return tuple((cause, int(h)) for cause in causes for h in chosen if h >= time)


def _censored_before(data: LongitudinalData, time: int) -> bool:
    """Whether some unit is censored before node ``time``."""
    return bool(np.any(~data.uncensored_through(time - 1)))


#: The arguments :meth:`LTMLE.fit` passes its preflight on a prepared sub-panel.
_INNER_DEFAULTS: dict[str, Any] = {
    "outcome": None,
    "treatment": None,
    "baseline": None,
    "time_varying": None,
    "censoring": None,
    "id": None,
    "weights": None,
    "weights_type": "probability",
    "weights_estimated": False,
    "family": "auto",
    "continuous_treatment": (),
    "treatment_probabilities": None,
    "censoring_probabilities": None,
    "mechanism_law": None,
    "dose_atoms": None,
    "eliminate": (),
}


def _capture(
    captured: dict[str, Any], prepared: LongitudinalData, *, resolved: Any = None, **counts: Any
) -> None:
    """A stage-A fit's memory check that keeps its counts and checks nothing.

    ``resolved``, the plans that only the sequential baselines' check reads, is not a count.
    """
    del prepared, resolved
    captured.update(counts)


def _node_counts(
    node: BlipNode,
    sub: LongitudinalData,
    inner: LTMLE,
    captured: Mapping[str, Any],
    prefixed: Sequence[int],
) -> _blip_memory.NodeCounts:
    """Node ``node``'s counts, from its stage-A fit's captured memory-check counts."""
    return _blip_memory.NodeCounts(
        time=node.time,
        rows=int(sub.n),
        levels=len(node.levels),
        slots=len(node.slots),
        contrasts=len(node.contrasts),
        features=node.p,
        components=len(_components(node)),
        draw=_memory_guard.draw_bytes(_memory_guard.fit_counts(inner, sub, **captured)),
        prefixed=node.time in prefixed,
    )


def _stage_a_scope(time: int, scope: str) -> str:
    """The scope of a stage-A preview row of node ``time`` in the blip projection's record."""
    return f"node {time} stage A: {scope}"


def _node_status(fit: LongitudinalResult) -> InferenceStatus:
    """The status that a node's stage-A fit gives the blip projection.

    The blip coefficients count the units that decide them on their own curves.  When too few
    units decide every coefficient of the stage-A fit, that count is not the fit's status, and
    each coefficient gives the status it had before it.
    """
    status = fit.inference_status
    if status != FEW_DECIDING_UNITS_STATUS:
        return status
    return precedent_status(
        estimate.design_status or estimate.inference for estimate in fit.estimates.values()
    )


def _at_node(node: BlipNode, call: Callable[[], Any]) -> Any:
    """Run ``call`` for ``node``, naming the node in a declaration refusal it raises."""
    try:
        return _relayed(node.time, node.treatment, call)
    except CapabilityError as error:
        if error.refusal.reason is not RefusalReason.INVALID_DECLARATION:
            raise
        raise CapabilityError.from_refusal(
            replace(
                error.refusal,
                condition=f"at node {node.time} ({node.treatment}), {error.refusal.condition}",
            )
        ) from error


def _rows_at(data: LongitudinalData, time: int) -> BoolArray:
    """The rows in the study at ``time``: those :meth:`LongitudinalData.from_node` keeps."""
    return np.asarray(
        data.uncensored_through(time - 1) & data.event_free_through(time - 1), dtype=bool
    )


# ------------------------------------------------------------------------ the result


def _slim(fit: LongitudinalResult) -> LongitudinalResult:
    """``fit`` without its sub-panel, which :class:`NodeFits` rebuilds on access."""
    slim = copy.copy(fit)
    object.__setattr__(slim, "data", None)
    return slim


@dataclass(frozen=True)
class NodeFits(Sequence["LongitudinalResult"]):
    """The node fits of a blip result, each with its sub-panel rebuilt when it is read.

    A node's sub-panel (:meth:`~cleverly.longitudinal.LongitudinalData.from_node`) holds the
    node's full-history design as its baseline, so holding every node's panel costs about one
    design per node.  The fits are kept without it, and a read rebuilds it from the parent
    panel, a pure function of it, bit for bit the panel the node fitted.  A rebuilt fit is
    held weakly, so repeated reads of a fit the caller holds do not rebuild it.

    Parameters
    ----------
    data : LongitudinalData
        The parent panel.
    times : tuple of int
        Each fit's node, counted from one.
    slim : tuple of LongitudinalResult
        The fits without their sub-panels.
    """

    data: LongitudinalData
    times: tuple[int, ...]
    slim: tuple[LongitudinalResult, ...]
    _rebuilt: weakref.WeakValueDictionary[int, LongitudinalResult] = field(
        default_factory=weakref.WeakValueDictionary, init=False, repr=False, compare=False
    )

    def __len__(self) -> int:
        return len(self.slim)

    @overload
    def __getitem__(self, index: int) -> LongitudinalResult: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[LongitudinalResult, ...]: ...

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return tuple(self[k] for k in range(len(self))[index])
        k = range(len(self))[index]
        fit = self._rebuilt.get(k)
        if fit is None:
            fit = copy.copy(self.slim[k])
            object.__setattr__(fit, "data", self.data.from_node(self.times[k])[0])
            self._rebuilt[k] = fit
        return fit

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        del state["_rebuilt"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        object.__setattr__(self, "_rebuilt", weakref.WeakValueDictionary())


@dataclass(frozen=True, slots=True)
class NodeSplit:
    """One low-fold node, with a private fit for the four diagnostic plots."""

    data: LongitudinalData
    folds: Folds
    estimates: dict[str, SplitPoint]
    _fit: LongitudinalResult = field(repr=False)
    context: str = field(default="one split", init=False)


@dataclass(frozen=True, slots=True)
class _NodeViews(Sequence[LongitudinalResult | NodeSplit]):
    """Rebuild only requested panels through the shared weak cache."""

    _nodes: NodeFits = field(repr=False)

    def __len__(self) -> int:
        return len(self._nodes)

    @overload
    def __getitem__(self, index: int) -> LongitudinalResult | NodeSplit: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[LongitudinalResult | NodeSplit, ...]: ...

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return tuple(self[k] for k in range(len(self))[index])
        fit = self._nodes[index]
        if few_folds(fit.folds):
            return NodeSplit(fit.data, fit.folds, split_points(fit.estimates), fit)
        return fit


@dataclass(frozen=True)
class BlipProjectionResult(IntervalCheckMixin):
    """The projection coefficients of each declared node's blip, with their joint covariance.

    Behaves as a mapping from parameter name to
    :class:`~cleverly.inference.ParameterEstimate`.  The names are
    ``blip_projection[<treatment>:<level>:<feature>]``, so a name of
    :class:`~cleverly.longitudinal.StructuralNestedMeanResult` maps to one here by its prefix.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        The coefficients in report order: node, then level, then feature.
    data : LongitudinalData
        The prepared panel.
    config : BlipConfig
        The settings of the fit.
    folds : Folds
        The realized outer split, shared by every node.
    _node_fits : NodeFits
        Each declared node's working-model fit on its sub-panel, in node order.  A sequence
        that rebuilds a fit's sub-panel when the fit is read, so the result never holds
        every node's panel at once.
    coefficients : tuple of ndarray
        Each node's ``(p_t, S_t (J_t - 1))`` coefficients: one row per feature and one column
        per slot and non-reference level, slot-major (:attr:`BlipNode.slots`; one slot on an
        end-of-study outcome).
    reference_projection : tuple of ndarray
        Each node's ``(p_t, S_t)`` projection of the reference arm's conditional mean, one
        column per slot, a point value with no interval.  With censoring before the node it
        is the projection weighted by the inverse retention
        :math:`1/\\hat{\\bar\\pi}_{t-1}`, consistent only when the retention is right.
    provenance : Provenance
        The runtime and data record.
    estimator : BlipProjection
        The settings the fit ran with, which a refit reuses.
    label : str
        What the intervals are valid for.
    simultaneous : SimultaneousBands or None
        Joint bands over every coefficient. ``None`` when the fit asked for none, chose
        fewer than two coefficients, or read a Student t reference (fewer than 40 clusters
        of positive weight).
    fit_warnings : tuple of FitWarning
        The package warnings the fit raised, in first-seen order.
    prefix_fits : tuple of PrefixFit or None
        Each declared node's pre-node stage, ``None`` at a node with no unit censored before
        it, where :math:`b` and :math:`M` are sample means.
    retention : PrefixRetention or None
        The full panel's retention at the nodes before the last node with a pre-node stage,
        ``None`` when no node has one.

    Attributes
    ----------
    assessment_cache : AssessmentCache
        Saved diagnostic outputs.  Not a constructor argument, so every result owns its own.

    See Also
    --------
    BlipProjection : The estimator.
    StructuralNestedMeanResult : The structural model's coefficients of the same blip.
    """

    estimates: dict[str, ParameterEstimate]
    data: LongitudinalData
    config: BlipConfig
    folds: Folds
    _node_fits: NodeFits = field(repr=False)
    coefficients: tuple[FloatArray, ...]
    reference_projection: tuple[FloatArray, ...]
    provenance: Provenance
    estimator: BlipProjection
    label: str
    simultaneous: SimultaneousBands | None = None
    fit_warnings: tuple[FitWarning, ...] = ()
    prefix_fits: tuple[PrefixFit | None, ...] = ()
    retention: PrefixRetention | None = None
    assessment_cache: AssessmentCache = field(
        default_factory=AssessmentCache, init=False, repr=False
    )

    #: The assessment family (:data:`cleverly.assessment.ASSESSMENT_CAPABILITIES`).
    assessment_family: ClassVar[str] = "blip"
    #: The projection keeps no fold learners of its own (each node fit keeps its own), so
    #: this is always ``None``.
    fitted_learners: ClassVar[None] = None
    #: The method identity of the result.
    fitted_method: ClassVar[str] = "tmle"

    # ------------------------------------------------------------- mapping API

    def __getitem__(self, name: str) -> ParameterEstimate:
        try:
            return self.estimates[name]
        except KeyError:
            raise KeyError(
                f"{name!r} was not estimated; this fit reports {list(self.estimates)}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    def __contains__(self, name: object) -> bool:
        return name in self.estimates

    def keys(self) -> Any:
        """The parameter names in report order.

        Returns
        -------
        KeysView of str
            The keys of ``estimates``.
        """
        return self.estimates.keys()

    def values(self) -> Any:
        """The estimates in report order.

        Returns
        -------
        ValuesView of ParameterEstimate
            The values of ``estimates``.
        """
        return self.estimates.values()

    def items(self) -> Any:
        """The ``(name, estimate)`` pairs in report order.

        Returns
        -------
        ItemsView of (str, ParameterEstimate)
            The items of ``estimates``.
        """
        return self.estimates.items()

    # --------------------------------------------------------------- inference

    @property
    def estimate(self) -> ParameterEstimate:
        """The sole estimate, refusing ambiguity on a multi-parameter result."""
        return sole_estimate(self.estimates)

    @property
    def inference_status(self) -> InferenceStatus:
        """The inference status of the fit."""
        return reported_status(self.estimates)

    @property
    def n(self) -> int:
        """The number of rows."""
        return self.data.n

    def psi(self, name: str | None = None) -> float:
        """Return a point estimate by parameter name.

        Parameters
        ----------
        name : str or None
            The parameter name.  ``None`` is allowed when the fit reported one.

        Returns
        -------
        float
            The point estimate.
        """
        return self.estimate.psi if name is None else self[name].psi

    @property
    def influence_curves(self) -> dict[str, FloatArray]:
        """The influence curves by parameter name, on all ``n`` rows."""
        return estimate_curves(self.estimates)

    def covariance(self, names: Sequence[str] | None = None) -> FloatArray:
        """Return the joint covariance of selected coefficients, across nodes as well.

        Parameters
        ----------
        names : sequence of str or None
            Names in output order.  ``None`` selects every coefficient.

        Returns
        -------
        ndarray
            The covariance of the estimators, at the cluster level on a clustered fit.
        """
        return estimate_covariance(self.estimates, names, cluster=self.data.cluster)

    def contrast(
        self,
        function: Callable[[FloatArray], float],
        names: Sequence[str],
        *,
        name: str | None = None,
        scale: Scale = _DEFAULT_DIFFERENCE,
        gradient: Callable[[FloatArray], FloatArray] | None = None,
        transform: Transform | None = None,
    ) -> ParameterEstimate:
        """Return a smooth function of coefficients with joint delta-method inference.

        Parameters
        ----------
        function : callable
            A smooth scalar function of the selected estimates.
        names : sequence of str
            The names passed to ``function`` in order.
        name : str or None
            The name of the derived estimate.
        scale : str
            The reported scale.
            Omitting the scale uses difference inference. Forest plots then say
            "Contrast" unless the estimate records the two means it subtracts.
        gradient : callable or None
            The analytic gradient.  ``None`` uses central differences.
        transform : Transform or None
            The map the interval is computed on.

        Returns
        -------
        ParameterEstimate
            The derived estimate, with the inference status of the selected estimates.
        """
        return smooth_contrast(
            self.estimates,
            function,
            names,
            n=self.n,
            cluster=self.data.cluster,
            alpha=self.config.alpha_sig,
            name=name,
            scale=scale,
            gradient=gradient,
            transform=transform,
        )

    def _node(self, node: int | str) -> int:
        """The position of a declared node in :attr:`BlipConfig.nodes`."""
        for position, declared in enumerate(self.config.nodes):
            if node in (declared.time, declared.treatment):
                return position
        raise KeyError(
            f"node {node!r} was not declared; this fit reports nodes "
            f"{[declared.time for declared in self.config.nodes]}"
        )

    def blip(self, node: int | str, level: object = None) -> Any:
        """One node's coefficients, one row per feature and level.

        Parameters
        ----------
        node : int or str
            The node counted from one, or its treatment column.
        level : object or None
            One non-reference level.  ``None`` gives every level.

        Returns
        -------
        dataframe
            Columns ``level``, ``feature``, ``name``, ``estimate``, ``std_error``,
            ``ci_lower`` and ``ci_upper``, in the backend the data came from.  On a curve
            outcome, ``cause`` and ``horizon`` come first.  A coefficient without inference has
            ``nan`` in the last three.
        """
        declared = self.config.nodes[self._node(node)]
        curve = bool(declared.horizons)
        levels = declared.contrasts
        if level is not None:
            levels = tuple(other for other in levels if _same_label(level, other))
            if not levels:
                raise KeyError(
                    f"level {level!r} is not a non-reference level of node {declared.time}; "
                    f"they are {list(declared.contrasts)}"
                )
        keys = ("level", "feature", "name", "estimate", "std_error", "ci_lower", "ci_upper")
        rows: dict[str, list[Any]] = {
            key: [] for key in (("cause", "horizon", *keys) if curve else keys)
        }
        for slot in declared.slots:
            for other in levels:
                for feature in declared.features:
                    name = blip_name(declared, other, feature, slot)
                    estimate = self.estimates[name]
                    shown = estimate.supplies_inference
                    low, high = estimate.ci if shown else (np.nan, np.nan)
                    if curve:
                        rows["cause"].append(slot[0])
                        rows["horizon"].append(slot[1])
                    rows["level"].append(str(other))
                    rows["feature"].append(feature)
                    rows["name"].append(name)
                    rows["estimate"].append(float(estimate.psi))
                    rows["std_error"].append(float(estimate.std_error) if shown else np.nan)
                    rows["ci_lower"].append(float(low))
                    rows["ci_upper"].append(float(high))
        return self.data.frame_like(rows)

    @property
    def node_fits(self) -> Sequence[LongitudinalResult | NodeSplit]:
        """Lazy node fits, with descriptive points at two to four folds."""
        return _NodeViews(self._node_fits)

    def node_fit(self, node: int | str) -> LongitudinalResult | NodeSplit:
        """One declared node's working-model fit on its sub-panel.

        Its regimens are the node's cells, each a level at the node and the reference after.
        The positivity, learner and calibration views of a longitudinal fit draw on it.

        Parameters
        ----------
        node : int or str
            The node counted from one, or its treatment column.

        Returns
        -------
        LongitudinalResult or NodeSplit
            Diagnostics only at two to four realized folds, otherwise the fit.
        """
        return self.node_fits[self._node(node)]

    # ----------------------------------------------------------------- reports

    @property
    def diagnostics(self) -> Any:
        """The diagnostics facade: support, nuisance models, scores and the truncation curve."""
        from ..assessment import DiagnosticsFacade

        return DiagnosticsFacade(self)

    @property
    def sensitivity(self) -> Any:
        """The sensitivity-analysis facade.

        Every row refuses on a blip projection, with its reason code and the roadmap item that
        tracks the derivation.
        """
        from ..assessment import SensitivityFacade

        return SensitivityFacade(self)

    @property
    def replayability(self) -> Any:
        """Which assessment operations survive from the stored artifacts."""
        from ..assessment import replayability

        return replayability(self)

    def validate(self) -> Any:
        """Run the inexpensive default battery without refitting.

        Returns
        -------
        ValidationReport
            One item per validated check, each stating its row's status.
        """
        from ..assessment import validate_result

        return validate_result(self)

    def assess(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> Any:
        """Run the applicable post-fit assessment battery.

        Parameters
        ----------
        include_refits : bool
            Run requested operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        AssessmentReport
            Validation, diagnostics, and sensitivity in one report.
        """
        from ..assessment import assess_result

        return assess_result(
            self,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

    def support_report(self) -> dict[str, Any]:
        """Each node's positivity record and its smallest cumulative probability.

        Returns
        -------
        dict
            By reported node, the stage-A fit's longitudinal diagnostics and the smallest
            bounded cumulative probability of each cell, keyed as the stage-A fit keys it
            (with the horizon and cause on a curve outcome).  A node whose earlier censoring was
            fitted also reports ``smallest_retention``: the smallest bounded
            :math:`\\hat{\\bar\\pi}_{t-1}` over the units observed at the node.
        """
        report: dict[str, Any] = {}
        for declared, fit in zip(self.config.nodes, self._node_fits, strict=True):
            entry: dict[str, Any] = {
                "diagnostics": fit.diagnostics.support(),
                "smallest_cumulative": {
                    _fit_key(
                        cell.regimen.label, cell.cause, cell.horizon, fit.data.reports_curve
                    ): float(np.min(cell.cumulative[cell.cumulative > 0.0]))
                    if np.any(cell.cumulative > 0.0)
                    else float("nan")
                    for msm_fit in fit.msm_fits
                    for cell in msm_fit.fits
                },
            }
            if self.retention is not None and declared.time > 1:
                rows = _rows_at(self.data, declared.time)
                kappa = self.retention.through(declared.time - 1)[rows]
                entry["smallest_retention"] = float(np.min(kappa)) if kappa.size else float("nan")
            report[f"node {declared.time} ({declared.treatment})"] = entry
        return report

    def nuisance_report(self) -> dict[str, Any]:
        """Each node's stage-A learner diagnostics, and its pre-node stage's record.

        Returns
        -------
        dict
            By reported node, ``"stage_a"``: the nuisance-model report of its stage-A fit;
            and ``"pre_node"``: per earlier node :math:`s`, the share of the rows at risk
            whose initial value of each component was clipped, the components regressed and
            targeted (a component constant over the rows at risk is neither), and whether
            the retention factor at :math:`s` was ``"fitted"``, declared ``"known"`` or
            ``"constant"`` (no unit was censored); ``"retention_learners"``, the Super
            Learner diagnostics of the retention fit at :math:`s`;
            ``"competing_learners"``, those of the competing factor
            :math:`P(D_s = 0 \\mid H_s, A_s, C_s = 1)` of an ``eliminate=`` fit (empty
            otherwise); and ``"regression_learners"``, those of the stage-B regressions at
            :math:`s` in every fold (empty for a learner that is not a Super Learner).
            ``"pre_node"`` is empty for a node that ran no pre-node stage.
        """
        report: dict[str, Any] = {}
        prefixes = self.prefix_fits or (None,) * len(self._node_fits)
        # The nuisance rows read each node's sub-panel, so it is rebuilt one node at a time.
        for declared, fit, stage in zip(self.config.nodes, self._node_fits, prefixes, strict=True):
            record: dict[str, Any] = {}
            if stage is not None:
                record = {
                    f"s={s}": {
                        "clipped_shares": dict(
                            zip(
                                stage.components,
                                map(float, stage.clipped_shares[s - 1]),
                                strict=True,
                            )
                        ),
                        "regressed": [
                            name
                            for name, fixed in zip(stage.components, stage.constant, strict=True)
                            if not fixed
                        ],
                        "retention": self._retention_kind(s),
                        "retention_learners": tuple(self.retention.diagnostics[s - 1])
                        if self.retention is not None
                        else (),
                        "competing_learners": tuple(self.retention.competing_diagnostics[s - 1])
                        if self.retention is not None and self.retention.competing_diagnostics
                        else (),
                        "regression_learners": tuple(stage.learner_diagnostics[s - 1]),
                    }
                    for s in range(1, declared.time)
                }
            stage_a = fit.diagnostics.nuisance_models()
            if getattr(stage_a, "weight_calibration", None) is not None:
                # A node fit's inverse-weight members are tested with the projection's other
                # members in one family (X132 Part B), not in the node fit's own.
                stage_a = replace(
                    stage_a,
                    weight_calibration=None,
                    weight_calibration_omission=BLIP_NODE_WEIGHTS,
                )
            report[f"node {declared.time} ({declared.treatment})"] = {
                "stage_a": stage_a,
                "pre_node": record,
            }
        return report

    def _retention_kind(self, node: int) -> str:
        """Whether the retention factor at ``node`` was fitted, declared known or constant."""
        if self.retention is not None and node in self.retention.known_nodes:
            return "known"
        if self.retention is not None and node in self.retention.constant_nodes:
            return "constant"
        return "fitted"

    def score_report(self, tolerance: float | None = None) -> Any:
        """Every stacked node score of every node's fit, against its tolerance.

        Parameters
        ----------
        tolerance : float or None
            The bound each score is read against.  ``None`` reads the fit's own ``tol``, the
            bound each targeting step stopped at.

        Returns
        -------
        dataframe
            One row per declared node, stage, sub-node and term: the stacked score, the
            tolerance, whether the solve converged and whether the score is within the
            tolerance.  Stage ``"A"`` rows are the working-model scores of the sub-panel
            fit, by sub-node (with ``[<cause>]`` after the term when causes compete); stage
            ``"B"`` rows are the pre-node scores, by earlier node :math:`s` and component of
            :math:`F`, on the components' ``[0, 1]`` scale.
        """
        rows: dict[str, list[Any]] = {
            key: []
            for key in (
                "node",
                "stage",
                "sub_node",
                "term",
                "score",
                "tolerance",
                "converged",
                "passed",
            )
        }
        tolerance = float(self.estimator.tol if tolerance is None else tolerance)

        def add(node: int, stage: str, sub_node: int, term: str, score: float, done: bool) -> None:
            rows["node"].append(node)
            rows["stage"].append(stage)
            rows["sub_node"].append(sub_node)
            rows["term"].append(term)
            rows["score"].append(score)
            rows["tolerance"].append(tolerance)
            rows["converged"].append(done)
            rows["passed"].append(done and abs(score) <= tolerance)

        prefixes = self.prefix_fits or (None,) * len(self._node_fits)
        # The slim fits: the report reads no sub-panel, so none is rebuilt.
        for declared, fit, prefix in zip(
            self.config.nodes, self._node_fits.slim, prefixes, strict=True
        ):
            for msm_fit in fit.msm_fits:
                depth = len(msm_fit.nodes)
                suffix = "" if msm_fit.cause is None else f" [{msm_fit.cause}]"
                for index, fluctuation in enumerate(msm_fit.nodes):
                    scores = np.atleast_1d(np.asarray(fluctuation.score, dtype=float))
                    for term, score in zip(msm_fit.model.terms, scores, strict=True):
                        add(
                            declared.time,
                            "A",
                            depth - index,
                            f"{term}{suffix}",
                            float(score),
                            bool(fluctuation.converged),
                        )
            if prefix is None:
                continue
            for s, stacked in enumerate(prefix.nodes, start=1):
                if stacked is None:
                    continue
                active = [
                    name
                    for name, fixed in zip(prefix.components, prefix.constant, strict=True)
                    if not fixed
                ]
                scores = np.atleast_1d(np.asarray(stacked.score, dtype=float))
                for term, score in zip(active, scores, strict=True):
                    add(declared.time, "B", s, term, float(score), bool(stacked.converged))
        return self.data.frame_like(rows)

    def truncation_report(
        self, bounds: Sequence[Any], estimands: Sequence[str] | None = None
    ) -> Any:
        """The coefficients refitted at each cumulative mechanism bound.

        Each bound refits every node on the fit's own split and seed; the row at the fit's own
        bound reproduces the fit.

        Parameters
        ----------
        bounds : sequence of float or (lower, upper) pairs
            The bounds.  A scalar ``b`` is ``(b, upper)`` with the fit's own upper bound.
        estimands : sequence of str or None
            The coefficients to report.  ``None`` reports all.

        Returns
        -------
        dataframe
            One row per bound and coefficient: the bound, the estimate, the fitted estimate
            and the move from it.
        """
        names = list(self.estimates) if estimands is None else list(estimands)
        unknown = [name for name in names if name not in self.estimates]
        if unknown or not names:
            raise _invalid(
                f"estimands {unknown or names!r} name no coefficient this fit reported; choose "
                f"from {list(self.estimates)}"
            )
        bounds = list(bounds)
        if not bounds:
            # An empty grid would return a frame the curve's summary and plot cannot read
            # (X177-F2); the other sweeps refuse it the same way.
            raise _invalid(
                "the truncation curve needs at least one cumulative bound; the requested grid "
                "is empty"
            )
        fitted = tuple(float(value) for value in self.config.g_bounds)
        rows: list[dict[str, Any]] = []
        for bound in bounds:
            pair = (
                (float(bound[0]), float(bound[1]))
                if isinstance(bound, (tuple, list))
                else (float(bound), fitted[1])
            )
            refit = self.estimator.refit(
                self.data,
                frozen_folds=(self.folds,),
                frozen_seeds=(self.config.fit_seed,),
                g_bounds=pair,
            )
            for name in names:
                value = float(refit[name].psi)
                rows.append(
                    {
                        "lower_bound": pair[0],
                        "upper_bound": pair[1],
                        "estimand": name,
                        "psi": value,
                        "fitted_psi": float(self[name].psi),
                        "delta_from_fitted": value - float(self[name].psi),
                        "is_fitted_bound": pair == fitted,
                        "fitted_lower_bound": fitted[0],
                        "fitted_upper_bound": fitted[1],
                        "inference_status": str(display_status(refit[name].inference)),
                    }
                )
        keys = list(rows[0]) if rows else ["lower_bound", "estimand", "psi"]
        return self.data.frame_like({key: [row[key] for row in rows] for key in keys})

    def save(self, path: Any) -> Any:
        """Persist the fitted result to a trusted joblib artifact.

        The artifact records :data:`cleverly.__version__`.  A load by a different version
        warns with :class:`~cleverly.exceptions.VersionMismatchWarning`.

        Parameters
        ----------
        path : path-like
            Destination file.

        Returns
        -------
        Path
            The destination path.
        """
        from ..estimators.serialize import save as _save

        return _save(self, path)

    def to_frame(self) -> Any:
        """One row per coefficient, in the backend the data came from.

        Returns
        -------
        dataframe
            The columns of a point-treatment report, plus ``node``, ``level``, ``feature``
            and ``target``, what the interval is valid for; on a curve outcome also ``cause``
            and ``horizon``.
            A fit with a simultaneous band adds ``simultaneous_lower``, ``simultaneous_upper``
            and the band's ``simultaneous_cautions``,
            ``simultaneous_caution_counts`` and ``simultaneous_assumptions``.
            These are null on a row the band leaves out.
        """
        rows = [estimate.to_dict() for estimate in self.estimates.values()]
        payload = columns_of(rows)
        nodes, levels, features, causes, horizons = [], [], [], [], []
        for declared in self.config.nodes:
            for (cause, horizon), level in _blocks(declared):
                for feature in declared.features:
                    nodes.append(declared.time)
                    levels.append(str(level))
                    features.append(feature)
                    causes.append(cause)
                    horizons.append(horizon)
        payload["node"] = nodes
        payload["level"] = levels
        payload["feature"] = features
        if any(horizon is not None for horizon in horizons):
            payload["cause"] = causes
            payload["horizon"] = horizons
        payload["target"] = [self.label for _ in self.estimates]
        payload.update(band_columns(self.simultaneous, list(self.estimates), "simultaneous"))
        return self.data.frame_like(payload)

    def plot(self, **kwargs: Any) -> Any:
        """Draw the coefficients with their intervals, as :func:`cleverly.plotting.forest`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`cleverly.plotting.forest`.

        Returns
        -------
        Figure
            The forest plot.
        """
        from ..plotting import forest

        return forest(self, **kwargs)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The coefficients, what each one means, the features and the target.

        Parameters
        ----------
        detail : {"short", "full"}, default="short"
            ``"full"`` adds the assumptions, the settings and the method.

        Returns
        -------
        Summary
            The summary. It prints as text and renders as HTML in a notebook.
        """
        from ._blip_summary import blip_summary

        return blip_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._blip_summary import blip_repr

        return blip_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


# ---------------------------------------------------------------------- one-call form


def blip_projection(
    data: Any,
    *,
    outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated,
    treatment: Sequence[str],
    baseline: Sequence[str],
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    nodes: Sequence[int | str] | None = None,
    eliminate: Sequence[str] = (),
    **kwargs: Any,
) -> BlipProjectionResult:
    """One-call blip projection, mirroring :func:`cleverly.longitudinal.ltmle`.

    Parameters
    ----------
    data : DataFrame or LongitudinalData
        One wide frame, or a container that has already read the columns.
    outcome : str, sequence of str, mapping or Repeated
        The outcome, as :meth:`BlipProjection.fit` reads it.
    treatment : sequence of str
        The treatment column of each node, in time order.
    baseline : sequence of str
        The covariates measured before any treatment.
    time_varying : sequence of sequence of str or None
        The covariates measured before the treatment of each node.
    censoring : sequence of str or None
        The censoring column of each node.
    id : str or None
        A cluster column.
    weights : str or None
        A column of known observation weights.
    nodes : sequence of int or str, or None
        The nodes to report, as :class:`BlipProjection` reads them.
    eliminate : sequence of str, default=()
        Competing causes to prevent.
    **kwargs : Any
        The remaining :class:`BlipProjection` settings.

    Returns
    -------
    BlipProjectionResult
        The coefficients of every declared node.

    See Also
    --------
    BlipProjection : The estimator class and its settings.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.learners import GLM
    >>> from cleverly.longitudinal import blip_projection
    >>> frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    >>> result = blip_projection(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     nodes=[2],
    ...     outcome_learner=GLM(family="binomial"),
    ...     treatment_learner=GLM(family="binomial"),
    ...     n_folds=2,
    ...     random_state=0,
    ... )
    >>> list(result)
    ['blip_projection[A2:1.0:intercept]']
    """
    return BlipProjection(nodes, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        eliminate=eliminate,
    )
