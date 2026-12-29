r"""Separable effects of a held baseline treatment on two competing causes.

A separable intervention gives the component of the treatment that acts on one cause the
arm :math:`a_D` and the component that acts on the other cause the arm :math:`a_Y`
(Stensrud, Young, Didelez, Robins and Hernán 2022, estimand (5), identification (8) in
Section 5.2 and its censored form (10) in Section 5.4, arXiv v3 numbering).  With the first
cause :math:`D` counted before the second cause :math:`Y` within a node, each node's draw is
two binary factors: :math:`D` with probability :math:`\lambda_D(k \mid a, W)` among the units
at risk, then :math:`Y` with probability :math:`h_Y(k \mid a, W)` among those also free of
:math:`D`.  The separable law composes them across the two arms,

.. math::

    \tilde\lambda_D(k) = \lambda_D(k \mid a_D), \qquad
    \tilde\lambda_Y(k) = h_Y(k \mid a_Y)\,(1 - \lambda_D(k \mid a_D)), \qquad
    \tilde S(k) = \prod_{s \le k} (1 - h_Y(s \mid a_Y))(1 - \lambda_D(s \mid a_D)),

and the parameter of cause :math:`j` at horizon :math:`t` is
:math:`\psi_j(t) = E_W \sum_{k \le t} \tilde S(k - 1)\,\tilde\lambda_j(k)`.  At
:math:`a_Y = a_D` it is the cumulative incidence of that static arm.

The efficient influence curve follows from the chain rule through the composed hazards
(``X91-D-design.md`` section 2; Martinussen and Stensrud 2023 give the continuous-time
counterpart).  With :math:`c_l(k) = 1\{l = j\} - (\tilde F_j(t) - \tilde F_j(k)) / \tilde S(k)`
and :math:`S(k - 1 \mid a)` the factual survival at level :math:`a`, its factor clever
covariates are

.. math::

    H_Y(k) = \frac{\tilde S(k-1)\,(1 - \lambda_D(k \mid a_D))\,c_Y(k)}
        {g(a_Y) G_k(a_Y)\,S(k-1 \mid a_Y)\,(1 - \lambda_D(k \mid a_Y))}, \qquad
    H_D(k) = \frac{\tilde S(k-1)\,(c_D(k) - h_Y(k \mid a_Y)\,c_Y(k))}
        {g(a_D) G_k(a_D)\,S(k-1 \mid a_D)},

read at :math:`A = a_Y` and :math:`A = a_D` respectively, and the curve is
:math:`\sum_k [H_D R_k (dN_D - \lambda_D) + H_Y R_k (1 - dN_D)(dN_Y - h_Y)] + \tilde F_j(t)
- \psi_j(t)`.

The state is held as :math:`\beta_D = \operatorname{logit} \lambda_D` and
:math:`\beta_Y = \operatorname{logit} h_Y`, and each factor is fluctuated on its own logistic
submodel with one coefficient per target.  Solving both factors' score equations separately
leaves a correct factor where it is, so the estimate is consistent when the mechanism and
either :math:`\lambda_D` or :math:`h_Y` (at both arms) are consistent, as well as when both
hazards are (design section 2a).  The shipped softmax fluctuation of
:mod:`cleverly.longitudinal.hazard` solves the same scores but loses that robustness, which is
why separable fits target here.  The targeting is the one-step walk of
:func:`~cleverly.longitudinal.hazard.walk_curve` (Rytgaard and van der Laan 2024, Section 3.4)
over the :math:`2M` factor scores.  When the walk's relative score stops halving over
``_STALL`` steps, the classical iterative TMLE takes over: the covariates are frozen, each
factor's fluctuation coefficients are fitted by maximum likelihood on that factor's rows, the
state moves, and the covariates are recomputed.  If that stops short, Newton steps on the full
Jacobian of the factor scores, whose covariates move with the state, finish it.  Every phase
moves each factor only along its own covariates at its own level, and the state with the
smallest relative score is reported.

The fallbacks matter for cross-fitted saturated learners.  When the targets that move a factor
at a level span most of its cells in every fold, the score equations move those cells toward
their own fold's empirical hazard: the root lies far from the cross-fitted start, by up to two
logits in small cells.  The walk's fixed-length steps crawl over that distance.  A full Newton
step at frozen covariates overshoots there, because it ignores how the covariates change with
the state; the exact fluctuation fit of the iterative TMLE is damped by its own likelihood and
does not.  Nearly collinear targets leave the iterative TMLE with a residual that only the full
Jacobian's small directions solve.  Where scores have more than one root, the reported one
depends on this path.  When the rows of a cell hold no event of a factor, the score of that
cell is solved only at a hazard of zero, outside the walk's interval: the fit then stops
with ``failure="cell_separated"``, as separation stops a logistic fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from scipy.special import expit, log_expit, xlogy

from .._refusal import Refusal
from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import warn as _warn
from ..exceptions import CapabilityError, ConvergenceWarning, DataError, RefusalReason
from ..fluctuation._score import relative_score
from ..fluctuation.iterative import TargetingFailure
from ..utils.bounds import OutcomeFloor, combined_floor, resolve_hazard_floors
from ._fit_cache import frozen
from .data import LongitudinalData
from .hazard import (
    SIGMA_FLOOR,
    HazardFit,
    ObservedCumulative,
    event_indicators,
    excess_share,
    filed_omitted,
    is_multinode,
    loss_limit,
)
from .regimen import Plan, Regimen, Separable
from .sequential import RegimenFit

__all__ = [
    "FACTORS",
    "SEPARABLE_COMBINATION_REFUSAL",
    "SEPARABLE_ENGINE_REFUSAL",
    "SEPARABLE_METHOD_REFUSAL",
    "SEPARABLE_RATIO_TRIM_REFUSAL",
    "Separable",
    "SeparableInputs",
    "SeparablePlan",
    "SeparableState",
    "SeparableTarget",
    "influence",
    "resolve_separable",
    "scores",
    "separable_data_refusal",
    "separable_direction",
    "split_separable",
    "target_separable",
    "walk_loss",
    "walk_separable",
]

#: The two factors of a node, in score order within each target.
FACTORS = ("competing", "event")

#: The shortest step before the walk gives up, as in the shipped hazard walk.
_MIN_STEP = 1e-14
#: Accepted walk steps over which the relative score must halve; otherwise the walk hands
#: over to the iterative TMLE.
_STALL = 50
#: Steps of each fallback phase without a lower relative score, by at least the share
#: below, before the phase stops.
_PATIENCE = 6
#: The share of the best relative score a step must reach to count as progress.
_PROGRESS = 0.9
#: The most steps of the iterative TMLE and of the Newton steps on the full score Jacobian.
_ITERATIVE_STEPS = 30
_JACOBIAN_STEPS = 20
#: The central-difference length of the full score Jacobian, per unit coefficient.
_JACOBIAN_STEP = 1e-6
#: The logit distance from the clip within which a row counts as at the clip: rounding only,
#: because the state's clip sets a pinned logit to the bound itself.
_AT_CLIP = 1e-9
#: The share of the score norm that rows at the clip must carry for a stopped fit to read
#: ``cell_separated``.
_BOUND_SHARE = 0.5
#: The refusal a :class:`Separable` regimen meets on every longitudinal estimator except
#: ``LTMLE(survival_model="hazard")``, raised before any learner.
SEPARABLE_ENGINE_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a Separable regimen needs the cause-specific hazards at two treatment levels, which only "
    "LTMLE(survival_model='hazard') fits.",
    alternative="Fit LTMLE(survival_model='hazard', targeting='one_step').",
)

#: The same refusal as the study's method table gives it, with the method-spec alternative.
SEPARABLE_METHOD_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    SEPARABLE_ENGINE_REFUSAL.condition,
    alternative=(
        "Use method=TMLEMethod(models=ModelSpec(survival_model='hazard'), "
        "targeting=Targeting(algorithm='one_step'))."
    ),
)


#: The refusal of ``ratio_trim=`` beside a :class:`Separable` regimen, raised before any
#: learner.  The separable weights read two treatment arms and a ratio of hazard factors, so
#: no single matrix of per-node density ratios sets the trim's threshold.
SEPARABLE_RATIO_TRIM_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "ratio_trim= trims each regimen's per-node density ratios at a quantile of their n x T "
    "matrix, as lmtp's .trim does. A separable regimen's weight reads two treatment arms and "
    "multiplies them by a ratio of survival and cause-specific hazard factors, so it has no "
    "single matrix of per-node density ratios whose quantile would set the threshold, and no "
    "result gives the remainder of a trimmed separable fit.",
    alternative=(
        "Fit the separable regimen without ratio_trim= and bound the treatment mechanism with "
        "g_bounds=, or trim a static, rule or policy regimen."
    ),
)

#: The refusal of a :class:`Separable` regimen beside a learned regimen or ``msm=``.  The
#: estimand decides it, so the study's method table gives it before any fit.
SEPARABLE_COMBINATION_REFUSAL = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a Separable regimen is not combined with a learned regimen or a marginal structural model.",
    alternative="Fit the separable regimens in their own fit.",
    roadmap="X91",
)


def separable_data_refusal(data: LongitudinalData) -> Refusal | None:
    """The refusal the data alone give every fit of a :class:`Separable` regimen.

    ``LTMLE`` raises it before any learner, and the study's method table gives it to ``tmle``,
    so the table and the fit agree.  The order is the fit's: an eliminated cause, covariates
    measured after baseline, then a treatment at several nodes.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Returns
    -------
    Refusal or None
        The first refusal, or ``None`` when the data admit a separable fit.
    """
    if data.eliminated:
        return Refusal(
            RefusalReason.DIFFERENT_ESTIMAND,
            "a Separable regimen is not combined with eliminate=: eliminating the competing "
            "cause removes it, so no component of the treatment acts on it.",
            alternative="Fit the separable regimens without eliminate=.",
        )
    later = [name for block in data.time_varying_names for name in block]
    if later:
        return Refusal(
            RefusalReason.INFERENCE_GAP,
            "a Separable regimen is identified with baseline covariates only here. With "
            f"covariates measured after baseline ({', '.join(later)}), Stensrud et al. "
            "(2021), Equation (19), identify the separable effects, but no source gives the "
            "efficient influence curve of that formula.",
            alternative="Fit the separable regimens with baseline covariates only.",
            roadmap="X91",
        )
    if is_multinode(data):
        # H18: the separable engine targets the two hazard factors of one held baseline
        # treatment, and a design with a treatment at several nodes has none.
        return Refusal(
            RefusalReason.API_REDIRECTION,
            "a Separable regimen is built for one baseline treatment held over every node, "
            f"and this design declares a treatment at {data.n_decisions} nodes. A separable "
            "effect splits that one treatment into the components that act on each cause.",
            alternative=(
                "Declare one baseline treatment held over every node, as treatment='A', for "
                "separable effects. A treatment at several nodes takes static regimens, "
                "known rules and known policies."
            ),
        )
    return None


#: Newton-Raphson iterations of one factor's fluctuation fit at frozen covariates, and the
#: largest logit move of a full step that ends the fit.
_FIT_ITERATIONS = 100
_FIT_CHANGE = 1e-9

#: Cells of one row block, ``rows * T * L``.  The walk keeps only the factor logits at full
#: size; the hazards, the survival and every covariate are formed one block of units at a time,
#: so its peak does not grow with the number of targets.  Every per-unit quantity is a function
#: of that unit's row alone, and every sum over units runs on a full-length array, so the result
#: does not depend on the block size.
_BLOCK_CELLS = 1 << 19


def _blocks(shape: tuple[int, ...]) -> list[slice]:
    """The row blocks of an ``(n, T, L, ...)`` array, each of about :data:`_BLOCK_CELLS`
    cells of its first three axes."""
    n, cells = shape[0], int(np.prod(shape[1:3], dtype=np.int64))
    rows = max(1, _BLOCK_CELLS // max(1, cells))
    return [slice(start, min(start + rows, n)) for start in range(0, n, rows)]


@dataclass(frozen=True)
class SeparableTarget:
    """One reported parameter of a separable fit.

    Parameters
    ----------
    label : str
        The regimen's label.
    levels : tuple of int
        ``(a_D, a_Y)``: the level codes whose components act on the first and the second
        cause.
    role : {"competing", "event"}
        Whether the parameter is the incidence of the first cause (``"competing"``) or the
        second (``"event"``).
    cause : str
        The cause label.
    horizon : int
        The horizon, counted from one.
    """

    label: str
    levels: tuple[int, int]
    role: str
    cause: str
    horizon: int


@dataclass(frozen=True)
class SeparablePlan:
    """A resolved separable intervention.

    Parameters
    ----------
    label : str
        The regimen's label.
    first : int
        The cause index counted first.
    levels : tuple of int
        ``(a_D, a_Y)``: the level codes of the first and the second cause.
    declared : Separable
        The declaration.
    """

    label: str
    first: int
    levels: tuple[int, int]
    declared: Separable


def separable_words(declared: Separable) -> str:
    """The separable intervention in plain words, for a summary.

    Parameters
    ----------
    declared : Separable
        The declaration.

    Returns
    -------
    str
        For example ``"the part acting on relapse at 1, the part acting on death at 0;
        death counted first within a time step"``.
    """
    parts = ", ".join(
        f"the part acting on {cause} at {level}" for cause, level in declared.arms.items()
    )
    return f"{parts}; {declared.first} counted first within a time step"


def split_separable(spec: Any) -> tuple[Any, tuple[tuple[str, Separable], ...]]:
    """Separate the ``Separable`` entries of a ``regimens=`` mapping from the rest.

    Parameters
    ----------
    spec : Any
        The ``regimens=`` argument.

    Returns
    -------
    tuple
        The remaining specification, and ``(label, Separable)`` of each separable entry in
        order.  A specification without one comes back unchanged with an empty tuple.
    """
    if not isinstance(spec, Mapping) or not any(isinstance(v, Separable) for v in spec.values()):
        if isinstance(spec, Separable):
            raise DataError(
                "a Separable needs a label and a static reference arm: pass "
                "regimens={'a0': 0, 'separable': Separable(...)}"
            )
        return spec, ()
    rest = {label: plan for label, plan in spec.items() if not isinstance(plan, Separable)}
    found = tuple((str(label), plan) for label, plan in spec.items() if isinstance(plan, Separable))
    if not rest:
        raise DataError(
            "a fit with a Separable regimen needs at least one static arm in regimens=, "
            "which is the reference of the separable direct and indirect contrasts; add, "
            "for example, 'a0': 0"
        )
    return rest, found


def resolve_separable(
    data: LongitudinalData, separables: Sequence[tuple[str, Separable]]
) -> tuple[SeparablePlan, ...]:
    """Resolve each separable intervention against the panel's causes and levels.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    separables : sequence of tuple
        ``(label, Separable)`` of each entry.

    Returns
    -------
    tuple of SeparablePlan
        One plan per entry, in order.

    Raises
    ------
    DataError
        If the panel does not hold exactly two causes, an arm names an unknown cause or
        level, or two entries declare different first causes.
    """
    causes = tuple(data.cause_labels)
    if len(causes) != 2:
        raise DataError(
            "a Separable regimen needs exactly two causes, the event of interest and one "
            f"competing event; this panel holds {len(causes) or 1}. Stensrud et al. (2022) "
            "state the separable effects for one competing event"
        )
    out = []
    firsts = set()
    for label, declared in separables:
        keys = {str(key) for key in declared.arms}
        if keys != set(causes):
            raise DataError(
                f"Separable {label!r} names causes {sorted(keys)}, but the panel's causes "
                f"are {sorted(causes)}"
            )
        codes = {}
        for cause, level in declared.arms.items():
            # The panel's own encoding, so a level matches exactly as a static arm's does.
            try:
                encoded = data.encode_assignment((level,) * data.n_decisions, label)
            except DataError as error:
                raise DataError(
                    f"Separable {label!r} gives cause {cause!r} the level {level!r}, which "
                    f"the treatment does not take: {error}"
                ) from error
            codes[str(cause)] = int(encoded[0, 0])
        first = causes.index(str(declared.first))
        firsts.add(first)
        second = causes[1 - first]
        out.append(SeparablePlan(label, first, (codes[causes[first]], codes[second]), declared))
    if len(firsts) > 1:
        raise CapabilityError(
            "every Separable regimen of one fit must declare the same first cause: the "
            "initial hazards are fitted once, in that order.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            roadmap="X91",
            alternative="Fit the two orders in two fits.",
        )
    return tuple(out)


def refuse_separable_companions(regimens: Sequence[Any]) -> None:
    """Refuse a regimen beside a ``Separable`` that is not one static level.

    Parameters
    ----------
    regimens : sequence
        The resolved regimens declared beside the separable entries.

    Raises
    ------
    CapabilityError
        If a regimen holds a rule, a policy, a shift or a tilt.
    """
    for regimen in regimens:
        if not isinstance(regimen, Regimen):
            label = getattr(regimen, "label", repr(regimen))
            raise CapabilityError(
                f"regimen {label!r} is not a static arm. Beside a Separable regimen, the "
                "factor-wise targeting reads every arm as one level of the baseline "
                "treatment; a rule, a policy, a shift or a tilt mixes levels across units, "
                "and its factor-wise form is not built.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X91",
                alternative="Fit that regimen in its own fit, without the Separable.",
            )


def _per(value: FloatArray, denominator: FloatArray) -> FloatArray:
    """``value / denominator``, and zero where the denominator is zero."""
    return np.asarray(
        np.divide(
            value,
            denominator,
            out=np.zeros(np.broadcast_shapes(value.shape, denominator.shape)),
            where=denominator > 0.0,
        ),
        dtype=float,
    )


@dataclass(frozen=True)
class SeparableState:
    """The two factors at every unit, node and level, as clipped logits.

    Parameters
    ----------
    beta_d : FloatArray
        ``(n, T, L)`` :math:`\\operatorname{logit} \\lambda_D(k \\mid a, W)`.  A held cell is
        :math:`\\pm\\infty`.
    beta_y : FloatArray
        ``(n, T, L)`` :math:`\\operatorname{logit} h_Y(k \\mid a, W)`.
    """

    beta_d: FloatArray
    beta_y: FloatArray
    #: Per-state memo of the covariates for one inputs object (held under ``"inputs"`` and
    #: checked by identity), so the scores and the walk direction at one state compute
    #: them once.  The walk fills it only on row blocks of a state.
    cache: dict[Any, Any] = field(init=False, repr=False, compare=False)
    #: The hazards and the survival, formed on first read.
    _derived: dict[str, FloatArray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "cache", {})
        object.__setattr__(self, "_derived", {})

    @property
    def lam_d(self) -> FloatArray:
        """``(n, T, L)`` :math:`\\lambda_D(k \\mid a, W)`."""
        if "lam_d" not in self._derived:
            self._derived["lam_d"] = expit(np.asarray(self.beta_d, dtype=float))
        return self._derived["lam_d"]

    @property
    def h_y(self) -> FloatArray:
        """``(n, T, L)`` :math:`h_Y(k \\mid a, W)`."""
        if "h_y" not in self._derived:
            self._derived["h_y"] = expit(np.asarray(self.beta_y, dtype=float))
        return self._derived["h_y"]

    @property
    def survival(self) -> FloatArray:
        """``(n, T, L)`` the factual survival through each node at every level."""
        if "survival" not in self._derived:
            self._derived["survival"] = np.cumprod((1.0 - self.lam_d) * (1.0 - self.h_y), axis=1)
        return self._derived["survival"]

    def block(self, rows: slice) -> SeparableState:
        """The state of the units in ``rows``, sharing this state's logits."""
        return SeparableState(self.beta_d[rows], self.beta_y[rows])

    @classmethod
    def from_hazards(
        cls,
        hazards: FloatArray,
        first: int,
        bounds: tuple[float, float],
        held: tuple[BoolArray, BoolArray, BoolArray, BoolArray],
    ) -> SeparableState:
        """The state of ``(n, T, L, 2)`` cause-specific hazards fitted in the declared order.

        ``hazards[..., first]`` is :math:`\\lambda_D`, and the other cause over
        :math:`1 - \\lambda_D` is :math:`h_Y`.  ``held`` holds the ``(T, L)`` cells whose
        factor is held: empty and full :math:`D`, then empty and full :math:`Y` among the
        :math:`D`-free.

        Parameters
        ----------
        hazards : FloatArray
            ``(n, T, L, 2)`` cause-specific hazards by unit, node, level and cause.
        first : int
            The index of the cause counted first within a node.
        bounds : tuple of float
            The clip interval of every factor logit.
        held : tuple of BoolArray
            The ``(T, L)`` held cells, in the order above.

        Returns
        -------
        SeparableState
            The factors, with held cells at :math:`\\pm\\infty`.
        """
        lam = np.asarray(hazards, dtype=float)
        empty_d, full_d, empty_y, full_y = (np.asarray(cell, dtype=bool)[None] for cell in held)
        beta_d = np.empty(lam.shape[:3])
        beta_y = np.empty(lam.shape[:3])
        for rows in _blocks(lam.shape):
            lam_d = lam[rows, ..., first]
            h_y = _per(lam[rows, ..., 1 - first], 1.0 - lam_d)
            with np.errstate(divide="ignore"):
                part_d = np.clip(np.log(lam_d) - np.log1p(-lam_d), *bounds)
                part_y = np.clip(np.log(h_y) - np.log1p(-h_y), *bounds)
            beta_d[rows] = np.where(empty_d, -np.inf, np.where(full_d, np.inf, part_d))
            beta_y[rows] = np.where(empty_y, -np.inf, np.where(full_y, np.inf, part_y))
        return cls(beta_d, beta_y)

    def moved(
        self,
        delta_d: FloatArray,
        delta_y: FloatArray,
        bounds: tuple[float, float],
        scale: float | None = None,
    ) -> SeparableState:
        """The state after adding each factor's increment, then clipping; held cells stay.

        Parameters
        ----------
        delta_d : FloatArray
            ``(n, T, L)`` increment of :math:`\\beta_D`.
        delta_y : FloatArray
            ``(n, T, L)`` increment of :math:`\\beta_Y`.
        bounds : tuple of float
            The clip interval of every factor logit.
        scale : float, optional
            A step length each increment is multiplied by first, one row block at a time.

        Returns
        -------
        SeparableState
            The moved state, with an empty cache.
        """

        def step(beta: FloatArray, delta: FloatArray) -> FloatArray:
            beta = np.asarray(beta, dtype=float)
            out = np.empty(beta.shape)
            for rows in _blocks(beta.shape):
                part = delta[rows] if scale is None else scale * delta[rows]
                out[rows] = np.where(
                    np.isinf(beta[rows]), beta[rows], np.clip(beta[rows] + part, *bounds)
                )
            return out

        return SeparableState(step(self.beta_d, delta_d), step(self.beta_y, delta_y))

    def composed(self, levels: tuple[int, int]) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(n, T)`` composed survival, ``(n, T)`` survival before each node, and
        ``(n, T, 2)`` composed incidence by role, under the arms ``(a_D, a_Y)``.

        Each incidence is a running sum of non-negative products, so it is non-decreasing over
        the nodes in floating point.

        Parameters
        ----------
        levels : tuple of int
            The level codes ``(a_D, a_Y)``.

        Returns
        -------
        tuple of FloatArray
            The composed survival, the survival before each node, and the incidence by role.
        """
        a_d, a_y = levels
        lam_d = self.lam_d[:, :, a_d]
        h_y = self.h_y[:, :, a_y]
        return _composed(lam_d, h_y)


def _composed(lam_d: FloatArray, h_y: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    survival = np.cumprod((1.0 - h_y) * (1.0 - lam_d), axis=1)
    before = np.concatenate([np.ones_like(survival[:, :1]), survival[:, :-1]], axis=1)
    incidence = np.stack(
        [
            np.cumsum(before * lam_d, axis=1),
            np.cumsum(before * (h_y * (1.0 - lam_d)), axis=1),
        ],
        axis=2,
    )
    return survival, before, incidence


@dataclass(frozen=True)
class SeparableInputs:
    """Everything the separable targeting reads besides the factors.

    Parameters
    ----------
    at_risk : BoolArray
        ``(n, T)`` :math:`R_k`: uncensored through ``k`` and event-free before ``k``.
    event_d : FloatArray
        ``(n, T)`` :math:`dN_D(k)` on the rows at risk, zero elsewhere.
    event_y : FloatArray
        ``(n, T)`` :math:`dN_Y(k)` on the rows at risk, zero elsewhere.
    observed : IntArray
        ``(n,)`` dense code of the baseline treatment each unit received.
    inverse : FloatArray
        ``(n, T, L)`` :math:`1 / (g(a \\mid W) G_k(a, W))` at every level, after
        ``g_bounds``.
    weights : FloatArray
        ``(n,)`` observation weights, mean one.
    floor : OutcomeFloor
        The interval that each factor is clipped into after every step.
    """

    at_risk: BoolArray
    event_d: FloatArray
    event_y: FloatArray
    observed: IntArray
    inverse: FloatArray
    weights: FloatArray
    floor: OutcomeFloor

    @property
    def n(self) -> int:
        """The number of units."""
        return int(self.at_risk.shape[0])

    @property
    def bounds(self) -> tuple[float, float]:
        """The clip interval of every factor logit."""
        return self.floor.logits

    @property
    def rows(self) -> IntArray:
        """``(n,)`` the unit index, for reading each unit's observed level."""
        return np.arange(self.n)

    def block(self, rows: slice) -> SeparableInputs:
        """The inputs of the units in ``rows``, as views."""
        return SeparableInputs(
            at_risk=self.at_risk[rows],
            event_d=self.event_d[rows],
            event_y=self.event_y[rows],
            observed=self.observed[rows],
            inverse=self.inverse[rows],
            weights=self.weights[rows],
            floor=self.floor,
        )

    def rows_d(self) -> BoolArray:
        """``(n, T)`` the rows of the competing factor: at risk."""
        return self.at_risk

    def rows_y(self) -> BoolArray:
        """``(n, T)`` the rows of the event factor: at risk and free of the competing cause."""
        return self.at_risk & (self.event_d == 0.0)


def _factual(state: SeparableState, level: int) -> FloatArray:
    """``(n, T)`` the factual survival before each node at one level, :math:`S(k - 1 \\mid a)`.

    The running product of one level's column is the same as that column of the running
    product over every level, so it is formed alone.
    """
    survival = np.cumprod((1.0 - state.lam_d[:, :, level]) * (1.0 - state.h_y[:, :, level]), axis=1)
    return np.concatenate([np.ones_like(survival[:, :1]), survival[:, :-1]], axis=1)


def _level_block(
    state: SeparableState, inputs: SeparableInputs, levels: tuple[int, int]
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """``(n, T)`` composed survival, ``(n, T, 2)`` composed incidence, and the ``(n, T)``
    weights of :math:`H_Y` at :math:`a_Y` and of :math:`H_D` at :math:`a_D`, shared by every
    target with these levels."""
    key = ("levels", levels)
    if state.cache.get("inputs") is not inputs:
        state.cache.clear()
        state.cache["inputs"] = inputs
    if key not in state.cache:
        a_d, a_y = levels
        survival, before, incidence = state.composed(levels)
        lam_d = state.lam_d
        factual_d = _factual(state, a_d)  # (n, T): S(k - 1 | a_D)
        factual_y = factual_d if a_y == a_d else _factual(state, a_y)
        weight_y = _per(
            before * (1.0 - lam_d[:, :, a_d]) * inputs.inverse[:, :, a_y],
            factual_y * (1.0 - lam_d[:, :, a_y]),
        )
        weight_d = _per(before * inputs.inverse[:, :, a_d], factual_d)
        state.cache[key] = (survival, incidence, weight_y, weight_d)
    return state.cache[key]


def _coefficients(
    survival: FloatArray, incidence: FloatArray, t: int, j: int
) -> tuple[FloatArray, FloatArray]:
    remaining = _per(incidence[:, t - 1, j][:, None] - incidence[:, :, j], survival)
    c_d = (1.0 if j == 0 else 0.0) - remaining
    c_y = (1.0 if j == 1 else 0.0) - remaining
    return c_d, c_y


@dataclass(frozen=True, eq=False)
class _FactorTrials:
    """Trials shared by the two causes, every plan and every reported horizon."""

    at_risk: BoolArray
    events: tuple[BoolArray, BoolArray]
    targeted: tuple[FloatArray, FloatArray]
    bounded: tuple[FloatArray, ...]
    raw: tuple[FloatArray, ...]
    hazards: FloatArray
    first: int
    bounds: tuple[float, float]
    held: tuple[BoolArray, BoolArray, BoolArray, BoolArray]

    def initial(self, level: int, t: int) -> tuple[FloatArray, FloatArray]:
        """Recover the clipped and held factors from the fitted hazard columns."""
        d, f, y, g = self.held
        col = slice(level, level + 1)
        start = SeparableState.from_hazards(
            self.hazards[:, :t, col, :],
            self.first,
            self.bounds,
            (d[:t, col], f[:t, col], y[:t, col], g[:t, col]),
        )
        return start.lam_d[:, :, 0], start.h_y[:, :, 0]


@dataclass(frozen=True, eq=False)
class _FactorRecord:
    """Read signed covariate numerators from the shared targeted hazards."""

    trials: _FactorTrials
    target: SeparableTarget

    def numerators(self) -> tuple[FloatArray, FloatArray]:
        t = self.target.horizon
        a, b = self.target.levels
        d, h = self.trials.targeted
        death, event = d[:, :t, a], h[:, :t, b]
        survival, before, incidence = _composed(death, event)
        c_d, c_y = _coefficients(survival, incidence, t, FACTORS.index(self.target.role))
        return before * (c_d - event * c_y), before * (1.0 - death) * c_y


def _covariates(
    state: SeparableState, inputs: SeparableInputs, target: SeparableTarget
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(n, T)`` :math:`H_D` at :math:`a_D` and :math:`H_Y` at :math:`a_Y` for every unit, and
    ``(n,)`` the plug-in :math:`\\tilde F_j(t \\mid W)`.

    Both covariates are zero after the horizon.
    """
    if state.cache.get("inputs") is not inputs:
        state.cache.clear()
        state.cache["inputs"] = inputs
    key = ("target", target)
    if key in state.cache:
        return state.cache[key]
    survival, incidence, weight_y, weight_d = _level_block(state, inputs, target.levels)
    t = target.horizon
    j = 0 if target.role == FACTORS[0] else 1
    c_d, c_y = _coefficients(survival, incidence, t, j)
    h_event = weight_y * c_y
    h_competing = weight_d * (c_d - state.h_y[:, :, target.levels[1]] * c_y)
    h_event[:, t:] = 0.0
    h_competing[:, t:] = 0.0
    out = (h_competing, h_event, incidence[:, t - 1, j])
    state.cache[key] = out
    return out


def _residuals(state: SeparableState, inputs: SeparableInputs) -> tuple[FloatArray, FloatArray]:
    """``(n, T)`` each factor's residual at the observed level, zero off its rows."""
    rows, levels = inputs.rows, inputs.observed
    lam_d = state.lam_d[rows, :, levels]
    h_y = state.h_y[rows, :, levels]
    residual_d = np.where(inputs.rows_d(), inputs.event_d - lam_d, 0.0)
    residual_y = np.where(inputs.rows_y(), inputs.event_y - h_y, 0.0)
    return residual_d, residual_y


def _terms(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    losses: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(2M, n)`` factor score terms, ``(2M,)`` scales and ``(M, n)`` plug-ins.

    The factors of target ``m`` sit at rows ``2m`` (competing) and ``2m + 1`` (event).  Given
    two ``(n, T)`` buffers in ``losses``, the same pass fills each factor's log-likelihood
    terms, which :func:`_summed_loss` reads as :func:`walk_loss`.
    """
    terms = np.zeros((2 * len(targets), inputs.n))
    units = np.zeros((2 * len(targets), inputs.n))
    plug = np.zeros((len(targets), inputs.n))
    for rows in _blocks(state.beta_d.shape):
        part, inputs_b = state.block(rows), inputs.block(rows)
        residual_d, residual_y = _residuals(part, inputs_b)
        rows_d, rows_y = inputs_b.rows_d(), inputs_b.rows_y()
        weight = np.abs(inputs_b.weights)
        if losses is not None:
            losses[0][rows] = _loss_part(part, inputs_b, 0)
            losses[1][rows] = _loss_part(part, inputs_b, 1)
        for m, target in enumerate(targets):
            h_d, h_y, plug[m, rows] = _covariates(part, inputs_b, target)
            a_d, a_y = target.levels
            at_d = (inputs_b.observed == a_d)[:, None]
            at_y = (inputs_b.observed == a_y)[:, None]
            terms[2 * m, rows] = np.where(at_d, h_d * residual_d, 0.0).sum(axis=1)
            terms[2 * m + 1, rows] = np.where(at_y, h_y * residual_y, 0.0).sum(axis=1)
            units[2 * m, rows] = weight * np.where(at_d & rows_d, np.abs(h_d), 0.0).sum(axis=1)
            units[2 * m + 1, rows] = weight * np.where(at_y & rows_y, np.abs(h_y), 0.0).sum(axis=1)
    scale = np.array([np.mean(row) for row in units]).reshape(2 * len(targets))
    return terms, scale, plug


def _summed_loss(losses: tuple[FloatArray, FloatArray]) -> float:
    """:func:`walk_loss` from the two filled buffers of :func:`_terms`."""
    total = losses[0].sum()
    total += losses[1].sum()
    return -float(total)


def _scored(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    losses: tuple[FloatArray, FloatArray],
) -> tuple[FloatArray, FloatArray]:
    """:func:`scores`, filling the loss buffers in the same pass."""
    terms, scale, _ = _terms(state, inputs, targets, losses)
    return np.asarray((terms * inputs.weights).mean(axis=-1), dtype=float), scale


def _stepped(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    coefficients: FloatArray,
    length: float,
) -> SeparableState:
    """``state`` moved ``length`` along :func:`separable_direction`, one row block at a time,
    so the full increments are never held."""
    beta_d = np.empty(np.shape(state.beta_d))
    beta_y = np.empty(np.shape(state.beta_y))
    for rows in _blocks(beta_d.shape):
        part = state.block(rows)
        delta_d, delta_y = separable_direction(part, inputs.block(rows), targets, coefficients)
        moved = part.moved(delta_d, delta_y, inputs.bounds, scale=length)
        beta_d[rows], beta_y[rows] = moved.beta_d, moved.beta_y
    return SeparableState(beta_d, beta_y)


def scores(
    state: SeparableState, inputs: SeparableInputs, targets: Sequence[SeparableTarget]
) -> tuple[FloatArray, FloatArray]:
    """``(2M,)`` weighted factor scores :math:`P_n D^{(1)}` and their scales.

    Parameters
    ----------
    state : SeparableState
        The current factors.
    inputs : SeparableInputs
        The targeting inputs.
    targets : sequence of SeparableTarget
        The targets, in report order.

    Returns
    -------
    tuple of FloatArray
        The scores and the per-score scale, ``mean(|w| sum_k |H|)`` over the factor's rows.
    """
    terms, scale, _ = _terms(state, inputs, targets)
    return np.asarray((terms * inputs.weights).mean(axis=-1), dtype=float), scale


def influence(
    state: SeparableState, inputs: SeparableInputs, targets: Sequence[SeparableTarget]
) -> tuple[FloatArray, FloatArray]:
    """The plug-in levels and the weighted influence curves of every target.

    Parameters
    ----------
    state : SeparableState
        The reported factors.
    inputs : SeparableInputs
        The targeting inputs.
    targets : sequence of SeparableTarget
        The targets, in report order.

    Returns
    -------
    tuple of FloatArray
        ``(M,)`` levels and ``(M, n)`` influence curves :math:`(w / E[w]) D^*(P_w)`.
    """
    terms, _, plug = _terms(state, inputs, targets)
    levels = np.average(plug, axis=1, weights=inputs.weights)
    hazard = terms[0::2] + terms[1::2]
    curves = hazard + plug - levels[:, None]
    return np.asarray(levels, dtype=float), np.asarray(curves * inputs.weights, dtype=float)


def omitted_curves(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    share: FloatArray,
) -> FloatArray:
    """``(M, n)`` what the cumulative bound leaves out of each target's influence curve.

    The factor terms are linear in the inverse weight, so they are read at the weight times
    ``share`` (:func:`~cleverly.longitudinal.hazard.excess_share`).

    Parameters
    ----------
    state : SeparableState
        The reported factors.
    inputs : SeparableInputs
        The targeting inputs.
    targets : sequence of SeparableTarget
        The targets, in report order.
    share : FloatArray
        ``(n, T)`` the relative excess of the raw weight over the bounded one.

    Returns
    -------
    FloatArray
        The curves on the scale of :func:`influence`.
    """
    excess = replace(inputs, inverse=inputs.inverse * share[:, :, None])
    terms, _, _ = _terms(state, excess, targets)
    return np.asarray((terms[0::2] + terms[1::2]) * inputs.weights, dtype=float)


def separable_direction(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    coefficients: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """``(n, T, L)`` increments of :math:`\\beta_D` and :math:`\\beta_Y` per unit coefficient.

    Target ``m``'s competing covariate moves :math:`\\beta_D` at its level :math:`a_D` with
    coefficient ``coefficients[2m]``, and its event covariate moves :math:`\\beta_Y` at
    :math:`a_Y` with ``coefficients[2m + 1]``.  No target moves :math:`\\lambda_D` at
    :math:`a_Y` or :math:`h_Y` at :math:`a_D` unless the two levels agree.

    Parameters
    ----------
    state : SeparableState
        The current factors.
    inputs : SeparableInputs
        The targeting inputs.
    targets : sequence of SeparableTarget
        The targets, in report order.
    coefficients : FloatArray
        ``(2M,)`` coefficient of every factor score.

    Returns
    -------
    tuple of FloatArray
        The increments of the two factor logits.
    """
    delta_d = np.zeros(np.shape(state.beta_d))
    delta_y = np.zeros(np.shape(state.beta_y))
    for rows in _blocks(delta_d.shape):
        part, inputs_b = state.block(rows), inputs.block(rows)
        for m, target in enumerate(targets):
            h_d, h_y, _ = _covariates(part, inputs_b, target)
            a_d, a_y = target.levels
            delta_d[rows, :, a_d] += coefficients[2 * m] * h_d
            delta_y[rows, :, a_y] += coefficients[2 * m + 1] * h_y
    return delta_d, delta_y


def _loss_part(state: SeparableState, inputs: SeparableInputs, factor: int) -> FloatArray:
    """``(n, T)`` one factor's weighted log-likelihood terms on its rows, zero elsewhere."""
    levels = inputs.observed
    if factor == 0:
        hazard = state.lam_d[inputs.rows, :, levels]
        events, factor_rows = inputs.event_d, inputs.rows_d()
    else:
        hazard = state.h_y[inputs.rows, :, levels]
        events, factor_rows = inputs.event_y, inputs.rows_y()
    term = xlogy(events, hazard) + xlogy(1.0 - events, 1.0 - hazard)
    weight = inputs.weights[:, None]
    counted = (inputs.weights != 0.0)[:, None]
    return np.asarray(np.where(factor_rows & counted, weight * term, 0.0), dtype=float)


def walk_loss(state: SeparableState, inputs: SeparableInputs) -> float:
    """The negative weighted log-likelihood of both factors on their rows.

    Parameters
    ----------
    state : SeparableState
        The current factors.
    inputs : SeparableInputs
        The targeting inputs.

    Returns
    -------
    float
        The loss.
    """
    # Each factor's (n, T) part is filled one row block at a time and summed whole, so the sum
    # runs in the order of the unblocked loss.
    part = np.empty(inputs.at_risk.shape)
    total = np.float64(0.0)
    for factor in (0, 1):
        for rows in _blocks(np.shape(state.beta_d)):
            part[rows] = _loss_part(state.block(rows), inputs.block(rows), factor)
        total = part.sum() if factor == 0 else total + part.sum()
    return -float(total)


def _factor_fit(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    factor: int,
) -> FloatArray:
    """The ``(n, T, L)`` increment of one factor's logits from its fluctuation fit at frozen
    covariates.

    With the covariates of ``state`` frozen, the factor's coefficients enter its binomial
    log-likelihood as a logistic regression with the current logits as offset, one column per
    target.  The likelihood is concave in the coefficients, so Newton-Raphson with step halving
    reaches its maximum; duplicate or zero columns are resolved by the minimum-norm least-squares
    step.  The fit reads the logits without the clip, so a cell that starts at the clip (an
    out-of-fold start from a training fold with no event) moves inward when its own rows hold
    events, and a cell whose rows hold none heads outward until the state's clip stops it.  This
    is one step of the classical iterative TMLE (van der Laan and Rubin 2006).
    """
    rows, observed = inputs.rows, inputs.observed
    beta = state.beta_d if factor == 0 else state.beta_y
    events = inputs.event_d if factor == 0 else inputs.event_y
    factor_rows = inputs.rows_d() if factor == 0 else inputs.rows_y()
    offset = beta[rows, :, observed]
    used = factor_rows & np.isfinite(offset) & (inputs.weights != 0.0)[:, None]
    offset = np.where(used, offset, 0.0)
    weight = np.where(used, inputs.weights[:, None], 0.0)
    blocks = _blocks(np.shape(beta))
    design = np.zeros((len(targets), *inputs.at_risk.shape))  # (M, n, T)
    for block in blocks:
        part, inputs_b = state.block(block), inputs.block(block)
        for m, target in enumerate(targets):
            covariate = _covariates(part, inputs_b, target)[factor]
            at = (inputs_b.observed == target.levels[factor])[:, None]
            design[m, block] = np.where(at, covariate, 0.0)
    flat = design.reshape(len(targets), -1)

    def logits(coefficients: FloatArray) -> FloatArray:
        return np.asarray(offset + np.tensordot(coefficients, design, axes=1), dtype=float)

    def loss(coefficients: FloatArray) -> float:
        eta = logits(coefficients)
        return -float(np.sum(weight * (events * log_expit(eta) + (1.0 - events) * log_expit(-eta))))

    coefficients = np.zeros(len(targets))
    current = loss(coefficients)
    for _ in range(_FIT_ITERATIONS):
        p = expit(logits(coefficients))
        gradient = flat @ (weight * (events - p)).reshape(-1)
        curvature = (weight * p * (1.0 - p)).reshape(-1)
        information = (flat * curvature) @ flat.T
        step = np.linalg.lstsq(information, gradient, rcond=1e-13)[0]
        if float(gradient @ step) <= 0.0:
            break
        slack = 1e-12 * max(1.0, abs(current))
        length = 1.0
        trial = loss(coefficients + step)
        while trial > current + slack and length > _MIN_STEP:
            length *= 0.5
            trial = loss(coefficients + length * step)
        if trial > current + slack:
            break
        coefficients = coefficients + length * step
        current = trial
        # Newton's steps shrink quadratically, so once a full step moves no logit by more than
        # _FIT_CHANGE the next would move them by about its square: the fit has converged,
        # whatever the scale of the weights.  The halving test allows the rounding of the loss.
        moved = np.abs(np.tensordot(step, design, axes=1))[used]
        if length == 1.0 and (moved.size == 0 or float(moved.max()) <= _FIT_CHANGE):
            break
    delta = np.zeros(np.shape(beta))
    for block in blocks:
        part, inputs_b = state.block(block), inputs.block(block)
        for m, target in enumerate(targets):
            covariate = _covariates(part, inputs_b, target)[factor]
            delta[block, :, target.levels[factor]] += coefficients[m] * covariate
    return delta


def _iterative_direction(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    score: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """The increments of both factor logits from their fluctuation fits at frozen covariates.

    The two factors' fits are separate, because a coefficient of one factor does not move the
    other factor's likelihood.
    """
    return (
        _factor_fit(state, inputs, targets, 0),
        _factor_fit(state, inputs, targets, 1),
    )


def _jacobian_direction(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    score: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """The Newton increments on the full score Jacobian, with the covariates moving.

    Each of the ``2M`` coefficients moves its own factor along its own covariate at its own
    level, the change of all ``2M`` scores is read by a central difference, and the step is the
    minimum-norm least-squares solution of ``J c = -s``.  A central difference is accurate to
    about the square of its length, which is what lets the solve keep the Jacobian's directions
    down to ``rcond = 1e-10``; nearly collinear targets put the root along them.  It costs
    ``4M`` score evaluations, so the walk calls it only after the iterative TMLE stops short.
    """
    directions: list[tuple[int, int]] = [
        (m, factor) for m in range(len(targets)) for factor in (0, 1)
    ]

    def increments(weights: FloatArray) -> tuple[FloatArray, FloatArray]:
        delta_d = np.zeros(np.shape(state.beta_d))
        delta_y = np.zeros(np.shape(state.beta_y))
        for rows in _blocks(delta_d.shape):
            part, inputs_b = state.block(rows), inputs.block(rows)
            for weight, (m, factor) in zip(weights, directions, strict=True):
                if weight != 0.0:
                    level = targets[m].levels[factor]
                    covariate = _covariates(part, inputs_b, targets[m])[factor]
                    (delta_d if factor == 0 else delta_y)[rows, :, level] += weight * covariate
        return delta_d, delta_y

    jacobian = np.empty((score.size, len(directions)))
    for k in range(len(directions)):
        unit = np.zeros(len(directions))
        unit[k] = _JACOBIAN_STEP
        up = scores(state.moved(*increments(unit), inputs.bounds), inputs, targets)[0]
        down = scores(state.moved(*increments(-unit), inputs.bounds), inputs, targets)[0]
        jacobian[:, k] = (up - down) / (2.0 * _JACOBIAN_STEP)
    coefficients = np.linalg.lstsq(jacobian, -score, rcond=1e-10)[0]
    return increments(coefficients)


def _separated(
    state: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    sigma: FloatArray,
) -> bool:
    """Whether rows the clip holds carry most of the remaining score.

    The rows whose factor logit at their observed level sits on either clip are read together,
    events and non-events, so their part of the score is the net residual of the cells the clip
    holds.  The fluctuation fit of the iterative TMLE reads the logits without the clip, so it
    takes a cell whose root lies inside the clip off the clip, and leaves on it only a cell whose
    rows hold no event (or only events), whose root lies at a hazard of zero (or one).  A cell
    near the clip but inside it is not counted: at its root its net residual vanishes, and only
    rounding is left.  The fit reads ``cell_separated`` when that part has at least
    :data:`_BOUND_SHARE` of the whole score's :math:`\\Sigma`-norm.  The solver offsets that
    part by moving other cells off their own solution, so the rest of the score can be as large
    as the whole and does not decide.
    """
    low, high = inputs.bounds
    rows, observed = inputs.rows, inputs.observed

    def near(beta: FloatArray, factor_rows: BoolArray) -> BoolArray:
        logit_at = beta[rows, :, observed]
        finite = np.isfinite(logit_at) & factor_rows
        lower = logit_at <= low + _AT_CLIP
        upper = logit_at >= high - _AT_CLIP
        return np.asarray(finite & (lower | upper), dtype=bool)

    near_d = near(state.beta_d, inputs.rows_d())
    near_y = near(state.beta_y, inputs.rows_y())
    if not (near_d.any() or near_y.any()):
        return False
    score, _ = scores(state, inputs, targets)
    sums = np.zeros((score.size, inputs.n))
    for block in _blocks(np.shape(state.beta_d)):
        part, inputs_b = state.block(block), inputs.block(block)
        residual_d, residual_y = _residuals(part, inputs_b)
        for m, target in enumerate(targets):
            h_d, h_y, _ = _covariates(part, inputs_b, target)
            a_d, a_y = target.levels
            at_d = (inputs_b.observed == a_d)[:, None] & near_d[block]
            at_y = (inputs_b.observed == a_y)[:, None] & near_y[block]
            sums[2 * m, block] = np.where(at_d, h_d * residual_d, 0.0).sum(axis=1)
            sums[2 * m + 1, block] = np.where(at_y, h_y * residual_y, 0.0).sum(axis=1)
    pinned = np.zeros_like(score)
    for k in range(score.size):
        pinned[k] = np.mean(inputs.weights * sums[k])
    total = float(np.sqrt(np.sum(score**2 / sigma)))
    heading_part = float(np.sqrt(np.sum(pinned**2 / sigma)))
    return heading_part >= _BOUND_SHARE * total


def walk_separable(
    initial: SeparableState,
    inputs: SeparableInputs,
    targets: Sequence[SeparableTarget],
    *,
    step_size: float,
    tol: float,
    max_steps: int = 20_000,
    warn: bool = True,
) -> tuple[SeparableState, HazardFit]:
    """Walk the universal least favorable submodel over every factor score.

    The direction is :math:`\\Sigma^{-1} s / \\lVert s \\rVert_\\Sigma` with :math:`s` the
    ``2M`` factor scores and the fixed :math:`\\Sigma = \\operatorname{diag}(P_n D_f^2)` of
    each factor's part of the initial influence curve.  A step is accepted only when the
    :math:`\\Sigma`-norm of the score does not rise; otherwise it is halved.  Only a state whose
    loss is within the limit set by the start can be reported
    (:func:`~cleverly.longitudinal.hazard.loss_limit`).

    Parameters
    ----------
    initial : SeparableState
        The initial factors.
    inputs : SeparableInputs
        The targeting inputs.
    targets : sequence of SeparableTarget
        The targets, in report order.
    step_size : float
        The first step length.
    tol : float
        Relative-score tolerance.
    max_steps : int
        The cap on steps taken, counting the steps of an abandoned fallback tail.
    warn : bool
        Whether a walk that stops short raises a ``ConvergenceWarning``.

    Returns
    -------
    tuple
        The targeted state and its record, whose ``targets`` holds one
        ``(label, cause, horizon, factor)`` entry per score.
    """
    bounds = inputs.bounds
    state = initial
    # The start without its cached arrays: the reported state when the walk ends uphill.
    origin = SeparableState(initial.beta_d, initial.beta_y)
    del initial
    # One pass gives the initial levels, Sigma and scores: influence and scores read the same
    # terms, scales and plug-ins.
    losses_buffer = (np.empty(inputs.at_risk.shape), np.empty(inputs.at_risk.shape))
    terms, scale, plug = _terms(state, inputs, targets, losses_buffer)
    levels = np.asarray(np.average(plug, axis=1, weights=inputs.weights), dtype=float)
    del plug
    weighted = terms * inputs.weights
    centred = weighted - weighted.mean(axis=1, keepdims=True)
    sigma = np.maximum(np.mean(centred**2, axis=1), SIGMA_FLOOR)
    score = np.asarray(weighted.mean(axis=-1), dtype=float)
    del terms, weighted, centred
    first = score.copy()
    norm = float(np.sqrt(np.sum(score**2 / sigma)))
    trace = [relative_score(score, scale)]
    norms = [norm]
    losses = [_summed_loss(losses_buffer)]
    limit = loss_limit(losses[0])
    begin = (trace[0], origin, score, scale, norm)
    dx = float(step_size)
    steps = 0
    while trace[-1] > tol and steps < max_steps and norm > 0.0:
        coefficients = score / sigma / norm
        candidate = _stepped(state, inputs, targets, coefficients, dx)
        candidate_score, candidate_scale = _scored(candidate, inputs, targets, losses_buffer)
        candidate_norm = float(np.sqrt(np.sum(candidate_score**2 / sigma)))
        if candidate_norm > norm:
            del candidate
            dx *= 0.5
            if dx < _MIN_STEP:
                break
            continue
        state, score, scale, norm = candidate, candidate_score, candidate_scale, candidate_norm
        del candidate
        steps += 1
        trace.append(relative_score(score, scale))
        norms.append(norm)
        losses.append(_summed_loss(losses_buffer))
        if steps >= _STALL and trace[-1] > 0.5 * trace[-1 - _STALL]:
            break
    # The fallbacks, each from the best state so far: the classical iterative TMLE, then Newton
    # steps on the full score Jacobian.  Both take full steps, because a step that raises the
    # score can lead to the root; each keeps the best state and stops after a few steps
    # without a new best.  The record describes the reported (best) state, so the steps of an
    # abandoned tail are dropped.
    # A state whose loss is above that of the start heads for another root of the same scores,
    # so it is never the best state.
    best = (trace[-1], state, score, scale, norm) if losses[-1] <= limit else begin
    best_steps, spent = (steps if losses[-1] <= limit else 0), steps
    phase: Literal["walk", "iterative", "jacobian"] = "walk"
    fallback = False
    fallbacks: tuple[tuple[Literal["iterative", "jacobian"], Any, int], ...] = (
        ("iterative", _iterative_direction, _ITERATIVE_STEPS),
        ("jacobian", _jacobian_direction, _JACOBIAN_STEPS),
    )
    for name, fallback_direction, cap in fallbacks:
        if best[0] <= tol or spent >= max_steps or best[4] <= 0.0:
            break
        if fallback and _separated(best[1], inputs, targets, sigma):
            break
        fallback = True
        _, state, score, scale, norm = best
        steps = best_steps
        del trace[steps + 1 :], norms[steps + 1 :], losses[steps + 1 :]
        mark, since, taken = best[0], 0, 0
        while best[0] > tol and spent < max_steps and since < _PATIENCE and taken < cap:
            delta_d, delta_y = fallback_direction(state, inputs, targets, score)
            state = state.moved(delta_d, delta_y, bounds)
            del delta_d, delta_y
            score, scale = _scored(state, inputs, targets, losses_buffer)
            norm = float(np.sqrt(np.sum(score**2 / sigma)))
            steps += 1
            spent += 1
            taken += 1
            trace.append(relative_score(score, scale))
            norms.append(norm)
            losses.append(_summed_loss(losses_buffer))
            if trace[-1] < best[0] and losses[-1] <= limit:
                best, best_steps, phase = (trace[-1], state, score, scale, norm), steps, name
            if trace[-1] < _PROGRESS * mark:
                mark, since = trace[-1], 0
            else:
                since += 1
    _, state, score, scale, norm = best
    steps = best_steps
    del trace[steps + 1 :], norms[steps + 1 :], losses[steps + 1 :]
    relative = relative_score(score, scale)
    converged = bool(relative <= tol)
    failure: TargetingFailure | None = None
    if not converged:
        if spent >= max_steps:
            failure = "max_iter_reached"
        elif not fallback:
            failure = "line_search_exhausted"
        elif _separated(state, inputs, targets, sigma):
            failure = "cell_separated"
        else:
            failure = "newton_stalled"
    if failure is not None and warn:
        advice = {
            "cell_separated": (
                "A hazard the targets move can solve its score only at zero or one, as when "
                "one fold's cell holds no event of a cause; the clip of the walk stops it"
            ),
            "newton_stalled": (
                "The iterative TMLE and the Newton steps stopped short of the root; check "
                "result.diagnostics for a positivity problem"
            ),
        }.get(
            failure, "Try a smaller step_size, or check result.diagnostics for a positivity problem"
        )
        _warn(
            f"one-step separable targeting stopped after {steps} step(s) with a relative score "
            f"of {relative:.3g} > {tol:g}. {advice}",
            ConvergenceWarning,
            stacklevel=3,
        )
    record_targets = tuple(
        (target.label, target.cause, target.horizon, factor)
        for target in targets
        for factor in FACTORS
    )
    return state, HazardFit(
        algorithm="one_step",
        targets=record_targets,
        converged=converged,
        n_iter=steps,
        score_initial=first,
        score=score,
        score_scale=scale,
        trace=tuple(trace),
        initial_levels=levels,
        sigma=sigma,
        norm_trace=tuple(norms),
        walk_loss_trace=tuple(losses),
        failure=failure,
        tol=tol,
        phase=phase,
        outcome_floor=inputs.floor,
    )


def _held_cells(
    data: LongitudinalData,
    at_risk: BoolArray,
    event_d: FloatArray,
    event_y: FloatArray,
    n_levels: int,
) -> tuple[BoolArray, BoolArray, BoolArray, BoolArray]:
    """``(T, L)`` cells whose factor is held: empty and full :math:`D`, then empty and full
    :math:`Y` among the :math:`D`-free, each among the rows of positive weight at that level."""
    observed = np.asarray(np.nan_to_num(data.node_codes(1), nan=0.0), dtype=np.int64)
    positive = (np.asarray(data.weights, dtype=float) > 0.0)[:, None, None]
    at_level = observed[:, None, None] == np.arange(n_levels)[None, None, :]
    rows_d = at_risk[:, :, None] & positive & at_level
    rows_y = rows_d & (event_d == 0.0)[:, :, None]
    d = (event_d > 0.0)[:, :, None]
    y = (event_y > 0.0)[:, :, None]
    present_d = rows_d.any(axis=0)
    present_y = rows_y.any(axis=0)
    empty_d = present_d & ~(rows_d & d).any(axis=0)
    full_d = present_d & ~(rows_d & ~d).any(axis=0)
    empty_y = present_y & ~(rows_y & y).any(axis=0)
    full_y = present_y & ~(rows_y & ~y).any(axis=0)
    return empty_d, full_d, empty_y, full_y


def _factor_floor(
    alpha: float | str,
    hazards: FloatArray,
    events: FloatArray,
    visits: FloatArray,
    observed: IntArray,
    first: int,
    levels: Sequence[tuple[int, int]],
    horizons: Sequence[int],
) -> OutcomeFloor:
    """The one interval of a separable walk: the widest over factors, levels and horizons.

    The groups of a factor are the person-visits of its risk set at each treatment level that
    a regimen reads there, up to each horizon.  The second factor's risk set leaves out the
    visits at which the first cause occurred.
    """
    rows = np.arange(visits.shape[0])
    at = np.asarray(hazards, dtype=float)[rows, :, observed]
    lam_d = at[:, :, first]
    free = visits * (events[:, :, first] == 0.0)
    factors = (
        (events[:, :, first], lam_d, visits, {a_d for a_d, _ in levels}),
        (
            events[:, :, 1 - first],
            _per(at[:, :, 1 - first], 1.0 - lam_d),
            free,
            {a for _, a in levels},
        ),
    )
    floors: list[OutcomeFloor] = []
    sizes: list[int] = []
    scored: list[FloatArray] = []
    for outcome, initial, risk, used in factors:
        groups = [risk * (observed == level)[:, None] for level in sorted(used)]
        floors.extend(
            resolve_hazard_floors(alpha, outcome[:, :, None], initial[:, :, None], groups, horizons)
        )
        sizes.extend(int(np.count_nonzero(risk[:, :t])) for t in horizons)
        scored.extend(initial[:, :t][risk[:, :t] > 0.0] for t in horizons)
    return combined_floor(floors, sizes, scored)


def target_separable(
    data: LongitudinalData,
    plans: Sequence[Plan],
    separables: Sequence[SeparablePlan],
    hazards: FloatArray,
    cumulative: Sequence[FloatArray],
    unbounded: Sequence[FloatArray],
    observed_cumulative: ObservedCumulative,
    *,
    horizons: Sequence[int],
    alpha: float | str,
    tol: float,
    step_size: float,
) -> dict[tuple[str, str | None, int], RegimenFit]:
    """Target every regimen of a separable fit and report one fit per regimen, cause and horizon.

    The static arms are targeted as separable interventions with equal levels, in the same
    walk, so one set of factors carries every reported curve.

    Parameters
    ----------
    data : LongitudinalData
        A two-cause survival panel of a held design.
    plans : sequence of Plan
        The static arms' plans, in report order.
    separables : sequence of SeparablePlan
        The separable interventions, in report order after the static arms.
    hazards : FloatArray
        ``(n, T, L, 2)`` initial cause-specific hazards fitted in the declared order.
    cumulative : sequence of FloatArray
        One ``(n, T)`` bounded :math:`g G_k` per level.
    unbounded : sequence of FloatArray
        The same columns before bounding.
    observed_cumulative : tuple of FloatArray
        The unbounded and bounded ``(n, T)`` :math:`g G_k` at each unit's observed level.
    horizons : sequence of int
        The reported horizons, counted from one.
    alpha : float or "auto"
        The probability bound of each factor.
    tol : float
        Relative-score tolerance.
    step_size : float
        The first step of the walk.

    Returns
    -------
    dict
        One :class:`~cleverly.longitudinal.sequential.RegimenFit` per
        ``(regimen, cause, horizon)``.

    Raises
    ------
    CapabilityError
        If a level whose component acts on the second cause holds a node where every event
        was the first cause, so the second cause's hazard there is not identified.
    """
    causes = tuple(data.cause_labels)
    first = separables[0].first
    second = 1 - first
    at_risk, events = event_indicators(data)
    inverse = np.stack([1.0 / np.asarray(c, dtype=float) for c in cumulative], axis=2)
    observed = np.asarray(np.nan_to_num(data.node_codes(1), nan=0.0), dtype=np.int64)
    weights = np.asarray(data.weights, dtype=float)
    regimens: list[tuple[str, tuple[int, int], Any]] = [
        (plan.label, (int(plan.values[0, 0]),) * 2, plan) for plan in plans
    ]
    regimens += [(sep.label, sep.levels, sep) for sep in separables]
    horizons = tuple(horizons)
    inputs = SeparableInputs(
        at_risk=at_risk,
        event_d=events[:, :, first],
        event_y=events[:, :, second],
        observed=observed,
        inverse=inverse,
        weights=weights,
        floor=_factor_floor(
            alpha,
            hazards,
            events,
            np.where(at_risk, weights[:, None], 0.0),
            observed,
            first,
            [levels for _, levels, _ in regimens],
            horizons,
        ),
    )
    held = _held_cells(data, at_risk, inputs.event_d, inputs.event_y, inverse.shape[2])
    last = max(horizons)
    full_d, full_y = held[1], held[3]
    targets: list[SeparableTarget] = []
    for label, levels, _ in regimens:
        a_d, a_y = levels
        if a_d != a_y:
            blocked = np.flatnonzero(full_d[:last, a_y])
            if blocked.size:
                raise CapabilityError(
                    f"Separable {label!r} reads the hazard of {causes[second]!r} among those "
                    f"free of {causes[first]!r} at level code {a_y}, but every unit at risk "
                    f"there had {causes[first]!r} at node {int(blocked[0]) + 1}, so that "
                    "hazard is not identified (positivity (7) of Stensrud et al. 2022).",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative="Fit fewer horizons, or coarsen the time grid.",
                )
            dropped = np.flatnonzero(full_y[:last, a_d])
            if dropped.size:
                node = int(dropped[0]) + 1
                kept = tuple(t for t in horizons if t <= node)
                _warn(
                    f"Separable {label!r}: no unit at level code {a_d} stays event-free past "
                    f"node {node}, so the horizons after it are not reported for this regimen "
                    f"({[t for t in horizons if t > node]}).",
                    stacklevel=3,
                )
            else:
                kept = horizons
        else:
            kept = horizons
        for j, cause in ((first, causes[first]), (second, causes[second])):
            role = FACTORS[0] if j == first else FACTORS[1]
            targets.extend(SeparableTarget(label, levels, role, cause, t) for t in kept)
    initial = SeparableState.from_hazards(hazards, first, inputs.bounds, held)
    state, record = walk_separable(
        initial,
        inputs,
        targets,
        step_size=step_size,
        tol=tol,
    )
    levels_out, curves = influence(state, inputs, targets)
    share = excess_share(*observed_cumulative)
    omitted = omitted_curves(state, inputs, targets, share) if share.any() else None
    trials = _FactorTrials(
        at_risk,
        (inputs.event_d.astype(bool), inputs.event_y.astype(bool)),
        (state.lam_d, state.h_y),
        tuple(cumulative),
        tuple(b if np.array_equal(a, b) else a for a, b in zip(unbounded, cumulative, strict=True)),
        hazards,
        first,
        inputs.bounds,
        held,
    )
    assignment = np.broadcast_to(observed[:, None].astype(float), (data.n, data.n_times))
    by_label = {label: spec for label, _, spec in regimens}
    out: dict[tuple[str, str | None, int], RegimenFit] = {}
    # The clever weight reads only the level pair and the final state, so the targets of one
    # pair (both roles, every horizon) share one read-only base and keep views of it.
    bases: dict[tuple[int, int], FloatArray] = {}
    for m, target in enumerate(targets):
        if target.levels not in bases:
            a_d, a_y = target.levels
            base = np.empty(at_risk.shape)
            for rows in _blocks(np.shape(state.beta_d)):
                part, inputs_b = state.block(rows), inputs.block(rows)
                _, before, _ = part.composed(target.levels)
                factual = np.concatenate(
                    [np.ones_like(part.survival[:, :1]), part.survival[:, :-1]], axis=1
                )
                at = inputs_b.observed
                reads = (at == a_d) | (at == a_y)
                weight = _per(
                    before * inputs_b.inverse[inputs_b.rows, :, at],
                    factual[inputs_b.rows, :, at],
                )
                base[rows] = np.where(
                    inputs_b.at_risk & reads[:, None] & (before > 0.0), weight, 0.0
                )
            bases[target.levels] = frozen(base)
        clever = bases[target.levels][:, : target.horizon]
        spec = by_label[target.label]
        regimen = spec.regimen if isinstance(spec, Plan) else spec
        role_index = FACTORS.index(target.role)
        # A view would pin both roles at every visit for this single column.
        risk = initial.composed(target.levels)[2][:, target.horizon - 1, role_index, None].copy()
        hd, hy, _ = _covariates(state, inputs, target)
        # This target is reported only once. Do not retain its full score matrices.
        state.cache.pop(("target", target), None)
        rd, ry = _residuals(state, inputs)
        score = np.where((observed == target.levels[0])[:, None], hd * rd, 0.0) + np.where(
            (observed == target.levels[1])[:, None], hy * ry, 0.0
        )
        out[(target.label, target.cause, target.horizon)] = RegimenFit(
            regimen=regimen,
            psi_scaled=float(levels_out[m]),
            influence_curve_scaled=np.asarray(curves[m], dtype=float),
            horizon=target.horizon,
            cause=target.cause,
            steps=(),
            cumulative_unbounded=observed_cumulative[0],
            cumulative=observed_cumulative[1],
            assignment=assignment,
            obs_weights=weights,
            policy=(),
            hazard=record,
            _factor_levels=target.levels,
            _factors=_FactorRecord(trials, target),
            _hazard_predictions=(risk,) * target.horizon,
            _hazard_residuals=tuple(
                (score[:, : target.horizon] * observed_cumulative[1][:, : target.horizon]).T
            ),
            hazard_clever=clever,
            hazard_constant_nodes=_constant_nodes(held, target),
            # The assignment above is the observed arm, so the at-risk positivity check
            # reads each level's static arm instead: ``(a,)`` or ``(a_D, a_Y)``.
            at_risk_levels=tuple(dict.fromkeys(target.levels)),
            omitted_curve_scaled=filed_omitted(
                None if omitted is None else omitted[m], clever, observed_cumulative, weights
            ),
        )
    return out


def _constant_nodes(
    held: tuple[BoolArray, BoolArray, BoolArray, BoolArray], target: SeparableTarget
) -> tuple[int, ...]:
    """The nodes up to the horizon with a held cell the target reads: :math:`h_Y` at
    :math:`a_Y`, :math:`\\lambda_D` at :math:`a_D`, and a full :math:`D` cell at :math:`a_Y`.

    A full cell of :math:`h_Y` at :math:`a_D` is not flagged: the horizons after it are
    dropped, and at its own node :math:`h_Y(k \\mid a_D)` enters no kept target."""
    empty_d, full_d, empty_y, full_y = held
    a_d, a_y = target.levels
    t = target.horizon
    flagged = (
        empty_y[:t, a_y] | full_y[:t, a_y] | empty_d[:t, a_d] | full_d[:t, a_d] | full_d[:t, a_y]
    )
    return tuple(int(k) + 1 for k in np.flatnonzero(flagged))
