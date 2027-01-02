r"""A working model over regimens, and the projection that defines its coefficients.

A fit declaring many regimens reports a mean per plan, which is a table rather than an
answer -- the same complaint :mod:`cleverly.msm` exists to answer at one time point, and
worse here because the plans number :math:`2^T`.  ``msm=`` declares a working model
:math:`m(\bar a, V; \beta)` summarising them, and makes the fit's parameters its
coefficients.

:math:`\beta` is a **projection**, not a modelling assumption.  It minimises

.. math::

    E\Big[ \sum_c h(c, V)\,\big\{ B\big(\eta(c, V; \beta)\big)
        - E[Y^{c} \mid V]\,\eta(c, V; \beta) \big\} \Big]

over a *known* weight function :math:`h`, with :math:`B` the link's cumulant
(:class:`cleverly.msm.Link`): least squares under the identity link, and the
quasi-binomial loss under the logit, which is the parameter of Petersen et al. (2014),
equation (5).  It is well defined whether or not the working model is right: "the best
:math:`m`-shaped summary of the counterfactual means" under that loss (Neugebauer & van der
Laan 2007, and Orellana, Rotnitzky & Robins 2010 for the regimen-indexed case).  Where the
model happens to be right, :math:`\beta` is the truth; where it is wrong, the interval is still an
honest interval for the projection, which is the thing that was estimated.

**What a cell is.**  :math:`c` ranges over the *cells* of the parameter grid: a declared
regimen on an end-of-study fit, and a ``(regimen, horizon)`` pair on a survival one.  The
horizon is inside the design rather than beside it, so a coefficient can be a trend across
horizons and the whole grid shares one covariance.  A design saturated in the horizon
reproduces the per-horizon coefficients exactly, so this contains the per-horizon report
rather than replacing it.  A *cause*, by contrast, is a different estimand and not a
further column: each cause gets its own projection, sharing every nuisance fit exactly as
the per-regimen recursion already shares them.

**Three things differ from the working model at one time point**, and each is a place the
obvious generalisation is wrong.

*The node fluctuation is pooled across the cells.*  At one time point the design's
:math:`p` columns get their rank from summing over the arms *within one row*: a unit
contributes :math:`\varphi(a, V)` at the arm it received.  Here there is nothing to sum
over within a row -- a regimen is a plan, not a value some unit took -- and whenever the
working model has no effect modifier :math:`\varphi(c, V)` is *constant down the rows*.
A cell's :math:`p` score equations therefore collapse to one.  Each node instead solves
a single fluctuation over the cells stacked, :math:`C \cdot n` rows and one shared
:math:`\epsilon`.  The submodel design is :math:`\varphi(c,V)` and the loss
weight is :math:`h(c,V)h_t^c`, where :math:`h_t^c` is the cumulative inverse treatment
and censoring probability.  Their product is the EIF numerator.  Under a saturated
model the stacked design is exactly block-diagonal and its loss weights are those of the
per-regimen recursion, which is why the report reduces to that one.

*The recursion is therefore lockstep* -- outer loop over the nodes, inner loop over the
cells for the regressions, then one pooled fluctuation, then every cell carried forward
together.  The regressions themselves are unchanged; only where the update happens moved.

*Every link is one backward pass.*  The projection's estimating equation weights the
residual by :math:`h\varphi` under every link, so the submodel is free of :math:`\beta`
(Petersen et al. 2014, Section 3.5).  The pass targets every node once, and the projection
of the first node's :math:`\bar Q^*` is read off at the end.

**Cross-fitting pools the update.**  Above one fold, each outer fold runs the
*untargeted* backward recursion of every cell on its training rows, as the per-regimen
cross-fit does (Díaz, Williams, Hoffman and Schenck 2023, Section 5.2, Steps 1-4).  The
held-out predictions are stitched into one out-of-fold initial estimate per node and
cell.  Then the lockstep pass above runs over those stitched predictions, with one
stacked fluctuation per node over every follower of every live cell.  No fold solves a
fluctuation, and no pooled :math:`\epsilon_t` or :math:`\beta` returns to a fold
regression.

**A cell may be a policy.**  A regimen with a known policy node
(:class:`~cleverly.interventions.Stochastic` inside a
:class:`~cleverly.longitudinal.DynamicRegimen`) is one more cell.  Its node inputs carry the
policy numerator in the loss weight and the per-arm predictions of its policy nodes.  The
stacked fluctuation moves those per-arm predictions by the same steps, along the cell's own
block of the design, and the cell carries their policy-weighted mean.  The plug-in and the
first curve term read that mean, and the residual reads the observed-arm prediction.  So
the projection stays a fixed-dimension stacked estimating equation over the cells, in sample
and cross-fitted alike.

**The projection is solved on the raw outcome scale**, as it is at one time point and for
the same reason: a coefficient vector has no single scale to map back with.  So the curve
carries ``scaler.range`` on its residual half and ``lower + range * Q̄*`` on its plug-in
half, and the estimates never go through the unscaling the per-regimen report does.

**:math:`h(\bar a, V)` and the observation weights are different objects.**  The first
says how the cells are traded off against each other; the second tilts the population
the projection is taken over.  Both multiply the node's loss weight, while only the
observation weight multiplies the finished curve row-wise.  The distinction remains in
the estimand even though multiplication puts them in the same numerical array.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._declarations import FunctionDeclaration, FunctionKind
from .._summary import Detail, Summary, check_detail
from .._typing import BoolArray, FloatArray, Learner
from ..data.weighting import positive_rows
from ..estimators._outcome_floor import design_levels
from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from ..fluctuation._score import StopContext
from ..fluctuation.iterative import (
    Fluctuation,
    InitialFit,
    solve_fluctuation,
)
from ..fluctuation.submodel import Submodel
from ..inference._projection_leverage import (
    Corrected,
    ScorePiece,
    Unread,
    constant_cells,
    correct_working_model,
    pooled_covariance,
    working_model_piece,
)
from ..inference._silent_outcomes import OutcomeRows, one_value_parts, outcome_block
from ..learners.crossfit import Folds
from ..msm import (
    MSM,
    Link,
    ProjectionFit,
    check_projection_rank,
    link_for,
    refuse_msm_functions,
    solve_projection,
)
from ..utils.bounds import OutcomeScaler, combined_floor
from ..utils.phases import phase
from ._omission import _projection_omission
from .data import LongitudinalData
from .regimen import Plan
from .sequential import (
    _FILLER,
    _REGIMEN_ARM,
    FoldRecursionCell,
    Mechanism,
    NodeInputs,
    RegimenFit,
    SequentialStep,
    _carried,
    _policy_arm,
    _probe_arms,
    constant_target,
    node_floor,
    omitted_curve,
    pooled_node_inputs,
    prepare_node,
    seed_carried,
    tuning_term,
    untargeted_fold_recursions,
)

if TYPE_CHECKING:
    from .hazard import HazardFit

__all__ = [
    "Cell",
    "MSMRegimenFit",
    "RegimenMSM",
    "cell_outcomes",
    "cell_terms",
    "evaluate_regimen_msm",
    "fit_regimens_msm",
    "node_pieces",
    "outcome_rows",
    "project_sdr_cells",
    "read_constant_cells",
    "refuse_evaluated_msm_functions",
    "silent_cell_parts",
]


_EVALUATED_FUNCTIONS_DECLARATION = FunctionDeclaration(
    field="functions_kind",
    meaning="It records whether the source MSM design and projection weights were declared known.",
    undeclared=Refusal(
        RefusalReason.INFERENCE_GAP,
        "the saved longitudinal MSM projection has no proof that its design and projection "
        "weights were declared known. Its evaluated arrays and point estimates remain "
        "available, but a replay or interval cannot treat those functions as fixed.",
        alternative=(
            "Refit the original MSM with design_kind='known' and, when weights= is callable, "
            "weights_kind='known' to restore inference."
        ),
    ),
    estimated=Refusal(
        RefusalReason.INFERENCE_GAP,
        "the saved longitudinal MSM projection does not declare known design and projection "
        "weights.",
        alternative=(
            "Refit the original MSM with fixed functions declared known to restore inference."
        ),
    ),
)


@dataclass(frozen=True)
class Cell:
    """One column of the parameter grid: a regimen, and the horizon it is reported at.

    On an end-of-study fit the horizon is ``T`` for every cell and the grid is the
    regimens.  A cell is *not* a cause: causes are separate estimands with separate
    projections, and they share every nuisance fit rather than a coefficient vector.
    """

    label: str
    horizon: int


@dataclass(frozen=True)
class RegimenMSM:
    r"""A working model over regimens, evaluated on the data.

    Arrays only, no callables -- the rule :class:`cleverly.msm.MSMSet` follows, and for
    the first of its two reasons: the design is evaluated once, where the fit begins, so
    that every node of the pass and every quantity read off the result agree on
    what the working model is by construction rather than by re-running the user's
    function and hoping it is deterministic.

    Deliberately **not** :class:`cleverly.msm.MSMSet`.  That class's second axis is the
    treatment arms and says so in its field name, its docstring and its accessors; this
    one's is the cells of a regimen grid, keyed by label and horizon rather than by a
    float code, and its constructor reads a :class:`~cleverly.data.CausalData` throughout.
    What the two share is the rank rule, which lives in
    :func:`cleverly.msm.check_projection_rank` so that it cannot drift.

    Parameters
    ----------
    terms : tuple of str
        One name per coefficient, in column order.
    design : ndarray
        ``(n, C, p)``: ``design[i, k, :]`` is :math:`\varphi(c_k, V_i)`.
    weights : ndarray
        ``(n, C)``: ``weights[i, k]`` is :math:`h(c_k, V_i)` -- the *working model's*
        weight, never the observation weights.
    cells : tuple of Cell
        What the second axis is keyed by, in its order.
    link : str
        The declared link, by name.  A string rather than a :class:`cleverly.msm.Link`,
        keeping this object arrays-and-scalars as its point-treatment sibling is.
    functions_kind : {"known", "estimated"} or None
        ``"known"`` only when :func:`evaluate_regimen_msm` checked the source MSM's
        design and projection-weight declarations. ``None`` on a manually built
        projection, whose evaluated arrays cannot prove those declarations.
    """

    terms: tuple[str, ...]
    design: FloatArray
    weights: FloatArray
    cells: tuple[Cell, ...]
    link: str = "identity"
    functions_kind: FunctionKind | None = None

    def __post_init__(self) -> None:
        link_for(str(self.link))
        design = np.asarray(self.design, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        if design.ndim != 3 or design.shape[1] != len(self.cells):
            raise DataError(
                f"the working model's design must have shape (n, {len(self.cells)}, p) ("
                f"rows, regimen-horizon cells, terms), got {design.shape}"
            )
        if design.shape[2] != len(self.terms):
            raise DataError(
                f"the design has {design.shape[2]} column(s) but {len(self.terms)} term "
                f"name(s) {list(self.terms)}"
            )
        if weights.shape != design.shape[:2]:
            raise DataError(
                f"the working model's weights must have shape {design.shape[:2]}; "
                f"got {weights.shape}"
            )
        if not np.all(np.isfinite(design)):
            raise DataError("the working model's design contains a non-finite value")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise DataError(
                "the working model's weights must be finite and non-negative; h(a-bar, V) "
                "is a weight in a projection, not a signed contrast"
            )
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "weights", weights)
        check_projection_rank(self.gram, self.terms, axis="regimens")

    # ------------------------------------------------------------------ access

    @property
    def n(self) -> int:
        return int(self.design.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.design.shape[1])

    @property
    def n_terms(self) -> int:
        return len(self.terms)

    @property
    def labels(self) -> tuple[str, ...]:
        """The regimen label of each cell, in column order."""
        return tuple(cell.label for cell in self.cells)

    @property
    def gram(self) -> FloatArray:
        r"""``(p, p)`` weighted Gram matrix :math:`P_n \sum_c h\,\varphi\varphi^\top`.

        Here for the rank check only, exactly as :attr:`cleverly.msm.MSMSet.gram` is: the
        matrix the estimate inverts is built inside :func:`cleverly.msm.solve_projection`
        and carries the observation weights and, under a link, :math:`dm/d\eta`.
        """
        return np.einsum(
            "ikp,ikq,ik->pq", self.design, self.design, self.weights, optimize=True
        ) / max(self.n, 1)

    @property
    def weighted_design(self) -> FloatArray:
        r""":math:`h\,\varphi`, the ``(n, C, p)`` numerator of the curve's covariate.

        The same array under every link, because the projection's estimating equation
        weights the residual by :math:`h\varphi` alone (:mod:`cleverly.msm`).
        """
        return np.asarray(self.design * self.weights[:, :, None], dtype=float)

    @property
    def fluctuation_design(self) -> FloatArray:
        r""":math:`\varphi`, the loss-weighted fluctuation's design.

        The projection weight :math:`h` and cumulative inverse probability live in the
        loss weight, following ``ltmle::UpdateQ``.  :attr:`weighted_design` keeps them in
        the EIF numerator; keeping the two arrays named separately prevents the
        algebraically equivalent score from being mistaken for the same submodel path.
        """
        return np.asarray(self.design, dtype=float)

    def fitted(self, beta: FloatArray) -> FloatArray:
        """``(n, C)`` fitted means :math:`m(c, V; \\beta)`."""
        spec = link_for(str(self.link))
        return np.asarray(spec.inverse(np.einsum("ikp,p->ik", self.design, beta)), dtype=float)


def refuse_evaluated_msm_functions(model: RegimenMSM | None) -> None:
    """Refuse replay or inference without provenance for the MSM's source functions.

    A result stores evaluated arrays rather than the design and weight callables. Only the
    evaluation site can assert that their declarations passed. A model built without that
    assertion must be refitted from its original MSM.

    Parameters
    ----------
    model : RegimenMSM or None
        The evaluated model retained by a longitudinal result, or ``None`` if the fit
        reported regimen means instead of a working-model projection.

    Raises
    ------
    CapabilityError
        If a projection has no proof that its source functions were declared known.
    DataError
        If the saved declaration has a value outside the three supported states.
    """
    if model is not None:
        _EVALUATED_FUNCTIONS_DECLARATION.refuse(getattr(model, "functions_kind", None))


# ------------------------------------------------------------------ evaluation


def evaluate_regimen_msm(
    msm: MSM,
    data: LongitudinalData,
    plans: Sequence[Plan],
    horizons: Sequence[int],
) -> RegimenMSM:
    """Evaluate ``msm``'s design and weights at every ``(regimen, horizon)`` cell.

    The design is handed the regimen's **label** -- the caller's own key, not an internal
    code -- the horizon, and the baseline covariates in the backend the data arrived in.
    That the frame stops at the baseline is the estimand's own statement rather than a
    convenience; :meth:`~cleverly.longitudinal.LongitudinalData.baseline_frame` says why.

    It runs :func:`~cleverly.msm.refuse_msm_functions` before it calls the design or the
    weight, because a modified model can reach it directly with a declaration this
    version refuses.

    Parameters
    ----------
    msm : MSM
        The declared working model, with a design that takes
        ``(regimen_label, horizon, baseline_frame)``.
    data : LongitudinalData
        Validated panel data, which supplies the baseline covariates.
    plans : sequence of Plan
        The declared regimens, in cell order.
    horizons : sequence of int
        The horizons the cells cross the regimens with.

    Returns
    -------
    RegimenMSM
        The design and the weights at every ``(regimen, horizon)`` cell, as arrays.

    Raises
    ------
    CapabilityError
        If :func:`~cleverly.msm.refuse_msm_functions` refuses a declaration of ``msm``.
    DataError
        If a declaration is not one of the three states, if ``msm`` came from
        :meth:`MSM.linear <cleverly.msm.MSM.linear>`, or if the design or the weights do not
        fit the data.
    """
    refuse_msm_functions(msm)
    if msm.from_linear:
        raise DataError(
            "MSM.linear reads the label it is handed as a dose to interpolate between, "
            "which a treatment arm can be and a regimen cannot: a plan is a sequence of "
            "decisions, and no arithmetic on its name is a summary of it. Pass design= "
            "with design_kind='known' and code the grid yourself, e.g. design=lambda label, "
            "horizon, w: np.column_stack([np.ones(len(w)), np.full(len(w), "
            "duration[label])]), so that what the coefficient is per unit of is written "
            "down."
        )
    _check_support(link_for(str(msm.link)), data)
    frame = data.baseline_frame()
    cells = tuple(Cell(plan.label, int(horizon)) for horizon in horizons for plan in plans)
    designs = [_cell_design(msm, cell, frame, data.n) for cell in cells]
    weights = [_cell_weights(msm, cell, frame, data.n) for cell in cells]
    return RegimenMSM(
        msm.terms,
        np.stack(designs, axis=1),
        np.column_stack(weights),
        cells,
        msm.link,
        functions_kind="known",
    )


def _call(function: Any, cell: Cell, frame: Any, *, what: str) -> Any:
    """Call a user design or weight function, naming the signature if it has the old one."""
    from ..learners._keeping import inside_learner

    try:
        # A working model's own fits are part of its declaration: they keep nothing.
        with inside_learner():
            return function(cell.label, cell.horizon, frame)
    except TypeError as error:
        shape = "(n, p)" if what == "design" else "(n,)"
        raise DataError(
            f"a working model's {what} over regimens takes three arguments: "
            f"(regimen_label, horizon, baseline_frame) -> {shape}"
            ", rather than the (arm_label, covariate_frame) pair a working model over "
            "arms takes. The horizon is inside the design so that a coefficient can be a "
            "trend across horizons; on an end-of-study fit it is the last node and may be "
            f"ignored. Called for regimen {cell.label!r} at horizon {cell.horizon}."
        ) from error


def _cell_design(msm: MSM, cell: Cell, frame: Any, n: int) -> FloatArray:
    values = np.asarray(_as_float(_call(msm.design, cell, frame, what="design")), dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or values.shape[0] != n:
        raise DataError(
            f"the working model's design returned {values.shape} for regimen "
            f"{cell.label!r} at horizon {cell.horizon}; it must return (n, p) = "
            f"({n}, {len(msm.terms)})"
        )
    if values.shape[1] != len(msm.terms):
        raise DataError(
            f"the working model's design returned {values.shape[1]} column(s) for regimen "
            f"{cell.label!r} at horizon {cell.horizon} but names {len(msm.terms)} term(s) "
            f"{list(msm.terms)}"
        )
    return values


def _cell_weights(msm: MSM, cell: Cell, frame: Any, n: int) -> FloatArray:
    if msm.weights is None:
        return np.ones(n)
    values = np.asarray(
        _as_float(_call(msm.weights, cell, frame, what="weights")), dtype=float
    ).reshape(-1)
    if values.shape[0] != n:
        raise DataError(
            f"the working model's weights returned {values.shape[0]} value(s) for regimen "
            f"{cell.label!r} at horizon {cell.horizon}; it must return one per row ({n})"
        )
    return values


def _as_float(values: Any) -> Any:
    """Whatever backend's column or frame a user function returned, as an array."""
    if hasattr(values, "to_numpy"):
        return values.to_numpy()
    return np.asarray(values)


def _check_support(link: Link, data: LongitudinalData) -> None:
    """Refuse a link whose mean function cannot reach the outcome being modelled.

    Checked against the observed outcome rather than against the predictions, and against
    the *event* indicators on a survival fit, where the parameter is a cumulative
    incidence and so lives in ``[0, 1]`` whatever the link.  A repeated outcome is checked
    over every node's observed values.  The reasoning is
    :func:`cleverly.msm._check_support`'s.
    """
    if link.support is None or data.is_survival:
        return
    # Every horizon's observed values on a repeated outcome: one working model spans the
    # curve, so the link must reach every node's outcome, not only the last one's.
    observed = data.observed_outcomes()
    observed = observed[np.isfinite(observed)]
    if observed.size == 0:  # pragma: no cover - an all-missing outcome fails much earlier
        return
    low, high = float(np.min(observed)), float(np.max(observed))
    name = "/".join(data.repeated_names) if data.is_repeated else data.outcome_name
    if link.support == "nonnegative" and low < 0.0:
        raise DataError(
            f"link={link.name!r} models the counterfactual mean as exp(beta' phi), which "
            f"is positive, and {name} takes the value {low:g}. A log-link "
            "working model needs a non-negative outcome: a risk, a count or a rate. Use "
            "link='identity' for an outcome that can be negative."
        )
    if link.support == "unit" and (low < 0.0 or high > 1.0):
        raise DataError(
            f"link='logit' models the counterfactual mean as a probability, and "
            f"{name} ranges over [{low:g}, {high:g}]. A logit working model "
            "needs an outcome in [0, 1]: a binary outcome or a proportion. Note that "
            "the projection is solved on the outcome's own scale, so that its "
            "coefficients are reported in the units they were declared in."
        )


# ------------------------------------------------------------------ the fit


@dataclass(frozen=True)
class MSMRegimenFit:
    """One cause's working-model coefficients, and everything they were built from.

    ``beta`` and ``influence_curves`` are on the **raw** outcome scale already, unlike
    :attr:`~cleverly.longitudinal.RegimenFit.psi_scaled`: a coefficient vector has no
    single scale to map back with, so the projection is solved unscaled and the estimate
    layer above must not unscale it a second time.
    """

    model: RegimenMSM
    cause: str | None
    beta: FloatArray
    influence_curves: FloatArray
    projection: ProjectionFit
    #: Per cell, keyed as :attr:`RegimenMSM.cells` is, so that ``diagnostics()`` can
    #: report the leverage and the risk set a regimen actually had.
    fits: tuple[RegimenFit, ...]
    #: One per node, deepest first, each shared by every cell live at that node.
    nodes: tuple[Fluctuation, ...]
    #: The ``(n, C, p)`` design the pass fluctuated along, in sample and cross-fitted alike:
    #: :attr:`RegimenMSM.fluctuation_design`, under every link.
    fluctuation_design: FloatArray
    #: The walk record of a ``survival_model="hazard"`` fit, which targets the coefficient
    #: scores on the hazards and has no node fluctuation; ``None`` on the recursion.
    hazard: HazardFit | None = None
    #: With ``keep_first``, the ``(K, n, C)`` untargeted first-node value of each outer fold's
    #: models on every row, on the outcome's own scale: fold ``k``'s entry is a function of
    #: fold ``k``'s training rows alone.  ``None`` in sample and without ``keep_first``.
    fold_first: FloatArray | None = None
    #: The curves with the leverage correction of the coefficients, and what decides each one.
    #: ``influence_curves`` holds the first-order curves, which a cluster jackknife
    #: and a replicate refit read.
    corrected: Corrected | None = None
    #: The first column of ``corrected`` that is this cause's: the causes of a hazard fit share
    #: one record, because one walk targets the coefficients of all of them.
    corrected_from: int = 0
    #: ``(p,)`` how far an error of the outcome model in treatment histories that no unit has can
    #: move each coefficient (:mod:`cleverly.longitudinal.unseen_history`).  ``None`` when no
    #: regimen of the model draws its treatment.
    unseen_shifts: FloatArray | None = None

    @property
    def converged(self) -> bool:
        targeted = all(node.converged for node in self.nodes)
        if self.hazard is not None:
            targeted = targeted and self.hazard.converged
        return targeted and self.projection.converged

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The working model's link, its cells, and the coefficient of each term.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds what the coefficients summarize.

        Returns
        -------
        Summary
            The summary. The result's ``summary()`` gives each coefficient's interval.
        """
        from ._record_summary import msm_fit_summary

        return msm_fit_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._record_summary import msm_fit_repr

        return msm_fit_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


def fit_regimens_msm(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    model: RegimenMSM,
    *,
    cause: str | None = None,
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    alpha: float | str = "auto",
    max_iter: int = 20,
    tol: float = 1e-10,
    n_jobs: int = 1,
    warn: bool = True,
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    keep_first: bool = False,
) -> MSMRegimenFit:
    r"""Target every declared cell against one working model, and project.

    The recursion is **lockstep**: outer loop over the nodes, inner loop over the cells
    live at that node, then a single fluctuation over the cells stacked, then every cell
    carried forward together.  Pooling is not an optimisation -- it is what gives the
    design its rank.  With no effect modifier a cell's :math:`p` columns are constant
    down the rows and the :math:`p` score equations collapse to one; stacking cells with
    distinct :math:`\varphi` is what separates them again.  As in
    ``ltmle::UpdateQ``, cumulative inverse probability and projection weights multiply
    the loss while :math:`\varphi` defines the submodel direction.  That direction is free
    of :math:`\beta` under every link, so the pass runs once and the projection is read off
    its first node (:mod:`cleverly.msm`).

    **Above one fold the update is pooled.**  Each outer fold runs the untargeted recursion of every
    cell on its training rows
    (:func:`~cleverly.longitudinal.sequential.untargeted_fold_recursions`), the construction the
    per-regimen cross-fit uses (Díaz, Williams, Hoffman and Schenck 2023, Section 5.2, Steps 1-4).
    The held-out predictions are stitched into one out-of-fold initial estimate per node and cell.
    The lockstep pass then runs over those stitched predictions: one stacked fluctuation per node
    over every follower of every live cell, with the out-of-fold cumulative mechanism in the loss
    weight.  No fold solves a fluctuation and no fold computes a :math:`\beta`.  A saturated working
    model therefore reproduces the cross-fitted per-regimen report, as it reproduces the single-fold
    one, which ``tests/e2e/test_ltmle_msm.py`` pins at both fold counts.

    **A declared stopping rule** (``stopping="scaled_var"`` or ``"sample_size"``) judges each
    node's stacked solve.  The stacked rows are ``C`` copies of the panel, so the unit of a
    stacked row is still its subject (its cluster, when the data declare one), and a threshold
    counts each subject once.  Counting the copies as separate units would shrink the threshold
    by ``sqrt(C)``.  The score columns are contrasts of the cells in this sense, so the
    threshold has no a priori bound as a coefficient's standard error.  The rule is asked of
    every combination of the terms (:func:`~cleverly.fluctuation._score.joint_rule_ratio`).

    **A step bound** (``step_bound=``) bounds each node's stacked iteration by the constrained
    step, whose direction and length are read in a basis built from the node's own design
    (:class:`~cleverly.fluctuation._basis.FreeBasis`), as for a point working model.
    ``step_search`` chooses whether the step searches its length.

    **A best iterate** (``iterate="best"``) reports, at each node, the iterate of the stacked
    walk whose score over the working-model terms has the smallest norm in that basis.

    **``keep_first``** keeps, above one fold, each fold's untargeted first-node value of every
    cell on every row (:attr:`MSMRegimenFit.fold_first`).  It changes no other output.
    """
    plan_of = {plan.label: plan for plan in plans}
    missing = sorted({cell.label for cell in model.cells} - set(plan_of))
    if missing:  # pragma: no cover - LTMLE.fit builds the cells from these very plans
        raise DataError(f"the working model names regimens the fit did not declare: {missing}")
    cumulative_pairs = {
        plan.label: mechanism.cumulative_with_unbounded(data, plan, g_bounds) for plan in plans
    }
    cumulative_unbounded = {label: pair[0] for label, pair in cumulative_pairs.items()}
    # Above one fold these are the out-of-fold prefixes, and they are the only mechanism
    # any clever covariate divides by, as on a per-regimen cross-fitted fit.
    cumulative = {label: pair[1] for label, pair in cumulative_pairs.items()}
    # Once per regimen, not once per node.
    masks = {plan.label: plan.masks(data) for plan in plans}
    # ``None`` for a plan without a policy node, whose loss weight is the deterministic one.
    numerators = {plan.label: plan.cumulative_numerator(data) for plan in plans}
    weights = np.asarray(data.weights, dtype=float)
    # The subject of each row, which the stacked copies of the panel share.  Built once; a
    # node stacks as many copies as it has live cells.
    subject = np.arange(data.n) if data.cluster is None else np.asarray(data.cluster)

    def backward_pass(
        node_inputs: Callable[[int, int, FloatArray], NodeInputs],
        regression_target: Callable[[int, int], FloatArray | None],
    ) -> tuple[list[list[SequentialStep]], list[Fluctuation]]:
        """One lockstep pass over the nodes ``node_inputs`` supplies."""
        fluctuation_design = model.fluctuation_design
        carried = [seed_carried(data, scaler, horizon=cell.horizon) for cell in model.cells]
        steps: list[list[SequentialStep]] = [[] for _ in model.cells]
        nodes: list[Fluctuation] = []
        for time in range(max(cell.horizon for cell in model.cells), 0, -1):
            live = [k for k, cell in enumerate(model.cells) if cell.horizon >= time]
            prepared = {k: node_inputs(k, time, carried[k]) for k in live}
            # A cell whose followers all hold 0 or all hold 1, such as a node with no event,
            # has that value as its regression.  The pooled logistic fluctuation would first
            # move it into its bounds, so such a cell is refused.
            # Keep all fitted rows here. Extending this pooled refusal to a cell
            # constant only on positive mass would also discard estimable coefficients
            # of other cells, including the reference intercept.
            pinned = sorted(
                {
                    model.cells[k].label
                    for k in live
                    if constant_target(prepared[k].pseudo_outcome, prepared[k].fitted_on)
                    is not None
                }
            )
            if pinned:
                raise CapabilityError(
                    f"every follower of regimen(s) {pinned} holds one outcome value, 0 or 1, at "
                    f"time {time}, such as a node with no event. A per-regimen fit reads that "
                    "node's regression as the value and does not fluctuate it, but the "
                    "pooled working-model fluctuation would move the value into its bounds.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=(
                        "Fit without msm=, or report horizons at which the followers of every "
                        "regimen hold both outcome values."
                    ),
                )
            initial = np.concatenate([prepared[k].initial for k in live])
            stacked_design = np.concatenate([fluctuation_design[:, k, :] for k in live])
            initial_arms, design_arms = _stacked_arms(
                [prepared[k] for k in live], initial, stacked_design
            )
            floors = [
                node_floor(
                    alpha,
                    prepared[k],
                    weights,
                    plan_of[model.cells[k].label].drawn_probability(data),
                    rows=model.weights[:, k] > 0.0,
                    levels=design_levels(fluctuation_design[:, k, :]),
                )
                for k in live
            ]
            with phase("fluctuation"):
                fluctuation = solve_fluctuation(
                    np.concatenate([prepared[k].pseudo_outcome for k in live]),
                    InitialFit(initial, initial_arms),
                    Submodel(
                        stacked_design,
                        design_arms,
                        tuple(f"epsilon[{term}, t={time}]" for term in model.terms),
                        "sequential",
                        # The columns are the terms of the basis the user codes.
                        free_basis=True,
                    ),
                    np.concatenate(
                        [weights * model.weights[:, k] * prepared[k].counterfactual for k in live]
                    ),
                    # ``fitted_on``: the set the score is taken over, and the same mask
                    # ``fit_regimen`` passes.  Note what this is *not* -- a guard on
                    # which rows reach the estimating equation.  The loss weight above
                    # is nonzero on every at-risk row, so the same mask is material:
                    # only followers enter the score, exactly as in the per-regimen
                    # update and ltmle::UpdateQ.  Cross-fitted or not, it is every
                    # follower of every live cell.
                    np.concatenate([prepared[k].fitted_on for k in live]),
                    # One stacked solve, so one interval: the smallest over the live cells.
                    floor=combined_floor(
                        floors,
                        [int(np.sum(prepared[k].fitted_on)) for k in live],
                        [prepared[k].initial[prepared[k].fitted_on] for k in live],
                    ),
                    max_iter=max_iter,
                    tol=tol,
                    warn=warn,
                    stopping=stopping,
                    stop=(
                        None
                        if stopping == "relative"
                        else StopContext(
                            np.tile(subject, len(live)),
                            scaler.range,
                            positive_rows(np.tile(weights, len(live))),
                        )
                    ),
                    step_bound=step_bound,
                    step_search=step_search,
                    iterate=iterate,
                )
            targeted = np.split(fluctuation.targeted.arms[_REGIMEN_ARM], len(live))
            for position, k in enumerate(live):
                node = prepared[k]
                by_arm, marginal = _cell_policy(fluctuation, node, position, len(live))
                probes = (
                    None
                    if node.probes is None
                    else np.column_stack(
                        [
                            np.split(fluctuation.targeted.arms[key], len(live))[position]
                            for key in _probe_arms(node.probes.shape[1])
                        ]
                    )
                )
                step = SequentialStep(
                    time=time,
                    trained_on=node.trained_on,
                    at_risk=node.at_risk,
                    pseudo_outcome=node.pseudo_outcome,
                    initial=node.initial,
                    targeted=targeted[position],
                    clever=node.clever,
                    fluctuation=fluctuation,
                    learner_diagnostics=node.learner_diagnostics,
                    regression_target=regression_target(k, time),
                    marginal=marginal,
                    targeted_by_arm=by_arm,
                    initial_by_arm=node.initial_by_arm,
                    probes=probes,
                )
                steps[k].append(step)
                carried[k] = np.where(node.at_risk, step.value, _FILLER)
            nodes.append(fluctuation)
        for cell_steps in steps:
            cell_steps.reverse()
        return steps, nodes

    if folds.is_single:

        def in_sample(k: int, time: int, carried: FloatArray) -> NodeInputs:
            label = model.cells[k].label
            return prepare_node(
                data,
                plan_of[label],
                cumulative[label],
                carried,
                time,
                model.cells[k].horizon,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                folds=folds,
                cause=cause,
                masks=masks[label],
                numerator=numerators[label],
                n_jobs=n_jobs,
            )

        steps, node_fits = backward_pass(in_sample, lambda k, time: None)

    else:
        stitched = untargeted_fold_recursions(
            data,
            [
                FoldRecursionCell(
                    plan_of[cell.label], masks[cell.label], cell.horizon, keep_first=keep_first
                )
                for cell in model.cells
            ],
            folds=folds,
            scaler=scaler,
            cause=cause,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            n_jobs=n_jobs,
        )

        def pooled(k: int, time: int, carried: FloatArray) -> NodeInputs:
            label = model.cells[k].label
            return pooled_node_inputs(
                data,
                plan_of[label],
                stitched[k],
                masks[label],
                cumulative[label],
                numerators[label],
                carried,
                time,
                cause,
            )

        steps, node_fits = backward_pass(
            pooled, lambda k, time: stitched[k].regression_target[time]
        )

    fold_first = None
    if keep_first and not folds.is_single:
        fold_first = np.stack(
            [scaler.unscale_levels(np.asarray(cell.fold_first)) for cell in stitched], axis=-1
        )
    projection = _project(data, model, steps, scaler)
    tuned = _tuning_terms(data, model, plan_of, steps)
    influence = _influence(
        data, model, steps, scaler, projection, projection.beta, _tuner_matrix(data, tuned)
    )
    fits = tuple(
        _cell_fit(
            data,
            model,
            steps,
            cause,
            cumulative_unbounded,
            cumulative,
            numerators,
            plan_of,
            k,
            tuned[k],
        )
        for k in range(model.n_cells)
    )
    corrected = correct_working_model(
        [
            *node_pieces(data, model, steps, scaler),
            _projection_piece(data, model, projection, _raw_first(steps, scaler)),
        ],
        projection.jacobian,
        data,
        fixed=_tuner_curve(model, projection, scaler.unscale_influence(_tuner_matrix(data, tuned))),
        unread=read_constant_cells(data, model, fits),
        outcomes=outcome_rows(data, model, fits, scaler),
        cross_fitted=not folds.is_single,
    )
    return MSMRegimenFit(
        model=model,
        cause=cause,
        beta=projection.beta,
        influence_curves=influence,
        corrected=corrected,
        projection=projection,
        fits=fits,
        nodes=tuple(node_fits),
        fluctuation_design=model.fluctuation_design,
        fold_first=fold_first,
    )


def _stacked_arms(
    nodes: Sequence[NodeInputs], initial: FloatArray, design: FloatArray
) -> tuple[dict[float, FloatArray], dict[float, FloatArray]]:
    """The stacked fluctuation's arms: the observed key, and one key per policy level.

    Without a live policy cell this is ``{_REGIMEN_ARM: ...}`` alone, the solve every
    deterministic working model has always run.  With one, key :func:`_policy_arm` of level
    ``j`` stacks each policy cell's per-arm prediction at ``j``.  A cell without a policy node
    at this node stacks its observed-arm prediction under that key, which no reader takes.
    Every key travels along the stacked design, so each block moves along its own cell's
    rows of it, by the steps the observed key takes.  The score reads the observed key only,
    so the extra keys change no coefficient.

    Parameters
    ----------
    nodes : sequence of NodeInputs
        The live cells' node inputs, in stacking order.
    initial : FloatArray
        The stacked observed-arm initial predictions.
    design : FloatArray
        The stacked fluctuation design.

    Returns
    -------
    tuple of dict
        The initial fit's arms and the submodel's arms, keyed alike.
    """
    initial_arms = {_REGIMEN_ARM: initial}
    design_arms = {_REGIMEN_ARM: design}
    widths = {node.initial_by_arm.shape[1] for node in nodes if node.initial_by_arm is not None}
    for code in range(max(widths, default=0)):
        initial_arms[_policy_arm(code)] = np.concatenate(
            [
                # A cell whose node carries fewer columns -- a continuous policy carries one
                # per randomizer value, a categorical one one per level -- stacks its
                # observed-arm prediction under the extra key, which no reader takes.
                node.initial
                if node.initial_by_arm is None or code >= node.initial_by_arm.shape[1]
                else node.initial_by_arm[:, code]
                for node in nodes
            ]
        )
        design_arms[_policy_arm(code)] = design
    if any(node.probes is not None for node in nodes):
        # A tuned node's boundary and last-moved-dose probes move by the coefficient of
        # their own cell's block, as its observed-arm prediction does.  A cell without
        # probes stacks its observed-arm prediction, which no reader takes.
        width = max(node.probes.shape[1] for node in nodes if node.probes is not None)
        for position, key in enumerate(_probe_arms(width)):
            initial_arms[key] = np.concatenate(
                [
                    node.initial
                    if node.probes is None or position >= node.probes.shape[1]
                    else node.probes[:, position]
                    for node in nodes
                ]
            )
            design_arms[key] = design
    return initial_arms, design_arms


def _cell_policy(
    fluctuation: Fluctuation, node: NodeInputs, position: int, live: int
) -> tuple[FloatArray | None, FloatArray | None]:
    """One live cell's targeted per-arm predictions and their policy-weighted mean.

    ``(None, None)`` for a cell without a policy node at this node.

    Parameters
    ----------
    fluctuation : Fluctuation
        The stacked solve of the node.
    node : NodeInputs
        The cell's node inputs.
    position : int
        The cell's block in the stacking order.
    live : int
        How many cells are stacked.

    Returns
    -------
    tuple
        ``(n, K_t)`` targeted per-arm predictions and the marginal, filled with ``0.5`` off
        the cell's at-risk rows, or ``(None, None)``.
    """
    if node.policy is None:
        return None, None
    by_arm = np.column_stack(
        [
            np.split(fluctuation.targeted.arms[_policy_arm(code)], live)[position]
            for code in range(node.policy.shape[1])
        ]
    )
    return by_arm, np.where(node.at_risk, _carried(node.policy, by_arm), _FILLER)


def _raw_first(steps: Sequence[Sequence[SequentialStep]], scaler: OutcomeScaler) -> FloatArray:
    r"""``(n, C)`` targeted :math:`\bar Q^*_1`, on the outcome's own scale.

    The projection is solved unscaled for the reason
    :func:`cleverly.inference.influence.msm_coefficients` gives: a coefficient vector has
    no single :class:`~cleverly.inference.Scale` to map back with, and under a link
    :math:`m` is a probability rather than a scaled outcome besides.
    """
    return scaler.unscale_levels(np.column_stack([cell[0].value for cell in steps]))


def _project(
    data: LongitudinalData,
    model: RegimenMSM,
    steps: Sequence[Sequence[SequentialStep]],
    scaler: OutcomeScaler,
) -> ProjectionFit:
    """The working model's coefficients, from :func:`cleverly.msm.solve_projection`.

    The very solver the arm-indexed working model uses, with its arm axis read as the
    cell axis: nothing in it is about arms, and keeping one implementation is what makes
    the oracle that checks the point-treatment projection evidence about this one too.
    """
    return solve_projection(
        model.design,
        model.weights,
        _raw_first(steps, scaler),
        data.weights,
        str(model.link),
    )


def _tuning_terms(
    data: LongitudinalData,
    model: RegimenMSM,
    plan_of: dict[str, Plan],
    steps: Sequence[Sequence[SequentialStep]],
) -> list[tuple[FloatArray | None, tuple[FloatArray, ...]]]:
    r"""Each cell's weighted tuner term and derivatives, ``(None, ())`` without a tuned cap.

    Cell :math:`c` estimates :math:`\Phi_c(P, \theta_c(P))` when it declares a
    population-target tuned cap, so its curve gains
    :math:`w \sum_t \partial_t\Phi_c' \mathrm{IF}_t`
    (:func:`~cleverly.longitudinal.sequential.tuning_term`).  The projection's estimating
    equation is stacked over the cells, so its curve is linear in each cell's curve, and
    the term enters the bracket cell by cell.
    """
    return [tuning_term(data, plan_of[cell.label], steps[k]) for k, cell in enumerate(model.cells)]


def _tuner_matrix(
    data: LongitudinalData, terms: Sequence[tuple[FloatArray | None, tuple[FloatArray, ...]]]
) -> FloatArray:
    """``(n, C)`` weighted tuner terms, zero for a cell with no tuned cap."""
    return np.column_stack([np.zeros(data.n) if term is None else term for term, _ in terms])


def cell_terms(
    data: LongitudinalData,
    steps: Sequence[Sequence[SequentialStep]],
    scaler: OutcomeScaler,
) -> tuple[FloatArray, FloatArray]:
    r"""Each cell's targeted first-node value and its summed residual terms, unscaled.

    The two per-cell pieces of every curve built on the pooled pass: the ``(n, C)`` targeted
    :math:`\bar Q^{*c}_1` on the outcome's own scale, and the ``(n, C)`` sums
    :math:`\sum_s h^c_s (Z^c_s - \bar Q^{*c}_s)` of each cell's residuals, each weighted by
    its node's clever covariate and carried to the outcome scale by ``scaler.range``.  Neither
    holds the observation weights or the working model's weight: :func:`_influence` multiplies
    them in, and so does a caller that assembles another curve from the same cells
    (:class:`~cleverly.longitudinal.BlipProjection`).

    Node :math:`s`'s residual is weighted by the indicators and the probabilities **through
    node** :math:`s`: :math:`\bar Q^c_s` is the regression given the past through
    :math:`A_s, C_s`, so the residual has mean zero given that past and the weight stops there.

    Parameters
    ----------
    data : LongitudinalData
        The panel the pass ran on.
    steps : sequence of sequence of SequentialStep
        Per cell, the pass's steps, first node first.
    scaler : OutcomeScaler
        The fit's outcome transformation.

    Returns
    -------
    tuple of FloatArray
        The targeted first-node values and the residual sums, each ``(n, C)``.
    """
    raw = _raw_first(steps, scaler)
    residual = np.column_stack(
        [
            scaler.unscale_influence(
                sum(
                    (step.clever * (step.pseudo_outcome - step.targeted) for step in cell),
                    start=np.zeros(data.n),
                )
            )
            for cell in steps
        ]
    )
    return raw, residual


def _influence(
    data: LongitudinalData,
    model: RegimenMSM,
    steps: Sequence[Sequence[SequentialStep]],
    scaler: OutcomeScaler,
    projection: ProjectionFit,
    beta: FloatArray,
    tuner_terms: FloatArray,
) -> FloatArray:
    r"""``(n, p)`` efficient influence curve of :math:`\hat\beta`.

    .. math::

        D^*_\beta = M^{-1} \sum_c h\,\varphi
            \Big[ \sum_t h^c_t (Z^c_t - \bar Q^{*c}_t) + \bar Q^{*c}_1 - m(c, V; \beta) \Big]

    The bracket is the per-cell curve *uncentred*: :math:`m` stands where the plug-in
    mean would stand in :func:`fit_regimen`'s, because what this is a curve *for* is the
    coefficient and not the cell.
    :math:`M = P_n \sum_c h\,(dm/d\eta)\,\varphi\varphi^\top` is the matrix
    :func:`~cleverly.msm.solve_projection` already returned, so it is read from there
    rather than recomputed.  This is Petersen et al. (2014), Appendix B, Corollary 1, with
    :math:`c(Q) = M`.  The appendix prints each residual's weight one node late, as
    :math:`I(\bar A(k))/g_{0:k}`; the code weights node :math:`t`'s residual by the indicators
    and probabilities through node :math:`t` (:func:`cell_terms`), which is Section 3.5's
    :math:`I(\bar A(k-1))/g_{0:k-1}` in that paper's indexing.

    The observation weights multiply the whole bracket row-wise, after :math:`m` has been
    subtracted, exactly as :func:`fit_regimen` multiplies after subtracting ``psi``.  The
    working model's own :math:`h` is part of the EIF numerator and, at the targeting
    step, part of the loss weight.

    ``tuner_terms`` is each cell's already weighted tuner term (:func:`_tuning_terms`).  It
    enters beside the weighted bracket, on the outcome scale.
    """
    raw, residual = cell_terms(data, steps, scaler)
    bracket = residual + raw - model.fitted(beta)
    covariate = model.weighted_design
    contribution = np.einsum(
        "ikp,ik->ip",
        covariate,
        data.weights[:, None] * bracket + scaler.unscale_influence(tuner_terms),
    )
    return np.asarray(np.linalg.solve(projection.jacobian, contribution.T).T, dtype=float)


def _tuner_curve(
    model: RegimenMSM, projection: ProjectionFit, terms: FloatArray
) -> FloatArray | None:
    """The coefficients' curve of the cells' weighted tuner terms, which solve no equation."""
    if not np.any(terms):
        return None
    contribution = np.einsum("ikp,ik->ip", model.weighted_design, terms)
    return np.asarray(np.linalg.solve(projection.jacobian, contribution.T).T, dtype=float)


def _projection_piece(
    data: LongitudinalData, model: RegimenMSM, projection: ProjectionFit, means: FloatArray
) -> ScorePiece:
    """The projection residual of the cells' ``(n, C)`` means, on the outcome's own scale."""
    spec = link_for(str(model.link))
    fitted = model.fitted(projection.beta)
    return working_model_piece(
        model.design,
        model.weights,
        np.asarray(data.weights, dtype=float),
        lambda rows: np.asarray(spec.slope(fitted[rows]), dtype=float),
        means - fitted,
    )


def node_pieces(
    data: LongitudinalData,
    model: RegimenMSM,
    steps: Sequence[Sequence[SequentialStep]],
    scaler: OutcomeScaler,
) -> list[ScorePiece]:
    r"""One residual piece per node: the residuals of every cell live there, solved together.

    Node :math:`s`'s stacked fluctuation solves
    :math:`\sum_i \sum_c w_i h_{ic} H^c_{si} \varphi_{ic} (Z^c_{si} - \bar Q^{*c}_{si}) = 0`
    by moving each cell's logit along :math:`\varphi_{ic}`.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    model : RegimenMSM
        The evaluated working model.
    steps : sequence of sequence of SequentialStep
        Each cell's targeted nodes, the first node first.
    scaler : OutcomeScaler
        The outcome's scale.

    Returns
    -------
    list of ScorePiece
        One piece per node, each with the working model's terms as its scores.
    """
    weights = np.asarray(data.weights, dtype=float)
    pieces = []
    for time in range(1, max(cell.horizon for cell in model.cells) + 1):
        live = [k for k, cell in enumerate(model.cells) if cell.horizon >= time]
        nodes = [steps[k][time - 1] for k in live]
        targeted = np.column_stack([node.targeted for node in nodes])
        residual = scaler.unscale_influence(
            np.column_stack([node.pseudo_outcome for node in nodes]) - targeted
        )
        clever = np.column_stack([node.clever for node in nodes])
        score = np.asarray(weights[:, None] * model.weights[:, live] * clever, dtype=float)
        slope = np.clip(targeted * (1.0 - targeted), 1e-12, None)
        # A binary outcome has its model variance at the node that reads it. Every other
        # node reads a later node's mean.
        last = np.array([model.cells[k].horizon == time for k in live])
        binary = last & (data.family == "binomial")
        pieces.append(
            ScorePiece(
                model.design[:, live, :],
                score,
                slope,
                residual,
                pooled_covariance(
                    residual,
                    (score != 0.0).astype(float),
                    weights,
                    spread=np.where(binary, np.sqrt(slope), 1.0) if binary.any() else None,
                    unit=binary,
                ),
                np.eye(model.n_terms),
            )
        )
    return pieces


def cell_outcomes(
    data: LongitudinalData, fits: Sequence[RegimenFit]
) -> tuple[BoolArray, FloatArray]:
    """Which rows showed each cell its outcome, and that outcome.

    A row shows it at the last node it reaches in the cell's score: the horizon, or on a survival
    panel the node of its event.  A row that was censored or left the regimen first shows nothing.
    A competing event shows that the cell's own cause did not happen.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    fits : sequence of RegimenFit
        The fit of each cell, whose cause and horizon the outcome is read at.

    Returns
    -------
    tuple of (ndarray, ndarray)
        ``(n, C)`` booleans and the ``(n, C)`` outcomes, zero where not observed.
    """
    observed = np.zeros((data.n, len(fits)), dtype=bool)
    values = np.zeros((data.n, len(fits)))
    for k, fit in enumerate(fits):
        for node in fit.scored_nodes:
            ends = np.ones(data.n, dtype=bool)
            if node.time < fit.horizon:
                if not data.is_survival:
                    continue
                ends = data.event_by(node.time) > 0.0
            observed[:, k] |= node.trained_on & (node.clever != 0.0) & ends
        outcome = (
            data.event_by(fit.horizon, fit.cause)
            if data.is_survival
            else np.asarray(data.outcome_at(fit.horizon), dtype=float)
        )
        values[observed[:, k], k] = outcome[observed[:, k]]
    return observed, values


def read_constant_cells(
    data: LongitudinalData, model: RegimenMSM, fits: Sequence[RegimenFit]
) -> tuple[Unread, ...]:
    """:func:`~cleverly.inference._projection_leverage.constant_cells` of a working model.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    model : RegimenMSM
        The evaluated working model.
    fits : sequence of RegimenFit
        One fit per cell of ``model``, in cell order.
    """
    weights = model.weights * np.asarray(data.weights, dtype=float)[:, None]
    support = link_for(model.link).support
    limits = {"nonnegative": (0.0,), "unit": (0.0, 1.0)}.get(str(support), ())
    return constant_cells(model.design, weights, *cell_outcomes(data, fits), limits)


def silent_cell_parts(
    data: LongitudinalData, model: RegimenMSM, fits: Sequence[RegimenFit]
) -> FloatArray | None:
    """The part of each cell's design along directions that its outcome value alone reads.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    model : RegimenMSM
        The evaluated working model.
    fits : sequence of RegimenFit
        One fit per cell of ``model``, in cell order.

    Returns
    -------
    ndarray or None
        The ``(n, C, p)`` parts (:func:`~cleverly.inference._silent_outcomes.one_value_parts`), 0
        in a cell that shows no outcome, or ``None`` when no cell has one.
    """
    observed, values = cell_outcomes(data, fits)
    held = observed & (np.asarray(data.weights, dtype=float)[:, None] * model.weights > 0.0)
    parts = one_value_parts(model.design[held], values[held])
    if parts is None:
        return None
    out = np.zeros(model.design.shape)
    out[held] = parts
    return out


def outcome_rows(
    data: LongitudinalData, model: RegimenMSM, fits: Sequence[RegimenFit], scaler: OutcomeScaler
) -> tuple[OutcomeRows, ...]:
    r"""The rows that show each node of a working model their outcome.

    The entries of node :math:`t` are the rows with a nonzero clever weight there.  On a survival
    panel they are read over the cells whose horizon is not earlier, with the event of the fit's
    cause at the node as the outcome.  On another panel a node shows an outcome to the cells of
    that horizon alone.  A row's score is :math:`w_i \sum_c h_{ic} H^c_{it} \varphi_{ic}`.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container.
    model : RegimenMSM
        The evaluated working model.
    fits : sequence of RegimenFit
        One fit per cell of ``model``, in cell order.
    scaler : OutcomeScaler
        The outcome's scale.
    """
    weights = np.asarray(data.weights, dtype=float)
    silent = silent_cell_parts(data, model, fits)
    horizons = np.array([fit.horizon for fit in fits])
    blocks = []
    for time in range(1, int(horizons.max()) + 1):
        live = [
            k
            for k, last in enumerate(horizons.tolist())
            if last == time or (data.is_survival and last > time)
        ]
        if not live:
            continue
        nodes = [fits[k].scored_nodes[time - 1] for k in live]
        clever = np.column_stack([node.clever for node in nodes])
        read = (weights[:, None] * model.weights[:, live] > 0.0) & (clever != 0.0)
        read &= np.column_stack([node.trained_on for node in nodes])
        residual = np.column_stack(
            [
                scaler.unscale_influence(step.pseudo_outcome - step.targeted)
                for step in (fits[k].steps[time - 1] for k in live)
            ]
        )
        squares = np.where(read, residual, 0.0) ** 2
        entry = np.where(read, weights[:, None] * model.weights[:, live] * clever, 0.0)
        shows = horizons[live] == time
        if data.is_survival:
            outcome = np.asarray(data.event_by(time, fits[0].cause), dtype=float)
            # A row whose event of any cause comes first shows its outcome at that node.
            shows = shows | (np.asarray(data.event_by(time), dtype=float) > 0.0)[:, None]
        else:
            outcome = np.asarray(data.outcome_at(time), dtype=float)
        blocks.append(
            outcome_block(
                np.einsum("ic,icp->ip", entry, model.design[:, live]),
                weights * np.max(np.where(read, np.abs(clever), 0.0), axis=1),
                outcome,
                # A row that several cells read has the mean of their squares.
                np.sum(squares, axis=1) / np.maximum(np.sum(read, axis=1), 1),
                float(np.mean(squares[read])) if read.any() else 0.0,
                None
                if silent is None
                else np.einsum("ic,icp->ip", np.where(shows, entry, 0.0), silent[:, live]),
                read.any(axis=1),
            )
        )
    return tuple(blocks)


def _cell_fit(
    data: LongitudinalData,
    model: RegimenMSM,
    steps: Sequence[Sequence[SequentialStep]],
    cause: str | None,
    cumulative_unbounded: dict[str, FloatArray],
    cumulative: dict[str, FloatArray],
    numerators: dict[str, FloatArray | None],
    plan_of: dict[str, Plan],
    index: int,
    tuned: tuple[FloatArray | None, tuple[FloatArray, ...]],
) -> RegimenFit:
    """One cell's per-regimen fit, for the leverage and risk sets ``diagnostics()`` reports.

    Its ``psi_scaled`` is the plug-in mean the cell's own targeted predictions give, which
    is *not* what an MSM fit reports -- the report is the projection.  It is kept because
    the positivity diagnostics are about the regimen and are the same question whether or
    not a working model summarises it.
    """
    cell = model.cells[index]
    cell_steps = steps[index]
    psi = float(np.average(cell_steps[0].value, weights=data.weights))
    influence = cell_steps[0].value - psi
    for step in cell_steps:
        influence = influence + step.clever * (step.pseudo_outcome - step.targeted)
    return RegimenFit(
        regimen=plan_of[cell.label].regimen,
        psi_scaled=psi,
        influence_curve_scaled=data.weights * influence + (0.0 if tuned[0] is None else tuned[0]),
        horizon=cell.horizon,
        cause=cause,
        steps=tuple(cell_steps),
        cumulative_unbounded=cumulative_unbounded[cell.label],
        cumulative=cumulative[cell.label],
        assignment=np.asarray(plan_of[cell.label].values),
        obs_weights=np.asarray(data.weights, dtype=float),
        policy=plan_of[cell.label].policy,
        cumulative_numerator=numerators[cell.label],
        tuning_term=tuned[0],
        tuning_derivatives=tuned[1],
        omitted_curve_scaled=omitted_curve(
            cell_steps,
            cumulative_unbounded[cell.label],
            cumulative[cell.label],
            data.weights,
        ),
    )


def project_sdr_cells(
    data: LongitudinalData,
    model: RegimenMSM,
    fits: Sequence[RegimenFit],
    scaler: OutcomeScaler,
    *,
    cause: str | None,
    estimator: str = "sdr",
    cross_fitted: bool,
) -> MSMRegimenFit:
    r"""Project each cell's sequentially doubly robust transform onto the working model.

    An SDR fit targets nothing, so the projection reads each cell's
    :math:`\varphi_{1,c}` in place of a targeted first-node prediction, and its curve is
    the shipped :func:`_influence` with the bracket replaced:

    .. math::

        D_\beta = M^{-1} \sum_c h\,x(c, V)
            \bigl(\varphi_{1,c} - m(c, V; \beta)\bigr),

    with :math:`x` the design.  The steps are the conditional form of Equation (6) of Díaz,
    Williams, Hoffman and Schenck (2023) at :math:`H_1`, a baseline :math:`V`, and the
    projection's stacked estimating equation.  No published source states them for a
    working model, and ``docs/technical-reference/natural-extension-verdicts.md`` records
    the extension.

    A transform can leave ``[0, 1]`` (the paper's Section 5.3).  The cumulant loss stays
    convex for any real transform, but under a logit or log link its minimum can be at
    infinity, so the projection can have no finite solution.  When
    :func:`~cleverly.msm.solve_projection` does not converge under such a link, the fit is
    refused.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    model : RegimenMSM
        The evaluated working model.
    fits : sequence of RegimenFit
        One sequentially doubly robust fit per cell of ``model``, in cell order.
    scaler : OutcomeScaler
        The outcome transformation.
    cause : str or None
        The absorbing cause, on a competing-risk fit.
    estimator : {"sdr", "ipsi"}
        The estimator of the cells.  An :class:`~cleverly.longitudinal.IPSI` cell's
        :math:`\varphi_1` is its uncentered influence function, Kennedy (2019), Algorithm 1,
        and the projection reads it as it reads a transform.
    cross_fitted : bool
        Whether the cells' node regressions are out of fold.

    Returns
    -------
    MSMRegimenFit
        The coefficients and their curve.  It records no node fluctuation.

    Raises
    ------
    CapabilityError
        When a logit or log projection of the transforms does not converge.
    """
    transforms = []
    for fit in fits:
        first = fit.steps[0].transform
        if first is None:  # pragma: no cover - the SDR engine fills every transform
            raise ValueError("a working model over SDR cells needs each cell's transform")
        transforms.append(first)
    raw = scaler.unscale_levels(np.column_stack(transforms))
    with phase("influence_curve"):
        projection = solve_projection(
            model.design, model.weights, raw, data.weights, str(model.link)
        )
    link = str(model.link)
    if not projection.converged and not link_for(link).is_identity:
        if estimator == "ipsi":
            raise CapabilityError(
                f"the working model's {link} projection of the IPSI estimates did not "
                "converge. A one-step estimate can leave [0, 1], so a "
                f"{link} link can have no finite solution.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Use the identity link.",
            )
        raise CapabilityError(
            f"the working model's {link} projection of the SDR transforms did not converge. "
            "An SDR transform can leave [0, 1] (Díaz et al. 2023, Section 5.3), so a "
            f"{link} link can have no finite solution.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Use the identity link, or fit LTMLE(msm=...).",
        )
    beta = projection.beta
    bracket = raw - model.fitted(beta)
    covariate = model.weighted_design
    # Each cell's population-target tuned cap adds its chain-rule term (``fit.tuning_term``,
    # already weighted), as in ``_tuning_terms``.
    tuner_terms = np.column_stack(
        [
            np.zeros(data.n)
            if fit.tuning_term is None
            else scaler.unscale_influence(fit.tuning_term)
            for fit in fits
        ]
    )
    contribution = np.einsum("ikp,ik->ip", covariate, data.weights[:, None] * bracket + tuner_terms)
    influence = np.asarray(np.linalg.solve(projection.jacobian, contribution.T).T, dtype=float)
    corrected = correct_working_model(
        [_projection_piece(data, model, projection, raw)],
        projection.jacobian,
        data,
        fixed=_tuner_curve(model, projection, tuner_terms),
        unread=read_constant_cells(data, model, fits),
        outcomes=outcome_rows(data, model, fits, scaler),
        cross_fitted=cross_fitted,
    )
    return MSMRegimenFit(
        model=model,
        cause=cause,
        beta=beta,
        influence_curves=influence,
        corrected=corrected,
        projection=projection,
        fits=tuple(fits),
        nodes=(),
        fluctuation_design=model.fluctuation_design,
    )


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def coefficient_omission(
    data: LongitudinalData,
    fit: MSMRegimenFit,
    column: int,
    scaler: OutcomeScaler,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    bounds: tuple[float, float],
    prefix: tuple[FloatArray, FloatArray] | None,
) -> tuple[FloatArray | None, float]:
    """Return the omitted curve and error on one coefficient's scale."""
    baseline = residual = None
    if prefix is not None:
        raw, residual = cell_terms(data, [cell.steps for cell in fit.fits], scaler)
        baseline = raw - fit.model.fitted(fit.beta)
    return _projection_omission(
        data,
        fit.fits,
        {plan.label: plan for plan in plans},
        mechanism,
        bounds,
        fit.model.design,
        fit.model.weighted_design,
        fit.projection.jacobian,
        column,
        scaler.range,
        fit.influence_curves[:, column],
        prefix,
        baseline,
        residual,
    )
