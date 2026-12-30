r"""The width of an in-sample outcome regression, which the support label reads.

An in-sample fit evaluates its outcome regression on the rows that fitted it. The remainder of
its interval vanishes for a Donsker class, and a linear or GLM class is one because its dimension
is *fixed* (:func:`cleverly._support.nuisance_class`). A dimension that is not small beside the
sample is not fixed in any useful sense. With ``d`` fitted columns and ``m`` effective units, the
training residuals that the influence curve reads shrink by about ``1 - d/m``, and the variance of
the effect grows by about ``1/(1 - d/m)``. The ratio of the standard error to the true spread is
then about ``1 - d/m``: a nominal 95% interval covers .945 at ``d/m`` = .02 and .858 at .25.

:func:`design_columns` counts ``d`` from the learner's class, its fixed basis and a declared
width. :func:`design_width` reads ``m`` from the data and compares the ratio with its limit.
:func:`design_width_reason` writes the sentence for one kind of interval. No penalty, coefficient
or performance is read, so the label never follows how well a learner did.

The limits and the designs the studies ran are in :mod:`cleverly._support_rows`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

import numpy as np

from .utils.text import distinct_texts

if TYPE_CHECKING:
    from ._support import Classification, Descriptor, Kind, Target, TargetInterval
    from ._typing import BoolArray, FloatArray

__all__ = [
    "DESIGN_COLUMNS_DECLARATION",
    "DesignColumns",
    "DesignWidth",
    "RegressionWidth",
    "Role",
    "StudiedDesign",
    "WidthUnit",
    "design_columns",
    "design_width",
    "design_width_passage",
    "design_width_reason",
    "event_units",
    "fitted_columns",
    "hazard_columns",
    "in_sample_advice",
    "longitudinal_advice",
    "model_columns",
    "node_columns",
    "open_regressions",
    "rarest_class",
    "regression_width_reason",
    "states_unread_width",
    "states_wide_design",
    "wide_design_advice",
]

#: The method by which a learner class that declares its family also declares the columns it fits
#: beside the intercept, as a function of the number of columns it is given.
DESIGN_COLUMNS_DECLARATION: Final[str] = "cleverly_design_columns"

#: The relative slack of a comparison with a limit, so that a ratio of exactly .02 whose Kish
#: size carries rounding error stays inside.
_TOLERANCE: Final[float] = 1e-9

#: The unit a ratio counts.
#:
#: ``"rows"``: the effective rows of the regression. ``"clusters"``: its effective clusters, when
#: treatment shares differ between them. ``"equal_clusters"``: its effective clusters, when they
#: do not. ``"arm_rows"``, ``"arm_clusters"`` and ``"arm_equal_clusters"``: the same three in the
#: smallest treatment group. ``"events"``: four times the effective events of a binary outcome, or
#: non-events where those are fewer. ``"arm_events"``: the same in the treatment group with the
#: fewest. ``"learned_rule"``: the effective rows of an in-sample learned rule.
#:
#: A longitudinal regression (:mod:`cleverly.longitudinal._node_widths`) has its own.
#: ``"plan_*"``: the rows or clusters that follow a plan and are still observed. ``"risk_*"``:
#: those at risk at a visit, over all plans. ``"level_*"``: those on a plan in its smallest
#: combination of treatment levels, for a learner with treatment products. ``"persons"``: the
#: people of a fit that pools visits. It shares ``"events"``.
WidthUnit = Literal[
    "rows",
    "clusters",
    "equal_clusters",
    "arm_rows",
    "arm_clusters",
    "arm_equal_clusters",
    "arm_events",
    "learned_rule",
    "plan_rows",
    "plan_clusters",
    "plan_equal_clusters",
    "risk_rows",
    "risk_clusters",
    "risk_equal_clusters",
    "level_rows",
    "level_clusters",
    "level_equal_clusters",
    "persons",
    "events",
]

#: What a longitudinal regression models. ``"outcome"``: one node of an iterated mean, or the
#: outcome model of a parametric g-formula. ``"hazard"``: one node's hazard, or the pooled one.
#: ``"continuation"``: the later hazards given an earlier node's history. ``"covariate"`` and
#: ``"treatment"``: the other models of a parametric g-formula.
Role = Literal["outcome", "hazard", "continuation", "covariate", "treatment"]
#: A nuisance model of a point fit that reads covariates (:func:`uncounted_models`).
ModelName = Literal["outcome", "treatment", "response", "intermediate"]

_UNIT_WORDS: Final[dict[str, tuple[str, str]]] = {
    "rows": ("effective rows", "row"),
    "clusters": ("effective clusters", "cluster"),
    "equal_clusters": ("effective clusters", "cluster"),
    "arm_rows": ("effective rows in the smallest treatment group", "row"),
    "arm_clusters": ("effective clusters in the smallest treatment group", "cluster"),
    "arm_equal_clusters": ("effective clusters in the smallest treatment group", "cluster"),
    "arm_events": (
        "effective events, or non-events if fewer, in the treatment group with the fewest",
        "event",
    ),
    "learned_rule": ("effective rows", "row"),
    "plan_rows": ("effective rows that follow the plan and are still observed", "row"),
    "plan_clusters": (
        "effective clusters of the rows that follow the plan and are still observed",
        "cluster",
    ),
    "plan_equal_clusters": (
        "effective clusters of the rows that follow the plan and are still observed",
        "cluster",
    ),
    "risk_rows": ("effective rows at risk", "row"),
    "risk_clusters": ("effective clusters of the rows at risk", "cluster"),
    "risk_equal_clusters": ("effective clusters of the rows at risk", "cluster"),
    "level_rows": ("effective rows on the plan in its smallest treatment group", "row"),
    "level_clusters": (
        "effective clusters on the plan in its smallest treatment group",
        "cluster",
    ),
    "level_equal_clusters": (
        "effective clusters on the plan in its smallest treatment group",
        "cluster",
    ),
    "persons": ("effective people it reads", "person"),
    "events": ("effective events, or non-events if fewer", "event"),
}

#: The units that only a longitudinal regression has.
_LONGITUDINAL_UNITS: Final[frozenset[str]] = frozenset(
    unit
    for unit in _UNIT_WORDS
    if unit.startswith(("plan_", "risk_", "level_")) or unit == "persons"
)
#: The units that hold four times a count of events.
_EVENT_UNITS: Final[frozenset[str]] = frozenset({"events", "arm_events"})


@dataclass(frozen=True)
class DesignColumns:
    """The columns an outcome learner fits beside its intercept.

    Parameters
    ----------
    total : int
        Every column, after a fixed basis is expanded.
    within_arm : int
        The distinct columns that vary among rows of one treatment group. ``A * W`` repeats
        ``W`` there.
    treatment_products : bool
        Whether a product of the treatment and a covariate is among them, so that each group
        fits columns of its own.
    lower_bound : bool
        Whether the learner's class may fit more columns than counted, because it declares its
        family and not its width.
    """

    total: int
    within_arm: int
    treatment_products: bool = False
    lower_bound: bool = False


@dataclass(frozen=True)
class DesignWidth:
    """How the width of an in-sample outcome regression compares with its limit.

    Parameters
    ----------
    columns : int
        The columns of the ratio that governs.
    units : float
        Its effective units. Four times the events in the two units of events.
    unit : str
        What it counts, a :data:`WidthUnit`.
    limit : float or None
        The most columns per unit the label extends to. ``None`` for a learned rule, whose limit
        is a studied design, and for a width that could not be read.
    studied : tuple of int and float, or None
        The most columns and the fewest units that a study of the fit's row ran in this unit.
    past : bool
        Whether the width is past its limit and past the studied design.
    lower_bound : bool, default False
        Whether ``columns`` is only a lower bound (:class:`DesignColumns`).
    needs_bounds : bool, default False
        Whether cross-fitting the outcome would first need its bounds declared.
    unread : str or None, default None
        The error that kept the width from being read, or ``None``.
    learned : bool, default False
        Whether the fit scores a rule that it learned on the same rows.
    others : bool, default False
        Whether another ratio of the regression is past its limit too. A ratio that a studied
        design answers does not count, such as the rows of a learned rule inside its studied size.
    """

    columns: int
    units: float
    unit: WidthUnit
    limit: float | None
    studied: tuple[int, float] | None
    past: bool
    lower_bound: bool = False
    needs_bounds: bool = False
    unread: str | None = None
    learned: bool = False
    others: bool = False

    @property
    def ratio(self) -> float:
        """The columns per unit, infinite when a unit count is zero."""
        return _ratio(self.columns, self.units)


@dataclass(frozen=True)
class RegressionWidth:
    """One ratio past its limit, of one regression that a longitudinal estimate reads.

    A support record keeps these (:class:`~cleverly._support.WidthLayer`), so a quantity built
    from the estimate later, or from a loaded one, answers for its own kind of interval.

    Parameters
    ----------
    role : str or None
        What the regression models, a :data:`Role`. ``None`` when the widths of the fit could not
        be read.
    plan : str or None
        The plan whose rows it is fitted on, ``None`` when the plans share it.
    cause : str or None
        The cause it models. ``None`` without competing causes.
    visit : int or None
        The visit that fits it, ``None`` for a fit pooled over the visits.
    horizon : int
        The horizon of the estimate that reads it.
    shared : bool
        Whether the horizons share the regression, as they share a hazard.
    columns : int
        The columns of the ratio.
    units : float
        Its units. Four times the events in the unit ``"events"``.
    unit : str
        What it counts, a :data:`WidthUnit`.
    limit : float
        The most columns per unit the label extends to.
    lower_bound : bool
        Whether ``columns`` is only a lower bound.
    row : str or None
        The support row of the fit, whose studied designs can answer the ratio.
    refits : bool
        Whether the variance of the fit comes from refits.
    advice : str
        What to do about it (:func:`longitudinal_advice`).
    unread : str or None, default None
        The error that kept the widths from being read, or ``None``.
    """

    role: Role | None
    plan: str | None
    cause: str | None
    visit: int | None
    horizon: int
    shared: bool
    columns: int
    units: float
    unit: WidthUnit
    limit: float
    lower_bound: bool
    row: str | None
    refits: bool
    advice: str
    unread: str | None = None

    @property
    def excess(self) -> float:
        """The ratio relative to its limit, infinite for widths that could not be read."""
        return math.inf if self.unread else _ratio(self.columns, self.units) / self.limit

    @property
    def regression(self) -> tuple[Any, ...]:
        """What tells one regression from another. Its rows and its events share it."""
        horizon = None if self.shared else self.horizon
        return (self.role, self.plan, self.cause, self.visit, horizon)


@dataclass(frozen=True)
class StudiedDesign:
    """A design past a limit that a registered study of a support row ran and passed.

    It answers a fit with no more columns and no fewer units of the same kind. On a longitudinal
    row it also names what the study's cell measured, and answers nothing else: the evidence of a
    restricted mean does not license the risks it sums, and a late regression that is a small part
    of a five-visit estimate says nothing about an estimate at that visit.

    Parameters
    ----------
    columns : int
        The most columns that ran.
    units : float
        The fewest units that ran. Four times the events in the two units of events.
    unit : str
        What they count, a :data:`WidthUnit`.
    kind : str or None, default None
        The :data:`~cleverly._support.Kind` of the cell's estimate. This and the fields after it
        are ``None`` on a point row, whose design answers every kind, and all given otherwise.
    interval : str or None, default None
        The :data:`~cleverly._support.TargetInterval` of the cell.
    role : str or None, default None
        The :data:`Role` of the regression.
    visit : int or None, default None
        The first visit of a regression that it answers.
    horizon : int or None, default None
        The first horizon of an estimate that it answers.

    Raises
    ------
    ValueError
        When some of the last five fields are missing, when the unit is not of that kind of row,
        or when the design has less than one event per column.
    """

    columns: int
    units: float
    unit: WidthUnit
    kind: Kind | None = None
    interval: TargetInterval | None = None
    role: Role | None = None
    visit: int | None = None
    horizon: int | None = None

    def __post_init__(self) -> None:
        scope = (self.kind, self.interval, self.role, self.visit, self.horizon)
        longitudinal = self.unit in _LONGITUDINAL_UNITS or (
            self.unit == "events" and self.kind is not None
        )
        if any((value is None) is longitudinal for value in scope):
            raise ValueError(
                f"a studied design in {self.unit!r} names "
                f"{'all' if longitudinal else 'none'} of its kind, interval, role, visit and "
                f"horizon; got {scope}"
            )
        if self.unit in _EVENT_UNITS and self.units < 4.0 * self.columns:
            raise ValueError("a studied design needs at least one event per column")

    def answers(self, item: RegressionWidth, kind: str, interval: str) -> bool:
        """Whether it answers one ratio of an estimate that shows ``interval``.

        Parameters
        ----------
        item : RegressionWidth
            The ratio.
        kind : str
            The kind of the estimate.
        interval : str
            The interval it shows.

        Returns
        -------
        bool
            ``False`` for a lower bound, whose true width is unknown.
        """
        return (
            not item.lower_bound
            and item.unread is None
            and (kind, interval, item.role, item.unit)
            == (self.kind, self.interval, self.role, self.unit)
            and self.visit is not None
            and self.horizon is not None
            # A fit pooled over the visits is as late as the last visit it holds.
            and (item.horizon if item.visit is None else item.visit) >= self.visit
            and item.horizon >= self.horizon
            and _answers((self.columns, self.units), item.columns, item.units)
        )


def _ratio(columns: int, units: float) -> float:
    if columns == 0:
        return 0.0
    return columns / units if units > 0.0 else math.inf


# ------------------------------------------------------------------------------ the columns


def design_columns(
    learner: Any, columns: int, treatment_columns: int = 0, *, indicators: bool = False
) -> DesignColumns:
    """The columns ``learner`` fits beside its intercept, without fitting it to the data.

    It reads every class that :func:`~cleverly._support.donsker` accepts. A linear, penalized or
    GLM class fits its input columns, and :class:`~cleverly.learners.GLM` and
    :class:`~cleverly.learners.ParametricOutcome` fit their own products too. A ``Pipeline``
    expands its fixed basis; the bases of one spline sum to one, so each input counts one fewer.
    A Super Learner counts its widest candidate, because its fit is a convex combination of them.
    A constant learner and a known function fit no column. A class that declares its family
    declares its width with a ``cleverly_design_columns(columns)`` method, and without one its
    input columns are a lower bound. Its number holds one column for the treatment, or one for each
    group beyond the first, also when it fits products of the treatment and leaves the treatment
    itself out.

    Parameters
    ----------
    learner : object
        The outcome learner, as passed to the estimator.
    columns : int
        The columns of the outcome design, treatment columns included.
    treatment_columns : int, default 0
        How many of them, leading the design, hold the treatment.
    indicators : bool, default False
        Whether those are indicators of treatment groups. The product of two of them is zero and
        a power of one repeats it, so neither counts.

    Returns
    -------
    DesignColumns
        The count.

    Raises
    ------
    TypeError
        For a learner outside the classes this function counts.
    ValueError
        When a transform or a declaration does not fit the design.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.preprocessing import PolynomialFeatures
    >>> from cleverly._design_width import design_columns
    >>> design_columns(LinearRegression(), 4, 1).total
    4
    >>> design_columns(make_pipeline(PolynomialFeatures(2), LinearRegression()), 4, 1).total
    14
    """
    if not 0 <= treatment_columns <= columns:
        raise ValueError(f"{treatment_columns} treatment columns do not fit {columns} columns")
    design = DesignColumns(columns, columns - treatment_columns)
    return _fitted(learner, design, treatment_columns, indicators)


class _FittedModel(NamedTuple):
    """One covariate model of a point fit: its name, its learner, and the design it reads."""

    name: ModelName
    learner: Any
    columns: int
    treatment: int
    indicators: bool


def _fitted_models(estimator: Any, data: Any, known_mechanism: bool) -> Iterator[_FittedModel]:
    """The outcome, treatment, response and intermediate models that a point fit runs.

    The last two fall back to the treatment learner. A declared treatment mechanism runs no
    treatment model.
    """
    columns, treatment = _input_columns(
        data, by_arm=bool(getattr(estimator, "outcome_by_arm", False))
    )
    # The models of a seen outcome and of the intermediate read the treatment beside the
    # covariates; the model of a recorded treatment reads the covariates alone.
    block = _input_columns(data, by_arm=False)[1]
    atoms = _atoms_alone(data)
    if atoms:
        block = atoms - 1
        if treatment:
            columns, treatment = columns - treatment + block, block
    indicators = bool(data.has_arms) or bool(atoms)
    chosen = getattr(estimator, "outcome_learner", None)
    yield _FittedModel("outcome", chosen, columns, treatment, indicators)
    # Only the outcome model reads the intermediate variable.
    covariates = columns - treatment - bool(data.has_intermediate)
    if not known_mechanism:
        # The treatment model alone reads the covariates that the design declares for it.
        chosen = getattr(estimator, "treatment_learner", None)
        yield _FittedModel("treatment", chosen, _mechanism_columns(data), 0, False)
    others: tuple[tuple[ModelName, str, bool, int], ...] = (
        ("response", "missingness_learner", data.has_missing_outcome, block),
        ("response", "missingness_learner", data.has_missing_treatment, 0),
        ("intermediate", "intermediate_learner", data.has_intermediate, block),
    )
    for name, attribute, runs, held in others:
        if runs:
            chosen = getattr(estimator, attribute, None)
            if chosen is None:
                chosen = getattr(estimator, "treatment_learner", None)
            yield _FittedModel(name, chosen, covariates + held, held, indicators)


def fitted_columns(estimator: Any, data: Any, *, known_mechanism: bool = False) -> float | None:
    """The most covariate columns that a nuisance model of a point fit builds.

    It reads the outcome and treatment models, the response model of a fit with missing data and
    the model of an intermediate variable. The last two fall back to the treatment learner. A
    treatment model given a subset of the covariates (``treatment_covariates=``) counts that subset.

    A cap on the width of a cross-fitted fit reads this count, because the squared error of an
    out-of-fold model grows with the columns it fits and not with the covariates it is given.
    The columns of the treatment itself are left out, so a main-terms model counts its
    covariates. No penalty is read, and a term of a treatment-by-covariate product counts.

    A dose whose every recorded value is a declared atom counts as a treatment with one arm per
    atom, because its own column is a combination of the indicators of its atoms.

    Parameters
    ----------
    estimator : object
        The point-treatment estimator. It is read and never modified.
    data : CausalData
        The prepared data.
    known_mechanism : bool, default False
        Whether the treatment mechanism is declared, so that no treatment model runs.

    Returns
    -------
    float or None
        ``None`` where every learner is one known to build no such columns, such as a tree, or
        the default library. Of a Super Learner that mixes both kinds, the widest linear
        candidate. Infinite where the columns cannot be read, as behind a ``ColumnTransformer``
        or inside a class that ``cleverly`` does not know.
    """
    counts = [
        _countable(model.learner, model.columns, model.treatment, indicators=model.indicators)
        for model in _fitted_models(estimator, data, known_mechanism)
    ]
    return max((count for count in counts if count is not None), default=None)


def _atoms_alone(data: Any) -> int:
    """The number of declared atoms where they hold every recorded dose, and 0 otherwise.

    The mechanism of such a dose is one classifier of the atoms given the covariates.
    """
    atoms = np.asarray(getattr(data, "dose_atoms", ()), dtype=float).reshape(-1)
    if not data.is_continuous_treatment or not atoms.size:
        return 0
    doses = np.asarray(data.treatment, dtype=float)[np.asarray(data.treatment_recorded, bool)]
    return int(atoms.size) if bool(np.all(np.isin(doses, atoms))) else 0


def uncounted_models(
    estimator: Any, data: Any, *, known_mechanism: bool = False
) -> frozenset[ModelName]:
    """The nuisance models of a point fit that hold a part with no column count.

    Such a part is a tree, a forest, boosting, neighbors, a neural network, an isotonic calibrator
    or the default library. A Super Learner has one when any of its candidates does. A search has
    one when every setting that it tries does. A model whose columns cannot be read is otherwise
    not in the set: :func:`fitted_columns` is infinite there.

    Parameters
    ----------
    estimator : object
        The point-treatment estimator. It is read and never modified.
    data : CausalData
        The prepared data.
    known_mechanism : bool, default False
        Whether the treatment mechanism is declared, so that no treatment model runs.

    Returns
    -------
    frozenset of {"outcome", "treatment", "response", "intermediate"}
        The names of those models.
    """
    return frozenset(
        model.name
        for model in _fitted_models(estimator, data, known_mechanism)
        if _reading(model.learner, model.columns, model.treatment, indicators=model.indicators)[1]
    )


def model_columns(
    estimator: Any, data: Any, ratio_route: str | None = None
) -> tuple[float | None, frozenset[ModelName]]:
    """:func:`fitted_columns` and :func:`uncounted_models` of a point fit, as the fit records them.

    The count is defined for a treatment with arms and for a dose whose every recorded value is a
    declared atom and whose policy ratio comes from the density route. Any other dose is infinite:
    its density has a continuous part, or a classifier stacks the dose beside the covariates.

    Parameters
    ----------
    estimator : object
        The point-treatment estimator. It is read and never modified.
    data : CausalData
        The prepared data.
    ratio_route : str or None, default None
        The route that the fit resolved for the ratio of a policy on a dose, ``"density"`` or
        ``"classifier"``. It is read on a dose only.

    Returns
    -------
    columns : float or None
        The count, infinite where it cannot be read. ``None`` for a treatment vector, and where
        :func:`fitted_columns` gives ``None``.
    uncounted : frozenset of {"outcome", "treatment", "response", "intermediate"}
        The models with a part that has no count. Empty where the count is not defined, and where
        the learners cannot be read at all.
    """
    from .data.known_mechanism import divides_by_declaration

    if data.treatment_kind == "vector":
        return None, frozenset()
    if data.is_continuous_treatment and (ratio_route != "density" or not _atoms_alone(data)):
        return math.inf, frozenset()
    try:
        known = divides_by_declaration(data)
        return (
            fitted_columns(estimator, data, known_mechanism=known),
            uncounted_models(estimator, data, known_mechanism=known),
        )
    except Exception:
        # A learner that cannot be read must not stop the fit, and is past every cap.
        return math.inf, frozenset()


def hazard_columns(library: Iterable[Any], covariates: int) -> float:
    """The most columns beside the treatment's that a member of a hazard library fits.

    A hazard learner reads the treatment first and then the covariates
    (:mod:`cleverly.survival.cox`). :class:`~cleverly.survival.CoxHazard` fits none of them, each
    of them, or each of them and its product with the treatment. A
    :class:`~cleverly.survival.StratifiedNelsonAalen` by treatment alone fits none. Another class
    counts where it declares its family and its columns, as in :func:`design_columns`. The
    penalty of a member and the member that a fold selects are not read.

    Parameters
    ----------
    library : iterable of object
        The hazard learners.
    covariates : int
        The columns of the design beside the treatment.

    Returns
    -------
    float
        The count of the widest member. Infinite where that of one member cannot be read, as for a
        subclass with no declaration of its own or strata of a covariate.
    """
    try:
        return max(_hazard_member_columns(member, covariates) for member in library)
    except Exception:
        # A learner that cannot be read must not stop the fit, and is past every cap.
        return math.inf


def _hazard_member_columns(member: Any, covariates: int) -> float:
    from ._support import LEARNER_FAMILY_MARKER
    from .survival.cox import CoxHazard, StratifiedNelsonAalen

    if type(member) is CoxHazard:
        products = {"treatment": 0, "main": 1, "interaction": 2}
        return float(products[member.terms] * covariates)
    if type(member) is StratifiedNelsonAalen:
        return 0.0 if set(member.by) == {0} else math.inf
    if getattr(type(member), LEARNER_FAMILY_MARKER, None) is None:
        return math.inf
    design = _declared(member, DesignColumns(covariates + 1, covariates), 1)
    # A class may drop the treatment's own column and keep its products, which then all count.
    return math.inf if design.lower_bound else float(max(design.total - 1, design.within_arm))


def node_columns(learner: Any, data: Any, *, pooled: bool = False) -> float | None:
    """The most columns beside the treatment's that ``learner`` fits at a node of a panel.

    It reads the design of a node's hazard and of its censoring model, which holds the covariates
    through the node and the treatment, and takes the widest node. A power of a treatment repeats
    it, and counts all the same where more than one treatment node is in the window, so that count
    can be too high.

    Parameters
    ----------
    learner : object
        The learner of the node hazards or of the censoring nodes.
    data : LongitudinalData
        The prepared panel.
    pooled : bool, default False
        Whether one fit pools the nodes, with the grid time as one more column.

    Returns
    -------
    float or None
        ``None`` for a learner known to build no such column, such as a tree or the default
        library. Infinite where the columns cannot be read.
    """
    counts = []
    try:
        for node in range(1, data.n_times + 1):
            first = data.window_arm_start(node)
            blocks = [
                data.treatment_block_width(time)
                for time in range(first, node + 1)
                if not data.is_held_node(time)
            ]
            # The product of two indicators is zero within the block of one node only.
            indicators = len(blocks) == 1 and data.node_kind(first) == "categorical"
            columns = data.history_width(node, include_current=True) + int(pooled)
            counts.append(_countable(learner, columns, sum(blocks), indicators=indicators))
    except Exception:
        return math.inf
    return max((count for count in counts if count is not None), default=None)


#: The module of the neural networks of scikit-learn.
_NETWORKS: Final[str] = "sklearn.neural_network."


def _countable(
    learner: Any, columns: int, treatment: int, *, indicators: bool = False
) -> float | None:
    """The most columns beside the treatment's that a linear model inside ``learner`` fits.

    ``None`` only for a learner known to hold no linear model behind an expansion: a tree, a
    forest, boosting, neighbors, a neural network or the default library. A linear or GLM
    model has its count where every step in front of it can be read. Everything else is infinite,
    so a class or a wrapper that this function does not know never passes for a narrow one.
    """
    return _reading(learner, columns, treatment, indicators=indicators)[0]


def _reading(
    learner: Any, columns: int, treatment: int, *, indicators: bool = False
) -> tuple[float | None, bool]:
    """:func:`_countable` of ``learner``, and whether a part of it is known to have no count."""
    from sklearn.linear_model import LinearRegression

    from ._support import donsker
    from .learners import SuperLearner

    steps, last = _unpiped(learner)
    if last is None or _without_columns(last):
        # The default library holds a lasso, which would fit whatever the steps build.
        return (math.inf if last is None and steps else None), True
    if type(last) is SuperLearner:
        candidates = (None,) if last.library is None else last.library
        read = [
            _reading(
                _piped(steps, item[1] if isinstance(item, tuple) and len(item) == 2 else item),
                columns,
                treatment,
                indicators=indicators,
            )
            for item in candidates
        ]
        return (
            max((count for count, _ in read if count is not None), default=None),
            any(uncounted for _, uncounted in read),
        )
    if type(last).__module__.startswith(("sklearn.model_selection.", "sklearn.calibration")):
        # A search can set the steps of a pipeline, the order of a ``GLM`` or the activation of a
        # network, so only a scikit-learn linear model, whose settings add no column, is counted.
        inner = getattr(last, "estimator", None)
        if inner is None or (steps and type(inner).__module__.startswith(_NETWORKS)):
            return math.inf, False
        # An isotonic calibrator fits a step function whose steps the data choose, behind any model.
        stepped = getattr(last, "method", None) == "isotonic"
        count = _countable(_piped(steps, inner), columns, treatment, indicators=indicators)
        if count is None:
            stays = _stays_without_columns(last, steps, columns, treatment)
            return (None, True) if stays else (math.inf, stepped)
        fixed = type(inner).__module__.startswith("sklearn.linear_model.")
        return (count if fixed else math.inf), stepped
    if not donsker(last):
        if not type(last).__module__.startswith("sklearn.linear_model.") or hasattr(
            last, "estimator"
        ):
            return math.inf, False
        # Another linear model, such as one fitted by stochastic gradients, fits its input columns.
        last = LinearRegression()
    if _unread_expansion(steps, treatment):
        return math.inf, False
    scaled = [_as_read(step) for step in steps]
    try:
        design = design_columns(_piped(scaled, last), columns, treatment, indicators=indicators)
    except Exception:
        # A width that cannot be read is past every cap, as in :func:`design_width`.
        return math.inf, False
    if design.lower_bound:
        return math.inf, False
    # An expansion may drop the treatment's own column and keep its products, which then all
    # count. The columns that vary within a group are never fewer than the covariates' own.
    return float(max(design.total - treatment, design.within_arm)), False


def _unread_expansion(steps: list[Any], treatment: int) -> bool:
    """Whether a pipeline expands its columns in a way that is not counted.

    A count subtracts the treatment's own columns. Products that start above the first degree may
    leave those out, and which of them come back depends on every step and on the treatment. The
    same products from the first degree are counted.

    A count also leaves out the columns of an expansion that repeat others, such as the last basis
    of a spline. A later step that is not linear, such as a ``QuantileTransformer`` or another
    spline, can make them differ.
    """
    from sklearn.preprocessing import (
        MaxAbsScaler,
        MinMaxScaler,
        PolynomialFeatures,
        PowerTransformer,
        QuantileTransformer,
        RobustScaler,
        StandardScaler,
    )

    linear = (MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler)
    expanded = False
    for step in steps:
        products = type(step) is PolynomialFeatures
        if products and treatment and isinstance(step.degree, tuple) and step.degree[0] > 1:
            return True
        if type(step) in linear or _returns_its_input(step):
            continue
        if expanded and not products:
            return True
        # A first step that bends its columns one by one adds none.
        expanded = expanded or type(step) not in (PowerTransformer, QuantileTransformer)
    return False


def _stays_without_columns(search: Any, steps: list[Any], columns: int, treatment: int) -> bool:
    """Whether every setting that ``search`` tries leaves a model that builds no counted column.

    A setting can put a linear model in a tree's place, or turn a network or a booster into one, so
    each value is set on the template and read again. A distribution to draw from holds numbers,
    which do neither. A wrapper that searches nothing, such as a calibrator, has no settings.
    """
    from sklearn.base import clone

    grids = getattr(search, "param_grid", None) or getattr(search, "param_distributions", None)
    for grid in [grids] if isinstance(grids, Mapping) else grids or ():
        for name, values in grid.items():
            if hasattr(values, "rvs"):
                continue
            for value in values:
                try:
                    tried = clone(search.estimator).set_params(**{name: value})
                except Exception:
                    # Such as a setting of a step that another value puts in place.
                    return False
                if _countable(_piped(steps, tried), columns, treatment) is not None:
                    return False
    return True


def _unpiped(learner: Any) -> tuple[list[Any], Any]:
    """The steps in front of a learner's last model, and that model."""
    from sklearn.pipeline import Pipeline

    steps: list[Any] = []
    while type(learner) is Pipeline:
        *front, (_, learner) = learner.steps
        steps.extend(step for _, step in front if step is not None and step != "passthrough")
    return steps, learner


def _as_read(step: Any) -> Any:
    """A step as :func:`design_columns` reads it.

    One that rescales its columns one by one, such as ``MinMaxScaler``, returns as many columns
    as it takes, so it is given as a ``StandardScaler``.
    """
    from sklearn.preprocessing import (
        MaxAbsScaler,
        MinMaxScaler,
        PowerTransformer,
        QuantileTransformer,
        RobustScaler,
        StandardScaler,
    )

    scalers = (MaxAbsScaler, MinMaxScaler, PowerTransformer, QuantileTransformer, RobustScaler)
    return StandardScaler() if type(step) in scalers else step


def _piped(steps: list[Any], last: Any) -> Any:
    """``last`` behind ``steps``."""
    from sklearn.pipeline import make_pipeline

    return make_pipeline(*steps, last) if steps else last


def _without_columns(learner: Any) -> bool:
    """Whether ``learner`` is known to fit no linear model.

    A network with no hidden layer or no activation, boosting on linear leaves or a linear booster,
    and boosting that starts from another model can each hold one.
    """
    from sklearn import ensemble

    cls = type(learner)
    module = cls.__module__
    if module.startswith(("sklearn.tree.", "sklearn.neighbors.")):
        return True
    if module.startswith(_NETWORKS):
        hidden = getattr(learner, "hidden_layer_sizes", ())
        return getattr(learner, "activation", None) != "identity" and bool(np.size(hidden))
    if module.startswith(("xgboost.", "lightgbm.", "catboost.")):
        settings = learner.get_params()
        return settings.get("booster") != "gblinear" and not settings.get("linear_tree")
    if cls in (ensemble.GradientBoostingClassifier, ensemble.GradientBoostingRegressor):
        return learner.init is None or isinstance(learner.init, str)
    return cls in (
        ensemble.ExtraTreesClassifier,
        ensemble.ExtraTreesRegressor,
        ensemble.HistGradientBoostingClassifier,
        ensemble.HistGradientBoostingRegressor,
        ensemble.RandomForestClassifier,
        ensemble.RandomForestRegressor,
    )


def _fitted(
    learner: Any,
    design: DesignColumns,
    treatment: int,
    indicators: bool,
    transformed: bool = False,
) -> DesignColumns:
    """The columns ``learner`` fits to ``design``, whose first ``treatment`` columns are A's.

    ``transformed`` says that a basis already expanded the design.
    """
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    from ._support import (
        DENSITY_MARKER,
        LEARNER_FAMILY_MARKER,
        _donsker_classes,
        _parametric_classes,
    )
    from .learners import GLM, SuperLearner
    from .learners.parametric import ParametricMechanism, ParametricOutcome

    if isinstance(learner, tuple):
        return _widest(
            _fitted(item, design, treatment, indicators, transformed) for item in learner
        )
    cls = type(learner)
    marker = getattr(cls, LEARNER_FAMILY_MARKER, None)
    if marker == "known" or getattr(cls, DENSITY_MARKER, None) == "known":
        return DesignColumns(0, 0)
    if marker in ("parametric", "donsker"):
        return _declared(learner, design, treatment)
    if cls in (DummyClassifier, DummyRegressor):
        return DesignColumns(0, 0)
    if cls is GLM:
        order = int(learner.interactions)
        if transformed and order > 1:
            return _full_polynomial(design, treatment, order)
        within = _products(design.within_arm, order)
        return DesignColumns(
            within + treatment * (1 + _products(design.within_arm, order - 1))
            if indicators
            else _products(design.total, order),
            within,
            design.treatment_products or _crosses(design, treatment, order),
            design.lower_bound,
        )
    if cls is ParametricOutcome:
        return _parametric_outcome(learner, design, treatment)
    if cls is ParametricMechanism:
        return replace(design, total=int(learner.degree), within_arm=int(learner.degree))
    if cls is Pipeline:
        *transforms, (_, final) = learner.steps
        scaled = False
        for _, step in transforms:
            if step is not None and step != "passthrough":
                if type(step) is StandardScaler:
                    scaled = True
                    continue
                if _returns_its_input(step):
                    continue
                if transformed or (scaled and type(step) is PolynomialFeatures):
                    step = _spanning(step, transformed)
                design, treatment = _expanded(step, design, treatment, indicators, transformed)
                # An expanded indicator is no longer one.
                transformed, indicators = True, False
        return _fitted(final, design, treatment, indicators, transformed)
    if cls is SuperLearner:
        candidates = [
            item[1] if isinstance(item, tuple) and len(item) == 2 else item
            for item in learner.library
        ]
        return _widest(
            _fitted(candidate, design, treatment, indicators, transformed)
            for candidate in candidates
        )
    if cls in _parametric_classes() or cls in _donsker_classes():
        return design
    raise TypeError(f"the width of {cls.__name__} is not readable")


def _widest(candidates: Iterable[DesignColumns]) -> DesignColumns:
    """The widest of several fits whose convex combination is the regression.

    The width within a treatment group is that of the candidates that fit treatment products,
    where one does: only those fit columns to one group alone.
    """
    counted = list(candidates)
    products = [item for item in counted if item.treatment_products]
    return DesignColumns(
        max(item.total for item in counted),
        max(item.within_arm for item in products or counted),
        bool(products),
        any(item.lower_bound for item in counted),
    )


def _products(columns: int, order: int) -> int:
    """The products of 1 to ``order`` distinct columns."""
    return sum(math.comb(columns, size) for size in range(1, order + 1))


def _crosses(design: DesignColumns, treatment: int, order: int) -> bool:
    """Whether an expansion of ``order`` multiplies a treatment column by a covariate."""
    return order >= 2 and treatment > 0 and design.within_arm > 0


def _full_polynomial(design: DesignColumns, treatment: int, order: int) -> DesignColumns:
    """Every polynomial of 1 to ``order`` in the columns of an expanded design.

    An expanded design has dropped the basis that repeats the intercept, so its pairwise products
    alone can span fewer columns than the products of every basis do. The full polynomial spans
    at least those.
    """
    return DesignColumns(
        math.comb(design.total + order, order) - 1,
        math.comb(design.within_arm + order, order) - 1,
        design.treatment_products or _crosses(design, treatment, order),
        design.lower_bound,
    )


def _returns_its_input(step: Any) -> bool:
    """Whether a step is a ``PolynomialFeatures`` of degree one with no constant column."""
    from sklearn.preprocessing import PolynomialFeatures

    return type(step) is PolynomialFeatures and not step.include_bias and step.degree in (1, (1, 1))


def _spanning(step: Any, transformed: bool) -> Any:
    """A transform whose count bounds that of ``step`` after an earlier transform.

    Centering brings the lower degrees back into a product, and a basis repeats the intercept,
    so a product step counts every degree up to its highest.
    """
    from sklearn.base import clone
    from sklearn.preprocessing import PolynomialFeatures

    if type(step) is PolynomialFeatures:
        low, high = step.degree if isinstance(step.degree, tuple) else (1, step.degree)
        if transformed or low > 1:
            return clone(step).set_params(degree=high, interaction_only=False)
    return step


def _parametric_outcome(learner: Any, design: DesignColumns, treatment: int) -> DesignColumns:
    """The columns of a ``ParametricOutcome``: arms, covariates and, by its features, products."""
    arms = int(learner.arm_columns)
    covariates = design.total - arms
    if covariates < 1 or treatment not in (0, arms):
        raise ValueError(f"arm_columns={arms} does not fit {treatment} treatment columns")
    crossed = learner.features != "main_terms"
    total = arms + covariates + (arms * covariates if crossed else 0)
    if treatment == 0:
        return DesignColumns(total, total, False, design.lower_bound)
    return DesignColumns(total, covariates, crossed, design.lower_bound)


def _declared(learner: Any, design: DesignColumns, treatment: int) -> DesignColumns:
    """The columns a class that declares its family says it fits, or its inputs as a bound.

    A declared width above the input count may hold treatment products, and the declaration does
    not say, so it counts as holding them.
    """
    declaration = getattr(learner, DESIGN_COLUMNS_DECLARATION, None)
    if declaration is None:
        return replace(design, lower_bound=True)

    def width(columns: int) -> int:
        value = declaration(columns)
        if int(value) != value or value < 0:
            raise ValueError(f"{DESIGN_COLUMNS_DECLARATION}({columns}) returned {value!r}")
        return int(value)

    total = width(design.total)
    within = min(total, width(design.within_arm)) if design.within_arm else 0
    crossed = treatment > 0 and design.within_arm > 0 and total > design.total
    return DesignColumns(total, within, design.treatment_products or crossed, design.lower_bound)


def _expanded(
    step: Any, design: DesignColumns, treatment: int, indicators: bool, transformed: bool
) -> tuple[DesignColumns, int]:
    """``design`` after one fixed-basis transform, and its treatment columns.

    The transform is cloned and fitted to a small synthetic matrix, which gives its output width
    and never builds the expanded design.
    """
    from sklearn.base import clone
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer

    if design.total == 0:
        return design, treatment
    if type(step) is SplineTransformer:
        fitted = clone(step).fit(_synthetic(design.total))
        bases = int(fitted.n_features_out_) // design.total
        # With its bias the bases of an input sum to one, and without it the last is left out.
        # Those of a second spline are all counted, because its inputs already repeat it.
        own = bases - 1 if step.include_bias and not transformed else bases
        # The bases of an indicator take two values each, so they span one column.
        held = treatment if indicators else own * treatment
        covariates = design.total - treatment
        return (
            replace(design, total=held + own * covariates, within_arm=own * design.within_arm),
            held,
        )
    if type(step) is PolynomialFeatures:

        def width(transform: Any, columns: int) -> int:
            fitted = transform.fit(_synthetic(columns))
            return int(fitted.n_output_features_) - bool(transform.include_bias)

        low, high = step.degree if isinstance(step.degree, tuple) else (1, step.degree)
        total = width(clone(step), design.total)
        within = 0
        if design.within_arm and high >= 1:
            # Within a group a treatment column is a constant 0 or 1, so ``A W`` reads ``W``:
            # a product counts at the degree its covariate part has.
            reduced = low
            if treatment:
                reduced = low - 1 if step.interaction_only else 1
            grouped = clone(step).set_params(
                degree=(max(1, min(reduced, high)), high), include_bias=False
            )
            within = width(grouped, design.within_arm)
        if indicators and treatment and high >= 1:
            # Two indicators multiply to zero and a power repeats one, so each group adds itself
            # and its products with the covariate terms one degree lower.
            covariates = design.total - treatment
            lowest = max(int(low) - 1, 0) if step.interaction_only else 0

            def terms(first: int, last: int) -> int:
                if covariates == 0 or last < first:
                    return 0
                return width(
                    clone(step).set_params(degree=(first, last), include_bias=False), covariates
                )

            own = int(lowest == 0) + terms(max(1, lowest), int(high) - 1)
            total = terms(max(1, int(low)), int(high)) + treatment * own
        crossed = _crosses(design, treatment, int(high))
        return (
            replace(
                design,
                total=total,
                within_arm=within,
                treatment_products=design.treatment_products or crossed,
            ),
            max(total - within, 0) if treatment else 0,
        )
    raise TypeError(f"the width of {type(step).__name__} is not readable")


def _synthetic(columns: int) -> FloatArray:
    """A small matrix of ``columns`` distinct, non-constant columns."""
    rows = np.linspace(0.0, 1.0, 16)[:, None]
    return np.asarray(rows + np.arange(columns, dtype=float)[None, :])


# -------------------------------------------------------------------------------- the units


@dataclass(frozen=True)
class _Candidate:
    """One ratio that can govern, with its limit."""

    columns: int
    units: float
    unit: WidthUnit
    limit: float

    @property
    def excess(self) -> float:
        """The ratio relative to its limit."""
        return _ratio(self.columns, self.units) / self.limit


def _kish(weights: FloatArray) -> float:
    """``(sum w)^2 / sum w^2`` over the positive entries, and zero with none."""
    positive = weights[weights > 0.0]
    if positive.size == 0:
        return 0.0
    scaled = positive / positive.max()
    return float(scaled.sum() ** 2 / np.sum(scaled**2))


def event_units(mass: FloatArray, weights: FloatArray) -> float:
    r"""The effective count of one class of an outcome.

    With one row a person it is :math:`(\sum_i w_i y_i)^2 / \sum_i w_i^2 y_i`, the Kish size of
    the rows of the class. ``y`` may be a prediction in ``[0, 1]``. A person whose rows hold more
    of the class than one weight counts once.

    Parameters
    ----------
    mass : FloatArray
        ``(n,)`` the sum of ``w y`` over the rows of each person.
    weights : FloatArray
        ``(n,)`` the weight of each person.

    Returns
    -------
    float
        The count, zero when no row holds the class.
    """
    squares = float(np.sum(mass * np.maximum(weights, mass)))
    return float(mass.sum()) ** 2 / squares if squares > 0.0 else 0.0


def rarest_class(target: FloatArray, weights: FloatArray) -> float:
    """The smaller :func:`event_units` of a target in ``[0, 1]`` and of its complement.

    Parameters
    ----------
    target : numpy.ndarray
        The target of each row.
    weights : numpy.ndarray
        The weight of each row.

    Returns
    -------
    float
        The effective events, or non-events where those are fewer.
    """
    share = np.clip(target, 0.0, 1.0)
    return min(event_units(weights * part, weights) for part in (share, 1.0 - share))


def _input_columns(data: Any, *, by_arm: bool) -> tuple[int, int]:
    """The columns of the outcome design and how many hold the treatment.

    The column of zeros that a randomized design without covariates carries repeats the
    intercept, so it is not counted. A regression per treatment group reads no treatment column.
    """
    from .data.validate import RANDOMIZED_INTERCEPT

    covariates = sum(name != RANDOMIZED_INTERCEPT for name in data.covariate_names)
    covariates += bool(data.has_intermediate)
    if by_arm:
        return covariates, 0
    if data.treatment_kind == "vector":
        treatment = int(data.component_design().shape[1])
    else:
        treatment = int(data.treatment_block(np.zeros(1)).shape[1])
    return covariates + treatment, treatment


def _mechanism_columns(data: Any) -> int:
    """The covariate columns of the treatment model, less the zeros of a design with none."""
    from .data.validate import RANDOMIZED_INTERCEPT

    return sum(name != RANDOMIZED_INTERCEPT for name in data.mechanism_covariate_names)


def _candidates(data: Any, design: DesignColumns, *, by_arm: bool) -> list[_Candidate]:
    """Every ratio the fit is read by, each with its limit."""
    from ._support_rows import CLUSTER_WIDTH_CAP, DESIGN_WIDTH_LIMIT
    from .inference.cluster import arms_vary_by_cluster

    weights = np.asarray(data.weights, dtype=float)
    # The rows the outcome regression is fitted on.
    fitted: BoolArray = (
        np.asarray(data.observed, dtype=bool)
        & np.asarray(data.treatment_recorded, dtype=bool)
        & (weights > 0.0)
    )
    weights = weights[fitted]
    arms: list[BoolArray] = []
    if data.has_arms:
        treatment = np.asarray(data.treatment, dtype=float)[fitted]
        arms = [treatment == code for code in data.arm_codes]
    grouped = bool(arms) and (by_arm or design.treatment_products)
    within = design.total if by_arm else design.within_arm

    replicates = getattr(data, "replicates", None)
    units = data.cluster if replicates is None else replicates.groups
    found: list[_Candidate] = []
    by_row = True
    if units is not None:
        codes = np.unique(np.asarray(units)[fitted], return_inverse=True)[1].reshape(-1)
        count = int(codes.max()) + 1 if codes.size else 0
        rows = np.bincount(codes, minlength=count).astype(float)

        def clusters(mass: FloatArray) -> float:
            return _kish(np.bincount(codes, weights=mass, minlength=count))

        # A dose has no shares to test, so its clusters are its units.
        differ = not arms or arms_vary_by_cluster(arms, codes, rows)
        by_row = not differ
        limit = DESIGN_WIDTH_LIMIT if differ else CLUSTER_WIDTH_CAP
        found.append(
            _Candidate(
                design.total,
                clusters(weights),
                "clusters" if differ else "equal_clusters",
                limit,
            )
        )
        if grouped:
            smallest = min(clusters(weights * arm) for arm in arms)
            found.append(
                _Candidate(
                    within, smallest, "arm_clusters" if differ else "arm_equal_clusters", limit
                )
            )
    if by_row:
        found.append(_Candidate(design.total, _kish(weights), "rows", DESIGN_WIDTH_LIMIT))
        if grouped:
            smallest = min(_kish(weights[arm]) for arm in arms)
            found.append(_Candidate(within, smallest, "arm_rows", DESIGN_WIDTH_LIMIT))
    if data.family == "binomial":
        # A regression reads its events row by row, also beside clusters.
        outcome = np.asarray(data.outcome, dtype=float)[fitted]
        # One regression per treatment group has no pooled count.
        if not by_arm:
            events = 4.0 * rarest_class(outcome, weights)
            found.append(_Candidate(design.total, events, "events", DESIGN_WIDTH_LIMIT))
        if grouped:
            fewest = 4.0 * min(rarest_class(outcome[arm], weights[arm]) for arm in arms)
            found.append(_Candidate(within, fewest, "arm_events", DESIGN_WIDTH_LIMIT))
    return found


def _answers(studied: tuple[int, float], columns: int, units: float) -> bool:
    """Whether a studied design has at least the columns and at most the units of a fit."""
    return columns <= studied[0] and units >= studied[1] * (1.0 - _TOLERANCE)


def design_width(
    estimator: Any,
    data: Any,
    estimands: Sequence[str],
    *,
    row: str | None = None,
    fits_outcome: bool | None = None,
) -> DesignWidth | None:
    """The width of a point fit's in-sample outcome regression, against its limit.

    Each ratio of columns to units is compared with its own limit. A design that a study of
    ``row`` ran answers the ratio of its unit first. The largest ratio that remains, relative to
    its limit, governs. An in-sample learned rule has no ratio to its rows: choosing a rule and
    scoring it on the same rows biases its value upward, so its label holds only up to the size its
    studies ran, and there its events are read as on any fit.

    Parameters
    ----------
    estimator : TMLE
        The estimator. It is read and never modified.
    data : CausalData
        The prepared data.
    estimands : sequence of str
        The resolved estimand names.
    row : str or None, default None
        The id of the fit's support row, whose studied designs apply.
    fits_outcome : bool or None, default None
        Whether a retarget reads fitted outcome regressions. Omit for an initial fit.

    Returns
    -------
    DesignWidth or None
        ``None`` for a cross-fitted fit, a fit with no outcome regression on the covariates, and
        an outcome learner outside the Donsker classes, which has a reason of its own. A width
        that cannot be read is returned as past its limit, with the error's name.
    """
    from ._support import donsker, point_scheme

    if point_scheme(estimator) != "in_sample":
        return None
    if str(getattr(estimator, "_assessment_method", "")) == "adaptive_iptw":
        return None
    if fits_outcome is None:
        flags = getattr(estimator, "_plan_flags", None)
        fits_outcome = True if flags is None else flags(data, estimands).get("fit_outcome", True)
    if not fits_outcome or not donsker(estimator.outcome_learner):
        return None
    learned = getattr(estimator, "learned_rule", None) is not None
    needs_bounds = data.family != "binomial" and getattr(estimator, "q_bounds", None) is None
    try:
        width = _read_width(estimator, data, row, learned=learned)
    except Exception as error:
        width = DesignWidth(
            0,
            0.0,
            "learned_rule" if learned else "rows",
            None,
            None,
            past=True,
            unread=type(error).__name__,
        )
    return replace(width, needs_bounds=needs_bounds, learned=learned)


def _read_width(estimator: Any, data: Any, row: str | None, *, learned: bool) -> DesignWidth:
    """The width of a fit that has one."""
    from ._support_rows import LEARNED_RULE_DESIGN, STUDIED_DESIGNS

    by_arm = bool(getattr(estimator, "outcome_by_arm", False))
    columns, treatment = _input_columns(data, by_arm=by_arm)
    design = design_columns(
        estimator.outcome_learner, columns, treatment, indicators=bool(data.has_arms)
    )
    candidates = _candidates(data, design, by_arm=by_arm)
    if learned:
        # Rows are counted even beside clusters, which no in-sample learned-rule study ran.
        weights = np.asarray(data.weights, dtype=float)
        read = np.asarray(data.observed, dtype=bool) & np.asarray(data.treatment_recorded)
        units = _kish(weights[read])
        inside = not design.lower_bound and _answers(LEARNED_RULE_DESIGN, design.total, units)
        few = [item for item in candidates if item.unit in _EVENT_UNITS]
        fewest = max(few, key=lambda item: item.excess, default=None)
        if not inside or fewest is None or fewest.excess <= 1.0 + _TOLERANCE:
            return DesignWidth(
                design.total,
                units,
                "learned_rule",
                None,
                LEARNED_RULE_DESIGN,
                past=not inside,
                lower_bound=design.lower_bound,
            )
        # Inside the studied size, a rare outcome narrows the interval as on any other fit.
        candidates = few
    studied = {
        pair.unit: (pair.columns, pair.units)
        for pair in STUDIED_DESIGNS.get(row or "", ())
        if pair.kind is None
    }
    open_ratios = [
        item
        for item in candidates
        if design.lower_bound
        or item.unit not in studied
        or not _answers(studied[item.unit], item.columns, item.units)
    ]
    governing = max(open_ratios or candidates, key=lambda item: item.excess)
    return DesignWidth(
        governing.columns,
        governing.units,
        governing.unit,
        governing.limit,
        studied.get(governing.unit),
        past=bool(open_ratios) and governing.excess > 1.0 + _TOLERANCE,
        lower_bound=design.lower_bound,
        others=sum(item.excess > 1.0 + _TOLERANCE for item in open_ratios) > 1,
    )


# -------------------------------------------------------------------------------- the texts


#: The kinds whose interval reads refitted estimates and no training residual.
_REFIT_KINDS: Final[frozenset[str]] = frozenset({"bootstrap", "bootstrap_bca", "bootstrap_band"})


#: The openings that identify a width sentence inside a support reason.
_WIDE_OPENING: Final[str] = "The outcome model fits"
_UNREAD_OPENING: Final[str] = "The number of columns the outcome model fits"

_ROLE_WORDS: Final[dict[Role, str]] = {
    "outcome": "outcome model",
    "hazard": "hazard model",
    "continuation": "model of the later hazards",
    "covariate": "model of a covariate",
    "treatment": "model of the natural treatment",
}
#: The opening of a longitudinal width sentence. It holds no text of the user's.
_WIDE_NODE: Final[re.Pattern[str]] = re.compile(
    rf"(?:At visit \d+|Over all visits) the (?:{'|'.join(_ROLE_WORDS.values())}) .*?fits "
)

#: Said beside a count of events when a second ratio of the model is past its limit.
_ANOTHER_RATIO: Final[str] = "Another count of the model is past its limit too."

#: The point sentence whose governing ratio counts the events of one arm.
_WIDE_ARM_EVENTS: Final[re.Pattern[str]] = re.compile(
    rf"{_WIDE_OPENING} ([\d,]+) columns? to ([\d,.]*\d) effective events, or non-events if fewer, "
    "in the treatment group with the fewest"
)


def states_wide_design(reason: str) -> bool:
    """Whether a support reason holds the sentence of a width past its limit.

    It reads the saved text, so a loaded result and a derived estimate answer as the fit did.
    The sentence on the size of a learned rule's studies does not count. The one on its events
    does.

    Parameters
    ----------
    reason : str
        An estimate's ``support.reason``.

    Returns
    -------
    bool
        ``True`` when the outcome regression was past its limit. A width that could not be read
        answers :func:`states_unread_width`.
    """
    return f"{_WIDE_OPENING} " in reason or _WIDE_NODE.search(reason) is not None


def wide_arm_events(reason: str) -> tuple[tuple[int, float], ...] | None:
    """The columns and events of each width sentence whose one ratio past its limit is an arm's.

    Parameters
    ----------
    reason : str
        An estimate's ``support.reason``.

    Returns
    -------
    tuple of tuple of int and float, or None
        The columns of one arm and the effective events of the arm with the fewest, as printed.
        ``None`` when the reason holds no width sentence, or one of another unit, of a second
        ratio past its limit or of a width that is only a lower bound.
    """
    found = _WIDE_ARM_EVENTS.findall(reason)
    if not found or len(found) != reason.count(f"{_WIDE_OPENING} "):
        return None
    if _ANOTHER_RATIO in reason or _WIDE_NODE.search(reason):
        return None
    return tuple(
        (int(columns.replace(",", "")), float(events.replace(",", ""))) for columns, events in found
    )


def states_unread_width(reason: str) -> bool:
    """Whether a support reason says that the width could not be read.

    Parameters
    ----------
    reason : str
        An estimate's ``support.reason``.

    Returns
    -------
    bool
        ``True`` when no limit on the width was checked.
    """
    return f"{_UNREAD_OPENING} " in reason


def design_width_passage(reason: str) -> str | None:
    """Find the complete width explanation already covered by a fit note.

    Parameters
    ----------
    reason : str
        The saved support reason of one estimate.

    Returns
    -------
    str or None
        The width explanation through its advice, or ``None`` if incomplete or absent.
    """
    for opening in (_WIDE_OPENING, _UNREAD_OPENING):
        _, start, rest = reason.partition(f"{opening} ")
        if start:
            for needs_bounds in (False, True):
                body, advice, _ = rest.partition(in_sample_advice(needs_bounds=needs_bounds))
                if advice:
                    return start + body + advice
    return None


def _count_text(units: float) -> str:
    """A unit count: whole when it is within rounding of a whole number or large."""
    nearest = round(units)
    if abs(units - nearest) <= 1e-6 * max(1.0, units) or units >= 1000.0:
        return f"{nearest:,}"
    return f"{units:,.1f}"


def design_width_reason(classification: Classification, kind: Kind) -> str | None:
    """The sentence of a width past its limit, for one kind of estimate.

    Only an influence-curve interval reads the training residuals, so only its sentence says that
    the interval can be too narrow. For a bootstrap interval, or a replicate variance that refits,
    the sentence says only how far the label extends. The width moves an interval and not its
    estimate, so an ordinary point estimate takes no sentence, while the value of a learned rule
    does, because its point is biased.

    Parameters
    ----------
    classification : Classification
        The fit's classification.
    kind : str
        The kind the estimate needs from its row.

    Returns
    -------
    str or None
        The sentences, or ``None`` when the width is inside its limit or does not bear on
        ``kind``.
    """
    width = classification.design_width
    if width is None or not width.past:
        return None
    learned = width.unit == "learned_rule"
    if kind == "point" and not learned:
        return None
    advice = wide_design_advice(width)
    if width.unread is not None:
        return (
            f"{_UNREAD_OPENING} could not be read "
            f"({width.unread}), so no limit on it was checked. {advice}"
        )
    least = "at least " if width.lower_bound else ""
    if learned:
        assert width.studied is not None
        most, fewest = width.studied
        undeclared = (
            "The learner's class does not declare how many columns it fits "
            f"({DESIGN_COLUMNS_DECLARATION}), so its width cannot be compared with those studies. "
            if width.lower_bound
            else ""
        )
        return (
            f"The rule was learned and evaluated on the same {_count_text(width.units)} "
            f"{_UNIT_WORDS[width.unit][0]} with "
            f"{least}{_columns_text(width.columns)}. The studies of such a rule ran at most "
            f"{most} columns on at least {_count_text(fewest)} rows. With more columns or fewer "
            "rows the estimated value can be too high and its interval can miss. "
            + undeclared
            + advice
        )
    assert width.limit is not None
    units, unit = _UNIT_WORDS[width.unit]
    capped = width.unit in ("equal_clusters", "arm_equal_clusters")
    events = width.unit in _EVENT_UNITS
    scale = 4.0 if events else 1.0
    limit = f"{width.limit:.2f}"
    value = scale * width.ratio
    ratio = f"{value:.3f}"
    if float(ratio) <= scale * width.limit:
        ratio = distinct_texts(value, scale * width.limit, spec=".3g")[0]
    # No ratio is printed over no event at all.
    per = f" ({least}{ratio} per {unit})" if width.units > 0.0 else ""
    opening = (
        f"{_WIDE_OPENING} {least}{_columns_text(width.columns)} to "
        f"{_count_text(width.units / scale)} {units}{per}"
    )
    if capped:
        beyond = (
            ""
            if width.studied is None
            else f", or to {width.studied[0]} columns on {_count_text(width.studied[1])} {units}"
        )
        return f"{opening}. This label extends to {limit} per {unit}{beyond}. {advice}"
    options = dict(classification.key.options)
    refit = kind in _REFIT_KINDS or options.get("replicate_variance") == "refit"
    if events:
        if width.others:
            advice = f"{_ANOTHER_RATIO} {advice}"
        extent = f"This label needs at least {1.0 / (scale * width.limit):g} events per column"
        beyond = (
            ""
            if width.studied is None
            else f", or at most {width.studied[0]} columns on "
            f"{_count_text(width.studied[1] / scale)} events"
        )
        if refit:
            return (
                f"{opening} and is evaluated on the same rows. {extent}{beyond} for this kind of "
                f"interval. {advice}"
            )
        return (
            f"{opening} and is evaluated on the same rows. {extent}{beyond}. With fewer the "
            f"residuals the interval reads can be too small, and the interval too narrow. {advice}"
        )
    if refit:
        extent = (
            f"This label extends to {limit} for this kind of interval."
            if width.studied is None
            else f"This row's study ran at most {width.studied[0]} columns on "
            f"{_count_text(width.studied[1])} {units}."
        )
        return f"{opening} and is evaluated on the same rows. {extent} {advice}"
    return (
        f"{opening} and is evaluated on the same rows. Above {limit} the residuals the interval "
        "reads can be too small, and the interval too narrow. The count is of columns offered to "
        f"the learner, not of those a penalty keeps. {advice}"
    )


@dataclass(frozen=True)
class G14Scope:
    """Identify the two fits behind a three-arm difference.

    Parameters
    ----------
    target : Target
        The statistic, plans, visit and cause of the estimate.
    plans : tuple of Descriptor
        The fitted plans through visit 3, in contrast order.
    labels : tuple of str
        The names that link the plans to their regressions.
    mates : bool
        Whether both fits have complete row and event counts at visit 3.
    """

    target: Target
    plans: tuple[Descriptor, ...]
    labels: tuple[str, ...]
    mates: bool

    def answers(self, item: RegressionWidth, kind: str, interval: str) -> bool:
        """Match only a terminal read of the scored difference or its reverse."""
        from ._studied_widths import G14_TERMINAL

        t = self.target
        pair = G14_TERMINAL.get(item.unit)
        return (
            self.mates
            and item.row == "G14.three_arm"
            and (kind, interval) == ("wald", "wald")
            and (t.statistic, t.visit, t.cause) == ("difference", 3, 0)
            and t.regimens in (("2", "0"), ("0", "2"))
            and self.plans == t.regimens
            and item.plan in self.labels
            and item.cause is None
            and item.role == "outcome"
            and item.shared is False
            and item.visit == 3
            and item.horizon == 3
            and item.unread is None
            and not item.lower_bound
            and isinstance(item.columns, int)
            and item.columns > 0
            and math.isfinite(item.units)
            and pair is not None
            and _answers(pair, item.columns, item.units)
            and (item.unit != "events" or item.units >= 4 * item.columns)
        )


def open_regressions(
    items: Iterable[RegressionWidth],
    kind: Kind,
    interval: TargetInterval,
    scope: G14Scope | None = None,
) -> tuple[RegressionWidth, ...]:
    """The ratios of an estimate that no studied design of the fit's row answers.

    Parameters
    ----------
    items : iterable of RegressionWidth
        The ratios past their limits.
    kind : str
        The kind of the estimate.
    interval : str
        The interval it shows. The width moves an interval and not its estimate, so ``"point"``
        leaves none open.
    scope : G14Scope or None
        The fitted plans and counts checked for the three-arm exception.

    Returns
    -------
    tuple of RegressionWidth
        In the order given.
    """
    from ._support_rows import STUDIED_DESIGNS

    if interval == "point":
        return ()
    return tuple(
        item
        for item in items
        if not (scope and scope.answers(item, kind, interval))
        and not any(
            pair.answers(item, kind, interval) for pair in STUDIED_DESIGNS.get(item.row or "", ())
        )
    )


def regression_width_reason(
    items: Sequence[RegressionWidth], kind: Kind, interval: TargetInterval
) -> str:
    """The sentences of a longitudinal estimate that reads regressions past their limits.

    They name the regression with the largest excess and count the others.

    Parameters
    ----------
    items : sequence of RegressionWidth
        The ratios that remain (:func:`open_regressions`), at least one.
    kind : str
        The kind of the estimate.
    interval : str
        The interval it shows. A percentile or BCa interval, a studentized bootstrap band and a
        variance from refits read no training residual, so their sentence says only how far the
        label extends.

    Returns
    -------
    str
        The sentences, with the advice.
    """
    item = max(items, key=lambda one: one.excess)
    if item.unread is not None:
        return (
            f"{_UNREAD_OPENING} could not be read "
            f"({item.unread}), so no limit on it was checked. {item.advice}"
        )
    assert item.role is not None
    where = "Over all visits" if item.visit is None else f"At visit {item.visit}"
    named = [] if item.plan is None else [f'plan "{item.plan}"']
    named += [] if item.cause is None else [f'cause "{item.cause}"']
    owner = f"of {' and '.join(named)} " if named else ""
    least = "at least " if item.lower_bound else ""
    events = item.unit == "events"
    units = item.units / 4.0 if events else item.units
    words, unit = _UNIT_WORDS[item.unit]
    if events and item.role in ("covariate", "treatment"):
        words, unit = "effective rows in its smallest class", "row"
    limit = 4.0 * item.limit if events else item.limit
    value = _ratio(item.columns, units)
    ratio = f"{value:.3f}"
    if float(ratio) <= limit:
        ratio = distinct_texts(value, limit, spec=".3g")[0]
    opening = (
        f"{where} the {_ROLE_WORDS[item.role]} {owner}"
        f"fits {least}{_columns_text(item.columns)} to {_count_text(units)} {words} "
        f"({least}{ratio} per {unit})"
    )
    others = len({one.regression for one in items} - {item.regression})
    also = ""
    if others:
        counted = "1 other regression" if others == 1 else f"{others} other regressions"
        also = f"The estimate reads {counted} past the limit too. "
    refit = item.refits or kind in _REFIT_KINDS or interval in ("percentile", "bca")
    extent = (
        f"This label needs at least {1.0 / limit:g} {unit}s per column"
        if events
        else f"This label extends to {limit:.2f} per {unit}"
    )
    if item.unit.endswith("equal_clusters"):
        return f"{opening}. {extent}. {also}{item.advice}"
    if refit:
        return (
            f"{opening} and is evaluated on the same rows. {extent} for this kind of interval. "
            f"{also}{item.advice}"
        )
    if events:
        return (
            f"{opening} and is evaluated on the same rows. {extent}. With fewer the residuals the "
            f"interval reads can be too small, and the interval too narrow. {also}{item.advice}"
        )
    return (
        f"{opening} and is evaluated on the same rows. Above {limit:.2f} the residuals the "
        "interval reads can be too small, and the interval too narrow. The count is of columns "
        f"offered to the learner, not of those a penalty keeps. {also}{item.advice}"
    )


def longitudinal_advice(estimator: str, *, needs_bounds: bool) -> str:
    """What to do about a wide regression of an in-sample longitudinal fit.

    Parameters
    ----------
    estimator : str
        The fitted method, the ``estimator`` of the result's configuration.
    needs_bounds : bool
        Whether cross-fitting the outcome would first need its bounds declared.

    Returns
    -------
    str
        One or two sentences. The two g-computation estimators cannot be cross-fitted.
    """
    if estimator in ("gcomp", "parametric_gformula"):
        return (
            "Adjust for fewer covariates chosen before looking at the outcomes, or fit LTMLE with "
            "n_folds of five or more."
        )
    if needs_bounds:
        return in_sample_advice(needs_bounds=True)
    return (
        "Cross-fit (n_folds of five or more, or cross_fitting=CrossFitting() on a study), or "
        "adjust for fewer covariates chosen before looking at the outcomes."
    )


def _columns_text(columns: int) -> str:
    return f"{columns:,} column" + ("" if columns == 1 else "s")


def wide_design_advice(width: DesignWidth) -> str:
    """What to do about a width past its limit.

    Parameters
    ----------
    width : DesignWidth
        The width.

    Returns
    -------
    str
        One or two sentences (:func:`in_sample_advice`). An outcome with no declared bounds is
        not sent to a cross-fit that cleverly would refuse.
    """
    if width.learned:
        return (
            "Cross-fitting (cross_fit=True) evaluates each rule on rows that did not learn it, "
            "and estimates the cross-fitted learned-rule value, a different target."
        )
    return in_sample_advice(needs_bounds=width.needs_bounds)


def in_sample_advice(*, needs_bounds: bool) -> str:
    """The two ways out of a wide in-sample fit, in the order the outcome's scale allows.

    Parameters
    ----------
    needs_bounds : bool
        Whether cross-fitting the outcome would first need its bounds declared.

    Returns
    -------
    str
        One or two sentences.
    """
    if needs_bounds:
        return (
            "Adjust for fewer covariates chosen before looking at the outcomes. Cross-fitting "
            "also removes the problem, but needs the outcome's true bounds declared as q_bounds."
        )
    return (
        "Cross-fit (cross_fit=True), or adjust for fewer covariates chosen before looking at the "
        "outcomes."
    )
