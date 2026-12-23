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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from .utils.text import distinct_texts

if TYPE_CHECKING:
    from ._support import Classification, Kind
    from ._typing import BoolArray, FloatArray

__all__ = [
    "DESIGN_COLUMNS_DECLARATION",
    "DesignColumns",
    "DesignWidth",
    "WidthUnit",
    "design_columns",
    "design_width",
    "design_width_passage",
    "design_width_reason",
    "in_sample_advice",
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
#: smallest treatment group. ``"learned_rule"``: the effective rows of an in-sample learned rule.
WidthUnit = Literal[
    "rows",
    "clusters",
    "equal_clusters",
    "arm_rows",
    "arm_clusters",
    "arm_equal_clusters",
    "learned_rule",
]

_UNIT_WORDS: Final[dict[str, tuple[str, str]]] = {
    "rows": ("effective rows", "row"),
    "clusters": ("effective clusters", "cluster"),
    "equal_clusters": ("effective clusters", "cluster"),
    "arm_rows": ("effective rows in the smallest treatment group", "row"),
    "arm_clusters": ("effective clusters in the smallest treatment group", "cluster"),
    "arm_equal_clusters": ("effective clusters in the smallest treatment group", "cluster"),
    "learned_rule": ("effective rows", "row"),
}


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
        Its effective units.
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

    @property
    def ratio(self) -> float:
        """The columns per unit, infinite when a unit count is zero."""
        return _ratio(self.columns, self.units)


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
    input columns are a lower bound.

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
    its limit, governs. An in-sample learned rule has no ratio: choosing a rule and scoring it on
    the same rows biases its value upward, so its label holds only up to the size its studies ran.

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
    return replace(width, needs_bounds=needs_bounds)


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
        return DesignWidth(
            design.total,
            units,
            "learned_rule",
            None,
            LEARNED_RULE_DESIGN,
            past=not inside,
            lower_bound=design.lower_bound,
        )
    studied = {unit: (most, fewest) for most, fewest, unit in STUDIED_DESIGNS.get(row or "", ())}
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
    )


# -------------------------------------------------------------------------------- the texts


#: The kinds whose interval reads refitted estimates and no training residual.
_REFIT_KINDS: Final[frozenset[str]] = frozenset({"bootstrap", "bootstrap_bca", "bootstrap_band"})


#: The openings that identify a width sentence inside a support reason.
_WIDE_OPENING: Final[str] = "The outcome model fits"
_UNREAD_OPENING: Final[str] = "The number of columns the outcome model fits"


def states_wide_design(reason: str) -> bool:
    """Whether a support reason holds the sentence of a width past its limit.

    It reads the saved text, so a loaded result and a derived estimate answer as the fit did.
    The sentence of a learned rule does not count: its advice is in its fit warning.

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
    return f"{_WIDE_OPENING} " in reason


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
    limit = f"{width.limit:.2f}"
    ratio = f"{width.ratio:.3f}"
    if float(ratio) <= width.limit:
        ratio = distinct_texts(width.ratio, width.limit, spec=".3g")[0]
    opening = (
        f"{_WIDE_OPENING} {least}{_columns_text(width.columns)} to "
        f"{_count_text(width.units)} {units} ({least}{ratio} per {unit})"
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
    if width.unit == "learned_rule":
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
