r"""Registered evidence for the omitted-variable limits of a plain fit.

A bound is *plain* when :func:`cleverly.sensitivity.bound_features` gives it no feature, such as
the bound of a complete-data average treatment effect. The two studies of the ``ovb_limit`` rows,
``ovb-limit-default-level`` and the studies whose fits it reads, hold no such fit. This study
measures each one-sided limit that ``omitted_variable_bounds`` reports on one, at the default
level, 0.95, and at 0.975.

One law gives a continuous and a binary outcome, with :math:`W \sim N(0, I_p)`:

.. math::

    \operatorname{logit} g = -0.4 + 0.4 W_1 - 0.3 W_2 + 0.2 W_3, \qquad
    m = 0.5 W_1 - 0.4 W_2 + 0.3 W_4.

The continuous outcome is :math:`1 + A + m + N(0, 1)`, and the binary one has
:math:`\operatorname{logit} Q = -0.5 + 0.8 A + m`. :math:`W_4` enters the outcome only, and the
other covariates are noise that the nuisance models still fit. The adaptive law has three
covariates, :math:`\operatorname{logit} g = -0.4 + 0.5 \sin(1.5 W_1) - 0.3 W_2` and
:math:`m = 0.6 \cos(1.5 W_1) + 0.4 W_2`.

=====  ==========  ===============================  =====  =====  ==  =======================
cell   outcome     learners                         folds  n      p   strengths
=====  ==========  ===============================  =====  =====  ==  =======================
C5     continuous  linear and logistic, no penalty  5      2,000  10  default, measured
C10    continuous  the same                         10     2,000  10  default, measured
B5     binary      the same                         5      2,000  10  default, measured
B10    binary      the same                         10     2,000  10  default, measured
B0     binary      the same                         off    2,000  10  default, measured, strong
LC10   continuous  the same                         10     8,000  20  default, measured
LB10   binary      the same                         10     8,000  20  default, measured
LB0    binary      the same                         off    8,000  20  default, strong
AC10   continuous  splines, cross-validated         10     2,000  3   default, measured
AB10   binary      splines, cross-validated         10     2,000  3   default, measured
=====  ==========  ===============================  =====  =====  ==  =======================

Each fit reads both ends of the five estimands of a two-arm study. The target of an end is
:math:`\psi \pm S \sigma \nu` of the law, which can lie outside the range of a binary outcome.
The parametric cells carry the claim. The adaptive cells show the estimator with learners that
have to approximate the nuisance functions, and every row of the study reports the nuisance
errors beside the coverage, so a learner's miss can be told from a defect of the estimator.

B5 and B10 read one more end, the lower end of the arm-1 mean at the strong confounder. It has no
verdict. On the same draws the study also reads the limit that the package reported before X326,
the logit interval of the estimate at the moved end (:func:`old_limit`), and that control must
fail the coverage band.

The property phase is the gate (:mod:`tests.studies.ovb_limit_plain_properties`). The primary
phase reads each end at the default strengths under the shared performance tests. A primary row
holds both 0.975 limits about **one end**: its far side is not a number the package reports.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, OutcomeTailWarning
from cleverly.inference.cluster import influence_variance
from cleverly.sensitivity import omitted_variable as ov
from cleverly.sensitivity._limits import bound_limits
from cleverly.validation._interpretation import event_count
from tests.parallel import STUDY_JOBS
from tests.studies import _learned_rule_ovb_limits_law as rules
from tests.studies import ovb_limit_coverage as regimes
from tests.studies import ovb_limit_default_level as default_level
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

PRIMARY_REPLICATES = 4_000
PRIMARY_N = 2_000
LARGE_N = 8_000

SEED = 2026032601
RESAMPLING_SEED = 2026032602

#: The strengths ``(cf_y, cf_d, rho)``: the package's defaults, those of the other ``ovb_limit``
#: rows, and a strong confounder.
STRENGTHS = {
    "default": (0.03, 0.03, 1.0),
    "measured": (0.3, 0.2, 1.0),
    "strong": (0.5, 0.5, 1.0),
}

DEFAULT_LEVEL = 0.95
UPPER_LEVEL = 0.975
#: The levels of the controls: each fails the gate it is read against.
LOW_LEVEL = 0.85
HIGH_LEVEL = 0.995
GATED_LEVELS = (DEFAULT_LEVEL, UPPER_LEVEL)
EVERY_LEVEL = (*GATED_LEVELS, LOW_LEVEL, HIGH_LEVEL)

#: The strength the primary phase reads.
PRIMARY_STRENGTH = "default"

ESTIMANDS = ("ate", "att", "atc", "ey1", "ey0")
#: Each end of a bound and its side.
ENDS = {"lower": -1.0, "upper": 1.0}

#: The declared range of the continuous outcome.
Q_BOUNDS = (-40.0, 45.0)


@dataclass(frozen=True)
class Cell:
    """One fit of the study.

    Parameters
    ----------
    family : {"gaussian", "binomial"}
        The outcome.
    folds : int
        The cross-fitting folds, and 0 for a fit in sample.
    n, p : int
        The sample size and the number of covariates.
    strengths : tuple of str
        The strengths that carry a verdict, keys of :data:`STRENGTHS`.
    control : str
        The strength that the two level controls are read at.
    adaptive : bool
        Whether the cell takes the adaptive law and learners.
    """

    family: str
    folds: int
    n: int
    p: int
    strengths: tuple[str, ...]
    control: str = "measured"
    adaptive: bool = False


_WEAK = ("default", "measured")
CELLS: dict[str, Cell] = {
    "C5": Cell("gaussian", 5, PRIMARY_N, 10, _WEAK),
    "C10": Cell("gaussian", 10, PRIMARY_N, 10, _WEAK),
    "B5": Cell("binomial", 5, PRIMARY_N, 10, _WEAK),
    "B10": Cell("binomial", 10, PRIMARY_N, 10, _WEAK),
    "B0": Cell("binomial", 0, PRIMARY_N, 10, (*_WEAK, "strong")),
    "LC10": Cell("gaussian", 10, LARGE_N, 20, _WEAK),
    "LB10": Cell("binomial", 10, LARGE_N, 20, _WEAK),
    "LB0": Cell("binomial", 0, LARGE_N, 20, ("default", "strong"), control="strong"),
    "AC10": Cell("gaussian", 10, PRIMARY_N, 3, _WEAK, adaptive=True),
    "AB10": Cell("binomial", 10, PRIMARY_N, 3, _WEAK, adaptive=True),
}

#: The registry row that each cell's verdict licenses. The adaptive cells license none.
ROWS = {
    "cross-fitted continuous": ("C5", "C10", "LC10"),
    "cross-fitted binary": ("B5", "B10", "LB10"),
    "in-sample binary": ("B0", "LB0"),
}

#: The cells and the end that the control of the old rule is read on, at the strong confounder.
OLD_RULE_CELLS = ("B5", "B10")
OLD_RULE_END = ("ey1", "lower")

#: The least event count that each binary cell's registry row covers: the largest multiple of 25
#: that is at most the 5th percentile, and at least the minimum, of the smallest arm count of
#: events or non-events over the primary draws of the row's cells at n = 2,000. The counts are a
#: function of the seeds alone, so the floor was fixed before any fit
#: (:func:`event_floor`, recomputed by the design test).
EVENT_FLOORS = dict.fromkeys(("B5", "B10", "B0", "LB10", "LB0", "AB10"), 275)


def reads(cell: str, estimand: str, end: str) -> dict[str, tuple[float, ...]]:
    """The levels read at each strength of one bound end."""
    spec = CELLS[cell]
    out = {
        strength: EVERY_LEVEL if strength == spec.control else GATED_LEVELS
        for strength in spec.strengths
    }
    if cell in OLD_RULE_CELLS and (estimand, end) == OLD_RULE_END:
        out["strong"] = GATED_LEVELS
    return out


def gated(cell: str, strength: str) -> bool:
    """Whether the ends of ``cell`` state a verdict at ``strength``."""
    return strength in CELLS[cell].strengths


#: The property families.
DEFAULT_FAMILY = "default_level_coverage"
UPPER_FAMILY = "upper_level_coverage"
LOW_FAMILY = "level_control"
HIGH_FAMILY = "wide_level_control"
OLD_FAMILY = "moved_logit_control"
FAMILIES = (DEFAULT_FAMILY, UPPER_FAMILY, LOW_FAMILY, HIGH_FAMILY, OLD_FAMILY)


def property_cells(cell: str) -> tuple[str, ...]:
    """The rows of one draw of ``cell``, ``<cell>_<estimand>_<end>__<strength>``, in row order."""
    return tuple(
        f"{cell}_{estimand}_{end}__{strength}"
        for estimand in ESTIMANDS
        for end in ENDS
        for strength in reads(cell, estimand, end)
    )


_EVERY = tuple(name for cell in CELLS for name in property_cells(cell))
_CONTROLS = tuple(
    f"{cell}_{estimand}_{end}__{spec.control}"
    for cell, spec in CELLS.items()
    for estimand in ESTIMANDS
    for end in ENDS
)
PROPERTY_CELLS = {
    DEFAULT_FAMILY: _EVERY,
    UPPER_FAMILY: _EVERY,
    LOW_FAMILY: _CONTROLS,
    HIGH_FAMILY: _CONTROLS,
    OLD_FAMILY: tuple(f"{cell}_{'_'.join(OLD_RULE_END)}__strong" for cell in OLD_RULE_CELLS),
}

SCENARIOS = {
    cell: tuple(f"{estimand}_{end}" for estimand in ESTIMANDS for end in ENDS) for cell in CELLS
}
#: What a sharded run's last shard fits (:mod:`tests.canonical.sharded_run`).
PRIMARY_SCENARIOS = tuple(SCENARIOS)

#: How each red cell is read, declared before the run.
RED_CELL_READINGS = {
    "every red cell": (
        "diagnosed first, by its bias in standard errors, its SE ratio and, on an adaptive cell, "
        "the nuisance errors. No band, level, strength, size, law, learner or seed moves after "
        "a verdict is seen, no row is split by estimand, and no reading restores a license"
    ),
    DEFAULT_FAMILY: (
        "on a parametric cell, removes 0.95 from the registry row the cell licenses. A red cell "
        "at n = 8,000 removes it from the row of its outcome and scheme as well. A lower cap on "
        "p^2 / n may be tried only under a fresh declaration"
    ),
    UPPER_FAMILY: "the same for 0.975; a row with no level left is not registered",
    "adaptive cells": (
        "a defect suspect. Every draw of the cell is refitted with the correct parametric "
        "nuisances of the adaptive law, under the same folds and gates (`diagnose` of the "
        "properties module). If the cell is red there too, the estimator is at fault, and the cross-fitted row of "
        "that outcome loses the level. If it is green, the learner missed: the cell is published "
        "red with an owner, the row stays, and its sentence gives the measured shortfall beside "
        "the nuisance errors. No learner is swapped"
    ),
    "refusals": "a defect suspect: the package withheld the limits of a plain fit",
    "in-scope share": "a design defect: the row gains nothing from this study",
    "paired levels": "a harness defect: the study did not tell the two levels apart",
    LOW_FAMILY: "a harness defect: fix it and run again under a fresh declaration",
    HIGH_FAMILY: "a harness defect: fix it and run again under a fresh declaration",
    OLD_FAMILY: (
        "a harness defect: the study does not see the shortfall that the repair of X326 removed"
    ),
    "primary phase": (
        "a defect suspect at the default strengths, diagnosed before the cell's registry row "
        "changes; it withholds 0.975 and 0.95 from the row unless the diagnosis finds no defect "
        "in the limits and the property cells pass"
    ),
}

#: What a passing cell whose 99% interval lies wholly below nominal means.
GREEN_CELL_READING = (
    "passes, because the band starts at 0.92 and the floor at 0.955, but shows coverage inside "
    "the band and not nominal coverage. The bias of a cross-fitted end toward the estimate, of "
    "order p / sqrt(n) standard errors, is expected. The evidence page names the cell with its "
    "coverage, and the row's sentence gives the lowest coverage of its cells"
)

STUDY = StudyRecord(
    name="omitted-variable bound limits of a plain fit",
    slug="ovb-limit-plain",
    artifacts=ROOT / "tests" / "canonical" / "ovb_limit_plain",
    document="docs/technical-reference/method-evidence/ovb-limit-plain.md",
    anchor="omitted-variable-bound-limits-of-a-plain-fit",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    scenario_n={cell: spec.n for cell, spec in CELLS.items() if spec.n != PRIMARY_N},
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-ovb-limit-plain",
    reference=None,
    failure_bound={"cleverly-ovb-limit-plain": 0.01},
    modules=(
        "tests/studies/ovb_limit_plain.py",
        "tests/studies/ovb_limit_plain_properties.py",
        # The harness, the families and the gates are those of ovb-limit-default-level.
        *default_level.STUDY.modules,
    ),
    runner_module="tests.studies.ovb_limit_plain",
    properties_module="tests.studies.ovb_limit_plain_properties",
    property_cells=PROPERTY_CELLS,
    publication_policy="gated",
)

CONFIGURATION = {
    "fits": {
        name: {
            "outcome": spec.family,
            "folds": spec.folds,
            "n": spec.n,
            "covariates": spec.p,
            "learners": "cross-validated splines" if spec.adaptive else "GLM, no penalty",
        }
        for name, spec in CELLS.items()
    },
    "strengths": {
        name: dict(zip(("cf_y", "cf_d", "rho"), value, strict=True))
        for name, value in STRENGTHS.items()
    },
    "levels": {"gated": list(GATED_LEVELS), "controls": [LOW_LEVEL, HIGH_LEVEL]},
    "limit": "omitted_variable_bounds(..., level=level).ci_lower or .ci_upper",
    "old_limit": "bound_limits(estimate, psi=end, std_error=<that of the end>), the rule before "
    "X326, on the lower end of ey1 in B5 and B10 at the strong confounder",
    "target": "psi -/+ S sigma nu of the law, by quadrature",
    "primary_row": "estimate = one end at the default strengths; std_error = the standard error "
    "the limit reads; interval = both one-sided 0.975 limits about that end",
    "in_scope": "the estimate's support label reads 'supported' and the event count reaches "
    "EVENT_FLOORS; every other axis of the row is fixed by the cell",
    "nuisance_errors": "root mean squared errors over the sample of the ATE's representer and "
    "of the outcome regression at the observed treatment",
    "fold_seed": "stream_seed(record, 'fold_partition', phase, cell, replicate)",
}


# ----------------------------------------------------------------------------------- the laws


def indices(covariates: np.ndarray, *, adaptive: bool) -> tuple[np.ndarray, np.ndarray]:
    """The covariates' part of the propensity logit and of the outcome index, per row."""
    w = covariates
    if adaptive:
        return (
            0.5 * np.sin(1.5 * w[:, 0]) - 0.3 * w[:, 1],
            0.6 * np.cos(1.5 * w[:, 0]) + 0.4 * w[:, 1],
        )
    return (
        0.4 * w[:, 0] - 0.3 * w[:, 1] + 0.2 * w[:, 2],
        0.5 * w[:, 0] - 0.4 * w[:, 1] + 0.3 * w[:, 3],
    )


def propensity(treatment_index: np.ndarray) -> np.ndarray:
    """``P(A = 1 | W)``."""
    return np.asarray(expit(-0.4 + treatment_index), dtype=float)


def outcome_mean(family: str, arm: Any, outcome_index: np.ndarray) -> np.ndarray:
    """``E[Y | A = arm, W]``."""
    if family == "binomial":
        return np.asarray(expit(-0.5 + 0.8 * arm + outcome_index), dtype=float)
    return np.asarray(1.0 + arm + outcome_index, dtype=float)


def draw(cell: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``cell``'s law."""
    spec = CELLS[cell]
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, spec.p))
    treatment_index, outcome_index = indices(w, adaptive=spec.adaptive)
    a = rng.binomial(1, propensity(treatment_index)).astype(float)
    mean = outcome_mean(spec.family, a, outcome_index)
    if spec.family == "binomial":
        y = rng.binomial(1, mean).astype(float)
    else:
        y = mean + rng.normal(size=n)
    return pd.DataFrame(w, columns=[f"W{j + 1}" for j in range(spec.p)]).assign(A=a, Y=y)


@cache
def truth(cell: str, nodes: int = 80) -> dict[str, tuple[float, float]]:
    r"""Each estimand and its maximal bias :math:`\sigma \nu` at unit strength.

    Both indices depend on the covariates through two independent standard normals, after a
    rotation for the parametric law, so a two-dimensional Gauss-Hermite rule integrates them.
    """
    spec = CELLS[cell]
    points, weights = np.polynomial.hermite_e.hermegauss(nodes)
    weights = weights / weights.sum()
    first, second = (axis.ravel() for axis in np.meshgrid(points, points, indexing="ij"))
    omega = np.outer(weights, weights).ravel()
    if spec.adaptive:
        treatment_index, outcome_index = indices(np.column_stack([first, second]), adaptive=True)
    else:
        b, c = np.array([0.4, -0.3, 0.2, 0.0]), np.array([0.5, -0.4, 0.0, 0.3])
        along = float(b @ c) / math.sqrt(b @ b)
        treatment_index = math.sqrt(b @ b) * first
        outcome_index = along * first + math.sqrt(c @ c - along**2) * second
    g = propensity(treatment_index)
    q1, q0 = (outcome_mean(spec.family, arm, outcome_index) for arm in (1.0, 0.0))
    share = float(omega @ g)
    if spec.family == "binomial":
        variance = float(omega @ (g * q1 * (1.0 - q1) + (1.0 - g) * q0 * (1.0 - q0)))
    else:
        variance = 1.0
    psi = {
        "ate": omega @ (q1 - q0),
        "att": omega @ (g * (q1 - q0)) / share,
        "atc": omega @ ((1.0 - g) * (q1 - q0)) / (1.0 - share),
        "ey1": omega @ q1,
        "ey0": omega @ q0,
    }
    nu2 = {
        "ate": omega @ (1.0 / g + 1.0 / (1.0 - g)),
        "att": (share + omega @ (g**2 / (1.0 - g))) / share**2,
        "atc": (1.0 - share + omega @ ((1.0 - g) ** 2 / g)) / (1.0 - share) ** 2,
        "ey1": omega @ (1.0 / g),
        "ey0": omega @ (1.0 / (1.0 - g)),
    }
    return {name: (float(psi[name]), math.sqrt(variance * float(nu2[name]))) for name in ESTIMANDS}


def strength_of(name: str) -> float:
    """The bias multiplier ``|rho| sqrt(cf_y cf_d / (1 - cf_d))`` of a named strength."""
    cf_y, cf_d, rho = STRENGTHS[name]
    return abs(rho) * math.sqrt(cf_y * cf_d / (1.0 - cf_d))


def target(cell: str, estimand: str, end: str, strength: str) -> float:
    """What the limits of one end must cover."""
    psi, scale = truth(cell)[estimand]
    return psi + ENDS[end] * strength_of(strength) * scale


# ----------------------------------------------------------------------------------- the fits


def _adaptive_columns(design: Any) -> np.ndarray:
    """The columns in which both nuisances of the adaptive law are linear.

    The covariates are the last three columns of a design. The outcome regression's has the
    treatment before them, and that column passes through.
    """
    x = np.asarray(design, dtype=float)
    first, second = x[:, -3], x[:, -2]
    return np.column_stack([x[:, :-3], np.sin(1.5 * first), np.cos(1.5 * first), second])


def _learners(spec: Cell, diagnosis: bool) -> tuple[Any, Any]:
    """The outcome and the treatment learner of a cell."""
    plain = LogisticRegression(C=np.inf, max_iter=2000)
    if not spec.adaptive or diagnosis:
        outcome = plain if spec.family == "binomial" else LinearRegression()
        if not diagnosis:
            return outcome, plain
        columns = FunctionTransformer(_adaptive_columns)
        return make_pipeline(columns, outcome), make_pipeline(columns, plain)

    # The outcome design holds the treatment too. Its quantile knots leave one 0/1 column.
    def splines(last: Any) -> Any:
        return make_pipeline(SplineTransformer(n_knots=5, knots="quantile"), last)

    def logistic() -> Any:
        grid = np.logspace(-2, 3, 8)
        return splines(LogisticRegressionCV(Cs=grid, cv=5, max_iter=1000, scoring="neg_log_loss"))

    if spec.family == "binomial":
        return logistic(), logistic()
    return splines(RidgeCV(alphas=np.logspace(-3, 2, 8), cv=5)), logistic()


def fit(cell: str, frame: pd.DataFrame, fold_seed: int, *, diagnosis: bool = False) -> Any:
    """The declared fit of ``cell``.

    Parameters
    ----------
    cell : str
        One of :data:`CELLS`.
    frame : pandas.DataFrame
        The sample.
    fold_seed : int
        The seed of the folds.
    diagnosis : bool, default=False
        Whether an adaptive cell takes the correct parametric nuisances of its law instead of its
        learners: the declared diagnosis of a red adaptive cell.

    Returns
    -------
    TMLEResult
        The fitted result.
    """
    spec = CELLS[cell]
    if diagnosis and not spec.adaptive:
        raise ValueError(f"{cell} already takes the correct parametric nuisances")
    outcome_learner, treatment_learner = _learners(spec, diagnosis)
    options: dict[str, Any] = {"cross_fit": False}
    if spec.folds:
        options = {"cross_fit": True, "n_folds": spec.folds}
    if spec.family == "gaussian":
        options["q_bounds"] = Q_BOUNDS
    estimator = TMLE(
        outcome_learner=outcome_learner,
        treatment_learner=treatment_learner,
        estimands=ESTIMANDS,
        simultaneous=False,
        random_state=fold_seed,
        **options,
    )
    with warnings.catch_warnings():
        # The binary outcome is binary by its law, and the penalties of the cross-validated
        # logistic fits are the declared ones whatever scikit-learn's next defaults are.
        warnings.simplefilter("ignore", OutcomeTailWarning)
        warnings.simplefilter("ignore", FutureWarning)
        return estimator.fit(frame, outcome="Y", treatment="A").single()


def nuisance_errors(cell: str, frame: pd.DataFrame, result: Any) -> tuple[float, float]:
    """The root mean squared errors of the ATE's representer and of the outcome regression."""
    spec = CELLS[cell]
    w = frame.loc[:, [f"W{j + 1}" for j in range(spec.p)]].to_numpy(dtype=float)
    a = frame["A"].to_numpy(dtype=float)
    treatment_index, outcome_index = indices(w, adaptive=spec.adaptive)
    g = propensity(treatment_index)
    nuisance = result.repeats[0].nuisance
    fitted = np.asarray(nuisance.propensity.values, dtype=float)[:, 1]
    alpha = np.where(a == 1.0, 1.0 / fitted - 1.0 / g, 1.0 / (1.0 - fitted) - 1.0 / (1.0 - g))
    q = np.asarray(nuisance.outcome.observed, dtype=float)
    if spec.family == "gaussian":
        q = Q_BOUNDS[0] + (Q_BOUNDS[1] - Q_BOUNDS[0]) * q
    error = q - outcome_mean(spec.family, a, outcome_index)
    return math.sqrt(float(np.mean(alpha**2))), math.sqrt(float(np.mean(error**2)))


# ------------------------------------------------------------------------------- the readings


@dataclass(frozen=True)
class End:
    """One end of one bound at one strength.

    Parameters
    ----------
    target : float
        What the end's limits must cover.
    center : float
        The end of the point bound, or the estimate where the package reports no bound
        (:data:`NEGATIVE_SECOND_MOMENT`).
    std_error : float
        The standard error the limits read.
    limits : dict
        The package's limit at each level read, empty when the package withholds them.
    interval : tuple of float
        Both one-sided limits at :data:`UPPER_LEVEL` about ``center``.
    old : float
        The 0.95 limit of the rule before X326, and NaN where the control does not read it.
    """

    target: float
    center: float
    std_error: float
    limits: dict[float, float]
    interval: tuple[float, float]
    old: float


@dataclass(frozen=True)
class Reading:
    """One draw.

    Parameters
    ----------
    ends : dict
        ``(estimand, end, strength)`` to its :class:`End`.
    refusals : dict
        Each estimand to the key of its bound's limit refusal, or ``None``.
    labels : dict
        Each estimand to the support label of its estimate.
    events : int or None
        The smallest arm count of events or non-events, for a binary outcome.
    errors : tuple of float
        The two nuisance errors (:func:`nuisance_errors`).
    """

    ends: dict[tuple[str, str, str], End]
    refusals: dict[str, str | None]
    labels: dict[str, str]
    events: int | None
    errors: tuple[float, float]


def package_limit(result: Any, estimand: str, strength: str, level: float) -> Any:
    """The package's bound of ``estimand`` at a named strength and one level."""
    cf_y, cf_d, rho = STRENGTHS[strength]
    return ov.omitted_variable_bounds(result, estimand, cf_y=cf_y, cf_d=cf_d, rho=rho, level=level)


#: The refusal of a draw whose estimate of ``nu**2`` is negative, so that the package reports no
#: bound at all and not only no limit. It has no key of its own.
NEGATIVE_SECOND_MOMENT = "negative_nu2"


def _bounds(
    result: Any, estimand: str, asked: Iterable[tuple[str, float]]
) -> dict[tuple[str, float], Any] | None:
    """The package's bound at each strength and level, or ``None`` when ``nu**2`` is negative."""
    try:
        return {key: package_limit(result, estimand, *key) for key in sorted(asked)}
    except CapabilityError as error:
        if "estimator of nu^2 returned" not in str(error):
            raise
        return None


def scope_fault(cell: str, label: str, events: int | None) -> str:
    """Why the registry row of ``cell`` would not cover a draw, and empty when it would.

    The cell fixes every other axis of the row, which the design test checks. An adaptive cell
    has no row: its spline columns are past the cap that the rows gained after the run, and
    this reads the label and the event floor alone.
    """
    faults = [] if label == "supported" else ["estimate"]
    if events is not None and events < EVENT_FLOORS[cell]:
        faults.append("events")
    return "+".join(faults)


@dataclass(frozen=True)
class _Parts:
    """What every end of one estimand's bound is rebuilt from.

    ``factor`` is the arm leverage's multiplier of the variance.
    """

    estimate: Any
    curve: np.ndarray
    max_bias: float
    bias_curve: np.ndarray
    factor: float

    def variance(self, curve: Any) -> float:
        """The variance the limits read of a curve."""
        return float(influence_variance(curve, None)) * self.factor


def _parts(result: Any, estimand: str) -> _Parts:
    estimate, elements = result[estimand], ov.sensitivity_elements(result, estimand)
    leverage = estimate.leverage
    return _Parts(
        estimate,
        np.asarray(estimate.influence_curve, dtype=float),
        float(elements.max_bias),
        np.asarray(elements.psi_max_bias, dtype=float),
        1.0 if leverage is None or not leverage.scales_variance else leverage.multiplier,
    )


def rebuilt(parts: _Parts, bounds: Any, side: float) -> tuple[float, float, tuple[float, float]]:
    """The point end, its standard error and both limits about it, from the fit's curves."""
    strength = bounds.confounding_strength
    center = float(bounds.lower if side < 0 else bounds.upper)
    interval = regimes.end_interval(
        parts.estimate,
        level=bounds.level,
        end=side,
        center=center,
        bias=strength * parts.max_bias,
        bias_curve=strength * parts.bias_curve,
        variance=parts.variance,
    )
    std_error = math.sqrt(parts.variance(parts.curve + side * strength * parts.bias_curve))
    return center, std_error, interval


def old_limit(parts: _Parts, bounds: Any, side: float) -> float:
    """The limit that the package reported before X326: the estimate's interval at the end."""
    curve = parts.curve + side * bounds.confounding_strength * parts.bias_curve
    read = bound_limits(
        parts.estimate,
        level=bounds.level,
        sided="one",
        psi=float(bounds.lower if side < 0 else bounds.upper),
        std_error=math.sqrt(parts.variance(curve)),
        influence_curve=curve,
    )
    return float(read.lower if side < 0 else read.upper)


def read_estimand(
    cell: str, result: Any, estimand: str, only: Mapping[str, Sequence[float]] | None = None
) -> tuple[dict[tuple[str, str, str], End], str | None]:
    """Read every limit of one estimand, and check each against a rebuilt one.

    Returns
    -------
    tuple
        The ends, keyed as :attr:`Reading.ends`, and the key of the limits' refusal or ``None``.

    Raises
    ------
    HarnessMismatch
        When a bound is not read at the level asked, when it is not a plain one, when a reported
        limit is not the one rebuilt from the fit's curves at that level, or when the limits
        refuse at some levels or strengths only.
    """
    plan = {end: only or reads(cell, estimand, end) for end in ENDS}
    asked = {
        (name, level) for read in plan.values() for name, held in read.items() for level in held
    }
    bounds = _bounds(result, estimand, asked)
    if bounds is None:
        # No end exists. The estimate stands in for it: the shared row check loses the whole draw
        # when an ``estimate`` is not finite, and every summary leaves a withheld row out.
        nothing, psi = (math.nan, math.nan), float(result[estimand].psi)
        withheld = {
            (estimand, end, strength): End(
                target(cell, estimand, end, strength), psi, math.nan, {}, nothing, math.nan
            )
            for end, read in plan.items()
            for strength in read
        }
        return withheld, NEGATIVE_SECOND_MOMENT
    for (strength, level), item in bounds.items():
        where = f"{cell} {estimand} {strength}"
        if item.level != level:
            raise rules.HarnessMismatch(f"{where}: a limit asked at {level} reads {item.level}")
        if tuple(item.features):
            raise rules.HarnessMismatch(f"{where}: the bound reads {item.features}")
    keys = {rules.refusal_key(item) for item in bounds.values()}
    if len(keys) != 1:
        raise rules.HarnessMismatch(f"{cell} {estimand}: the reads disagree on a refusal: {keys}")
    refusal = keys.pop()
    parts = None if refusal is not None else _parts(result, estimand)
    ends: dict[tuple[str, str, str], End] = {}
    for end, side in ENDS.items():
        for strength, levels in plan[end].items():
            aim = target(cell, estimand, end, strength)
            if parts is None:
                point = bounds[strength, levels[0]]
                center = float(point.lower if side < 0 else point.upper)
                nothing = (math.nan, math.nan)
                ends[estimand, end, strength] = End(aim, center, math.nan, {}, nothing, math.nan)
                continue
            limits, shape = {}, {}
            for level in levels:
                item = bounds[strength, level]
                limits[level] = float(item.ci_lower if side < 0 else item.ci_upper)
                shape[level] = rebuilt(parts, item, side)
                found = shape[level][2][0 if side < 0 else 1]
                if not abs(found - limits[level]) <= regimes.LIMIT_TOLERANCE * max(1.0, abs(found)):
                    raise rules.HarnessMismatch(
                        f"{cell} {estimand} {end} {strength}: the rebuilt limit is {found!r}, "
                        f"not the reported {limits[level]!r}"
                    )
            old = math.nan
            if cell in OLD_RULE_CELLS and (estimand, end) == OLD_RULE_END and strength == "strong":
                old = old_limit(parts, bounds[strength, DEFAULT_LEVEL], side)
            center, std_error, interval = shape[UPPER_LEVEL]
            ends[estimand, end, strength] = End(aim, center, std_error, limits, interval, old)
    return ends, refusal


def measured(
    cell: str,
    frame: pd.DataFrame,
    fold_seed: int,
    only: Mapping[str, Sequence[float]] | None = None,
    *,
    diagnosis: bool = False,
) -> Reading:
    """Fit one draw of ``cell`` and read every limit.

    Parameters
    ----------
    cell : str
        One of :data:`CELLS`.
    frame : pandas.DataFrame
        The sample.
    fold_seed : int
        The seed of the folds.
    only : mapping, optional
        The levels to read at each strength, in place of those of :func:`reads`.
    diagnosis : bool, default=False
        Passed to :func:`fit`.

    Returns
    -------
    Reading
        The draw's reading.
    """
    result = fit(cell, frame, fold_seed, diagnosis=diagnosis)
    ends: dict[tuple[str, str, str], End] = {}
    refusals: dict[str, str | None] = {}
    for estimand in ESTIMANDS:
        found, refusals[estimand] = read_estimand(cell, result, estimand, only)
        ends |= found
    labels = {estimand: str(result[estimand].support.label) for estimand in ESTIMANDS}
    return Reading(
        ends,
        refusals,
        labels,
        event_count(result.data),
        nuisance_errors(cell, frame, result),
    )


# -------------------------------------------------------------------------- the primary phase


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample from an explicit seed, with the target of each of its rows."""
    if scenario not in CELLS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    targets = {
        f"{estimand}_{end}": target(scenario, estimand, end, PRIMARY_STRENGTH)
        for estimand in ESTIMANDS
        for end in ENDS
    }
    return draw(scenario, n, seed), targets


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario``, from this study's declared seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def arm_events(frame: pd.DataFrame) -> int:
    """The smallest arm count of events or non-events of a complete two-arm sample."""
    codes = 2.0 * frame["A"].to_numpy() + frame["Y"].to_numpy()
    return int(np.bincount(codes.astype(int), minlength=4).min())


def event_floor(row: str) -> tuple[int, float, int]:
    """The rule of :data:`EVENT_FLOORS` for a registry row, with the 5th percentile and minimum."""
    counts = [
        arm_events(draw_scenario(cell, PRIMARY_N, replicate)[0])
        for cell in ROWS[row]
        if CELLS[cell].n == PRIMARY_N
        for replicate in range(PRIMARY_REPLICATES)
    ]
    low, least = float(np.quantile(counts, 0.05)), min(counts)
    floor = 25 * int(low // 25)
    return (floor if floor >= least else int(low)), low, least


def _primary(key: tuple[str, int, int], frame: pd.DataFrame) -> list[dict[str, Any]]:
    cell, replicate, n = key
    fold_seed = stream_seed(STUDY, "fold_partition", "primary", cell, replicate)
    reading = measured(cell, frame, fold_seed, {PRIMARY_STRENGTH: (UPPER_LEVEL,)})
    refused = {name: why for name, why in reading.refusals.items() if why is not None}
    if refused:
        raise rules.LimitRefused(cell, refused)
    rows = []
    for (estimand, end, _), read in reading.ends.items():
        low, high = read.interval
        rows.append(
            {
                "implementation": STUDY.implementation,
                "scenario": cell,
                "replicate": replicate,
                "n": n,
                "estimand": f"{estimand}_{end}",
                "truth": read.target,
                "estimate": read.center,
                "inference_estimate": read.center,
                "std_error": read.std_error,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "identity",
                "covered": int(low <= read.target <= high),
                "initial_estimate": math.nan,
            }
        )
    return rows


def _sample(key: tuple[str, int, int]) -> pd.DataFrame:
    cell, replicate, n = key
    return draw(cell, n, replicate_seed(STUDY, cell, replicate))


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication."""
    outcomes = replication.fit_primary(
        [
            (cell, replicate, size)
            for cell, size in STUDY.sizes(n).items()
            for replicate in range(replicates)
        ],
        _primary,
        draw=_sample,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for fitted in outcomes.kept for row in fitted])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])
