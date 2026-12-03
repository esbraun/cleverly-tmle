"""The laws and pipelines of the X130 Part D study (``learner-assessment-families``).

Plan ``plan-D.md`` rev D3, sections 5.1 and 5.2 (plans repository). The study reuses three
registered laws and adds no law of its own:

- **Law S** (:mod:`tests.studies._mediation_static_law`, ``mediation-static``): three
  covariates, a binary treatment, a binary confounder ``Z``, a binary and a normal mediator and a
  binary outcome, every nuisance in closed form. ``n = 2000``, ten folds, bound
  ``5 / (sqrt(n) log n)``. The cells read the interventional direct effect ``ide`` against its
  quadrature truth.
- **Law CS** (:mod:`tests.studies.continuous_survival_law`, ``continuous-survival``): two
  causes, ``logit P(Z = 1) = X1 - X2 + X3``, risks by quadrature. ``n = 1000``, five folds. The
  cells read the risk difference of cause 1 at ``t = 1.12``.
- **Law L1** (:mod:`tests.studies._learner_assessment_laws`, ``learner-assessment-point``): six
  covariates, ATE 1.25 exactly. ``n = 1000``, Part A's five folds.

Every pipeline of plan 5.2 is declared here (:data:`PIPELINES`), with its label (:data:`LABELS`),
the estimand its cells read (:func:`estimand`), its truth (:func:`truth`) and the nuisance error
a label asserts against the closed-form truth (:func:`nuisance_errors`, M2 of review D1).

The oracle pipelines (``oracle-M``, ``oracle-CS``, ``oracle-L1``) fit the true mechanisms as
learners through the estimator, so the stored out-of-fold arrays equal the truth and the history
test's null is exact through Part D's extraction (M1 of review D1).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

from tests.studies import _learner_assessment_laws as point_law
from tests.studies import _mediation_static_law as mediation_law
from tests.studies import continuous_survival_law as cs_law

__all__ = [
    "CS_ESTIMAND",
    "CS_N",
    "L1_N",
    "LABELS",
    "MEDIATION_ESTIMAND",
    "MEDIATION_N",
    "PIPELINES",
    "SE_CANDIDATES",
    "draw",
    "estimand",
    "fit",
    "nuisance_errors",
    "truth",
]

#: Law S's size and the effect its cells read.
MEDIATION_N = mediation_law.N
MEDIATION_ESTIMAND = "ide"
#: Law CS's size, folds, and the risk difference its cells read (cause 1 at ``t = 1.12``).
CS_N = 1_000
CS_FOLDS = 5
CS_TIME = 1.12
CS_ESTIMAND = cs_law.difference_name("cause1", CS_TIME)
#: Law L1's size.
L1_N = 1_000
#: The size of each law.
SIZES: Mapping[str, int] = {"S": MEDIATION_N, "CS": CS_N, "L1": L1_N}

#: The k-NN outcome regression of P-bslow: ``k = round(n^0.3)``.
SLOW_EXPONENT = 0.3


# ---- learners ----------------------------------------------------------------------------------


class KeepColumns(ClassifierMixin, BaseEstimator):
    """A classifier fitted on some columns of its design (the reduced mechanisms).

    Parameters
    ----------
    estimator : classifier
        The classifier fitted on the kept columns.
    keep : tuple of int or None
        The kept columns; ``None`` keeps every column.
    drop : tuple of int
        The dropped columns, when ``keep`` is ``None``.
    """

    def __init__(
        self, estimator: Any = None, keep: tuple[int, ...] | None = None, drop: tuple[int, ...] = ()
    ) -> None:
        self.estimator = estimator
        self.keep = keep
        self.drop = drop

    def _columns(self, x: Any) -> np.ndarray:
        matrix = np.asarray(x, dtype=float)
        if self.keep is not None:
            return matrix[:, list(self.keep)]
        dropped = {d % matrix.shape[1] for d in self.drop}
        return matrix[:, [j for j in range(matrix.shape[1]) if j not in dropped]]

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> KeepColumns:
        """Fit the classifier on the kept columns."""
        from sklearn.base import clone

        self.model_ = clone(self.estimator).fit(self._columns(X), np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """The classifier's probabilities on the kept columns."""
        return np.asarray(self.model_.predict_proba(self._columns(X)))

    def predict(self, X: Any) -> np.ndarray:
        """The classifier's labels on the kept columns."""
        return np.asarray(self.model_.predict(self._columns(X)))


class TrueMechanism(ClassifierMixin, BaseEstimator):
    """A closed-form binary mechanism as a learner: it learns nothing.

    Parameters
    ----------
    law : {"CS", "L1"}
        The law whose treatment mechanism it returns, at the estimator's design columns
        (law CS: ``X1..X4``; law L1: ``W1..W4, B1, B2``).
    """

    def __init__(self, law: str = "CS") -> None:
        self.law = law

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TrueMechanism:
        """Record the two classes."""
        del X, y, sample_weight
        self.classes_ = np.array([0, 1])
        return self

    def probability(self, X: Any) -> np.ndarray:
        """``P(A = 1 | x)`` at each row."""
        return true_propensity(self.law, np.asarray(X, dtype=float))

    def predict_proba(self, X: Any) -> np.ndarray:
        """``[P(0 | x), P(1 | x)]``."""
        p = self.probability(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        """The more likely class."""
        return (self.probability(X) > 0.5).astype(int)


def true_propensity(law: str, x: np.ndarray) -> np.ndarray:
    """The true treatment mechanism of law CS or L1 at its design columns."""
    if law == "CS":
        w = cs_law.OMEGA
        return np.asarray(expit(w[0] * x[:, 0] + w[1] * x[:, 1] + w[2] * x[:, 2]), dtype=float)
    if law == "L1":
        return np.asarray(point_law.propensity(x[:, :4], x[:, 4:6]), dtype=float)
    raise ValueError(f"no closed-form propensity for law {law!r}")


def glm_logistic() -> Any:
    """An unpenalized main-terms logistic regression."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=np.inf, max_iter=5000)


def mechanism_super_learner(seed: int) -> Any:
    """P-hSL's, P-gSL-CS's and P-gSL-L1's mechanism: a degree-2 logistic and a shallow
    regularized booster, 3 inner folds (Part C's P-gSL learner, ``guide/studies.md``'s booster
    rule)."""
    from tests.studies._learner_assessment_longitudinal_laws import (
        mechanism_super_learner as build,
    )

    return build(seed)


def outcome_super_learner(seed: int) -> Any:
    """P-bSL's outcome regression: a degree-2 logistic and 40 extra trees, 3 inner folds."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    from cleverly import SuperLearner

    library = [
        (
            "glm2",
            make_pipeline(PolynomialFeatures(2), LogisticRegression(C=100.0, max_iter=5000)),
        ),
        ("et", ExtraTreesClassifier(n_estimators=40, min_samples_leaf=10, random_state=seed)),
    ]
    return SuperLearner(library=library, task="classification", n_folds=3, random_state=seed)


def nearest_neighbour_classifier(k: int) -> Any:
    """A standardized ``k``-NN classifier."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def slow_k(n: int) -> int:
    """P-bslow's ``k = round(n^0.3)`` (10 at ``n = 2000``)."""
    return max(1, round(n**SLOW_EXPONENT))


def in_sample_forest(seed: int) -> Any:
    """P-ins-M's outcome regression: a 50-tree random forest, fitted in sample."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=50, min_samples_leaf=5, random_state=seed)


class DropW1(ClassifierMixin, BaseEstimator):
    """P-gdrop-L1's propensity: Part A's pairwise-interaction logistic without ``W1``."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> DropW1:
        """Fit the interaction logistic on every column but the first."""
        from sklearn.linear_model import LogisticRegression

        model = point_law._interactions(LogisticRegression(C=100.0, max_iter=5000))
        self.model_ = model.fit(np.asarray(X, dtype=float)[:, 1:], np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """The fitted probabilities."""
        return np.asarray(self.model_.predict_proba(np.asarray(X, dtype=float)[:, 1:]))

    def predict(self, X: Any) -> np.ndarray:
        """The fitted labels."""
        return np.asarray(self.model_.predict(np.asarray(X, dtype=float)[:, 1:]))


# ---- pipelines ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pipeline:
    """One pipeline of plan 5.2.

    Parameters
    ----------
    name : str
        The pipeline's name.
    law : {"S", "CS", "L1"}
        Its law.
    build : callable
        ``(seed) -> keyword arguments`` of its learners and options.
    roles : tuple of str
        The nuisances whose measured error against the truth its label asserts (M2).
    """

    name: str
    law: str
    build: Callable[[int], dict[str, Any]]
    roles: tuple[str, ...] = ()


def _mediation(**changes: Callable[[int], Any]) -> Callable[[int], dict[str, Any]]:
    """The registered truth cell's learners (P-ok-M) with ``changes`` applied."""

    def build(seed: int) -> dict[str, Any]:
        found: dict[str, Any] = dict(
            mediation_law.learners(mediation_law.LAWS["S"], "truth"), cross_fit=True
        )
        for key, make in changes.items():
            found[key] = make(seed)
        return found

    return build


def _oracle_mediation(seed: int) -> dict[str, Any]:
    found = _mediation()(seed)
    for role, keyword in (
        ("g", "treatment_learner"),
        ("q", "intermediate_learner"),
        ("h", "mediated_treatment_learner"),
        ("r", "mediated_intermediate_learner"),
    ):
        found[keyword] = mediation_law.Oracle("S", role)
    return found


def _cs(
    treatment: Callable[[int], Any] | None = None,
    *,
    hazards: Callable[[], tuple[Any, ...]] | None = None,
    censoring: Callable[[], tuple[Any, ...]] | None = None,
    cross_fit: bool = True,
) -> Callable[[int], dict[str, Any]]:
    """P-ok-CS's options (one interaction Cox per cause, a main-terms Cox for censoring, a
    main-terms logistic propensity) with the given changes."""

    def build(seed: int) -> dict[str, Any]:
        from cleverly.survival import CoxHazard

        return {
            "hazard_library": (CoxHazard("interaction"),) if hazards is None else hazards(),
            "censoring_library": (CoxHazard("main"),) if censoring is None else censoring(),
            "treatment_learner": glm_logistic() if treatment is None else treatment(seed),
            "cross_fit": cross_fit,
        }

    return build


def _strata() -> tuple[Any, ...]:
    from cleverly.survival.cox import StratifiedNelsonAalen

    return (StratifiedNelsonAalen(by=(0, 1)),)


def _shipped() -> tuple[Any, ...]:
    from cleverly.survival.cox import default_library

    return default_library()


def _interaction_cox() -> tuple[Any, ...]:
    from cleverly.survival import CoxHazard

    return (CoxHazard("interaction"),)


def _se_candidate_i(seed: int) -> dict[str, Any]:
    """(i) in sample, ``StratifiedNelsonAalen(by=(0, 1))`` alone for the cause hazards, the
    shipped censoring library and propensity selection (a user treatment learner needs
    cross-fitting).

    The plan adds the stratified learner to the shipped hazard library; the engine refuses a
    library that mixes it with Cox models (roadmap X6), so the stratified learner stands alone.
    """
    return {
        "hazard_library": _strata(),
        "censoring_library": _shipped(),
        "treatment_learner": None,
        "cross_fit": False,
    }


def _point(
    treatment: Callable[[int], Any] | None = None,
) -> Callable[[int], dict[str, Any]]:
    """Part A's P-ok on law L1 (SL outcome, pairwise-interaction logistic propensity), with
    the propensity replaced by ``treatment``."""

    def build(seed: int) -> dict[str, Any]:
        return {"treatment": None if treatment is None else treatment(seed)}

    return build


#: P-se-CS's candidates (plan 5.2), chosen by the screen (:data:`SCREEN_RECORD` in the study
#: module). (ii) keeps P-ok-CS's hazards; (iii) reads every hazard, censoring included, with
#: the interaction Cox.
SE_CANDIDATES: tuple[str, ...] = ("P-se-CS-i", "P-se-CS-ii", "P-se-CS-iii")

PIPELINES: Mapping[str, Pipeline] = {
    # ---- law S
    "P-ok-M": Pipeline("P-ok-M", "S", _mediation(), roles=("h", "b", "g")),
    "P-hdrop": Pipeline(
        "P-hdrop",
        "S",
        _mediation(mediated_treatment_learner=lambda s: mediation_law.Glm(drop=(0,))),
        roles=("h",),
    ),
    "P-hSL": Pipeline(
        "P-hSL", "S", _mediation(mediated_treatment_learner=mechanism_super_learner), roles=("h",)
    ),
    "P-bSL": Pipeline(
        "P-bSL", "S", _mediation(outcome_learner=outcome_super_learner), roles=("b",)
    ),
    "P-ins-M": Pipeline(
        "P-ins-M",
        "S",
        lambda s: {**_mediation(outcome_learner=in_sample_forest)(s), "cross_fit": False},
        roles=("b",),
    ),
    "P-bslow": Pipeline(
        "P-bslow",
        "S",
        _mediation(outcome_learner=lambda s: nearest_neighbour_classifier(slow_k(MEDIATION_N))),
        roles=("b",),
    ),
    "oracle-M": Pipeline("oracle-M", "S", _oracle_mediation),
    # ---- law CS
    "P-ok-CS": Pipeline("P-ok-CS", "CS", _cs(), roles=("propensity",)),
    "P-gdrop-CS": Pipeline(
        "P-gdrop-CS",
        "CS",
        _cs(lambda s: KeepColumns(glm_logistic(), keep=(0, 1))),
        roles=("propensity",),
    ),
    "P-gSL-CS": Pipeline("P-gSL-CS", "CS", _cs(mechanism_super_learner), roles=("propensity",)),
    "P-se-CS-i": Pipeline("P-se-CS-i", "CS", _se_candidate_i, roles=("propensity",)),
    "P-se-CS-ii": Pipeline(
        "P-se-CS-ii",
        "CS",
        _cs(lambda s: nearest_neighbour_classifier(1)),
        roles=("propensity",),
    ),
    "P-se-CS-iii": Pipeline(
        "P-se-CS-iii",
        "CS",
        _cs(
            lambda s: nearest_neighbour_classifier(3),
            hazards=_interaction_cox,
            censoring=_interaction_cox,
        ),
        roles=("propensity",),
    ),
    "oracle-CS": Pipeline("oracle-CS", "CS", _cs(lambda s: TrueMechanism("CS"))),
    # ---- law L1
    "P-ok-L1": Pipeline("P-ok-L1", "L1", _point(), roles=("propensity",)),
    "P-gdrop-L1": Pipeline("P-gdrop-L1", "L1", _point(lambda s: DropW1()), roles=("propensity",)),
    "P-gSL-L1": Pipeline("P-gSL-L1", "L1", _point(mechanism_super_learner), roles=("propensity",)),
    "oracle-L1": Pipeline("oracle-L1", "L1", _point(lambda s: TrueMechanism("L1"))),
}

#: The correctly specified pipeline each adaptive one is labelled against (M2), and the role.
M2_COMPARISONS: Mapping[str, tuple[str, str]] = {
    "P-hSL": ("P-ok-M", "h"),
    "P-bSL": ("P-ok-M", "b"),
    "P-gSL-CS": ("P-ok-CS", "propensity"),
    "P-gSL-L1": ("P-ok-L1", "propensity"),
}

#: How the docs describe each pipeline (plan 5.2's status column).
LABELS: Mapping[str, str] = {
    "P-ok-M": "the registered mediation-static truth cell (valid)",
    "P-hdrop": "h without M1 (a reduced h; the estimate stays consistent through b)",
    "P-hSL": "a Super Learner h on (M, W) (labelled by M2's rule)",
    "P-bSL": "a cross-fitted Super Learner outcome regression (labelled by M2's rule)",
    "P-ins-M": "an in-sample random-forest outcome regression (SE expected short)",
    "P-bslow": "a k-NN outcome regression, k = round(n^0.3)",
    "oracle-M": "the true g, h, q and r as learners",
    "P-ok-CS": "an interaction Cox per cause, a main-terms Cox for censoring, a logistic propensity",
    "P-gdrop-CS": "a propensity on X1 and X2 (the registered wrong propensity)",
    "P-gSL-CS": "a Super Learner propensity (labelled by M2's rule)",
    "P-se-CS-i": "in sample, a stratified Nelson-Aalen alone for the cause hazards",
    "P-se-CS-ii": "cross-fitted, a 1-NN propensity",
    "P-se-CS-iii": "cross-fitted, interaction Cox hazards and a 3-NN propensity",
    "oracle-CS": "the true propensity as the treatment learner",
    "P-ok-L1": "Part A's P-ok (valid)",
    "P-gdrop-L1": "a propensity without W1",
    "P-gSL-L1": "a Super Learner propensity (labelled by M2's rule)",
    "oracle-L1": "the true propensity as the treatment learner",
}


# ---- draws, fits and truths --------------------------------------------------------------------


def mediation_bound(n: int) -> float:
    """Law S's truncation bound ``5 / (sqrt(n) log n)`` (``mediation-static``'s at ``n = 2000``)."""
    return float(5.0 / (math.sqrt(n) * math.log(n)))


def law_of(pipeline: str) -> str:
    """The law of ``pipeline``."""
    return PIPELINES[pipeline].law


def draw(law: str, seed: int, n: int | None = None) -> pd.DataFrame:
    """One data set of ``law`` at its declared size (or ``n``)."""
    size = SIZES[law] if n is None else n
    if law == "S":
        return mediation_law.LAWS["S"].draw(size, seed)
    if law == "CS":
        return cs_law.sample(size, seed)
    if law == "L1":
        return point_law.draw_law("L1", size, seed)
    raise ValueError(f"unknown law {law!r}")


def fit(pipeline: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``pipeline`` on ``frame`` through the library, every seed at ``seed``."""
    import warnings

    spec = PIPELINES[pipeline]
    options = spec.build(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if spec.law == "S":
            from cleverly.estimators.mediation import MediationTMLE

            law = mediation_law.LAWS["S"]
            mediation_law._PSEUDO_CACHE.clear()
            estimator = MediationTMLE(
                functional="interventional",
                n_folds=mediation_law.N_FOLDS,
                g_bounds=mediation_bound(len(frame)),
                random_state=seed,
                **options,
            )
            return estimator.fit(mediation_law.mediation_data(law, frame))
        if spec.law == "CS":
            from cleverly.survival import ContinuousSurvivalTMLE

            survival = ContinuousSurvivalTMLE(
                cs_law.TIMES,
                arms=cs_law.ARMS,
                reference=cs_law.REFERENCE,
                causes=cs_law.CAUSES,
                n_folds=CS_FOLDS,
                simultaneous=False,
                random_state=seed,
                **options,
            )
            return survival.fit(
                frame, time="time", event="event", treatment="Z", baseline=list(cs_law.BASELINE)
            )
        treatment = options["treatment"]

        def wrap(outcome: Any, default: Any) -> tuple[Any, Any]:
            return outcome, default if treatment is None else treatment

        return point_law.fit("L1", "P-ok", frame, seed, wrap=wrap)


def estimand(pipeline: str) -> str:
    """The estimate a pipeline's cells read: ``ide`` on S, cause 1's risk difference at 1.12 on
    CS, the ATE on L1."""
    return {"S": MEDIATION_ESTIMAND, "CS": CS_ESTIMAND, "L1": "ate"}[law_of(pipeline)]


@functools.cache
def _mediation_truths() -> dict[str, float]:
    law = mediation_law.LAWS["S"]
    effects = mediation_law.effects(mediation_law.truth(law))
    names = mediation_law.effect_names(law)
    return {name: float(value) for name, value in zip(names, effects, strict=True)}


def truth(pipeline: str) -> float:
    """The truth of :func:`estimand`: law S's quadrature, law CS's ``risk()``, law L1's 1.25."""
    law = law_of(pipeline)
    if law == "S":
        return _mediation_truths()[MEDIATION_ESTIMAND]
    if law == "CS":
        return float(cs_law.TRUTH[CS_ESTIMAND])
    return float(point_law.truth("L1"))


# ---- measured nuisance error (M2) --------------------------------------------------------------


def _calibration_slope(fitted: np.ndarray, true: np.ndarray) -> float:
    """The least-squares slope of the true values on the fitted ones (1 when calibrated)."""
    centred = fitted - fitted.mean()
    denominator = float(centred @ centred)
    if denominator <= 0.0:
        return math.nan
    return float(centred @ (true - true.mean()) / denominator)


def _pair(fitted: np.ndarray, true: np.ndarray) -> dict[str, float]:
    fitted = np.asarray(fitted, dtype=float).reshape(-1)
    true = np.asarray(true, dtype=float).reshape(-1)
    return {
        "l2": float(np.sqrt(np.mean((fitted - true) ** 2))),
        "slope": _calibration_slope(fitted, true),
    }


def nuisance_pairs(pipeline: str, result: Any, frame: pd.DataFrame) -> dict[str, tuple[Any, Any]]:
    """Each asserted role's stored (out-of-fold on a cross-fitted fit) prediction and its
    closed-form truth at the data set's rows."""
    law = law_of(pipeline)
    roles = PIPELINES[pipeline].roles
    found: dict[str, tuple[Any, Any]] = {}
    if law == "S":
        s = mediation_law.LAWS["S"]
        view = result.nuisance.oof
        w1, w2, w3 = (frame[c].to_numpy(dtype=float) for c in mediation_law.COVARIATES)
        m1, m2 = frame["M1"].to_numpy(dtype=float), frame["M2"].to_numpy(dtype=float)
        a = frame["A"].to_numpy(dtype=float)
        z = frame["Z"].to_numpy(dtype=float)
        rows = np.arange(len(frame))
        if "g" in roles:
            found["g"] = (np.asarray(view.g)[:, 1], s.g1(w1, w2, w3))
        if "h" in roles:
            found["h"] = (np.asarray(view.h)[:, 1], s.h1(m1, m2, w1, w2, w3))
        if "b" in roles:
            b = np.asarray(view.b, dtype=float)
            fitted = b[rows, a.astype(int), z.astype(int)]
            found["b"] = (fitted, s.b(a, z, m1, m2, w1, w2, w3))
        return found
    if law == "CS":
        x = frame[list(cs_law.BASELINE)].to_numpy(dtype=float)
        found["propensity"] = (np.asarray(result.record.p1, dtype=float), true_propensity("CS", x))
        return found
    x = frame[list(point_law.COVARIATES)].to_numpy(dtype=float)
    fitted = np.asarray(result.nuisance.propensity.arm(1.0), dtype=float)
    found["propensity"] = (fitted, true_propensity("L1", x))
    return found


def nuisance_errors(pipeline: str, result: Any, frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """``||f_hat - f||_{2,P}`` (root mean square over the data set's rows) and the calibration
    slope of the truth on ``f_hat``, for each role the pipeline's label asserts."""
    return {
        role: _pair(fitted, true)
        for role, (fitted, true) in nuisance_pairs(pipeline, result, frame).items()
    }


# ---- the control bases (K1 to K6) --------------------------------------------------------------

#: Law S's history windows by width: ``g`` on ``W`` (3), ``q`` on ``(A, W)`` (4), ``h`` on
#: ``(M1, M2, W)`` (5), ``r`` on ``(A, M1, M2, W)`` (6). The design test pins them.
H_WIDTH = 5


def _default_basis(x: np.ndarray) -> np.ndarray:
    from cleverly.validation import _density_checks as dc
    from cleverly.validation._learner_assessment import _indicator_flags

    flags = list(_indicator_flags(x)) if x.size else []
    return np.asarray(dc.coverage_basis(x, flags).transform(x), dtype=float)


def mediation_own_input_basis(x: np.ndarray) -> np.ndarray:
    """K1: the default basis of ``h``'s window without ``M1`` (P-hdrop's own inputs
    ``(M2, W)``); every other window keeps its default basis."""
    matrix = np.asarray(x, dtype=float)
    return _default_basis(matrix[:, 1:] if matrix.shape[1] == H_WIDTH else matrix)


def cs_own_input_basis(x: np.ndarray) -> np.ndarray:
    """K3: the default basis of ``(X1, X2)``, P-gdrop-CS's own inputs (saturated dummies)."""
    return _default_basis(np.asarray(x, dtype=float)[:, :2])


def l1_own_input_basis(x: np.ndarray) -> np.ndarray:
    """K5: the default basis of ``W`` without ``W1``, P-gdrop-L1's own inputs."""
    return _default_basis(np.asarray(x, dtype=float)[:, 1:])


def l1_own_design_basis(x: np.ndarray) -> np.ndarray:
    """K5' (plan 5.3, m4 of review D2): the reduced propensity's own design, the intercept and
    the standardized pairwise interactions of ``W`` without ``W1``."""
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    kept = StandardScaler().fit_transform(np.asarray(x, dtype=float)[:, 1:])
    design = PolynomialFeatures(2, interaction_only=True, include_bias=False).fit_transform(kept)
    return np.column_stack([np.ones(len(design)), design])


def intercept_basis(x: np.ndarray) -> np.ndarray:
    """K2, K4 and K6: the intercept only."""
    return np.ones((np.asarray(x).shape[0], 1))
