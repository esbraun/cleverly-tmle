"""Repeated-sampling properties of stratified incremental and MSM targeting.

Every family is measured against the exact truths of
:mod:`tests.studies.stratified_alternating_law`.  Declared before any run:

==================================  ============================================================  =====  =====
family                              cells                                                         n      R
==================================  ============================================================  =====  =====
``interval_calibration``            ``v<s>_<key>``: the fifteen stratum incremental parameters    2,000  2,000
                                    of in-sample fits with correct main-terms logistic learners,
                                    with shrunken-SE and noise controls
``simultaneous_coverage``           ``ipsi_strata__*``: the band over all twenty parameters of    2,000  2,000
                                    the same fits
``stratum_targeting_necessity``     ``v<s>_ey_x2__stratified`` against                           2,000  1,200
                                    ``__marginal_fluctuation`` in the two outer strata, with
                                    ``Q`` fitted on ``(A, W)`` only
``interval_calibration`` (MSM)      ``logit_<scope>_<term>``: the logit-link MSM ``(1, a, W)``,   2,000  2,000
                                    marginal and stratum, with controls
``double_robustness`` (MSM)         ``v<s>_a_arm__{both_correct, outcome_correct,                 2,000  1,200
                                    treatment_correct, both_wrong}`` of the logit MSM
                                    ``(1, a)``; a wrong model is intercept-only
``targeting_necessity`` (MSM)       ``v<s>_a__targeted`` against ``v<s>_a__untargeted`` in        2,000  1,200
                                    strata 0 and 1, the stratum projection of the initial ``Q``
                                    fitted on ``(A, W)``
``double_robustness`` (dose)        ``continuous_<link>_<scope>_<term>__outcome_correct``: the    2,000  2,000
                                    identity and logit MSMs ``(1, a)`` of L2 over :data:`GRID`,
                                    with a correct outcome regression and the binned density
``interval_calibration``            ``natural_<scope>``: the cross-fitted natural-course mean     2,000  2,000
(natural course)                    of L1 with a missing outcome, marginal and stratum, with
                                    controls
``interval_calibration`` (dose)     ``dose_<link>_n<n>_<scope>_<term>``: the L2 dose MSMs with    8,000  4,000
                                    the correct outcome regression and the interval-normal
                                    hazard, with controls; gated at n = 8,000, diagnostic at      2,000  2,000
                                    n = 2,000
``double_robustness`` (dose,        ``dose_<link>_<scope>_<term>__treatment_correct``: the        2,000  1,600
wrong outcome)                      outcome regression on ``(A, W)`` and the interval-normal
                                    hazard, against ``__untargeted``, the initial projection
==================================  ============================================================  =====  =====

One configuration shares one fit per replication, seeded by
``stream_seed(STUDY, "property_sample", family, configuration, r)``: the fifteen incremental
calibration cells and both band cells read one fit, and so do the twelve logit calibration
cells, and each dose link's eight cells.  Correct learners are main-terms logistic
regressions (``C=1e6``) on ``(A, W, V)`` and ``(W, V)``, and for L2 a linear (identity) or
logistic (logit) outcome regression with ``a:V`` and the package's binned density on six bins.
The natural-course fits are cross-fitted on ten folds, with main-terms logistic regressions on
``(A, W, V)`` for the outcome and the observation mechanism, both correct.  A 200-replication
smoke run before the declaration measured SE ratios of 1.00 to 1.05 for its four cells.

The dose cells are robustness cells.  The binned density is not the law's density, so the
outcome regression alone makes the fit consistent and no theory predicts a calibrated
standard error.  A 400-replication smoke run before the declaration measured SE ratios of
0.63 to 1.52 and standardized biases of at most 0.13, inside the union-model rule
(``property_verdicts.UNION_MODEL_SE_BAND`` and the bias margin).  The dose fits therefore
publish no calibration cell and no band.

The incremental marginal-fluctuation control is the package's own unstratified fit on the
same draw, its targeted mixture averaged inside the stratum.  It solves no stratum's score, so
a ``Q`` that omits ``V`` stays biased inside a stratum.

Two controls of the plan are not declared, because
``tests/unit/test_stratified_alternating_design.py`` shows on L1 that they cannot fail.  A
mechanism that omits ``W`` is repaired by the stratum mechanism tilt, whose three covariates
saturate the three ``W`` cells (at most 0.09 SD off).  A marginal MSM fluctuation is at most
0.56 SD off in every stratum, so the MSM family pairs the stratified fit with the untargeted
projection instead.  The robustness family fits ``(1, a)`` rather than ``(1, a, W)``: inside a
stratum the logit model ``(1, a, W)`` contains ``Q``, so its both-wrong fit stays within 0.5 SD
of the truth and that control could not fail either.

The ``outcome_correct`` fit with an intercept-only mechanism has a small-sample bias in the
smallest stratum.  On independent seeds, ``v2_a_arm__outcome_correct`` measured +0.098 of its
own SD at n = 2,000 (R = 1,500; 99% interval 0.031 to 0.164) and +0.064 at n = 8,000
(R = 1,000).  The absolute bias fell from 0.041 to 0.012, an O(1/n) term, and the population
limit is the truth (the design test).  At the declared R = 1,200 the expected upper limit of the
bias interval is about 0.17, inside the 0.25 margin, so the cell is declared as it stands.  The exact-law tests carry
the mechanism block and the stratum MSM blocks instead
(``tests/unit/test_stratified_incremental_exact.py``,
``tests/unit/test_stratified_msm_exact.py``).

The study claims calibration, not efficiency: no efficiency ratio is published.  The efficiency
bounds size the noise controls only.

X158-F2 (declared in Rev 7 of the row's study declaration).  The dose estimand is the integral
over the dose range, and the calibration cells fit :class:`IntervalNormalHazard`, which
contains L2's binned density, with the correct outcome regression, in sample, four quadrature
nodes per piece.  Replicate ``r`` of ``dose_<link>_n<n>`` reads index ``1,000 + r`` of its
stream.  The n = 8,000 cells gate; the n = 2,000 cells and their derived controls are
``diagnostic`` readings.  Every calibration reading of the dose rows is published, read on the
dose rows alone.  The wrong-outcome cells read the union-model bias rule: the slopes gate and
the intercepts are ``diagnostic``; each ``__untargeted`` control is the untargeted projection of
the same fit's initial regression with the fit's standard error, and the logit ``v1`` slope's
control is ``diagnostic`` (about 0.17 TMLE SD off: the wrong outcome model is nearly right in
that stratum, so failing the rule would not show that the positive's rule catches such a bias).  Every dose fit
checks that the density read the edges the hazard was given, and records its quadrature shift
and the hazard's convergence; each wrong-outcome positive records its first-order remainder.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.fluctuation.node_arms import is_lazy
from cleverly.learners.density import ConditionalDensity, bin_edges, default_density_bins
from cleverly.msm import MSM, solve_projection
from tests.parallel import STUDY_JOBS
from tests.studies import stratified_alternating_law as law
from tests.studies.canonical_stratified_incremental_msm import (
    BOTH_WRONG_LABELS,
    CALIBRATION_KINDS,
    CONTINUOUS_LABELS,
    CONTINUOUS_TERMS,
    DOSE_CALIBRATION_LABELS,
    DOSE_CALIBRATION_REPLICATES,
    DOSE_DIAGNOSTIC_N,
    DOSE_LINKS,
    DOSE_WRONG_ARMS,
    DOSE_WRONG_LABELS,
    DOUBLE_ROBUST_CONFIGURATIONS,
    DOUBLE_ROBUST_LABELS,
    IPSI_LABELS,
    MSM_LABELS,
    NATURAL_COURSE_LABELS,
    NECESSITY_ARMS,
    NECESSITY_LABELS,
    NECESSITY_STRATA,
    STUDY,
    TARGETING_ARMS,
    TARGETING_LABELS,
    fit_cleverly,
    label_name,
    msm_label_name,
    natural_label_name,
)
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import (
    REPLICATE_COLUMNS,
    PropertyCell,
    control_row,
    payload_cell,
    payload_replicate,
    replicate_row,
)
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_controls,
    calibration_derived,
    calibration_reading_verdicts,
    calibration_verdicts,
    finish,
    necessity_verdicts,
    simultaneous_coverage_verdicts,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed
from tests.studies.evidence.simultaneous import FAMILY as JOINT_FAMILY
from tests.studies.evidence.simultaneous import (
    joint_cells,
    joint_coverage_rows,
    joint_property_cells,
)

CALIBRATION_N = 2_000
CALIBRATION_REPLICATES = 2_000
NECESSITY_N = 2_000
NECESSITY_REPLICATES = 1_200
DOUBLE_ROBUST_N = 2_000
DOUBLE_ROBUST_REPLICATES = 1_200
SHRUNKEN_SE_FACTOR = 0.70
TARGETING_DISPLACEMENT = 0.25
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
DENSITY_BINS = 6
#: X158-F2.  The wrong-outcome robustness cells' size and budget.  R = 1,600 is the smallest
#: multiple of 400 whose predictive pass probability for the 8 gating slope cells clears the
#: family floor with margin: 0.975 from an 800-draw pilot of the weighted fit per link
#: (R = 1,200 gives 0.951, on the floor).
DOSE_WRONG_N = 2_000
DOSE_WRONG_REPLICATES = 1_600
#: The dose calibration stream's index offset: replicate ``r`` reads index ``1,000 + r`` of its
#: stream, because pilots read indexes 0 to 149 of it.  The replicate ids stay 0 to R - 1.
DOSE_SEED_OFFSET = 1_000
#: The quadrature rule of the dose calibration fits, the library's default.
DOSE_NODES_PER_PIECE = 4
#: A fit whose quadrature shift is above this many standard errors counts in the shift reading.
SHIFT_READING = 0.05
#: The wrong-outcome control the bias rule reads without a verdict: its projection is about
#: 0.17 TMLE SD off the truth, so although it fails the rule on its own SD, its failure does not
#: show that the positive's rule would catch a bias of that size.
DOSE_WRONG_READING_CONTROLS = ("dose_logit_v1_a",)
#: The per-fit records of the X158-F2 fits, written beside each row.
DOSE_RECORD_COLUMNS = ("quadrature_shift", "hazard_converged", "remainder")
#: The summary columns those records feed.
DOSE_READING_COLUMNS = ("shift_reading", "unconverged_reading", "remainder_reading")

#: The MSM the L1 calibration and necessity families fit, the robustness family's MSM, and
#: the dose MSM of L2.
L1_MSM = MSM.linear(modifiers=("W",), interaction=False, link="logit")
ARM_MSM = MSM.linear(interaction=False, link="logit")
NATURAL_COURSE_FOLDS = 10


def l2_msm(link: str) -> MSM:
    return MSM.linear(doses=law.GRID, link=link)  # type: ignore[arg-type]


def _efficiency_bounds() -> dict[str, float]:
    bounds = {label: law.efficiency_sd(label_name(label)) for label in IPSI_LABELS}
    for label in MSM_LABELS:
        bounds[label] = law.efficiency_sd(msm_label_name(label), "logit")
    for label in NATURAL_COURSE_LABELS:
        scope = label.split("_", 1)[1]
        bounds[label] = law.natural_course_sd(None if scope == "marginal" else int(scope[1:]))
    curves: dict[tuple[str, str], np.ndarray] = {}
    terms = list(CONTINUOUS_TERMS.values())
    for label in DOSE_CALIBRATION_LABELS:
        _, link, _, scope, term = label.split("_")
        if (link, scope) not in curves:
            stratum = None if scope == "marginal" else int(scope[1:])
            curves[link, scope] = law.l2_efficiency_sd(link, stratum)
        bounds[label] = float(curves[link, scope][terms.index(term)])
    return bounds


#: The SD each noise control is sized by.
EFFICIENCY_SD: dict[str, float] = _efficiency_bounds()

#: Each sampled batch: its family, its configuration key, its size and its budget.
BATCHES: tuple[tuple[str, str, int, int], ...] = (
    ("interval_calibration", "ipsi", CALIBRATION_N, CALIBRATION_REPLICATES),
    ("interval_calibration", "msm_logit", CALIBRATION_N, CALIBRATION_REPLICATES),
    ("interval_calibration", "natural_course", CALIBRATION_N, CALIBRATION_REPLICATES),
    ("double_robustness", "continuous_identity", CALIBRATION_N, CALIBRATION_REPLICATES),
    ("double_robustness", "continuous_logit", CALIBRATION_N, CALIBRATION_REPLICATES),
    ("stratum_targeting_necessity", "paired", NECESSITY_N, NECESSITY_REPLICATES),
    *(
        ("double_robustness", configuration, DOUBLE_ROBUST_N, DOUBLE_ROBUST_REPLICATES)
        for configuration in (*DOUBLE_ROBUST_CONFIGURATIONS, "both_wrong")
    ),
    ("targeting_necessity", "paired", NECESSITY_N, NECESSITY_REPLICATES),
    *(
        ("interval_calibration", f"dose_{link}_n{n}", n, replicates)
        for n, replicates in DOSE_CALIBRATION_REPLICATES.items()
        for link in DOSE_LINKS
    ),
    *(
        ("double_robustness", f"dose_wrong_{link}", DOSE_WRONG_N, DOSE_WRONG_REPLICATES)
        for link in DOSE_LINKS
    ),
)


def logistic() -> LogisticRegression:
    """The unpenalized main-terms logistic regression the correct L1 fits use."""
    return LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs")


class Columns(BaseEstimator, ClassifierMixin):
    """A classifier fitted on the declared design columns only.

    The outcome design is ``[A, W, V]`` and the treatment design ``[W, V]``.

    Parameters
    ----------
    base : estimator
        The classifier fitted on the kept columns.
    keep : tuple of int
        The design columns it reads.
    """

    def __init__(self, base: Any = None, keep: tuple[int, ...] = (0, 1)) -> None:
        self.base = base
        self.keep = keep

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> Columns:
        values = np.asarray(design, dtype=float)[:, list(self.keep)]
        self.model_ = clone(self.base).fit(values, target, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, design: Any) -> np.ndarray:
        values = np.asarray(design, dtype=float)[:, list(self.keep)]
        return np.asarray(self.model_.predict_proba(values), dtype=float)


class DoseInteraction(BaseEstimator, RegressorMixin, ClassifierMixin):
    """The correct L2 outcome regression: ``(A, W, V, A V)``, linear or logistic.

    Parameters
    ----------
    link : {"identity", "logit"}
        Linear least squares for the identity outcome, logistic for the binary one.
    """

    #: A fixed finite-dimensional fit, or cell means on a discrete design (X129).
    cleverly_learner_family = "donsker"

    def __init__(self, link: str = "identity") -> None:
        self.link = link

    @staticmethod
    def _design(design: Any) -> np.ndarray:
        values = np.asarray(design, dtype=float)
        return np.column_stack([values, values[:, 0] * values[:, 2]])

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> DoseInteraction:
        model = LinearRegression() if self.link == "identity" else logistic()
        self.model_ = model.fit(self._design(design), target, sample_weight=sample_weight)
        if self.link != "identity":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, design: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._design(design)), dtype=float)

    def predict_proba(self, design: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._design(design)), dtype=float)


class DoseWithoutV(BaseEstimator, RegressorMixin, ClassifierMixin):
    """The wrong L2 outcome regression: ``(A, W)`` only, linear or logistic.

    It omits ``V`` and ``A V``, so only the hazard can carry the stratum dose curves.

    Parameters
    ----------
    link : {"identity", "logit"}
        Linear least squares for the identity outcome, logistic for the binary one.
    """

    #: A fixed finite-dimensional fit, or cell means on a discrete design (X129).
    cleverly_learner_family = "donsker"

    def __init__(self, link: str = "identity") -> None:
        self.link = link

    @staticmethod
    def _design(design: Any) -> np.ndarray:
        return np.asarray(design, dtype=float)[:, :2]

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> DoseWithoutV:
        model = LinearRegression() if self.link == "identity" else logistic()
        self.model_ = model.fit(self._design(design), target, sample_weight=sample_weight)
        if self.link != "identity":
            self.classes_ = self.model_.classes_
        return self

    def predict(self, design: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._design(design)), dtype=float)

    def predict_proba(self, design: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._design(design)), dtype=float)


#: The hazard fits of the running dose fit, when :func:`recorded_hazard_fits` collects them.
_HAZARD_FITS: ContextVar[list[IntervalNormalHazard] | None] = ContextVar(
    "hazard_fits", default=None
)


@contextmanager
def recorded_hazard_fits() -> Iterator[list[IntervalNormalHazard]]:
    """Collect every :class:`IntervalNormalHazard` fitted inside, in fit order.

    The library clones the learner it is given, so a fit's ``converged_`` is read here.

    Yields
    ------
    list of IntervalNormalHazard
        The fitted hazards, filled as each fit ends.
    """
    fitted: list[IntervalNormalHazard] = []
    token = _HAZARD_FITS.set(fitted)
    try:
        yield fitted
    finally:
        _HAZARD_FITS.reset(token)


class IntervalNormalHazard(BaseEstimator, ClassifierMixin):
    """The binned hazard of ``A | x ~ N(b0 + x' b, s^2)``, fitted by maximum likelihood.

    The pooled hazard design is ``[x (p columns), bin index, drop-first bin indicators]``
    (``cleverly.learners.density._long_expansion``).  A record of bin ``j`` stops there with
    probability ``[Phi(u_{j+1}) - Phi(u_j)] / [1 - Phi(u_j)]``, ``u = (e - b0 - x' b) / s``,
    the first bin open below and the last open above.  The pooled Bernoulli likelihood of the
    records telescopes to the binned likelihood of the doses, so the fit is the
    interval-censored normal regression on the fit's own edges, which must be the library's
    (``bin_edges(A, default_density_bins(n))`` on the fitted rows).  BFGS runs on
    ``(b0, b, log s)`` with the analytic gradient and ``gtol`` 1e-8.  On L2, whose dose mean
    is linear in ``W`` and in ``V``, the model contains the law's binned density.

    Parameters
    ----------
    edges : array-like
        The ``(B + 1,)`` bin edges of the density fit.

    Attributes
    ----------
    coef_ : numpy.ndarray
        ``(b0, b, log s)``.
    converged_ : bool
        Whether BFGS reported success.
    n_iter_ : int
        The BFGS iterations.
    gradient_ : float
        The largest absolute gradient entry at the fit.
    """

    #: A fixed finite-dimensional maximum-likelihood fit.
    cleverly_learner_family = "donsker"

    def __init__(self, edges: Any = None) -> None:
        self.edges = edges

    def _split(self, design: Any) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(design, dtype=float)
        edges = np.asarray(self.edges, dtype=float)
        hazards = edges.size - 2
        p = values.shape[1] - hazards
        if p < 0:
            raise ValueError("the design is narrower than the edges' hazard block")
        index = values[:, p]
        if np.any(index != np.round(index)) or index.min() < 0 or index.max() >= hazards:
            raise ValueError("the bin index column does not match the edges")
        indicators = values[:, p + 1 :]
        if not np.array_equal(indicators.argmax(axis=1) + indicators.any(axis=1), index):
            raise ValueError("the bin indicators do not match the bin index")
        return values[:, :p], index.astype(np.int64)

    def _bounds(
        self, covariates: np.ndarray, index: np.ndarray, theta: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        edges = np.asarray(self.edges, dtype=float)
        mean = theta[0] + covariates @ theta[1:-1]
        scale = np.exp(theta[-1])
        lower = np.where(index == 0, -np.inf, edges[index])
        return (lower - mean) / scale, (edges[index + 1] - mean) / scale

    @staticmethod
    def _log_stay(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """``log(1 - hazard) = log S(upper) - log S(lower)``, at most 0."""
        return np.asarray(np.minimum(norm.logsf(upper) - norm.logsf(lower), 0.0))

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> IntervalNormalHazard:
        covariates, index = self._split(design)
        stop = np.asarray(target, dtype=float)
        weight = np.ones(stop.size) if sample_weight is None else np.asarray(sample_weight, float)
        # Records repeat: one row per distinct (x, bin, target) with its summed weight.
        keys, inverse = np.unique(
            np.column_stack([covariates, index, stop]), axis=0, return_inverse=True
        )
        weight = np.bincount(inverse.ravel(), weights=weight) / weight.sum()
        covariates, index, stop = keys[:, :-2], keys[:, -2].astype(np.int64), keys[:, -1]
        edges = np.asarray(self.edges, dtype=float)
        start = np.r_[
            np.median(edges), np.zeros(covariates.shape[1]), np.log((edges[-2] - edges[1]) / 4)
        ]
        design1 = np.column_stack([np.ones(index.size), covariates])

        def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
            lower, upper = self._bounds(covariates, index, theta)
            stay = self._log_stay(lower, upper)
            log_hazard = np.log(-np.expm1(np.minimum(stay, -1e-300)))
            loglik = np.where(stop == 1.0, log_hazard, stay)
            # d stay / d theta through the normal hazard h(u) = phi(u) / S(u).
            finite = np.isfinite(lower)
            h_low = np.where(finite, np.exp(norm.logpdf(lower) - norm.logsf(lower)), 0.0)
            h_up = np.exp(norm.logpdf(upper) - norm.logsf(upper))
            u_low = np.where(finite, lower, 0.0)
            scale = np.exp(theta[-1])
            d_stay = np.column_stack(
                [design1 * ((h_up - h_low) / scale)[:, None], h_up * upper - h_low * u_low]
            )
            # d loglik / d stay: 1 if survived, -e^stay / (1 - e^stay) if stopped.
            ratio = np.exp(stay - log_hazard)
            slope = np.where(stop == 1.0, -ratio, 1.0)
            return -float(weight @ loglik), -(weight * slope) @ d_stay

        fit = minimize(loss, start, jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 500})
        self.coef_ = fit.x
        self.converged_ = bool(fit.success)
        self.n_iter_ = int(fit.nit)
        self.gradient_ = float(np.abs(fit.jac).max())
        self.classes_ = np.array([0.0, 1.0])
        fitted = _HAZARD_FITS.get()
        if fitted is not None:
            fitted.append(self)
        return self

    def predict_proba(self, design: Any) -> np.ndarray:
        covariates, index = self._split(design)
        lower, upper = self._bounds(covariates, index, self.coef_)
        hazard = -np.expm1(self._log_stay(lower, upper))
        return np.column_stack([1.0 - hazard, hazard])


class L1Sampler:
    """L1 as a coverage-study sampler: incremental truths, or one link's MSM truths."""

    def __init__(self, link: str | None = None) -> None:
        self.link = link
        self.name = "stratified_l1" if link is None else f"stratified_l1_msm_{link}"

    def truth(self) -> dict[str, float]:
        return dict(law.truths(self.link))

    def __call__(self, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
        return law.sample(n, seed), self.truth()


class ArmMSMSampler:
    """L1 as a coverage-study sampler, with the truths of the logit MSM ``(1, a)``."""

    name = "stratified_l1_msm_arm"

    def truth(self) -> dict[str, float]:
        return dict(law.TRUTH_ARM_MSM)

    def __call__(self, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
        return law.sample(n, seed), self.truth()


class MissingSampler:
    """L1 with a missing outcome as a coverage-study sampler, with natural-course truths."""

    name = "stratified_l1_missing"

    def truth(self) -> dict[str, float]:
        return law.natural_course_truths()

    def __call__(self, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
        return law.missing_sample(n, seed), self.truth()


class L2Sampler:
    """L2 as a coverage-study sampler, with one link's truths."""

    def __init__(self, link: str) -> None:
        self.link = link
        self.name = f"stratified_l2_{link}"

    def truth(self) -> dict[str, float]:
        return law.l2_truths(self.link)

    def __call__(self, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
        return law.l2_sample(n, seed), self.truth()


def _seed(family: str, key: str, replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", family, key, replicate)


def fit_msm(frame: pd.DataFrame, *, strata: bool = True, msm: MSM = L1_MSM, **learners: Any) -> Any:
    """The in-sample logit-link MSM fit of L1."""
    settings = {"outcome_learner": logistic(), "treatment_learner": logistic(), **learners}
    return (
        TMLE(
            msm=msm,
            cross_fit=False,
            simultaneous=False,
            max_iter=100,
            tol=1e-10,
            random_state=0,
            **settings,
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W", "V"],
            **({"strata": ["V"]} if strata else {}),
        )
        .single()
    )


def fit_natural_course(frame: pd.DataFrame) -> Any:
    """The cross-fitted stratified natural-course fit of L1 with a missing outcome."""
    return (
        TMLE(
            estimands=("ey_obs",),
            outcome_learner=logistic(),
            treatment_learner=logistic(),
            missingness_learner=logistic(),
            cross_fit=True,
            n_folds=NATURAL_COURSE_FOLDS,
            simultaneous=False,
            max_iter=100,
            tol=1e-10,
            random_state=0,
        )
        .fit(
            frame,
            outcome="Yobs",
            treatment="A",
            covariates=["W", "V"],
            delta="Delta",
            strata=["V"],
        )
        .single()
    )


def fit_dose(frame: pd.DataFrame, link: str, *, simultaneous: bool = False) -> Any:
    """The in-sample stratified dose MSM fit of L2."""
    return (
        TMLE(
            msm=l2_msm(link),
            outcome_learner=DoseInteraction(link),
            treatment_learner=logistic(),
            density_bins=DENSITY_BINS,
            cross_fit=False,
            simultaneous=simultaneous,
            max_iter=100,
            tol=1e-10,
            random_state=0,
        )
        .fit(
            frame,
            outcome="Yc" if link == "identity" else "Yd",
            treatment="D",
            treatment_kind="continuous",
            covariates=["W", "V"],
            strata=["V"],
        )
        .single()
    )


def dose_edges(frame: pd.DataFrame) -> np.ndarray:
    """The density bin edges a dose fit of ``frame`` reads, computed before the fit."""
    doses = frame["D"].to_numpy(dtype=float)
    return np.asarray(bin_edges(doses, default_density_bins(doses.size)), dtype=float)


def fit_dose_hazard(frame: pd.DataFrame, link: str, outcome_learner: Any) -> tuple[Any, bool]:
    """The X158-F2 dose fit: in sample, strata ``V``, the interval-normal hazard.

    The hazard reads the edges :func:`dose_edges` computes; the fit refuses to continue unless
    the library's density used the same edges and fitted exactly one hazard.

    Parameters
    ----------
    frame : pandas.DataFrame
        One draw of L2.
    link : {"identity", "logit"}
        The MSM link, which also picks the outcome (``Yc`` or ``Yd``).
    outcome_learner : estimator
        The outcome regression.

    Returns
    -------
    tuple
        The single-draw result and the hazard's ``converged_``.
    """
    edges = dose_edges(frame)
    with recorded_hazard_fits() as fitted:
        result = (
            TMLE(
                msm=MSM.linear(doses=law.GRID, link=link, nodes_per_piece=DOSE_NODES_PER_PIECE),  # type: ignore[arg-type]
                outcome_learner=outcome_learner,
                treatment_learner=IntervalNormalHazard(edges=edges),
                cross_fit=False,
                simultaneous=False,
                max_iter=100,
                tol=1e-10,
                random_state=0,
            )
            .fit(
                frame,
                outcome="Yc" if link == "identity" else "Yd",
                treatment="D",
                treatment_kind="continuous",
                covariates=["W", "V"],
                strata=["V"],
            )
            .single()
        )
    density = result.nuisance.density
    if not isinstance(density, ConditionalDensity) or not np.array_equal(
        np.asarray(density.edges, dtype=float), edges
    ):
        raise RuntimeError("the fitted density's edges are not the edges the hazard read")
    if len(fitted) != 1:
        raise RuntimeError(f"a dose fit fitted {len(fitted)} hazards, not one")
    return result, fitted[0].converged_


def _dose_records(result: Any, converged: bool) -> dict[str, float]:
    """The per-fit records every X158-F2 row carries."""
    return {
        "quadrature_shift": float(result.extra["msm_quadrature"]["shift"]),
        "hazard_converged": float(converged),
    }


def first_order_remainder(
    result: Any, frame: pd.DataFrame, link: str, outcome: Any
) -> dict[str, float]:
    """The analytic first-order remainder of a dose fit, for each coefficient name.

    ``M^-1 sum_c P_n(c | scope) int phi(a) (1 - g0 / g_n)(Q_n - Q0)(a, c) da`` over the
    ``(W, V)`` cells ``c`` of the scope, on the law's quadrature: the bias that the fitted
    density's error leaves through the outcome regression's.  ``outcome`` is the fit's initial
    outcome regression, refitted on the draw.

    Parameters
    ----------
    result : SingleResult
        The dose fit.
    frame : pandas.DataFrame
        Its draw.
    link : {"identity", "logit"}
        The MSM link.
    outcome : estimator
        An unfitted copy of the outcome regression.

    Returns
    -------
    dict
        Each ``msm[...]`` name to its remainder, on the coefficient's scale.
    """
    inverse, slope = law._link(link)
    nodes, mass = law.quadrature()
    phi = np.column_stack([np.ones_like(nodes), nodes])
    a, w, v = (frame[column].to_numpy(dtype=float) for column in ("D", "W", "V"))
    y = frame["Yc" if link == "identity" else "Yd"].to_numpy(dtype=float)
    fitted = clone(outcome).fit(np.column_stack([a, w, v]), y)
    density = result.nuisance.density
    gaps: dict[tuple[int, int], np.ndarray] = {}
    for wi in (0, 1, 2):
        for vi in (0, 1, 2):
            rows = np.flatnonzero((w == wi) & (v == vi))
            if rows.size == 0:
                continue
            g_n = density._density_on(rows[:1], nodes)[0]
            g_0 = norm.pdf(nodes - law.dose_mean(wi, vi))
            design = np.column_stack([nodes, np.full_like(nodes, wi), np.full_like(nodes, vi)])
            q_n = (
                fitted.predict(design) if link == "identity" else fitted.predict_proba(design)[:, 1]
            )
            q_0 = law.l2_outcome(link, nodes, wi, vi)
            gaps[wi, vi] = phi.T @ (mass * (1.0 - g_0 / g_n) * (q_n - q_0))
    out: dict[str, float] = {}
    for stratum in (None, *law.STRATA):
        inside = np.ones(v.size, dtype=bool) if stratum is None else v == stratum
        m = inverse(phi @ law.l2_beta(link, stratum))
        jacobian = np.einsum("j,jp,jq,j->pq", slope(m), phi, phi, mass)
        moment = np.zeros(2)
        for (wi, vi), gap in gaps.items():
            share = np.sum(inside & (w == wi) & (v == vi)) / inside.sum()
            moment += share * gap
        remainder = np.linalg.solve(jacobian, moment)
        out.update(zip(law.l2_names(stratum), remainder.tolist(), strict=True))
    return out


def _row(
    family: str,
    cell: str,
    role: str,
    replicate: int,
    n: int,
    requested: int,
    truth: float,
    estimate: Any,
) -> dict[str, Any]:
    return replicate_row(
        property_name=family,
        cell=cell,
        role=role,
        replicate=replicate,
        n=n,
        requested=requested,
        truth=float(truth),
        estimate=estimate,
        alpha=STUDY.margins.alpha,
    )


def _calibration(
    frame: pd.DataFrame, key: str, replicate: int, n: int, requested: int
) -> list[dict[str, Any]]:
    family = "interval_calibration"
    if key == "ipsi":
        result = fit_cleverly(
            frame, outcome_learner=logistic(), treatment_learner=logistic(), simultaneous=True
        )
        truth = law.truths()
        rows = [
            _row(
                family,
                f"{label}__correctly_specified",
                "positive",
                replicate,
                n,
                requested,
                truth[label_name(label)],
                result[label_name(label)],
            )
            for label in IPSI_LABELS
        ]
        return rows + joint_coverage_rows(
            result,
            truth,
            tuple(result.estimates),
            label="ipsi_strata",
            replicate=replicate,
            n=n,
            requested=requested,
            pointwise_critical=CRITICAL,
        )
    if key == "msm_logit":
        result = fit_msm(frame)
        truth = law.truths("logit")
        return [
            _row(
                family,
                f"{label}__correctly_specified",
                "positive",
                replicate,
                n,
                requested,
                truth[msm_label_name(label)],
                result[msm_label_name(label)],
            )
            for label in MSM_LABELS
        ]
    if key == "natural_course":
        result = fit_natural_course(frame)
        truth = law.natural_course_truths()
        return [
            _row(
                family,
                f"{label}__correctly_specified",
                "positive",
                replicate,
                n,
                requested,
                truth[natural_label_name(label)],
                result[natural_label_name(label)],
            )
            for label in NATURAL_COURSE_LABELS
        ]
    raise KeyError(key)  # pragma: no cover - declaration guard


def _dose(
    frame: pd.DataFrame, key: str, replicate: int, n: int, requested: int
) -> list[dict[str, Any]]:
    link = key.split("_", 1)[1]
    result = fit_dose(frame, link)
    truth = law.l2_truths(link)
    return [
        _row(
            "double_robustness",
            f"{label}__outcome_correct",
            "positive",
            replicate,
            n,
            requested,
            truth[msm_label_name(label)],
            result[msm_label_name(label)],
        )
        for label in CONTINUOUS_LABELS
        if label.split("_")[1] == link
    ]


def dose_role(family: str, cell: str) -> str:
    """The declared role of one X158-F2 cell.

    In ``interval_calibration`` the n = 2,000 cells and their controls are diagnostic, and the
    n = 8,000 positive and its controls gate.  In ``double_robustness`` the slopes gate and the
    intercepts are diagnostic, and so is the logit ``v1`` slope's control.
    """
    label, kind = cell.rsplit("__", 1)
    if family == "interval_calibration":
        if label.split("_")[2] == f"n{DOSE_DIAGNOSTIC_N}":
            return DIAGNOSTIC_ROLE
        return "positive" if kind == "correctly_specified" else "control"
    if kind == "treatment_correct":
        return DIAGNOSTIC_ROLE if label.endswith("_intercept") else "positive"
    if label.endswith("_intercept") or label in DOSE_WRONG_READING_CONTROLS:
        return DIAGNOSTIC_ROLE
    return "control"


def _dose_labels(labels: tuple[str, ...], prefix: str) -> list[str]:
    return [label for label in labels if label.startswith(f"{prefix}_")]


def _dose_calibration(
    frame: pd.DataFrame, key: str, replicate: int, n: int, requested: int
) -> list[dict[str, Any]]:
    family = "interval_calibration"
    link = key.split("_")[1]
    result, converged = fit_dose_hazard(frame, link, DoseInteraction(link))
    truth = law.l2_truths(link)
    records = _dose_records(result, converged)
    rows = []
    for label in _dose_labels(DOSE_CALIBRATION_LABELS, key):
        cell = f"{label}__correctly_specified"
        name = msm_label_name(label)
        row = _row(
            family,
            cell,
            dose_role(family, cell),
            replicate,
            n,
            requested,
            truth[name],
            result[name],
        )
        rows.append({**row, **records})
    return rows


def _dose_wrong(
    frame: pd.DataFrame, key: str, replicate: int, n: int, requested: int
) -> list[dict[str, Any]]:
    family = "double_robustness"
    link = key.rsplit("_", 1)[1]
    result, converged = fit_dose_hazard(frame, link, DoseWithoutV(link))
    truth = law.l2_truths(link)
    records = _dose_records(result, converged)
    remainder = first_order_remainder(result, frame, link, DoseWithoutV(link))
    terms = list(CONTINUOUS_TERMS.values())
    rows: list[dict[str, Any]] = []
    for label in _dose_labels(DOSE_WRONG_LABELS, f"dose_{link}"):
        name = msm_label_name(label)
        scope, term = label.split("_")[-2:]
        positive = f"{label}__treatment_correct"
        row = _row(
            family,
            positive,
            dose_role(family, positive),
            replicate,
            n,
            requested,
            truth[name],
            result[name],
        )
        rows.append({**row, **records, "remainder": remainder[name]})
        control = f"{label}__untargeted"
        rows.append(
            {
                **control_row(
                    property_name=family,
                    cell=control,
                    replicate=replicate,
                    n=n,
                    requested=requested,
                    truth=row["truth"],
                    estimate=initial_projection(
                        result,
                        frame,
                        None if scope == "marginal" else int(scope[1:]),
                        terms.index(term),
                    ),
                    standard_error=float(result[name].std_error),
                    critical=CRITICAL,
                    role=dose_role(family, control),
                ),
                **records,
            }
        )
    return rows


def marginal_ipsi(result: Any, frame: pd.DataFrame, name: str, stratum: int) -> float:
    """The stratum average of an unstratified incremental fit's targeted mixture."""
    fluctuation = result.fluctuations["ipsi"]
    treated = np.asarray(fluctuation.mechanism.propensity, dtype=float)
    tilts = result.nuisance.incremental.at(np.column_stack([1.0 - treated, treated]))
    arms = np.column_stack(
        [result.nuisance.scaler.unscale_levels(fluctuation.targeted.arms[a]) for a in (0.0, 1.0)]
    )
    mixtures = np.einsum("ikr,ik->ir", tilts.values, arms)
    code = float(tilts.names.index(name))
    inside = frame["V"].to_numpy() == stratum
    return float(np.mean(mixtures[inside, int(code)]))


def _necessity(frame: pd.DataFrame, replicate: int, n: int, requested: int) -> list[dict[str, Any]]:
    family = "stratum_targeting_necessity"
    outcome = Columns(logistic(), keep=(0, 1))
    stratified = fit_cleverly(frame, outcome_learner=outcome, treatment_learner=logistic())
    marginal = fit_cleverly(
        frame,
        outcome_learner=Columns(logistic(), keep=(0, 1)),
        treatment_learner=logistic(),
        strata=False,
    )
    truth = law.truths()
    rows: list[dict[str, Any]] = []
    for stratum, label in zip(NECESSITY_STRATA, NECESSITY_LABELS, strict=True):
        name = label_name(label)
        positive = _row(
            family,
            f"{label}__stratified",
            "positive",
            replicate,
            n,
            requested,
            truth[name],
            stratified[name],
        )
        rows.append(positive)
        rows.append(
            control_row(
                property_name=family,
                cell=f"{label}__marginal_fluctuation",
                replicate=replicate,
                n=n,
                requested=requested,
                truth=positive["truth"],
                estimate=marginal_ipsi(marginal, frame, "odds x2", stratum),
                standard_error=float(stratified[name].std_error),
                critical=CRITICAL,
            )
        )
    return rows


def _double_robustness(
    frame: pd.DataFrame, configuration: str, replicate: int, n: int, requested: int
) -> list[dict[str, Any]]:
    outcome_right = configuration in {"both_correct", "outcome_correct"}
    treatment_right = configuration in {"both_correct", "treatment_correct"}
    result = fit_msm(
        frame,
        msm=ARM_MSM,
        outcome_learner=logistic() if outcome_right else DummyClassifier(strategy="prior"),
        treatment_learner=logistic() if treatment_right else DummyClassifier(strategy="prior"),
    )
    truth = law.TRUTH_ARM_MSM
    role = "control" if configuration == "both_wrong" else "positive"
    labels = BOTH_WRONG_LABELS if configuration == "both_wrong" else DOUBLE_ROBUST_LABELS
    return [
        _row(
            "double_robustness",
            f"{label}__{configuration}",
            role,
            replicate,
            n,
            requested,
            truth[f"msm[a][V={label[1]}]"],
            result[f"msm[a][V={label[1]}]"],
        )
        for label in labels
    ]


def initial_projection(result: Any, frame: pd.DataFrame, stratum: int | None, term: int) -> float:
    """The stratum projection of a stratified MSM fit's initial regression, untargeted.

    ``stratum=None`` projects on every row, the marginal coefficient.
    """
    msm = result.nuisance.msm
    arms = result.nuisance.outcome.arms
    strata = frame["V"].to_numpy()
    inside = np.flatnonzero(
        np.ones(strata.size, dtype=bool) if stratum is None else strata == stratum
    )
    if is_lazy(arms):
        # A continuous MSM's node predictions are read as a tile of the rows (X142 9z Part B).
        columns = [arms.codes.index(float(a)) for a in msm.arms]
        raw = result.nuisance.scaler.unscale_levels(arms.tile(inside)[:, columns])
    else:
        scaler = result.nuisance.scaler
        raw = np.column_stack([scaler.unscale_levels(arms[a]) for a in msm.arms])[inside]
    beta = solve_projection(
        msm.design_tile(inside), msm.weights_tile(inside), raw, np.ones(inside.size), msm.link
    ).beta
    return float(beta[term])


def _targeting(frame: pd.DataFrame, replicate: int, n: int, requested: int) -> list[dict[str, Any]]:
    family = "targeting_necessity"
    result = fit_msm(frame, outcome_learner=Columns(logistic(), keep=(0, 1)))
    truth = law.truths("logit")
    rows: list[dict[str, Any]] = []
    for label in TARGETING_LABELS:
        stratum = int(label[1])
        name = f"msm[a][V={stratum}]"
        positive = _row(
            family,
            f"{label}__targeted",
            "positive",
            replicate,
            n,
            requested,
            truth[name],
            result[name],
        )
        rows.append(positive)
        rows.append(
            control_row(
                property_name=family,
                cell=f"{label}__untargeted",
                replicate=replicate,
                n=n,
                requested=requested,
                truth=positive["truth"],
                estimate=initial_projection(result, frame, stratum, 1),
                standard_error=float(result[name].std_error),
                critical=CRITICAL,
            )
        )
    return rows


def _calibration_labels() -> tuple[str, ...]:
    return (*IPSI_LABELS, *MSM_LABELS, *NATURAL_COURSE_LABELS)


#: The calibration positive arm of each label to the controls derived from it.
DERIVED_CELLS = calibration_derived((*_calibration_labels(), *DOSE_CALIBRATION_LABELS))

_Key = tuple[tuple[str, str, int, int, int, int]]


def _draw(key: _Key) -> pd.DataFrame:
    """The sample a key fits, a function of the key alone."""
    _, batch, _, n, _, seed = key[0]
    if batch.startswith(("continuous", "dose")):
        return law.l2_sample(n, seed)
    return law.missing_sample(n, seed) if batch == "natural_course" else law.sample(n, seed)


def _cells_of(key: _Key) -> list[str]:
    """The ``family/cell`` names the key's rows and derived controls fill."""
    family, batch = key[0][:2]
    if batch.startswith("continuous"):
        link = batch.split("_", 1)[1]
        return [
            f"{family}/{label}__outcome_correct"
            for label in CONTINUOUS_LABELS
            if label.split("_")[1] == link
        ]
    if batch.startswith("dose_wrong_"):
        link = batch.rsplit("_", 1)[1]
        return [
            f"{family}/{label}__{arm}"
            for label in _dose_labels(DOSE_WRONG_LABELS, f"dose_{link}")
            for arm in DOSE_WRONG_ARMS
        ]
    if batch.startswith("dose_"):
        names = []
        for label in _dose_labels(DOSE_CALIBRATION_LABELS, batch):
            name = f"{family}/{label}__correctly_specified"
            names += [name, *DERIVED_CELLS[name]]
        return names
    if family == "interval_calibration":
        labels = {
            "ipsi": IPSI_LABELS,
            "msm_logit": MSM_LABELS,
            "natural_course": NATURAL_COURSE_LABELS,
        }[batch]
        names = []
        for label in labels:
            name = f"{family}/{label}__correctly_specified"
            names += [name, *DERIVED_CELLS[name]]
        if batch == "ipsi":
            names += [f"{JOINT_FAMILY}/{name}" for name in joint_cells("ipsi_strata")]
        return names
    if family == "stratum_targeting_necessity":
        return [
            f"{family}/{label}__{kind}"
            for label in NECESSITY_LABELS
            for kind in ("stratified", "marginal_fluctuation")
        ]
    if family == "double_robustness":
        labels = BOTH_WRONG_LABELS if batch == "both_wrong" else DOUBLE_ROBUST_LABELS
        return [f"{family}/{label}__{batch}" for label in labels]
    return [
        f"{family}/{label}__{kind}"
        for label in TARGETING_LABELS
        for kind in ("targeted", "untargeted")
    ]


def _fit_replication(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    family, batch, replicate, n, requested, _seed = key[0]
    if batch.startswith("continuous"):
        return _dose(frame, batch, replicate, n, requested)
    if batch.startswith("dose_wrong_"):
        return _dose_wrong(frame, batch, replicate, n, requested)
    if batch.startswith("dose_"):
        return _dose_calibration(frame, batch, replicate, n, requested)
    if family == "interval_calibration":
        return _calibration(frame, batch, replicate, n, requested)
    if family == "stratum_targeting_necessity":
        return _necessity(frame, replicate, n, requested)
    if family == "double_robustness":
        return _double_robustness(frame, batch, replicate, n, requested)
    if family == "targeting_necessity":
        return _targeting(frame, replicate, n, requested)
    raise KeyError(family)  # pragma: no cover - declaration guard


def _payloads(
    budget: int | None = None,
    *,
    configurations: tuple[str, ...] | None = None,
    replicates: range | None = None,
) -> list[_Key]:
    """Each fit's key; ``configurations`` and ``replicates`` select one part of a run."""
    out: list[_Key] = []
    for family, key, n, declared in BATCHES:
        if configurations is not None and key not in configurations:
            continue
        count = declared if budget is None else budget
        offset = (
            DOSE_SEED_OFFSET if family == "interval_calibration" and key.startswith("dose_") else 0
        )
        out += [
            ((family, key, replicate, n, declared, _seed(family, key, offset + replicate)),)
            for replicate in range(count)
            if replicates is None or replicate in replicates
        ]
    return out


#: The share of a cell's requested replications that the accounting lets a run lose, declared
#: for the study's next property run (RM39b2 rev 3 section 6, confirmed 2026-10-14).  Up to
#: ``floor(0.01 R)`` lost replicates are judged by the worst case of each clause; one more is
#: ``bound exceeded``.
FAILURE_BOUND = 0.01

#: The draw-level statistic the accounting reports for each lost replicate (rev 3 D3'f).
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def generate_property_rows(
    *,
    n_jobs: int = STUDY_JOBS,
    budget: int | None = None,
    configurations: tuple[str, ...] | None = None,
    replicates: range | None = None,
) -> pd.DataFrame:
    """Fit every declared replication, or the first ``budget`` of each batch, then the controls.

    ``configurations`` and ``replicates`` fit one part of the run: those configurations' keys
    in that replicate range, at the declared requested count, so the part's checkpoints are
    the declared run's own.  A part returns its fitted rows without the derived controls.
    """
    outcomes = fit_properties(
        _payloads(budget, configurations=configurations, replicates=replicates),
        _fit_replication,
        cells_of=_cells_of,
        cell_of=payload_cell,
        replicate_of=payload_replicate,
        n_jobs=n_jobs,
        draw=_draw,
        derived=DERIVED_CELLS,
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    columns = [*REPLICATE_COLUMNS, *DOSE_RECORD_COLUMNS]
    if configurations is not None or replicates is not None:
        return rows.reindex(columns=columns)
    controls = [
        calibration_controls(
            rows,
            STUDY,
            labels=_calibration_labels(),
            efficiency_bounds=EFFICIENCY_SD,
            calibration_n=CALIBRATION_N,
            shrunken_se_factor=SHRUNKEN_SE_FACTOR,
            critical=CRITICAL,
        )
    ]
    # X158-F2: one call per dose size, each with its own n; the n = 2,000 controls are
    # diagnostic, like their positives.
    for n in DOSE_CALIBRATION_REPLICATES:
        derived = calibration_controls(
            rows,
            STUDY,
            labels=[label for label in DOSE_CALIBRATION_LABELS if f"_n{n}_" in label],
            efficiency_bounds=EFFICIENCY_SD,
            calibration_n=n,
            shrunken_se_factor=SHRUNKEN_SE_FACTOR,
            critical=CRITICAL,
        )
        derived["role"] = [
            dose_role("interval_calibration", cell) for cell in derived["cell"].astype(str)
        ]
        controls.append(derived)
    rows = pd.concat([rows, *controls], ignore_index=True)
    return rows.reindex(columns=columns).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


#: The two necessity declarations, read by the verdicts and the rules.
NECESSITIES = tuple(
    property_verdicts.Necessity(
        family=family,
        labels=labels,
        arms=arms,
        column="targeting_displacement",
        threshold=TARGETING_DISPLACEMENT,
    )
    for family, labels, arms in (
        ("stratum_targeting_necessity", NECESSITY_LABELS, NECESSITY_ARMS),
        ("targeting_necessity", TARGETING_LABELS, TARGETING_ARMS),
    )
)


def _is_dose(summary: pd.DataFrame) -> pd.Series:
    """The X158-F2 rows: the dose calibration family and the wrong-outcome cells."""
    return summary["cell"].astype(str).str.startswith("dose_")


def dose_readings(summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Publish the X158-F2 per-fit readings on each row whose replicates carry them.

    ``shift_reading`` is the share of fits whose quadrature shift is above
    :data:`SHIFT_READING`, ``unconverged_reading`` the share whose hazard did not report
    convergence (kept and counted, never dropped), and ``remainder_reading`` the mean
    first-order remainder of a wrong-outcome positive in its own empirical SDs.
    """
    if not set(DOSE_RECORD_COLUMNS) <= set(rows.columns):
        return
    selected = rows.loc[rows["cell"].astype(str).str.startswith("dose_")]
    groups = dict(tuple(selected.groupby(["property", "cell"], sort=False)))
    for index in summary.index[_is_dose(summary)]:
        group = groups.get((summary.loc[index, "property"], summary.loc[index, "cell"]))
        if group is None:
            continue
        shift = group["quadrature_shift"].dropna()
        if len(shift):
            summary.loc[index, "shift_reading"] = float(np.mean(shift > SHIFT_READING))
        converged = group["hazard_converged"].dropna()
        if len(converged):
            summary.loc[index, "unconverged_reading"] = float(np.mean(converged == 0.0))
        remainder = group["remainder"].dropna()
        if len(remainder):
            spread = float(group["estimate"].std(ddof=1))
            summary.loc[index, "remainder_reading"] = float(remainder.mean()) / spread


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared rules, the joint rule, the mechanism rule and both necessity rules.

    The X158-F2 dose calibration rows read the calibration rule, and the n = 2,000 rows and
    their controls publish it without a verdict.  Their readings come from
    :func:`~tests.studies.evidence.property_verdicts.calibration_reading_verdicts` on the dose
    rows alone, so every other calibration row keeps the helper's missing reading.  A
    diagnostic row of the wrong-outcome cells passes, as every diagnostic row does.
    """
    margins = STUDY.margins
    summary, rates = apply_shared_verdicts(
        rows.loc[:, list(REPLICATE_COLUMNS)],
        STUDY,
        extra_columns=("targeting_displacement", *DOSE_READING_COLUMNS),
        rate_labels=(),
    )
    # No efficiency band: the bounds size the noise controls only, so the summary carries no
    # efficiency columns (``calibration_efficiency_ratio=False`` on the record).
    calibration_verdicts(summary, margins=margins, efficiency_band=None)
    dose = summary.loc[(summary["property"] == "interval_calibration") & _is_dose(summary)].copy()
    calibration_reading_verdicts(
        dose, rows, STUDY, positive_suffix="correctly_specified", families=()
    )
    summary["calibration_reading"] = pd.Series(
        [np.nan] * len(summary), dtype=object, index=summary.index
    )
    summary.loc[dose.index, "calibration_reading"] = dose["calibration_reading"]
    simultaneous_coverage_verdicts(summary, margins=margins)
    for necessity in NECESSITIES:
        necessity_verdicts(summary, rows, necessity)
    dose_readings(summary, rows)
    property_verdicts.diagnostic_rows_state_no_verdict(summary)
    return finish(summary, rates)


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every published cell, with the law, the estimand and the stream root it reads."""
    cells: list[PropertyCell] = []

    def add(
        family: str,
        key: str,
        cell: str,
        role: str,
        name: str,
        sampler: Any,
        n: int,
        budget: int,
        offset: int = 0,
    ) -> None:
        cells.append(
            PropertyCell(
                property=family,
                cell=cell,
                dgp=sampler,
                outcome_learner=logistic,
                treatment_learner=logistic,
                n=n,
                replicates=budget,
                seed=_seed(family, key, offset),
                role=role,
                estimand=name,
            )
        )

    roles = dict(zip(CALIBRATION_KINDS, ("positive", "control", "control"), strict=True))
    for label in IPSI_LABELS:
        for kind, role in roles.items():
            add(
                "interval_calibration",
                "ipsi",
                f"{label}__{kind}",
                role,
                label_name(label),
                L1Sampler(),
                CALIBRATION_N,
                CALIBRATION_REPLICATES,
            )
    for label in MSM_LABELS:
        for kind, role in roles.items():
            add(
                "interval_calibration",
                "msm_logit",
                f"{label}__{kind}",
                role,
                msm_label_name(label),
                L1Sampler("logit"),
                CALIBRATION_N,
                CALIBRATION_REPLICATES,
            )
    for label in NATURAL_COURSE_LABELS:
        for kind, role in roles.items():
            add(
                "interval_calibration",
                "natural_course",
                f"{label}__{kind}",
                role,
                natural_label_name(label),
                MissingSampler(),
                CALIBRATION_N,
                CALIBRATION_REPLICATES,
            )
    for label in CONTINUOUS_LABELS:
        link = label.split("_")[1]
        add(
            "double_robustness",
            f"continuous_{link}",
            f"{label}__outcome_correct",
            "positive",
            msm_label_name(label),
            L2Sampler(link),
            CALIBRATION_N,
            CALIBRATION_REPLICATES,
        )
    cells.extend(
        joint_property_cells(
            "ipsi_strata",
            n=CALIBRATION_N,
            replicates=CALIBRATION_REPLICATES,
            seed=_seed("interval_calibration", "ipsi", 0),
        )
    )
    for label in NECESSITY_LABELS:
        for arm, role in zip(NECESSITY_ARMS, ("positive", "control"), strict=True):
            add(
                "stratum_targeting_necessity",
                "paired",
                f"{label}__{arm}",
                role,
                label_name(label),
                L1Sampler(),
                NECESSITY_N,
                NECESSITY_REPLICATES,
            )
    for configuration in (*DOUBLE_ROBUST_CONFIGURATIONS, "both_wrong"):
        role = "control" if configuration == "both_wrong" else "positive"
        labels = BOTH_WRONG_LABELS if configuration == "both_wrong" else DOUBLE_ROBUST_LABELS
        for label in labels:
            add(
                "double_robustness",
                configuration,
                f"{label}__{configuration}",
                role,
                f"msm[a][V={label[1]}]",
                ArmMSMSampler(),
                DOUBLE_ROBUST_N,
                DOUBLE_ROBUST_REPLICATES,
            )
    for label in TARGETING_LABELS:
        for arm, role in zip(TARGETING_ARMS, ("positive", "control"), strict=True):
            add(
                "targeting_necessity",
                "paired",
                f"{label}__{arm}",
                role,
                f"msm[a][V={label[1]}]",
                L1Sampler("logit"),
                NECESSITY_N,
                NECESSITY_REPLICATES,
            )
    for label in DOSE_CALIBRATION_LABELS:
        _, link, size, _, _ = label.split("_")
        n = int(size[1:])
        for kind in CALIBRATION_KINDS:
            cell = f"{label}__{kind}"
            add(
                "interval_calibration",
                f"dose_{link}_{size}",
                cell,
                dose_role("interval_calibration", cell),
                msm_label_name(label),
                L2Sampler(link),
                n,
                DOSE_CALIBRATION_REPLICATES[n],
                DOSE_SEED_OFFSET,
            )
    for label in DOSE_WRONG_LABELS:
        link = label.split("_")[1]
        for arm in DOSE_WRONG_ARMS:
            cell = f"{label}__{arm}"
            add(
                "double_robustness",
                f"dose_wrong_{link}",
                cell,
                dose_role("double_robustness", cell),
                msm_label_name(label),
                L2Sampler(link),
                DOSE_WRONG_N,
                DOSE_WRONG_REPLICATES,
            )
    return tuple(cells)


#: The failure accounting's declared rules (RM39b2 rev 3, D3'a).
PROPERTY_RULES = (*property_verdicts.necessity_rules(*NECESSITIES),)
