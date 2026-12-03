r"""The laws, learners and statistic-alone readers of the ``inverse-weight-calibration`` study.

X132 plan rev 13, section 5.1 (plans repository). Every law has ``n = 2000`` rows unless a cell
says otherwise, two standard normal covariates ``W1, W2`` (``LH`` adds 16 independent null
covariates, ``B2N`` cells 16 more at ``n = 10^5``), a binary treatment ``A`` and the outcome
``Y ~ Bernoulli(expit(0.5 A + 0.5 W1 - 0.25))``, whose known regression is the outcome learner of
every fit, so the outcome report is calibrated and a binary fit tests four members of the joined
family (outcome slope, propensity slope, ``propensity[1]``, ``propensity[0]``).

====  =================================================  =========================================
law   treatment law                                      role
====  =================================================  =========================================
L0    ``logit pi0 = -1 + 0.8 W1 + 0.8 W2``               size, false alarm, flexible learner
LC    L0's predictor plus ``b_c ~ N(0, sigma_b^2)``,     size with within-cluster dependence;
      200 clusters of 10; the oracle integrates ``b``    ``sigma_b`` is P0's (start 2)
LW    L0 with weights ``w = 1 + 1{W1 > 0}``              size of the weighted form
L1    L0's predictor plus ``c1 W1 W2`` (start 0.8)       miscalibrated low-score inverse weights
L2    ``logit pi0 = 0.3 W1 + 0.3 W2 + c W1 W2``           balance detection; ``c`` is P0-f's 0.18
LH    L0 plus 16 null covariates                         descriptive: many covariates
====  =================================================  =========================================

The statistic-alone readers (:func:`member_reading`, :func:`balance_alone`) call the shipped
statistics (:func:`cleverly.validation._weight_calibration.member` and
:func:`cleverly.sensitivity._balance_bands.compute_bands`) on a law's oracle score without a TMLE
fit, as P0-d, P0-e, P0-h and S1N declare; :func:`large_call` patches the shipped work cap so the
member falls back to the chi-square reference. M1's mutation (:func:`arm_one_mutation`) replaces
the shipped ``_observed_moment`` seam, so the observed statistic changes and its redraw
reference does not. The cross-term-dropped, empirical-variance and unweighted statistics are
study code: each is the shipped member's grouping with one deliberate change.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final
from unittest import mock

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from cleverly.sensitivity import _balance_bands as bands
from cleverly.utils.bounds import resolve_g_bounds
from cleverly.validation import _weight_calibration as iw

N: Final[int] = 2_000
#: Rows of the large-call fallback cells (B2N, P0-h).
LARGE_N: Final[int] = 100_000
#: The null covariates ``LH`` and the large ``m = 20`` fit add.
NULL_COVARIATES: Final[int] = 16
#: Clusters of ``LC`` and their size.
CLUSTERS: Final[int] = 200
CLUSTER_SIZE: Final[int] = 10
#: Gauss-Hermite nodes of the ``LC`` oracle.
HERMITE_NODES: Final[int] = 40
TREATMENT: Final[str] = "A"
OUTCOME: Final[str] = "Y"
CLUSTER: Final[str] = "cluster"
WEIGHT: Final[str] = "weight"

#: The constants P0 tunes (plan 5.1, 5.2). Rev 8's P0 fixed the L1 rung at 0.8, ``sigma_b`` at 2
#: and the L2 interaction at P0-f's 0.18 (plan 5.2); only P0-c and P0-d rerun after it. The
#: declared study reads :data:`DECLARED`, which the declaration sets from P0's summary.
PROVISIONAL: Final[Mapping[str, float]] = {
    "L1_interaction": 0.8,
    "LC_sigma_b": 2.0,
    "L2_interaction": 0.18,
}
#: P0's ladders: the L1 interaction rises in steps of 0.2 (P0-c), ``sigma_b`` in steps of 0.5
#: (P0-e). Each rung runs on its own pilot group, so the ladder is one pass.
L1_LADDER: Final[tuple[float, ...]] = (0.8, 1.0, 1.2)
SIGMA_LADDER: Final[tuple[float, ...]] = (2.0, 2.5, 3.0)


@dataclass(frozen=True)
class Law:
    """One treatment law.

    Parameters
    ----------
    name : str
        The law's name.
    intercept, slope : float
        ``logit pi0 = intercept + slope (W1 + W2) + interaction W1 W2`` (plus ``b_c``).
    interaction_key : str or None
        The :data:`PROVISIONAL` key of the interaction coefficient, or ``None`` for none.
    clustered : bool
        Whether rows share a normal cluster intercept (``LC``).
    weighted : bool
        Whether rows carry the weights ``1 + 1{W1 > 0}`` (``LW``).
    null_covariates : int
        Independent ``N(0, 1)`` covariates added after ``W1, W2``.
    """

    name: str
    intercept: float
    slope: float
    interaction_key: str | None = None
    clustered: bool = False
    weighted: bool = False
    null_covariates: int = 0

    @property
    def covariates(self) -> tuple[str, ...]:
        return tuple(f"W{j + 1}" for j in range(2 + self.null_covariates))


LAWS: Final[Mapping[str, Law]] = {
    law.name: law
    for law in (
        Law("L0", -1.0, 0.8),
        Law("LC", -1.0, 0.8, clustered=True),
        Law("LW", -1.0, 0.8, weighted=True),
        Law("L1", -1.0, 0.8, interaction_key="L1_interaction"),
        Law("L2", 0.0, 0.3, interaction_key="L2_interaction"),
        Law("LH", -1.0, 0.8, null_covariates=NULL_COVARIATES),
        # The large-call fallback's law: L0 with 16 null covariates, read at n = 10^5 by fits
        # on (W1, W2) and on all 18 (B2N).
        Law("L0H", -1.0, 0.8, null_covariates=NULL_COVARIATES),
    )
}


def parameter(law: Law, values: Mapping[str, float]) -> float:
    """The law's tuned constant from ``values`` (interaction or ``sigma_b``), 0 when it has none."""
    if law.interaction_key is not None:
        return float(values[law.interaction_key])
    if law.clustered:
        return float(values["LC_sigma_b"])
    return 0.0


def linear_predictor(law: Law, w1: np.ndarray, w2: np.ndarray, value: float) -> np.ndarray:
    """``intercept + slope (W1 + W2) + interaction W1 W2``; the cluster intercept is not in it."""
    interaction = value if law.interaction_key is not None else 0.0
    return np.asarray(law.intercept + law.slope * (w1 + w2) + interaction * w1 * w2, dtype=float)


def oracle_score(law: Law, w1: np.ndarray, w2: np.ndarray, value: float) -> np.ndarray:
    """``pi0(W) = P(A = 1 | W)``; for ``LC`` the cluster intercept integrated out (Gauss-Hermite)."""
    lp = linear_predictor(law, w1, w2, value)
    if not law.clustered:
        return np.asarray(expit(lp), dtype=float)
    nodes, weights = np.polynomial.hermite_e.hermegauss(HERMITE_NODES)
    weights = weights / weights.sum()
    return np.asarray(expit(lp[:, None] + value * nodes[None, :]) @ weights, dtype=float)


def qbar(treatment: np.ndarray, w1: np.ndarray) -> np.ndarray:
    """The known outcome regression."""
    return np.asarray(expit(0.5 * treatment + 0.5 * w1 - 0.25), dtype=float)


def draw(law_name: str, n: int, seed: int, value: float) -> pd.DataFrame:
    """One sample of ``n`` rows of ``law_name`` at its tuned constant ``value``.

    ``LC`` needs ``n`` to be a whole number of clusters of :data:`CLUSTER_SIZE`; its rows carry
    the cluster in :data:`CLUSTER`. ``LW``'s rows carry their weight in :data:`WEIGHT`.
    """
    law = LAWS[law_name]
    rng = np.random.default_rng(seed)
    covariates = rng.standard_normal((n, 2 + law.null_covariates))
    w1, w2 = covariates[:, 0], covariates[:, 1]
    lp = linear_predictor(law, w1, w2, value)
    frame = pd.DataFrame(covariates, columns=list(law.covariates))
    if law.clustered:
        if n % CLUSTER_SIZE:
            raise ValueError(f"LC needs n a multiple of {CLUSTER_SIZE}; got {n}")
        cluster = np.repeat(np.arange(n // CLUSTER_SIZE), CLUSTER_SIZE)
        lp = lp + value * rng.standard_normal(n // CLUSTER_SIZE)[cluster]
        frame[CLUSTER] = cluster
    treatment = (rng.random(n) < expit(lp)).astype(float)
    frame[TREATMENT] = treatment
    frame[OUTCOME] = (rng.random(n) < qbar(treatment, w1)).astype(float)
    if law.weighted:
        frame[WEIGHT] = 1.0 + (w1 > 0.0)
    return frame


def weights_of(law: Law, frame: pd.DataFrame) -> np.ndarray:
    """The row weights of a sample: :data:`WEIGHT` on ``LW``, ones elsewhere."""
    if law.weighted:
        return frame[WEIGHT].to_numpy(dtype=float)
    return np.ones(len(frame))


# ---- learners -----------------------------------------------------------------------------------


class OracleTreatment(BaseEstimator, ClassifierMixin):
    """Returns the law's ``pi0(W)`` from the first two design columns, whatever it was trained on.

    Fitted out of fold it is still a fixed function of ``W``, so its score does not depend on
    the treatments (the B2N cells rely on that).
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, law: str = "L0", value: float = 0.0) -> None:
        self.law = law
        self.value = value

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> OracleTreatment:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, design: Any) -> np.ndarray:
        values = np.asarray(design, dtype=float)
        p = oracle_score(LAWS[self.law], values[:, 0], values[:, 1], float(self.value))
        return np.column_stack([1.0 - p, p])


class KnownOutcome(BaseEstimator, ClassifierMixin):
    """Returns ``expit(0.5 A + 0.5 W1 - 0.25)`` from the ``[A, W]`` outcome design."""

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> KnownOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, design: Any) -> np.ndarray:
        values = np.asarray(design, dtype=float)
        p = qbar(values[:, 0], values[:, 1])
        return np.column_stack([1.0 - p, p])


class MainTermsLogistic(BaseEstimator, ClassifierMixin):
    """An unpenalized main-terms logistic model on every design column."""

    #: A fixed finite-dimensional fit (X129).
    cleverly_learner_family = "donsker"

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> MainTermsLogistic:
        self.model_ = LogisticRegression(
            C=np.inf, solver="newton-cholesky", max_iter=1000, tol=1e-10
        ).fit(np.asarray(design, dtype=float), target, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, design: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(np.asarray(design, dtype=float)))

    def predict(self, design: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(design, dtype=float)))


# ---- declared balance functions -----------------------------------------------------------------


def product_w1_w2(frame: Any) -> Any:
    """``W1 * W2``, a function the main-terms logistic does not fit as a term."""
    return frame["W1"] * frame["W2"]


def square_w1(frame: Any) -> Any:
    """``W1^2``, a function the main-terms logistic does not fit as a term."""
    return frame["W1"] ** 2


#: The two declared functions of B2L, B2C at ``m = 4``, C3b, C5 and P0-h.
TWO_FUNCTIONS: Final[Mapping[str, Callable[[Any], Any]]] = {
    "W1*W2": product_w1_w2,
    "W1^2": square_w1,
}
#: The declared function of B3 and P0-f.
PRODUCT_ONLY: Final[Mapping[str, Callable[[Any], Any]]] = {"W1*W2": product_w1_w2}


# ---- the inverse-weight statistic alone ---------------------------------------------------------


#: The family the statistic-alone readers hold a member to: a binary fit's two slopes and two
#: members, so the default redraws are ``max(2000, 400 * 4) = 2000``.
MEMBER_FAMILY: Final[int] = 4


def member_reading(
    indicator: np.ndarray,
    score: np.ndarray,
    weights: np.ndarray,
    cluster: np.ndarray | None,
    floor: float,
    *,
    seed: int | None = None,
    name: str = "propensity[1]",
    family: int = MEMBER_FAMILY,
    work_rows: int | None = None,
) -> iw.InverseWeightTest:
    """The shipped member (:func:`~cleverly.validation._weight_calibration.member`) on arrays.

    On independent rows it redraws at its default ``B`` from the stream ``seed`` keys with
    ``name``; on clustered rows it uses the clustered chi-square reference and reads no seed.
    ``work_rows`` is what the cap reads: a binary fit's two members redraw ``2 n`` rows. The
    bound and the clip share do not enter the statistic; they are filled with the no-clip
    values.
    """
    return iw.member(
        name,
        "propensity",
        name[name.find("[") + 1 : -1] if "[" in name else "1",
        "estimated",
        np.asarray(indicator, dtype=float),
        np.asarray(score, dtype=float),
        np.asarray(weights, dtype=float),
        cluster,
        bound=(0.0, 1.0),
        clipped=np.zeros(len(score), dtype=bool),
        floor=floor,
        family=family,
        seed=seed,
        work_rows=work_rows,
    )


@contextmanager
def large_call() -> Iterator[None]:
    """The shipped member with its work cap patched to one drawn indicator, so every
    independent-rows reading falls back to ``chi_square_large`` (S1N, P0-d's fallback). The
    large-call rule is patched to ``"gated"`` so the chi-square p-value is read whichever form
    ships."""
    with (
        mock.patch.object(iw, "_IW_DRAW_CAP", 1),
        mock.patch.object(iw, "_LARGE_CALL_FORM", "gated"),
    ):
        yield


def large_member_p(indicator: np.ndarray, score: np.ndarray, floor: float) -> float:
    """``propensity[1]``'s chi-square p-value through the shipped fallback (S1N, P0-d)."""
    with large_call():
        test = member_reading(
            indicator, score, np.ones(len(score)), None, floor, work_rows=2 * len(score)
        )
    if test.reference != "chi_square_large":
        raise RuntimeError(f"the large call used {test.reference!r}, not 'chi_square_large'")
    return test.p_value


def _arm_one_moment(
    name: str, indicator: np.ndarray, score: np.ndarray, weights: np.ndarray, code: np.ndarray
) -> np.ndarray:
    """M1's observed moment: arm 1's inverse weight read as ``1/(1 - s)``, others shipped."""
    count = int(code.max()) + 1
    denominator = 1.0 - score if name == "propensity[1]" else score
    return np.bincount(code, weights=weights * (indicator / denominator - 1.0), minlength=count)


@contextmanager
def arm_one_mutation() -> Iterator[None]:
    """M1: the shipped ``_observed_moment`` seam with arm 1's denominator ``1/(1 - s)``.

    Only the observed statistic changes; the redraws keep the shipped moments, so the mutated
    statistic is referred to the shipped reference (a mismatch, which must fail). The same
    mutation in both would still be a valid test (unit test 32(g)).
    """
    with mock.patch.object(iw, "_observed_moment", _arm_one_moment):
        yield


def _grouped(
    score: np.ndarray, weights: np.ndarray, floor: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """``(rows, code, groups)``: the shipped grouping's rows that formed a group."""
    codes = iw.groups(score, weights, floor)
    rows = np.flatnonzero(codes >= 0)
    count = int(codes.max()) + 1 if rows.size else 0
    return rows, codes[rows], count


def nocross_p(indicator: np.ndarray, score: np.ndarray, weights: np.ndarray, floor: float) -> float:
    """S3c's control: the clustered member with its within-cluster term dropped.

    The diagonal null variance alone, referred to the chi-square reference the clustered member
    uses, so the control differs from the shipped clustered reading only by the cross term.
    """
    d, s = np.asarray(indicator, dtype=float), np.asarray(score, dtype=float)
    w = np.asarray(weights, dtype=float)
    rows, code, count = _grouped(s, w, floor)
    if count == 0:
        return math.nan
    ds, ss, ws = d[rows], s[rows], w[rows]
    moment = np.bincount(code, weights=ws * (ds / ss - 1.0), minlength=count)
    variance = np.bincount(code, weights=ws * ws * (1.0 - ss) / ss, minlength=count)
    return float(chi2.sf(np.sum(moment**2 / variance), count))


def empirical_p(indicator: np.ndarray, score: np.ndarray, floor: float) -> float:
    """The rejected alternative: the shipped moment over its empirical (sandwich) variance.

    ``V_g = sum_g (D/s - 1)^2``, which reads the variance off the few level rows of a low-score
    group (plan 2.3); recorded for the docs, expected to over-reject.
    """
    d, s = np.asarray(indicator, dtype=float), np.asarray(score, dtype=float)
    rows, code, count = _grouped(s, np.ones_like(s), floor)
    if count == 0:
        return math.nan
    x = d[rows] / s[rows] - 1.0
    moment = np.bincount(code, weights=x, minlength=count)
    variance = np.bincount(code, weights=x**2, minlength=count)
    if np.any(variance <= 0.0):
        return 0.0
    return float(chi2.sf(np.sum(moment**2 / variance), count))


def unweighted_p(indicator: np.ndarray, score: np.ndarray, floor: float) -> float:
    """C2's comparator: the unweighted residual ``sum_g (D - s)`` on the shipped groups.

    Its null variance is ``sum_g s (1 - s)``; the statistic is calibration-in-the-small of the
    score without the inverse weight, the Hosmer-Lemeshow moment with a known variance.
    """
    d, s = np.asarray(indicator, dtype=float), np.asarray(score, dtype=float)
    rows, code, count = _grouped(s, np.ones_like(s), floor)
    if count == 0:
        return math.nan
    ds, ss = d[rows], s[rows]
    moment = np.bincount(code, weights=ds - ss, minlength=count)
    variance = np.bincount(code, weights=ss * (1.0 - ss), minlength=count)
    return float(chi2.sf(np.sum(moment**2 / variance), count))


# ---- the balance statistic alone ----------------------------------------------------------------

#: The binary ATE comparison, by arm column: arm 1 against arm 0, the spread over both arms.
ATE_CONTRAST: Final = bands.Contrast(1, (0,), None, (0, 1))


def balance_matrix(
    frame: pd.DataFrame, law: Law, functions: Mapping[str, Callable[[Any], Any]]
) -> np.ndarray:
    """The covariate columns of the table, then the declared functions, as ``(n, p)``."""
    columns = [frame[name].to_numpy(dtype=float) for name in law.covariates]
    columns += [np.asarray(f(frame), dtype=float) for f in functions.values()]
    return np.column_stack(columns)


def balance_alone(
    score: np.ndarray,
    treatment: np.ndarray,
    matrix: np.ndarray,
    *,
    cluster: np.ndarray | None,
    seed: int,
    draws: int | None = None,
) -> tuple[bands.Bands, np.ndarray, bands.BalanceLayout]:
    """The shipped bands of a binary ATE table on a fixed score, without a fit.

    The score is clipped at the automatic bound ``5/(sqrt(n) log n)`` a fit of ``n`` rows uses;
    the treatments are redrawn from the unclipped score, as
    :func:`cleverly.sensitivity.covariate_balance` does. Returns the bands, the observed
    SMDs and the layout.
    """
    s = np.asarray(score, dtype=float)
    n = s.shape[0]
    lower, upper = resolve_g_bounds("auto", n)
    raw = np.column_stack([1.0 - s, s])
    clipped = np.clip(raw, lower, upper)
    lay = bands.layout(raw, clipped, np.ones(n), matrix, (ATE_CONTRAST,))
    arm = np.asarray(treatment, dtype=float).astype(np.int8)
    observed = bands.smd(lay, arm)[0]
    found = bands.compute_bands(
        lay, arm, observed, cluster=cluster, draws=draws, seed_of=lambda: int(seed)
    )
    return found, observed, lay


def empirical_se(lay: bands.BalanceLayout, treatment: np.ndarray) -> np.ndarray:
    """The rejected empirical form of the SMD's standard error, ``sd(IF)/sqrt(n)`` per row."""
    arm = np.asarray(treatment, dtype=float).astype(np.int8)
    values = bands.influence(lay, arm)
    centred = values - values.mean(axis=0)
    return np.asarray(np.sqrt(np.sum(centred**2, axis=0)) / lay.n, dtype=float)


__all__ = [
    "ATE_CONTRAST",
    "LAWS",
    "MEMBER_FAMILY",
    "PROVISIONAL",
    "TWO_FUNCTIONS",
    "KnownOutcome",
    "Law",
    "MainTermsLogistic",
    "N",
    "OracleTreatment",
    "arm_one_mutation",
    "balance_alone",
    "draw",
    "empirical_p",
    "large_call",
    "large_member_p",
    "member_reading",
    "nocross_p",
    "oracle_score",
    "unweighted_p",
]
