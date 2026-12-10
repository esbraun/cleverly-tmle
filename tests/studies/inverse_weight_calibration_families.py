r"""Evidence for the inverse-weight calibration of the remaining families (X132 Part C).

The subject (``inverse-weight-calibration-families``, X132 plan C section 5.1, plans repository)
is the members of ``inverse_weight_calibration(result)`` on the families Part C adds, and the
confounding rows of a continuous-time survival fit's ``covariate_balance``:

- **mediation** (:mod:`cleverly.validation._weight_mediation`): A's treatment members, the
  mediated-treatment member ``h`` (weighted by ``h(a*)/g(a*)``), the mediated-intermediate
  members ``r`` (weighted by ``q``) and the compatibility member (``h``'s residual at the
  control arm weighted by ``1/g``, in groups of ``g``, on the ratio redraw; Eric, 2026-12-09,
  after P0-C's chi-square sandwich over-alarmed on learned fits), static and incremental;
- **continuous-time survival** (:mod:`cleverly.validation._weight_survival`): the propensity
  members and the cumulative member of the censoring steps, on the exact skip redraw;
- **continuous-time longitudinal** (:mod:`cleverly.validation._weight_cl`): the visit treatment
  members and each regime's cumulative member;
- **adaptive TMLE** (:mod:`cleverly.validation._weight_calibration`): the pooled propensity and
  the missingness member, the controls-only design and the ``cv`` form;
- **EP**: the members routed to the curve's nuisance fit;
- **bands**: the confounding rows of a continuous-time survival fit's balance (Part A's exact
  redraw); the joint and censoring rows are descriptive after P0-C and carry no band.

The study validates the readings, not any learner: the oracle groups declare a law's true
mechanisms, the learned groups fit a correctly specified learner, and the detection groups a
deliberately misspecified one.

**Fit groups** (:data:`GROUPS`). A cell reads one group; each group draws from its own named
stream (:data:`STREAMS`); P0-C drew from ``x132-p0c`` and the probes behind the declaration from
:data:`PROBE_STREAM`, which no declared group reads.

==========  ===========  =======================================  ================================
group       law (n)      fit                                      cells
==========  ===========  =======================================  ================================
O-S         S (2,000)    static mediation, every mechanism the    S-S (family-wise, each member)
                         law's truth
F-S         S            GLMs on the law's terms                  F-S, M-S (the swapped-arm seam)
D-S-h       S            ``h`` overconfident (logit x2)           D-S-h (the ``h`` member)
D-S-r       S            ``r`` overconfident                      D-S-r (the ``r`` members)
D-S-g       S            ``g`` overconfident                      D-S-g (treatment)
D-S-c       S (4,000)    ``h`` without ``W1``, which moves ``g``  D-S-c (compatibility)
O-SI        S            incremental (odds x0.5, x2), oracle      S-SI
F-SI        S            incremental, GLMs on the law's terms     F-SI
O-CS        ``ties``     the survival reading at the true         S-CS
            (2,000)      propensity and censoring retention
T-CS        ``coarse``   O-CS's reading on cells of 0.29          M-CS-tie (event rows back in the
            (12,000)                                              risk set, rebuilt)
F-CS        ``ties``     cross-fitted Cox hazards, main-terms     F-CS
                         Cox censoring, GLM propensity
D-CS        ``ties``     the censoring Cox predictor x2           D-CS (cumulative)
B-CS        ``ties``     ``covariate_balance`` at the truth       B-CS (confounding rows)
B-F-CS      ``ties``     ``covariate_balance`` on F-CS's fit      B-F-CS
B-D-CS      ``ties``     the propensity without ``X3``            B-D-CS (confounding detection)
R-CL        CT-day       the default learners                     R-CL (reading)
            (1,000)
F-CL        CT-day       treatment on the law's visit terms,      F-CL (ceiling 0.075)
                         main-terms Cox censoring
D-CL-a      CT-day       the treatment model without ``L``        D-CL-a (visit members)
D-CL-c      CT-day       the censoring Cox predictor x6           D-CL-c (cumulative)
F-AT        a5 (2,000)   adaptive TMLE ``cv`` form, GLMs on the   F-AT
                         law's terms
F-AT-pooled a5           the ``pooled`` form                      F-AT-pooled
F-AT-c      a4           controls only (``propensity[1]``         F-AT-c
                         omitted)
D-AT-g      a5           the treatment learner overconfident      D-AT-g (propensity)
D-AT-m      a5           the missingness learner overconfident    D-AT-m (missingness)
R-AT,       a5, a4       the spline learners                      R-AT, R-AT-c (readings)
R-AT-c
F-EP        L0 (2,000)   an EP curve, its routed nuisance fit     F-EP
==========  ===========  =======================================  ================================

An omitted-covariate learner stays calibrated on its own score, so most detection groups plant
an overconfident fit (the logit or Cox predictor scaled), which the calibration members exist to
catch; D-S-c's compatibility member reads an ``h`` that ignores a confounder of ``M`` and ``A``.
The size groups fit on each law's own terms, so their rate is the reading's, not a learner's;
the readings R-CL, R-AT and R-AT-c print the default and spline learners' rates.

The continuous-time longitudinal family has no oracle group: its engine takes no declared
mechanisms, and its references were decided on learned fits (P0-C's ``cl-ref``). Its size cell
is the correct cross-fitted fit's false alarm rate (F-CL), as Part A's F1.

**Gates** (plan 5.3, Part A's form): one-sided 99% Clopper-Pearson bounds through
``cleverly.utils.quantiles.beta_quantile``. A size cell is a ceiling at :data:`SIZE_CEILING` on
the rate of fits with any finding at the fit's own Bonferroni level, or of one member's
rejection at :data:`LEVEL`; a learned fit's false alarm cell a ceiling at :data:`RULE_CEILING`; a
detection cell a floor at :data:`DETECTION_FLOOR`. A reading the fit cannot make counts on the
unfavourable side of its gate.

**Sizing** (:data:`PILOT`): Part B's rule, each gated cell's pass probability averaged over the
Jeffreys posterior of its pilot count (a member exact on the oracle score over that posterior
conditioned on a rate at most 0.05), the product over every gated cell at least
:data:`FAMILY_PASS`, counts in multiples of :data:`SIZING_STEP`, gated groups at 1,000 or more.

**Probe.** ``python -m tests.studies.inverse_weight_calibration_families probe --group G --count
K --jobs J`` fits ``K`` keys of a group on :data:`PROBE_STREAM` and prints each column's rate:
the counts behind :data:`PILOT` that P0-C did not measure.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import re
import sys
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Final
from unittest import mock

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin

from cleverly.utils.quantiles import beta_quantile
from tests.parallel import STUDY_JOBS
from tests.studies import _inverse_weight_families_laws as laws
from tests.studies import inverse_weight_calibration_families_pilot as pilot
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

#: The family-wise error rate of a calibration family, and the level of one member's reading.
LEVEL: Final[float] = 0.05
SIZE_CEILING: Final[float] = 0.075
RULE_CEILING: Final[float] = 0.05
DETECTION_FLOOR: Final[float] = 0.80
SEED: Final[int] = 2026120901
PROBE_STREAM: Final[str] = "x132c-probe"
#: The logit scale of the overconfident learners (:class:`Sharpened`, :class:`CoxScaled`).
SHARPEN: Final[float] = 2.0

ORACLE: Final = "oracle"
FIT: Final = "fit"
BALANCE: Final = "balance"

MEDIATION: Final = "mediation"
INCREMENTAL: Final = "incremental"
SURVIVAL: Final = "survival"
LONGITUDINAL: Final = "longitudinal"
ATMLE: Final = "atmle"
EP: Final = "ep"


@dataclass(frozen=True)
class Group:
    """One group of fits that one or more cells read.

    Parameters
    ----------
    name : str
        The group id, which also labels its seeds.
    family : str
        The fitted family: :data:`MEDIATION`, :data:`INCREMENTAL`, :data:`SURVIVAL`,
        :data:`LONGITUDINAL`, :data:`ATMLE` or :data:`EP`.
    kind : str
        :data:`ORACLE`, :data:`FIT` (a learned fit's members) or :data:`BALANCE`.
    law : str
        The law it draws.
    replicates : int
        Its declared fits.
    learner : str
        ``"oracle"``, ``"ok"`` (correctly specified) or the misspecification's name.
    n : int
        The sample size.
    seams : bool
        Whether each fit also reads the seam controls.
    """

    name: str
    family: str
    kind: str
    law: str
    replicates: int
    learner: str = "ok"
    n: int = 2_000
    seams: bool = False

    @property
    def oracle(self) -> bool:
        return self.learner == "oracle"


GROUPS: Final[Mapping[str, Group]] = {
    group.name: group
    for group in (
        Group("O-S", MEDIATION, ORACLE, "S", 2_800, learner="oracle"),
        Group("F-S", MEDIATION, FIT, "S", 1_000, seams=True),
        Group("D-S-h", MEDIATION, FIT, "S", 1_000, learner="h-sharp"),
        Group("D-S-r", MEDIATION, FIT, "S", 1_000, learner="r-sharp"),
        Group("D-S-g", MEDIATION, FIT, "S", 1_000, learner="g-sharp"),
        Group("D-S-c", MEDIATION, FIT, "S", 1_000, learner="h-dropW", n=4_000),
        Group("R-S-g", MEDIATION, FIT, "S", 400, learner="g-drop"),
        Group("O-SI", INCREMENTAL, ORACLE, "S", 2_800, learner="oracle"),
        Group("F-SI", INCREMENTAL, FIT, "S", 1_000),
        Group("O-CS", SURVIVAL, ORACLE, "ties", 7_200, learner="oracle"),
        Group("T-CS", SURVIVAL, ORACLE, "coarse", 1_000, learner="oracle", n=12_000, seams=True),
        Group("F-CS", SURVIVAL, FIT, "ties", 1_000),
        Group("D-CS", SURVIVAL, FIT, "ties", 1_000, learner="censoring-sharp"),
        Group("B-CS", SURVIVAL, BALANCE, "ties", 2_400, learner="oracle"),
        Group("B-F-CS", SURVIVAL, BALANCE, "ties", 1_000),
        Group("B-D-CS", SURVIVAL, BALANCE, "ties", 1_000, learner="propensity-drop"),
        Group("R-CL", LONGITUDINAL, FIT, "ct_day", 400, learner="default", n=1000),
        Group("F-CL", LONGITUDINAL, FIT, "ct_day", 2_000, n=1_000),
        Group("D-CL-a", LONGITUDINAL, FIT, "ct_day", 1_000, learner="treatment-drop", n=1_000),
        Group("D-CL-c", LONGITUDINAL, FIT, "ct_day", 1_000, learner="censoring-sharp6", n=1_000),
        Group("F-AT", ATMLE, FIT, "a5", 3_200),
        Group("F-AT-pooled", ATMLE, FIT, "a5", 2_400, learner="pooled-form"),
        Group("F-AT-c", ATMLE, FIT, "a4", 2_400),
        Group("D-AT-g", ATMLE, FIT, "a5", 1_000, learner="treatment-sharp"),
        Group("D-AT-m", ATMLE, FIT, "a5", 1_000, learner="missingness-sharp"),
        Group("R-AT", ATMLE, FIT, "a5", 400, learner="spline"),
        Group("R-AT-c", ATMLE, FIT, "a4", 400, learner="spline"),
        Group("F-EP", EP, FIT, "L0", 1_200),
    )
}

#: Probe-only groups: candidate detection learners the declaration chooses among.
CANDIDATES: Final[Mapping[str, Group]] = {
    group.name: group
    for group in (
        Group("P-CL-a", LONGITUDINAL, FIT, "ct_day", 0, learner="treatment-sharp", n=1_000),
        Group("P-CL-c", LONGITUDINAL, FIT, "ct_day", 0, learner="censoring-sharp", n=1_000),
        Group("P-CL-c4", LONGITUDINAL, FIT, "ct_day", 0, learner="censoring-sharp4", n=1_000),
        Group("P-CL-c6", LONGITUDINAL, FIT, "ct_day", 0, learner="censoring-sharp6", n=1_000),
    )
}


def slug(name: str) -> str:
    """A member's record-column stem: ``"mediated_intermediate[0, 1]"`` is
    ``"mediated_intermediate_0_1"``."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---- seeds --------------------------------------------------------------------------------------


def sample_seed(stream: str, group: str, index: int) -> int:
    """The 64-bit draw seed of replicate ``index`` of ``group``."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(pilot._digest("sample", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def fit_seed(stream: str, group: str, index: int) -> int:
    """The fit's ``random_state`` (its folds and its redraws): a separate 32-bit stream."""
    sequence = np.random.SeedSequence(
        entropy=SEED, spawn_key=(pilot._digest("fit", stream, group, index),)
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


# ---- fits ---------------------------------------------------------------------------------------


class Sharpened(ClassifierMixin, BaseEstimator):
    """``base`` with its fitted logit scaled by ``factor``: an overconfident learner, the
    miscalibration within groups of its own score that the members are built to find.

    A misspecification that leaves a covariate out keeps a logistic fit calibrated on its own
    score (its score equations hold on the kept columns), so the members do not see it; the
    probes behind the declaration found no detection on law S with ``h`` or ``r`` reduced
    (``rows/X132/probe-C/``, plans).

    Parameters
    ----------
    base : estimator
        A classifier with ``fit(X, y, sample_weight)`` and ``predict_proba``.
    factor : float
        The scale of the fitted logit.
    """

    def __init__(self, base: Any = None, factor: float = 2.0) -> None:
        self.base = base
        self.factor = factor

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Sharpened:
        """Fit a clone of ``base``."""
        from sklearn.base import clone

        self.model_ = clone(self.base)
        if sample_weight is None:
            self.model_.fit(X, y)
        else:
            self.model_.fit(X, y, sample_weight=sample_weight)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """The base's probabilities with the logit scaled."""
        from scipy.special import expit, logit

        p = np.clip(np.asarray(self.model_.predict_proba(X))[:, 1], 1e-12, 1 - 1e-12)
        q = expit(self.factor * logit(p))
        return np.column_stack([1.0 - q, q])

    def predict(self, X: Any) -> np.ndarray:
        """The sharpened probability of class 1 (the conditional mean)."""
        return self.predict_proba(X)[:, 1]


class CoxScaled(BaseEstimator):
    """A main-terms Cox censoring model with its linear predictor scaled by ``factor`` about
    its training mean: an overconfident hazard, the survival analogue of :class:`Sharpened`.

    Parameters
    ----------
    factor : float
        The scale of the centred linear predictor.
    """

    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> CoxScaled:
        """Fit the main-terms Cox model and record its mean linear predictor."""
        from cleverly.survival import CoxHazard

        self.model_ = CoxHazard("main").fit(X, time, event, entry=entry)
        self.centre_ = float(np.mean(self.model_.linear_predictor(X)))
        return self

    def cumulative_hazard(self, X: Any, times: Any) -> np.ndarray:
        """The base model's cumulative hazard with the centred predictor scaled."""
        lp = self.model_.linear_predictor(X) - self.centre_
        shift = np.exp((self.factor - 1.0) * lp)
        return np.asarray(self.model_.cumulative_hazard(X, times)) * shift[:, None]


class TermsLogistic(ClassifierMixin, BaseEstimator):
    """An unpenalized logistic model on the law's own terms, the correct learned fit of the
    ATMLE size cells: ``"treatment"`` reads ``W1`` of ``W`` (law a4's pooled ``g`` is constant,
    a5's a monotone curve in ``W1`` the spline serves instead); ``"missingness"`` reads ``S``,
    ``S A`` and ``S W1`` of ``(W, S, A)`` (law a5: logit linear in ``A`` and ``W1`` in the
    trial, constant outside it).

    The main study's flexible learners (spline, every modifier product) leave the correct
    terms in but fit noise where the truth is flat; their out-of-fold scores then sort the
    groups on that noise, which the members report about the fitted weights. They are read
    as descriptive groups (``R-AT``, ``R-AT-c``).
    """

    def __init__(self, terms: str = "missingness", n_w: int = 3) -> None:
        self.terms = terms
        self.n_w = n_w

    def _design(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        if self.terms == "treatment":
            return x[:, [0]]
        s, a = x[:, self.n_w], x[:, self.n_w + 1]
        return np.column_stack([s, s * a, s * x[:, 0]])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TermsLogistic:
        from sklearn.linear_model import LogisticRegression

        self.model_ = LogisticRegression(penalty=None, max_iter=5000).fit(
            self._design(X), y, sample_weight=sample_weight
        )
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._design(X)))

    def predict(self, X: Any) -> np.ndarray:
        return self.predict_proba(X)[:, 1]


class VisitTerms(ClassifierMixin, BaseEstimator):
    """The CL treatment model on law CT's own terms, unpenalized: ``(1, L, W1)`` at baseline and
    ``(1, L, A(s_{k-1}), W2)`` at a visit, on the treatment design ``[W1, W2, L, A(s_{k-1}),
    k, s_k]``. The engine's main-terms member on the baseline-interacted design also carries
    ``W2`` at baseline and ``W1``, ``k``, ``s_k`` at the visits, whose noise spreads the
    out-of-fold baseline scores past the law's (0.34 to 0.73 against 0.43 to 0.69 on a probe
    fit), which the baseline members report (23 percent of them at 0.05 over 40 fits).

    ``drop_l`` leaves ``L`` out at every node: D-CL-a's omission, on the same terms otherwise.
    """

    def __init__(self, drop_l: bool = False) -> None:
        self.drop_l = drop_l

    def _design(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        b = (x[:, 4] == 0).astype(float)
        v = 1.0 - b
        if self.drop_l:
            return np.column_stack([b, b * x[:, 0], v, v * x[:, 3], v * x[:, 1]])
        return np.column_stack([b, b * x[:, 2], b * x[:, 0], v * x[:, 2], v * x[:, 3], v * x[:, 1]])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> VisitTerms:
        from sklearn.linear_model import LogisticRegression

        self.model_ = LogisticRegression(penalty=None, max_iter=5000).fit(
            self._design(X), y, sample_weight=sample_weight
        )
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._design(X)))

    def predict(self, X: Any) -> np.ndarray:
        return self.predict_proba(X)[:, 1]


def _mediation_fit(group: Group, frame: pd.DataFrame, seed: int) -> Any:
    from cleverly.estimators.mediation import MediationTMLE
    from tests.studies import _learner_assessment_families_laws as families
    from tests.studies import _mediation_incremental_law as incremental
    from tests.studies import _mediation_static_law as static

    law = static.LAWS["S"]
    if group.family == INCREMENTAL:
        options = incremental.learners(law, "truth")
        extra: dict[str, Any] = {
            "functional": "incremental",
            "interventions": incremental.interventions(),
        }
    else:
        options = static.learners(law, "truth")
        extra = {"functional": "interventional"}
    if group.oracle:
        for role in ("g", "q", "h", "r"):
            options[static.ROLE_KEYWORDS[role]] = static.Oracle("S", role)
    elif group.learner.endswith("-sharp"):
        role = group.learner.removesuffix("-sharp")
        keyword = static.ROLE_KEYWORDS[role]
        options[keyword] = Sharpened(options[keyword], SHARPEN)
    elif group.learner == "h-drop":
        options["mediated_treatment_learner"] = static.Glm(drop=(0,))
    elif group.learner == "r-drop":
        # ``r`` reads (A, M1, M2, W): M1 and M2 left out.
        options["mediated_intermediate_learner"] = static.Glm(drop=(1, 2))
    elif group.learner == "g-drop":
        options["treatment_learner"] = static.Glm(drop=(0,))
    elif group.learner == "h-dropW":
        # ``h`` reads (M1, M2, W1, W2, W3): W1, which moves g, left out.
        options["mediated_treatment_learner"] = static.Glm(drop=(2,))
    static._PSEUDO_CACHE.clear()
    estimator = MediationTMLE(
        cross_fit=True,
        n_folds=static.N_FOLDS,
        g_bounds=families.mediation_bound(len(frame)),
        random_state=seed,
        **extra,
        **options,
    )
    return estimator.fit(static.mediation_data(law, frame))


def survival_estimator(group: Group, seed: int) -> Any:
    """The cross-fitted survival fit of a learned group on the families' survival laws."""
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard
    from tests.studies import continuous_survival_law as cs_law
    from tests.studies._learner_assessment_families_laws import glm_logistic
    from tests.studies.continuous_time_longitudinal_law import CoxWithout, OmitColumn

    censoring: Any = CoxHazard("main")
    treatment: Any = glm_logistic()
    if group.learner == "censoring-drop":
        censoring = CoxWithout("main", 0)  # the hazard design's column 0 is A
    elif group.learner == "censoring-sharp":
        censoring = CoxScaled(SHARPEN)
    elif group.learner == "propensity-sharp":
        treatment = Sharpened(glm_logistic(), SHARPEN)
    elif group.learner == "propensity-drop":
        treatment = OmitColumn(glm_logistic(), 2)  # the baseline's X3
    return ContinuousSurvivalTMLE(
        list(laws.HORIZONS),
        causes=cs_law.CAUSES,
        cross_fit=True,
        n_folds=5,
        hazard_library=[CoxHazard("main")],
        censoring_library=[censoring],
        treatment_learner=treatment,
        random_state=seed,
    )


def _survival_fit(group: Group, drawn: dict[str, Any], seed: int) -> Any:
    if group.oracle:
        return laws.oracle_survival(drawn, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return survival_estimator(group, seed).fit(
            laws.frame(drawn),
            time="time",
            event="event",
            treatment="A",
            baseline=list(laws.BASELINE),
        )


def _longitudinal_fit(group: Group, frame: pd.DataFrame, seed: int) -> Any:
    from cleverly.survival import CoxHazard
    from tests.studies import continuous_time_longitudinal as study
    from tests.studies import continuous_time_longitudinal_law as ct

    estimator = study.engine(tuple(ct.REGIMES))
    if group.learner != "default":
        # The correct parametric fits: the treatment on the law's own terms, main-terms Cox
        # censoring. The study's default libraries are
        # read as R-CL.
        estimator.treatment_learner = VisitTerms()
        estimator.censoring_library = (CoxHazard("main"),)
    if group.learner == "treatment-drop":
        # The law's own terms with ``L`` left out, so the omission is the only change.
        estimator.treatment_learner = VisitTerms(drop_l=True)
    elif group.learner == "censoring-drop":
        estimator.censoring_library = (ct.CoxWithout("main", 0),)  # column 0 is A(s_k)
    elif group.learner == "treatment-sharp":
        estimator.treatment_learner = Sharpened(VisitTerms(), SHARPEN)
    elif group.learner.startswith("censoring-sharp"):
        factor = float(group.learner.removeprefix("censoring-sharp") or SHARPEN)
        estimator.censoring_library = (CoxScaled(factor),)
    estimator.random_state = int(seed)
    return study.fit_with(frame, estimator)


def _atmle_fit(group: Group, frame: pd.DataFrame, seed: int) -> Any:
    from tests.studies import _atmle_laws as al

    law = al.LAWS[group.law]
    learners = al.spline_learners(law)
    if not group.learner.startswith("spline"):
        if law.missing is not None:
            learners["missingness"] = TermsLogistic("missingness", law.d)
        if law.controls_only:
            learners["treatment"] = TermsLogistic("treatment", law.d)
    if group.learner == "treatment-drop":
        learners["treatment"] = al.SplineClassifier(n_w=law.d, products=False, use=(1, 2))
    elif group.learner == "missingness-drop":
        learners["missingness"] = al.InteractedLogistic(n_w=law.d, use=(1,))
    elif group.learner == "treatment-sharp":
        learners["treatment"] = Sharpened(learners["treatment"], SHARPEN)
    elif group.learner == "missingness-sharp":
        learners["missingness"] = Sharpened(learners["missingness"], SHARPEN)
    form = "pooled" if group.learner in ("pooled-form", "spline-pooled") else "cv"
    return al.fit_trial(frame, law, form=form, seed=seed, learners=learners)


def _ep_fit(frame: pd.DataFrame, seed: int) -> Any:
    from sklearn.linear_model import LogisticRegression

    from cleverly import CausalStudy, ConditionalContrast, PointTreatment
    from cleverly.bases import Cosine, Modifiers, Sieve
    from cleverly.methods import EPMethod
    from tests.studies import _inverse_weight_laws as point

    study = CausalStudy(
        frame.loc[:, ["Y", "A", "W1", "W2"]],
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
    )
    method = EPMethod(sieve=Sieve(Cosine(["W1"], size=3), size=2)).with_overrides(
        outcome_learner=point.KnownOutcome(),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=2000),
        random_state=seed,
    )
    contrast = ConditionalContrast(Modifiers(["W1"], domains={"W1": (-2.0, 2.0)}, outside="clip"))
    return study.identify(contrast).estimate(method)


def draw(group: Group, index: int, stream: str) -> Any:
    """One data set of ``group``."""
    seed = sample_seed(stream, group.name, index)
    if group.family in (MEDIATION, INCREMENTAL):
        from tests.studies import _mediation_static_law as static

        return static.LAWS["S"].draw(group.n, seed % (2**32))
    if group.family == SURVIVAL:
        return laws.survival_draw(group.law, group.n, seed)
    if group.family == LONGITUDINAL:
        from tests.studies import continuous_time_longitudinal_law as ct

        return ct.SAMPLERS[group.law](group.n, seed % (2**32))
    if group.family == ATMLE:
        from tests.studies import _atmle_laws as al

        return al.draw(al.LAWS[group.law], group.n, seed % (2**32))
    from tests.studies import _inverse_weight_laws as point

    return point.draw(group.law, group.n, seed % (2**32), 0.0)


def fit(group: Group, drawn: Any, seed: int) -> Any:
    """The fit of one key."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if group.family in (MEDIATION, INCREMENTAL):
            return _mediation_fit(group, drawn, seed)
        if group.family == SURVIVAL:
            return _survival_fit(group, drawn, seed)
        if group.family == LONGITUDINAL:
            return _longitudinal_fit(group, drawn, seed)
        if group.family == ATMLE:
            return _atmle_fit(group, drawn, seed)
        return _ep_fit(drawn, seed)


# ---- readings -----------------------------------------------------------------------------------


def _flag(value: bool | None) -> float:
    return math.nan if value is None else float(bool(value))


def _finding(test: Any, alpha: float) -> bool | None:
    """A member's finding at ``alpha``; ``None`` when it was not tested."""
    p = float(test.p_value)
    if not test.tested or not math.isfinite(p):
        return None
    return p < alpha


def _any(tests: Sequence[Any], alpha: float) -> float:
    """1 if any of ``tests`` finds at ``alpha``; ``nan`` if none was tested and none found."""
    found = [_finding(t, alpha) for t in tests]
    if any(f is True for f in found):
        return 1.0
    return 0.0 if any(f is False for f in found) else math.nan


#: The member prefixes a learned fit's reading summarizes, by record column.
PREFIXES: Final[Mapping[str, tuple[str, ...]]] = {
    "treatment": ("treatment[", "propensity["),
    "mediated_treatment": ("mediated_treatment[",),
    "mediated_intermediate": ("mediated_intermediate[",),
    "compatibility": ("compatibility[",),
    "cumulative": ("cumulative[",),
    "missingness": ("missingness",),
}


def _reading(result: Any, group: Group, seed: int) -> Any:
    """The shipped reading of one fit; an oracle survival stand-in reads the survival members
    directly with no slope (its family is the four members, as P0-C's ``cs-ties``)."""
    if group.family == SURVIVAL and group.oracle:
        from cleverly.validation import _weight_survival as ws

        return ws.cs_weight_reading(result, slopes=0, seed=seed)
    from cleverly.validation import inverse_weight_calibration

    return inverse_weight_calibration(result, random_state=seed)


def read_members(result: Any, group: Group, seed: int) -> dict[str, float]:
    """The members of one fit at the fit's own family level: any finding, each prefix's finding,
    and (oracle groups) each member's rejection at :data:`LEVEL`."""
    reading = _reading(result, group, seed)
    tests = list(reading.tests)
    family = int(reading.family_size)
    alpha = LEVEL / max(family, 1)
    record: dict[str, float] = {"family": float(family), "any": _any(tests, alpha)}
    # Members read on a chi-square reference: an exact cell counts such a fit against its
    # ceiling (``gate_verdicts``), so an oracle member cannot fall back silently.
    record["chi_square"] = float(
        sum(1 for t in tests if t.tested and str(t.reference or "").startswith("chi_square"))
    )
    for column, prefixes in PREFIXES.items():
        chosen = [t for t in tests if t.name.startswith(prefixes)]
        record[column] = _any(chosen, alpha) if chosen else math.nan
    if group.oracle:
        for test in tests:
            record[f"p05__{slug(test.name)}"] = _flag(_finding(test, LEVEL))
    return record


@contextlib.contextmanager
def tie_mutation() -> Iterator[None]:
    """M-CS-tie: an event row's censoring steps run through its own time (label 1 there), the
    risk set the tie rule leaves it out of; the steps are rebuilt, the reference redraws them."""
    from cleverly.survival import _censoring_steps as cs

    def through(T: Any, D: Any, grid: Any, stop: float) -> Any:
        T = np.asarray(T, dtype=float)
        inside = int(np.searchsorted(grid, stop, side="left"))
        return np.minimum(np.searchsorted(grid, T, side="right") - 1, inside - 1)

    with mock.patch.object(cs, "_last_index", through):
        yield


@contextlib.contextmanager
def swapped(target: str) -> Iterator[None]:
    """M-S: the observed moment of ``target`` divides arm 1's indicator by ``1 - s`` (the other
    arm's score); the reference is the shipped one (Part B's M-swap)."""
    from cleverly.validation import _weight_calibration as iw

    real = iw._observed_moment

    def mutated(name: str, d: Any, s: Any, w: Any, code: Any) -> Any:
        if name != target:
            return real(name, d, s, w, code)
        count = int(np.max(code)) + 1
        return np.bincount(code, weights=w * (d / (1.0 - s) - 1.0), minlength=count)

    with mock.patch.object(iw, "_observed_moment", mutated):
        yield


#: The member M-S mutates.
SWAP_TARGET: Final[str] = "treatment[1]"


def read_seams(result: Any, group: Group, drawn: Any, seed: int) -> dict[str, float]:
    """The seam control of one fit, in the fit's own family: M-S's swapped member, or
    M-CS-tie's cumulative members on the rebuilt steps."""
    from cleverly.validation import inverse_weight_calibration

    if group.family == SURVIVAL:
        with tie_mutation():
            mutated = laws.oracle_survival(drawn, seed)
        reading = _reading(mutated, group, seed)
        alpha = LEVEL / max(int(reading.family_size), 1)
        cumulative = [t for t in reading.tests if t.name.startswith("cumulative[")]
        return {"seam": _any(cumulative, alpha)}
    from cleverly.validation import _weight_families as wf

    # The shipped reading is cached on the fit, so the mutated one is rebuilt directly, with
    # the shipped reading's slope count (its family less its members).
    shipped = inverse_weight_calibration(result, random_state=seed)
    slopes = int(shipped.family_size) - len(shipped.tests)
    with swapped(SWAP_TARGET):
        reading = wf.mediation_weight_reading(result, slopes=slopes, seed=seed)
    alpha = LEVEL / max(int(reading.family_size), 1)
    tests = {t.name: t for t in reading.tests}
    return {"seam": _flag(_finding(tests[SWAP_TARGET], alpha))}


def read_balance(result: Any, group: Group, seed: int) -> dict[str, float]:
    """``covariate_balance`` on one fit: any banded finding, any confounding finding and the
    family (the joint and censoring rows ship descriptive and are not banded). The oracle
    stand-in reads the continuous-time balance directly, as P0-C's band groups."""
    from cleverly.sensitivity import balance_time as bt
    from cleverly.sensitivity import covariate_balance

    if group.oracle:
        table: Any = bt._continuous(result, 0.1, random_state=seed)
    else:
        table = covariate_balance(result, random_state=seed)
    banded = [row for row in table.rows if math.isfinite(row.smd_null_low)]
    confounding = [row for row in banded if row.diagnostic == "confounding"]
    return {
        "family": float(table.family_size),
        "any": float(any(row.finding for row in banded)) if banded else math.nan,
        "confounding": float(any(row.finding for row in confounding)) if confounding else math.nan,
    }


# ---- the members each oracle fit prints ---------------------------------------------------------

#: The members of each oracle group, as ``inverse_weight_calibration`` names them (P0-C's
#: ``med-S`` and ``cs-ties``, and the incremental smoke).
MEMBERS: Final[Mapping[str, tuple[str, ...]]] = {
    "O-S": (
        "treatment[0]",
        "treatment[1]",
        "mediated_treatment[1]",
        "mediated_intermediate[0, 0]",
        "mediated_intermediate[0, 1]",
        "mediated_intermediate[1, 0]",
        "mediated_intermediate[1, 1]",
        "compatibility[0]",
    ),
    "O-SI": (
        "treatment tilt (delta 0.5)",
        "mediated_treatment[0] (delta 0.5)",
        "mediated_treatment[1] (delta 0.5)",
        "treatment tilt (delta 2)",
        "mediated_treatment[0] (delta 2)",
        "mediated_treatment[1] (delta 2)",
        "mediated_intermediate[0, 0]",
        "mediated_intermediate[0, 1]",
        "mediated_intermediate[1, 0]",
        "mediated_intermediate[1, 1]",
    ),
    "O-CS": (
        "propensity[control]",
        "propensity[treated]",
        "cumulative[control]",
        "cumulative[treated]",
    ),
}


def exact(member: str) -> bool:
    """Whether a member's reference is exact on the oracle score: a label redrawn from a fixed
    score (treatment, tilt, mediated treatment and intermediate, propensity, and the
    compatibility member, which redraws ``A`` from ``h``); not the cumulative member, whose
    earlier weights the redraw holds fixed."""
    return not member.startswith("cumulative")


# ---- cells --------------------------------------------------------------------------------------

CEILING: Final = "ceiling"
FLOOR: Final = "floor"
READING: Final = "reading"
INVERSE_WEIGHT: Final = "inverse_weight"
BALANCE_FAMILY: Final = "balance"


@dataclass(frozen=True)
class Cell:
    """One declared reading.

    Parameters
    ----------
    name : str
        The cell id.
    family : str
        :data:`INVERSE_WEIGHT` or :data:`BALANCE_FAMILY`.
    group : str
        The fit group it reads.
    column : str
        The per-fit record column it reads: 1 for a rejection or finding, 0 for none, ``nan``
        when the fit cannot make the reading.
    rule : str
        :data:`CEILING`, :data:`FLOOR` or :data:`READING`.
    bound : float or None
        The ceiling or floor.
    member : str or None
        The member a per-member cell reads.
    """

    name: str
    family: str
    group: str
    column: str
    rule: str
    bound: float | None = None
    member: str | None = None

    @property
    def replicates(self) -> int:
        return GROUPS[self.group].replicates

    @property
    def gated(self) -> bool:
        return self.rule != READING


def _cells() -> dict[str, Cell]:
    iw, bal = INVERSE_WEIGHT, BALANCE_FAMILY
    out: list[Cell] = []
    for name, prefix in (("O-S", "S-S"), ("O-SI", "S-SI"), ("O-CS", "S-CS")):
        out.append(Cell(f"{prefix}__any", iw, name, "any", CEILING, SIZE_CEILING))
        out += [
            Cell(f"{prefix}__{slug(m)}", iw, name, f"p05__{slug(m)}", CEILING, SIZE_CEILING, m)
            for m in MEMBERS[name]
        ]
    out += [
        Cell("F-S__any", iw, "F-S", "any", CEILING, RULE_CEILING),
        Cell("M-S", iw, "F-S", "seam", FLOOR, DETECTION_FLOOR),
        Cell("D-S-h", iw, "D-S-h", "mediated_treatment", FLOOR, DETECTION_FLOOR),
        Cell("D-S-h__any", iw, "D-S-h", "any", READING),
        Cell("D-S-r", iw, "D-S-r", "mediated_intermediate", FLOOR, DETECTION_FLOOR),
        Cell("D-S-r__any", iw, "D-S-r", "any", READING),
        Cell("D-S-g", iw, "D-S-g", "treatment", FLOOR, DETECTION_FLOOR),
        Cell("D-S-c", iw, "D-S-c", "compatibility", FLOOR, DETECTION_FLOOR),
        Cell("D-S-c__treatment", iw, "D-S-c", "treatment", READING),
        # An omitted-covariate g (W1 left out) stays calibrated on its own score: the number
        # behind the docs' statement that omission controls cannot show the member's failure.
        Cell("R-S-g", iw, "R-S-g", "treatment", READING),
        Cell("F-SI__any", iw, "F-SI", "any", CEILING, RULE_CEILING),
        Cell("M-CS-tie", iw, "T-CS", "seam", FLOOR, DETECTION_FLOOR),
        Cell("T-CS__any", iw, "T-CS", "any", READING),
        Cell("F-CS__any", iw, "F-CS", "any", CEILING, RULE_CEILING),
        Cell("D-CS", iw, "D-CS", "cumulative", FLOOR, DETECTION_FLOOR),
        Cell("D-CS__any", iw, "D-CS", "any", READING),
        # The CL fit's family holds about 16 near-independent members (visit members on
        # disjoint rows), so even exact members give a Bonferroni any-rate of
        # 1 - (1 - 0.05/16)^16 = 0.049: a 0.05 ceiling leaves no margin for the learned fit's
        # estimation error. F-CL is also the family's only size cell (no CL oracle group), so
        # it carries the size ceiling the oracle cells carry (declared-C 1.5, study review C
        # finding 3).
        Cell("F-CL__any", iw, "F-CL", "any", CEILING, SIZE_CEILING),
        Cell("F-CL__cumulative", iw, "F-CL", "cumulative", READING),
        Cell("R-CL__any", iw, "R-CL", "any", READING),
        Cell("D-CL-a", iw, "D-CL-a", "treatment", FLOOR, DETECTION_FLOOR),
        Cell("D-CL-c", iw, "D-CL-c", "cumulative", FLOOR, DETECTION_FLOOR),
        Cell("F-AT__any", iw, "F-AT", "any", CEILING, RULE_CEILING),
        Cell("F-AT-pooled__any", iw, "F-AT-pooled", "any", CEILING, RULE_CEILING),
        Cell("F-AT-c__any", iw, "F-AT-c", "any", CEILING, RULE_CEILING),
        Cell("D-AT-g", iw, "D-AT-g", "treatment", FLOOR, DETECTION_FLOOR),
        Cell("D-AT-m", iw, "D-AT-m", "missingness", FLOOR, DETECTION_FLOOR),
        Cell("R-AT__any", iw, "R-AT", "any", READING),
        Cell("R-AT__missingness", iw, "R-AT", "missingness", READING),
        Cell("R-AT-c__any", iw, "R-AT-c", "any", READING),
        Cell("F-EP__any", iw, "F-EP", "any", CEILING, RULE_CEILING),
        Cell("B-CS", bal, "B-CS", "any", CEILING, SIZE_CEILING),
        Cell("B-F-CS", bal, "B-F-CS", "any", CEILING, SIZE_CEILING),
        Cell("B-D-CS", bal, "B-D-CS", "confounding", FLOOR, DETECTION_FLOOR),
    ]
    return {cell.name: cell for cell in out}


CELLS: Final[Mapping[str, Cell]] = _cells()

PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    family: tuple(name for name, cell in CELLS.items() if cell.family == family)
    for family in (INVERSE_WEIGHT, BALANCE_FAMILY)
}


def cells_of(group: str) -> tuple[Cell, ...]:
    """The cells that read one group's fits."""
    return tuple(cell for cell in CELLS.values() if cell.group == group)


def fits() -> int:
    """The declared run's fits."""
    return sum(group.replicates for group in GROUPS.values())


#: Every per-fit record column.
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "group",
    "law",
    "replicate",
    "stream",
    "n",
    "sample_seed",
    "fit_seed",
    "family",
    "any",
    *PREFIXES,
    *sorted({f"p05__{slug(m)}" for members in MEMBERS.values() for m in members}),
    "seam",
    "confounding",
    "chi_square",
    "seconds",
)

#: The named stream of each declared group. No other group, P0-C, a probe or a smoke reads one.
STREAMS: Final[Mapping[str, str]] = {name: f"x132c-{name}" for name in GROUPS}
SMOKE_STREAM: Final[str] = "x132c-smoke"


def key_record(group: Group, index: int, stream: str, drawn: Any = None) -> dict[str, Any]:
    """The per-fit record of one key: draw (unless given), fit, read."""
    if drawn is None:
        drawn = draw(group, index, stream)
    seed = fit_seed(stream, group.name, index)
    record: dict[str, Any] = dict.fromkeys(RECORD_COLUMNS, math.nan)
    record.update(
        group=group.name,
        law=group.law,
        replicate=index,
        stream=stream,
        n=group.n,
        sample_seed=sample_seed(stream, group.name, index),
        fit_seed=seed,
    )
    start = time.perf_counter()
    result = fit(group, drawn, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if group.kind == BALANCE:
            record.update(read_balance(result, group, seed))
        else:
            record.update(read_members(result, group, seed))
            if group.seams:
                record.update(read_seams(result, group, drawn, seed))
    record["seconds"] = time.perf_counter() - start
    return record


# ---- the study record ---------------------------------------------------------------------------

#: Why a declared run is refused, or ``""`` once the pre-run decisions are made.
DECLARATION_PENDING: Final[str] = ""

RESAMPLING_SEED: Final[int] = 2026120902
PRIMARY_SCENARIO: Final[str] = "S"
PRIMARY_ESTIMAND: Final[str] = "ide"
PRIMARY_REPLICATES: Final[int] = 1_000
PRIMARY_N: Final[int] = 2_000
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {PRIMARY_SCENARIO: (PRIMARY_ESTIMAND,)}
SUBJECT: Final[str] = "cleverly-inverse-weight-calibration-families"
#: The published table of every cell's count, rate, bound and verdict (:func:`gate_verdicts`).
GATES_ARTIFACT: Final[str] = "gates.csv"

STUDY = StudyRecord(
    name="inverse-weight calibration of the remaining families",
    slug="inverse-weight-calibration-families",
    artifacts=ROOT / "tests" / "canonical" / "inverse_weight_calibration_families",
    document="docs/technical-reference/method-evidence/inverse-weight-calibration-families.md",
    anchor="inverse-weight-calibration-of-the-remaining-families",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.01},
    modules=(
        "tests/studies/inverse_weight_calibration_families.py",
        "tests/studies/inverse_weight_calibration_families_properties.py",
        "tests/studies/inverse_weight_calibration_families_pilot.py",
        "tests/studies/_inverse_weight_families_laws.py",
        "tests/studies/_inverse_weight_laws.py",
        "tests/studies/_learner_assessment_families_laws.py",
        "tests/studies/_learner_assessment_dose_laws.py",
        "tests/studies/_learner_assessment_laws.py",
        "tests/studies/_learner_assessment_longitudinal_laws.py",
        "tests/studies/continuous_time_longitudinal_readings.py",
        "tests/studies/_mediation_static_law.py",
        "tests/studies/_mediation_incremental_law.py",
        "tests/studies/_atmle_laws.py",
        "tests/studies/continuous_survival_law.py",
        "tests/studies/continuous_time_longitudinal.py",
        "tests/studies/continuous_time_longitudinal_law.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.inverse_weight_calibration_families",
    properties_module="tests.studies.inverse_weight_calibration_families_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_ARTIFACT,),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": "mediation (static, incremental), continuous-time survival and longitudinal, "
    "adaptive TMLE and EP fits; oracle groups declare the law's mechanisms, learned groups fit "
    "correctly specified learners, detection groups a declared misspecification",
    "groups": {
        name: {
            "family": g.family,
            "kind": g.kind,
            "law": g.law,
            "learner": g.learner,
            "n": g.n,
            "replicates": g.replicates,
            "seams": g.seams,
        }
        for name, g in GROUPS.items()
    },
    "cells": {
        name: {"group": c.group, "column": c.column, "rule": c.rule, "bound": c.bound}
        for name, c in CELLS.items()
    },
    "gates": "one-sided 99% Clopper-Pearson",
    "unreadable": "a rejection under a ceiling, none under a floor",
    "streams": dict(STREAMS),
}


# ---- the primary phase --------------------------------------------------------------------------


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of law S from an explicit seed, with its quadrature truth."""
    from tests.studies import _learner_assessment_families_laws as families
    from tests.studies import _mediation_static_law as static

    if scenario not in SCENARIOS:
        raise KeyError(f"{STUDY.slug} has no scenario {scenario!r}")
    frame = static.LAWS["S"].draw(n, seed % (2**32))
    return frame, {PRIMARY_ESTIMAND: families.truth("oracle-M")}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of the primary scenario, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truth_map: Mapping[str, float], scenario: str, replicate: int, seed: int
) -> list[dict[str, Any]]:
    """The interventional direct effect of one oracle mediation fit (O-S's fit) as a primary
    row: a sanity row no verdict reads."""
    result = fit(GROUPS["O-S"], frame, seed)
    estimate = result[PRIMARY_ESTIMAND]
    low, high = (float(value) for value in estimate.ci)
    reference = float(truth_map[PRIMARY_ESTIMAND])
    return [
        {
            "implementation": SUBJECT,
            "scenario": scenario,
            "replicate": replicate,
            "n": len(frame),
            "estimand": PRIMARY_ESTIMAND,
            "truth": reference,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": float(estimate.std_error),
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": float(estimate.psi),
        }
    ]


def _primary_draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_scenario(scenario, n, index)


def _primary_fit(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, index, _ = key
    frame, truth_map = drawn
    return primary_rows(frame, truth_map, scenario, index, replicate_seed(STUDY, scenario, index))


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every primary replication of the sanity row."""
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in STUDY.scenarios for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


# ---- the gates ----------------------------------------------------------------------------------


def upper_bound(k: int | np.ndarray, r: int) -> Any:
    """The one-sided 99% Clopper-Pearson upper bound (1 at ``k = R``)."""
    k = np.asarray(k)
    return np.where(k >= r, 1.0, beta_quantile(0.99, k + 1, r - k))


def lower_bound(k: int | np.ndarray, r: int) -> Any:
    """The one-sided 99% Clopper-Pearson lower bound (0 at ``k = 0``)."""
    k = np.asarray(k)
    return np.where(k <= 0, 0.0, beta_quantile(0.01, k, r - k + 1))


def _ok(cell: Cell, k: Any, r: int) -> Any:
    if cell.bound is None:
        raise ValueError(f"{cell.name} is not a rate gate")
    if cell.rule == CEILING:
        return upper_bound(k, r) <= cell.bound
    if cell.rule == FLOOR:
        return lower_bound(k, r) >= cell.bound
    raise ValueError(f"{cell.name} is not a rate gate")


def passes(cell: Cell, k: int, r: int) -> bool:
    """Whether ``k`` rejections of ``r`` pass a rate cell's gate."""
    return bool(_ok(cell, k, r))


@functools.lru_cache(maxsize=1024)
def _passing(cell: Cell, replicates: int) -> tuple[int, int] | None:
    """The first and last passing count of a rate cell at ``replicates``, or ``None``. The
    passing counts are contiguous: each bound rises with ``k``."""
    ok = np.asarray(_ok(cell, np.arange(replicates + 1), replicates))
    passing = np.flatnonzero(ok)
    if passing.size == 0:
        return None
    first, last = int(passing[0]), int(passing[-1])
    if last - first + 1 != passing.size:
        raise RuntimeError(f"{cell.name}: the passing counts are not contiguous")
    return first, last


def pass_probability(cell: Cell, rate: float, r: int | None = None) -> float:
    """``P(gate passes)`` of a rate cell at a true rate, exact binomial over every count."""
    replicates = cell.replicates if r is None else r
    span = _passing(cell, replicates)
    if span is None:
        return 0.0
    first, last = span
    return float(
        stats.binom.cdf(last, replicates, rate) - stats.binom.cdf(first - 1, replicates, rate)
    )


def predictive_pass_probability(cell: Cell, k: int, n: int, r: int | None = None) -> float:
    """A rate cell's pass probability averaged over the Jeffreys posterior ``Beta(k + 1/2,
    n - k + 1/2)`` of its pilot count ``k`` of ``n``: the beta-binomial mass of its passing
    counts (Part A's rule)."""
    replicates = cell.replicates if r is None else r
    span = _passing(cell, replicates)
    if span is None:
        return 0.0
    first, last = span
    law = stats.betabinom(replicates, k + 0.5, n - k + 0.5)
    return float(law.cdf(last) - (law.cdf(first - 1) if first > 0 else 0.0))


#: The theory limit on the size of a member exact on the oracle score at :data:`LEVEL`: a redraw
#: p-value ``(1 + k) / (B + 1)`` counts ties against the finding, so its size is at most 0.05.
EXACT_LIMIT: Final[float] = LEVEL
#: The family-wise target: the product over every gated cell of its averaged pass probability.
FAMILY_PASS: Final[float] = 0.95
#: Counts are multiples of this; a gated group holds at least :data:`GATED_MINIMUM`.
SIZING_STEP: Final[int] = 400
GATED_MINIMUM: Final[int] = 1_000


def exact_cell(cell: Cell) -> bool:
    """Whether a cell's rate is at most ``LEVEL`` by construction: a per-member size cell exact
    on the oracle score, or a randomization-band size cell (Bonferroni over exact bands)."""
    group = GROUPS[cell.group]
    if cell.rule != CEILING or not group.oracle:
        return False
    if group.kind == BALANCE:
        return cell.column == "any"
    return cell.member is not None and exact(cell.member)


def conditioned_pass_probability(
    cell: Cell, k: int, n: int, limit: float, r: int | None = None
) -> float:
    """A rate cell's pass probability averaged over the Jeffreys posterior of its pilot count
    conditioned on the rate being at most ``limit`` (Gauss-Legendre over ``[0, limit]``)."""
    replicates = cell.replicates if r is None else r
    span = _passing(cell, replicates)
    if span is None:
        return 0.0
    first, last = span
    posterior = stats.beta(k + 0.5, n - k + 0.5)
    nodes, weights = np.polynomial.legendre.leggauss(400)
    rate = 0.5 * limit * (nodes + 1.0)
    passes = stats.binom.cdf(last, replicates, rate) - stats.binom.cdf(first - 1, replicates, rate)
    mass = 0.5 * limit * np.sum(weights * posterior.pdf(rate) * passes)
    return float(mass / posterior.cdf(limit))


def sizing_pass_probability(cell: Cell, k: int, n: int, r: int | None = None) -> float:
    """The pass probability the sizing reads for a gated cell with pilot count ``k`` of ``n``.

    A cell exact by construction (:func:`exact_cell`) is read over its pilot's Jeffreys
    posterior conditioned on the rate being at most :data:`EXACT_LIMIT`: the theory bounds the
    rate, and the pilot says where below the bound it lies, with its error (study review B,
    finding 3). Every other cell is read over the unconditioned posterior (Part A's rule)."""
    if exact_cell(cell):
        return conditioned_pass_probability(cell, k, n, EXACT_LIMIT, r)
    return predictive_pass_probability(cell, k, n, r)


#: Each gated cell's pilot count ``(k, n, source)``: the probes on :data:`PROBE_STREAM` on the
#: declared code (``rows/X132/probe-C/``, plans; ``pilot_counts.py`` rebuilds this table).
PILOT: Final[Mapping[str, tuple[int, int, str]]] = {
    "S-S__any": (27, 2_000, "probe O-S"),
    "S-S__treatment_0": (103, 2_000, "probe O-S"),
    "S-S__treatment_1": (105, 2_000, "probe O-S"),
    "S-S__mediated_treatment_1": (111, 2_000, "probe O-S"),
    "S-S__mediated_intermediate_0_0": (90, 2_000, "probe O-S"),
    "S-S__mediated_intermediate_0_1": (104, 2_000, "probe O-S"),
    "S-S__mediated_intermediate_1_0": (100, 2_000, "probe O-S"),
    "S-S__mediated_intermediate_1_1": (98, 2_000, "probe O-S"),
    "S-S__compatibility_0": (101, 2_000, "probe O-S"),
    "S-SI__any": (63, 2_000, "probe O-SI"),
    "S-SI__treatment_tilt_delta_0_5": (91, 2_000, "probe O-SI"),
    "S-SI__mediated_treatment_0_delta_0_5": (81, 2_000, "probe O-SI"),
    "S-SI__mediated_treatment_1_delta_0_5": (111, 2_000, "probe O-SI"),
    "S-SI__treatment_tilt_delta_2": (88, 2_000, "probe O-SI"),
    "S-SI__mediated_treatment_0_delta_2": (112, 2_000, "probe O-SI"),
    "S-SI__mediated_treatment_1_delta_2": (104, 2_000, "probe O-SI"),
    "S-SI__mediated_intermediate_0_0": (114, 2_000, "probe O-SI"),
    "S-SI__mediated_intermediate_0_1": (115, 2_000, "probe O-SI"),
    "S-SI__mediated_intermediate_1_0": (106, 2_000, "probe O-SI"),
    "S-SI__mediated_intermediate_1_1": (106, 2_000, "probe O-SI"),
    "S-CS__any": (116, 3_000, "probe O-CS"),
    "S-CS__propensity_control": (160, 3_000, "probe O-CS"),
    "S-CS__propensity_treated": (156, 3_000, "probe O-CS"),
    "S-CS__cumulative_control": (166, 3_000, "probe O-CS"),
    "S-CS__cumulative_treated": (156, 3_000, "probe O-CS"),
    "F-S__any": (5, 800, "probe F-S"),
    "M-S": (800, 800, "probe F-S"),
    "D-S-h": (40, 40, "probe D-S-h"),
    "D-S-r": (40, 40, "probe D-S-r"),
    "D-S-g": (40, 40, "probe D-S-g"),
    "D-S-c": (78, 80, "probe D-S-c"),
    "F-SI__any": (7, 800, "probe F-SI"),
    "M-CS-tie": (63, 64, "probe T-CS"),
    "F-CS__any": (4, 800, "probe F-CS"),
    "D-CS": (40, 40, "probe D-CS"),
    "F-CL__any": (24, 600, "probe F-CL"),
    "D-CL-a": (79, 80, "probe D-CL-a"),
    "D-CL-c": (80, 80, "probe P-CL-c6"),
    "F-AT__any": (18, 800, "probe F-AT"),
    "F-AT-pooled__any": (14, 800, "probe F-AT-pooled"),
    "F-AT-c__any": (25, 1_200, "probe F-AT-c"),
    "D-AT-g": (40, 40, "probe D-AT-g"),
    "D-AT-m": (40, 40, "probe D-AT-m"),
    "F-EP__any": (11, 1_000, "probe F-EP"),
    "B-CS": (11, 400, "probe B-CS"),
    "B-F-CS": (1, 200, "probe B-F-CS"),
    "B-D-CS": (40, 40, "probe B-D-CS"),
}


def counts(cell: Cell, values: np.ndarray) -> tuple[int, int]:
    """``(k, R)`` of a rate cell: an unreadable fit counts on the unfavourable side."""
    v = np.asarray(values, dtype=float)
    missing = ~np.isfinite(v)
    hits = (missing | (v == 1.0)) if cell.rule == CEILING else (~missing & (v == 1.0))
    return int(hits.sum()), int(v.size)


def gate_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Each cell's count, rate, bounds and verdict from the run's per-fit records."""
    out = []
    for cell in CELLS.values():
        rows = records.loc[records["group"] == cell.group]
        if rows.empty:
            continue
        values = rows[cell.column].to_numpy(dtype=float).copy()
        if exact_cell(cell) and "chi_square" in rows:
            # The sizing read this cell as exact; a fit whose member fell back to a chi-square
            # reference is not, and counts on the unfavourable side.
            values[rows["chi_square"].to_numpy(dtype=float) > 0] = math.nan
        k, r = counts(cell, values)
        out.append(
            {
                "cell": cell.name,
                "group": cell.group,
                "rule": cell.rule,
                "replicates": r,
                "rejections": k,
                "rate": k / r,
                "readable": int(np.isfinite(rows[cell.column].to_numpy(dtype=float)).sum()),
                "low": float(lower_bound(k, r)),
                "high": float(upper_bound(k, r)),
                "verdict": "reading"
                if cell.rule == READING
                else ("pass" if passes(cell, k, r) else "red"),
            }
        )
    return pd.DataFrame(out)


# ---- the probe ----------------------------------------------------------------------------------


def _probe_key(args: tuple[str, int]) -> dict[str, Any]:
    name, index = args
    return key_record({**GROUPS, **CANDIDATES}[name], index, PROBE_STREAM)


def probe(group: str, count: int, jobs: int, first: int = 0) -> pd.DataFrame:
    """``count`` keys of ``group`` on :data:`PROBE_STREAM`."""
    keys = [(group, index) for index in range(first, first + count)]
    if jobs <= 1:
        return pd.DataFrame([_probe_key(k) for k in keys])
    with ProcessPoolExecutor(jobs) as pool:
        return pd.DataFrame(list(pool.map(_probe_key, keys, chunksize=1)))


def summarize_probe(records: pd.DataFrame) -> dict[str, Any]:
    """Each numeric column's readable count and hits."""
    out: dict[str, Any] = {"keys": len(records)}
    for column in records.columns:
        if column in ("group", "stream", "replicate", "sample_seed", "fit_seed"):
            continue
        values = pd.to_numeric(records[column], errors="coerce").to_numpy(dtype=float)
        readable = np.isfinite(values)
        if column in ("family", "seconds"):
            out[column] = {
                "median": float(np.median(values[readable])) if readable.any() else None,
                "max": float(np.max(values[readable])) if readable.any() else None,
            }
            continue
        out[column] = [int(np.sum(values[readable] == 1.0)), int(readable.sum())]
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="inverse_weight_calibration_families")
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("probe")
    go.add_argument("--group", required=True, choices=sorted({**GROUPS, **CANDIDATES}))
    go.add_argument("--count", type=int, required=True)
    go.add_argument("--first", type=int, default=0)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--output", default=None)
    arguments = parser.parse_args(argv)
    records = probe(arguments.group, arguments.count, arguments.jobs, arguments.first)
    if arguments.output:
        records.to_csv(arguments.output, index=False)
    json.dump(summarize_probe(records), sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
