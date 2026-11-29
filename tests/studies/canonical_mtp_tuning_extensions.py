"""Declared evidence for the X75 extensions of tuned caps at a longitudinal node
(``mtp-tuning-extensions``).

The study extends ``mtp-tuning`` (:mod:`tests.studies.canonical_mtp_tuning`) to the compositions
X75 ships at a longitudinal node: a tuned cap at a dose with declared atoms on both targets, a
fitted policy on the fold-average target, a declared stopping rule on the fold-average target,
and repeated splits on the population target.  Every plan is ``LTMLE`` at n = 2,000.  The laws
and their quadrature truths are :mod:`tests.law_q_tuned_atoms` (laws QA and Q2A, atoms in the
node-2 dose) and :mod:`tests.law_q_tuned` (law Q); this module holds the oracle density, the
cells, the declared learners and the record.  No implementation fits a tuned cap or a fitted
policy's fold-average target, so the study has no comparator.

=============================  =============================================================
cell (X75 plan 5.1)            construction
=============================  =============================================================
P1 ``population_quantile_      law QA, one fold, ``DoseQuantile(0.75)`` at node 2 (case A1,
atoms``                        the atom held)
P2 ``population_quantile_      law QA, one fold, ``DoseQuantile(0.45)`` at node 2, inside the
in_jump``                      atom's jump (case A2: the tuner's influence is zero)
P3 ``population_regression_    law Q2A, one fold, ``LinearQuantileRegression(("W",))`` at level
atoms``                        0.6 at node 2, whose boundary crosses atom 0's image 1
P4 ``fold_average_quantile_    law QA, five folds, the fold-average target of P1's plan
atoms``
P5 ``fold_average_fitted``     law Q, five folds, a natural node 1 and a ``FittedPolicy`` at
                               node 2 that reads the outcome: :class:`RootShift`
P6 ``fold_average_stopping``   law Q, five folds, the fold-average target of ``DoseQuantile
                               (0.5)`` caps under ``stopping="sample_size"``, ``step_bound=0.1``
P7 ``population_quantile_      law Q, five folds, the classifier route, ``DoseQuantile(0.5)``
repeats``                      caps on the population target, ``repeats=3``
=============================  =============================================================

Node 1 of P1 to P4 and both nodes of P6 and P7 are ``Shift(1.0, cap=DoseQuantile(0.5))``.  The
claims are the property cells of :mod:`tests.studies.mtp_tuning_extensions_properties`.  The
primary phase draws 1,000 samples of law QA for P1's plan, fitted by ``LTMLE`` and ``SDR``.

**Declared and not run.**  The study is not in the register.  The property phase refuses until
a declaration commit sets :data:`DECLARED_REPLICATES` from the committed pilot.

**Red-cell reading**, declared before any run (X75 plan 5.1).  A positive below the band on a
cell whose term-dropped control reads its expected ratio points to an under-counted term (the
atom term, the density normalisation).  One above the band on P2 points to a nonzero A2
influence.  A failing P5 points to the fold maps of a fitted policy and a failing P7 to the
repeat aggregate.  P6 is a no-harm check: the per-fold rule acts on some folds but moved the
estimate by at most 0.09 SE in three probe fits, so the fast tier carries the rule's
correctness.  A red calibration row is a finite-sample red only when the 99% interval of its SE
ratio contains 1, its coverage is consistent with 0.95 and the diagnosis finds no defect; it
then is published red under ``reporting`` with the owner ``mtp-tuning-extensions-calibration``,
which registration adds to the roadmap's red-cell owners.  At R = 3,600 that interval's
half-width (0.0325) is under half the band, so an SE-ratio red always excludes 1.  Any other
red row is a defect suspect, diagnosed on the committed replicates and fixed in code under a
fresh declaration, never by moving a band.  A control that does not leave the band is a defect
of the control's law or of the code, diagnosed the same way.  Publication policy is
``reporting``.

**P3's known drift.**  P3's fitted atom term runs about 4% above the law's value at n = 2,000
(3.7% and 4.4% over a 240-fit probe), so its reported SE runs about 1.3% high (0.4963 against
sd(D_Psi) = 0.4898, +-0.6%) and its pass probability is about 0.974 (0.957 for the family,
0.980 at SE ratio 1).  A P3 red above the band is diagnosed on the committed replicates by its
mean atom term and its mean SE x sqrt(n) against sd(D_Psi).  When both match the probe within
two Monte Carlo SEs and coverage is at least consistent with 0.95, the red is the declared
O(1/n) atom-term drift: it is recorded for the owner under ``reporting``, with no code change and
no rerun.  Any other P3 red is a defect suspect.

**Sizing.**  At 800 pilot draws the arm-pooled rule cannot size seven cells, so the sizing
(:func:`~tests.studies.mtp_tuning_extensions_properties.sizing`) takes the at-target branch:
R = 3,600.  Each arm whose plug-in pass probability at 3,600 is below 0.90 is extended to 2,000
draws; a departure is confirmed when the 99% interval of the extended SE ratio excludes 1, and is
diagnosed before the declaration commit.  R stays at 3,600 whatever the extension shows.  A
diagnosis that finds a defect fixes the code and repeats that arm's pilot.  A confirmed
departure whose diagnosis finds no defect is recorded in the declaration commit as the arm's
expected reading, as P3's drift is: a red of that arm whose SE-ratio interval contains the
extended pilot's ratio, with coverage consistent with 0.95, is that reading, recorded for the
owner under ``reporting`` with no code change and no rerun.  Like P3's exception, this
departs from the letter of the guide's red-cell rule, which reads a red as finite-sample only
when its interval contains 1; the row owner records the waiver in the plans repo.

**The pilot** (``tests/studies/mtp_tuning_extensions_pilot/``, cleverly-tmle ``c94142a``).  At
800 draws the arm-pooled rule returns no R (tau 0.023), so R = 3,600 by the at-target branch.
Three arms read a plug-in pass probability below the cell target and were extended to 2,000
draws: ``population_quantile_in_jump`` (SE ratio 1.034, 99% interval 0.991 to 1.078),
``fold_average_fitted`` (0.999, 0.956 to 1.043) and ``fold_average_stopping`` (0.997, 0.953 to
1.040).  None confirms a departure, so no arm carries a declared expected reading beyond P3's
drift, and every red other than that drift is read by the rules above.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.base import BaseEstimator, clone

from cleverly.interventions import (
    DoseQuantile,
    FittedPolicy,
    LinearQuantileRegression,
    Shift,
    SupportBoundary,
)
from cleverly.learners.density import bin_edges
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen
from tests import law_q_tuned as lawq
from tests import law_q_tuned_atoms as lawa
from tests.parallel import STUDY_JOBS
from tests.studies import canonical_mtp_tuning as tuning
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.fractional_glm import QuasiBinomialGLM
from tests.studies.oracle_density_bins import oracle_bins

SLUG = "mtp-tuning-extensions"
PRIMARY_REPLICATES = 1_000
PRIMARY_N = 2_000
CALIBRATION_N = 2_000
FOLDS = 5
SEED = 20267501
RESAMPLING_SEED = 2026750101
G_BOUNDS = tuning.G_BOUNDS
Q_BOUNDS = tuning.Q_BOUNDS
FAILURE_BOUND = 0.01
LABEL = tuning.LABEL

#: The declared R, from the committed pilot's sizing (the at-target branch; see **Sizing**).
DECLARED_REPLICATES: int | None = 3_600
#: The plan's provisional R (X75 plan 5, sizing): 7 gated rows at a per-row target of
#: ``0.95 ** (1 / 7)``, which is also the at-target count of
#: :func:`~tests.studies.mtp_tuning_extensions_properties.at_target_count`, the count the
#: 800-draw pilot declares (the arm-pooled rule cannot size seven cells at that pilot size).
PROVISIONAL_REPLICATES = 3_600

#: The declared atoms of the node-2 dose on each law (:data:`tests.law_q_tuned_atoms.LAWS`).
ATOMS: dict[str, tuple[float, ...]] = {
    name: tuple(value for value, _ in spec["atoms"])  # type: ignore[attr-defined]
    for name, spec in lawa.LAWS.items()
}

#: The declared kernel bandwidth of each atom law, by the rule of X40 plan section 2.5 read off
#: :meth:`tests.law_q_tuned_atoms.AtomLawQ.kernel_biases` at n = 2,000.  At Silverman's
#: bandwidth node 1's ``f_1`` carries 1.86% (law QA) and 1.88% (law Q2A), and law QA's node-2
#: ``f_c`` 1.8%, above the 1% ceiling; undersmoothed every bias is at most 0.5%.  The design test
#: recomputes the rule.  Law Q's cells read ``mtp-tuning``'s declared rule.
BANDWIDTH: dict[str, Literal["silverman", "undersmoothed"]] = {
    "QA": "undersmoothed",
    "Q2A": "undersmoothed",
}


@dataclass(frozen=True)
class Cell:
    """One calibration cell's plan.

    Parameters
    ----------
    law : str
        ``"QA"``, ``"Q2A"`` or ``"Q"``.
    node2 : str
        ``"quantile"``, ``"regression"``, ``"fitted"`` or, on law Q, ``"law_q"`` (both nodes
        ``mtp-tuning``'s dose quantile).
    level : float
        The node-2 tuner's level.
    target : str
        ``"population"`` or ``"fold_average"``.
    folds : int
        Outer folds.
    route : str
        ``"density"`` or ``"classifier"``.
    options : tuple of tuple
        Further estimator settings.
    """

    law: str
    node2: str
    level: float
    target: Literal["population", "fold_average"]
    folds: int
    route: str = "density"
    options: tuple[tuple[str, Any], ...] = ()


CELLS: dict[str, Cell] = {
    "population_quantile_atoms": Cell("QA", "quantile", 0.75, "population", 1),
    "population_quantile_in_jump": Cell("QA", "quantile", 0.45, "population", 1),
    "population_regression_atoms": Cell("Q2A", "regression", 0.6, "population", 1),
    "fold_average_quantile_atoms": Cell("QA", "quantile", 0.75, "fold_average", FOLDS),
    "fold_average_fitted": Cell("Q", "fitted", 0.5, "fold_average", FOLDS),
    "fold_average_stopping": Cell(
        "Q",
        "law_q",
        0.5,
        "fold_average",
        FOLDS,
        options=(("stopping", "sample_size"), ("step_bound", 0.1)),
    ),
    "population_quantile_repeats": Cell(
        "Q", "law_q", 0.5, "population", FOLDS, route="classifier", options=(("repeats", 3),)
    ),
}
CALIBRATION_LABELS = tuple(CELLS)

#: Each calibration label's targeted controls beyond the shared two (X75 plan 5.1, and the
#: control-power readings of the design test).
EXTRA_CONTROLS: dict[str, tuple[str, ...]] = {
    "population_quantile_atoms": ("term_dropped_control", "atom_normalisation_control"),
    "population_quantile_in_jump": ("continuity_form_control",),
    "population_regression_atoms": ("term_dropped_control", "atom_term_dropped_control"),
    "fold_average_quantile_atoms": ("population_truth_control",),
    "fold_average_fitted": (),
    "fold_average_stopping": (),
    "population_quantile_repeats": (),
}
#: Each targeted control's side of the SE-ratio band (registered with
#: :data:`tests.studies.evidence.property_verdicts.SE_CONTROL_SIDES`).
CONTROL_SIDES: dict[str, str] = {
    "term_dropped_control": "below",
    "atom_normalisation_control": "below",
    "atom_term_dropped_control": "below",
    "continuity_form_control": "above",
    "population_truth_control": "below",
}
PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    "interval_calibration": tuple(
        f"{label}__{cell}"
        for label in CALIBRATION_LABELS
        for cell in (
            "correctly_specified",
            "shrunken_se_control",
            "noise_control",
            *EXTRA_CONTROLS[label],
        )
    ),
}

# ---------------------------------------------------------------------------- laws and truths


def tuners(label: str) -> tuple[lawa.Tuner, lawa.Tuner]:
    """The oracle's caps of an atom-law cell: node 1's median and the cell's node-2 tuner."""
    cell = CELLS[label]
    features = ("W",) if cell.node2 == "regression" else ()
    return lawa.Tuner(0.5), lawa.Tuner(cell.level, features)


@cache
def atom_law(label: str) -> lawa.AtomLawQ:
    """The quadrature law of a cell on law QA or Q2A, under its caps."""
    cell = CELLS[label]
    if cell.law not in ("QA", "Q2A"):
        raise KeyError(f"{label} is a law-Q cell")
    return lawa.law(cell.law, tuners(label))


#: P5's fitting rule: node 2's mean under ``Shift(delta, cap=FITTED_CAP)`` over the observed
#: histories, set equal to ``FITTED_TAU``, the value at ``delta = 0.5`` on law Q.
FITTED_CAP = 4.0
FITTED_DELTA = 0.5


@cache
def fitted_law(delta: float) -> lawa.AtomLawQ:
    """Law Q under a natural node 1 and ``Shift(delta, cap=FITTED_CAP)`` at node 2."""
    return lawa.law(
        "Q",
        (lawa.Tuner(constant=float("inf")), lawa.Tuner(constant=FITTED_CAP)),
        deltas=(0.0, float(delta)),
    )


@cache
def fitted_tau() -> float:
    """:math:`\\tau = \\Phi(0.5)`, so the population fitted shift is ``FITTED_DELTA``."""
    return fitted_law(FITTED_DELTA).tuned_psi


def fitted_value(delta: float) -> float:
    """:math:`\\Phi(\\delta)`: the mean under P5's plan at the fitted shift ``delta``."""
    return fitted_law(float(delta)).tuned_psi


@cache
def population_truth(label: str) -> float:
    """:math:`\\Psi_0` of a population cell, or the population value of a fold-average cell."""
    cell = CELLS[label]
    if cell.law == "Q":
        return fitted_tau() if cell.node2 == "fitted" else tuning.population_truth("dose_quantile")
    return atom_law(label).tuned_psi


def _plan(result: Any) -> Any:
    (plan,) = [p for p in result.replay_recipe.plans if p.label.split(",")[0] == LABEL]
    return plan


def fold_average_truth(result: Any, label: str) -> float:
    """The mean over folds of the exact value of each fold's map."""
    cell = CELLS[label]
    plan = _plan(result)
    if cell.node2 == "fitted":
        if not plan.fold_plans:
            raise ValueError("the fold-average truth needs every fold's fitted policy")
        deltas = [float(fold.regimen.plan[1].delta) for fold in plan.fold_plans]
        return float(np.mean([fitted_value(delta) for delta in deltas]))
    if cell.law == "Q":
        return tuning.fold_average_truth(result, "dose_quantile")
    by_node = {node.time: node for node in plan.tuning}
    first, second = by_node[1].fold_fits, by_node[2].fold_fits
    if not first or len(first) != len(second):
        raise ValueError("the fold-average truth needs every fold's tuner at both nodes")
    law = atom_law(label)
    return float(
        np.mean(
            [
                law.psi(theta=(np.asarray(a.theta, float), np.asarray(b.theta, float)))
                for a, b in zip(first, second, strict=True)
            ]
        )
    )


def replicate_truth_of(label: str, result: Any) -> float:
    """The truth a replication's positive row carries."""
    if CELLS[label].target == "population":
        return population_truth(label)
    return fold_average_truth(result, label)


# ---------------------------------------------------------------------------- samples


def sample(label: str, n: int, seed: int) -> pd.DataFrame:
    """``n`` draws of a cell's law."""
    law = CELLS[label].law
    return lawq.sample(n, seed) if law == "Q" else lawa.sample(law, n, seed)


# ---------------------------------------------------------------------------- learners


class OracleAtomHazard(BaseEstimator):
    """The exact pooled-hazard probabilities of an atom law's doses, and its atom classifier.

    The density layer hands this the history followed by the bin index (``bin_design =
    "index"``).  The history is ``[W]`` at node 1 and ``[W, L2, A1]`` at node 2, so a design of
    width 2 is node 1's hazard and one of width 4 is node 2's.  The atom classifier at node 2
    reads the history alone (width 3) with label ``k + 1`` at atom ``k`` and 0 off the atoms,
    and gets the declared masses, which do not depend on the history.  Node 2's hazard is the
    law of the rows off the atoms, the continuous part.

    Parameters
    ----------
    law : str
        ``"QA"`` or ``"Q2A"``.
    edges1 : tuple of float
        The bin edges of node 1.
    edges2 : tuple of float
        The bin edges of node 2's rows off the atoms.
    """

    #: The exact law's hazards: the support key reads this learner as a known density.
    cleverly_density = "known"
    bin_design = "index"

    def __init__(
        self, law: str = "QA", edges1: tuple[float, ...] = (), edges2: tuple[float, ...] = ()
    ) -> None:
        self.law = law
        self.edges1 = edges1
        self.edges2 = edges2

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleAtomHazard:
        del sample_weight
        if np.asarray(X).shape[1] == 3:
            self.classes_ = np.unique(np.asarray(y, dtype=float))
        else:
            self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        spec = lawa.law(self.law)
        design = np.asarray(X, dtype=float)
        width = design.shape[1]
        if width == 3:
            masses = np.concatenate([[spec.continuous_mass], spec.masses])
            columns = [masses[int(k)] for k in self.classes_]
            return np.tile(np.asarray(columns) / np.sum(columns), (design.shape[0], 1))
        history, index = design[:, :-1], np.rint(design[:, -1]).astype(int)
        if width == 2:
            edges, mean, sd = np.asarray(self.edges1, float), spec.mean1(history[:, 0]), 1.0
        elif width == 4:
            edges = np.asarray(self.edges2, float)
            mean = spec.mean2_of(history[:, 0], history[:, 2], history[:, 1])
            sd = spec.sd2
        else:
            raise ValueError(f"unexpected oracle design width {width}")
        last = len(edges) - 2
        lower = np.where(index == 0, -np.inf, edges[index])
        top = np.where(index == last, np.inf, edges[np.minimum(index + 1, last + 1)])
        below = spec._tilted_cdf(lower, mean, sd, 0.0)
        survived = 1.0 - below
        hazard = np.divide(
            spec._tilted_cdf(top, mean, sd, 0.0) - below,
            survived,
            out=np.ones_like(below),
            where=survived > 1e-15,
        )
        hazard = np.clip(hazard, 1e-12, 1.0 - 1e-12)
        return np.column_stack([1.0 - hazard, hazard])


def oracle_density(frame: pd.DataFrame, law: str) -> Any:
    """The oracle of a cell's law: :class:`OracleAtomHazard`, or law Q's own."""
    if law == "Q":
        return tuning.oracle_density(frame)
    bins = oracle_bins(len(frame))
    a2 = frame["A2"].to_numpy(dtype=float)
    off = ~np.isin(a2, np.asarray(ATOMS[law]))
    return OracleAtomHazard(
        law,
        tuple(float(v) for v in bin_edges(frame["A1"].to_numpy(dtype=float), bins)),
        tuple(float(v) for v in bin_edges(a2[off], bins)),
    )


@dataclass(frozen=True)
class RootShift:
    """P5's fitting rule: the shift whose plug-in mean on the training rows is ``tau``.

    The rule fits the node-2 outcome regression ``Q_v`` (a quasibinomial GLM of ``Y`` on
    ``W, L2, A1, A2``, correctly specified on law Q) on the fold's training rows and solves
    :math:`n_v^{-1} \\sum Q_v(H_i, d_\\delta(A_{2i})) = \\tau` for :math:`\\delta` in ``[0, 2]``
    with :math:`d_\\delta` the map of ``Shift(delta, cap=cap)``.  It reads the outcome, and its
    population value is the root at the true regression, ``FITTED_DELTA``, so the population
    target :math:`\\Phi(\\delta(P)) = \\tau` is constant in :math:`P`.

    Parameters
    ----------
    tau : float
        The declared level.
    cap : float
        The declared numeric cap of the returned shift.
    """

    tau: float
    cap: float = FITTED_CAP

    def __call__(self, frame: Any) -> Shift:
        columns = ["W", "L2", "A1", "A2"]
        x = np.asarray(frame[columns], dtype=float)
        model = QuasiBinomialGLM().fit(x, np.asarray(frame["Y"], dtype=float))
        dose = x[:, 3].copy()

        def gap(delta: float) -> float:
            moved = np.where(dose + delta <= self.cap, dose + delta, dose)
            design = x.copy()
            design[:, 3] = moved
            return float(np.mean(model.predict(design))) - self.tau

        delta = optimize.brentq(gap, 0.0, 2.0, xtol=1e-12)
        return Shift(float(delta), cap=self.cap)


def node2_cap(label: str) -> Any:
    cell = CELLS[label]
    if cell.node2 == "quantile":
        return DoseQuantile(cell.level, bandwidth=BANDWIDTH[cell.law])
    if cell.node2 == "regression":
        return SupportBoundary(
            LinearQuantileRegression(("W",)), cell.level, bandwidth=BANDWIDTH[cell.law]
        )
    raise KeyError(cell.node2)


def regimen(label: str) -> DynamicRegimen:
    """The cell's plan, labelled :data:`LABEL`."""
    cell = CELLS[label]
    if cell.node2 == "fitted":
        return DynamicRegimen(
            LABEL,
            (  # type: ignore[arg-type]
                Shift(0.0, cap=None),
                FittedPolicy("fitted shift", fit=RootShift(fitted_tau()), target="fold_average"),
            ),
        )
    if cell.node2 == "law_q":
        return tuning.regimen("dose_quantile", cell.target)
    first = DoseQuantile(0.5, bandwidth=BANDWIDTH[cell.law])
    return DynamicRegimen(
        LABEL,
        (
            Shift(1.0, cap=first, target=cell.target),
            Shift(1.0, cap=node2_cap(label), target=cell.target),
        ),
    )


def fit(
    frame: pd.DataFrame,
    label: str,
    *,
    estimator: str = "ltmle",
    random_state: int = 0,
    max_memory_bytes: int | None = None,
) -> Any:
    """``LTMLE`` (or ``SDR``) of a cell's plan with the declared learners.

    The learners are ``mtp-tuning``'s: a quasibinomial GLM at node 2, ``SplineFirst`` at node 1,
    and the oracle density on the density route, or ``mtp-tuning``'s declared classifier on the
    classifier route.
    """
    cell = CELLS[label]
    learner = tuning.classifier() if cell.route == "classifier" else oracle_density(frame, cell.law)
    settings: dict[str, Any] = {
        "q_bounds": Q_BOUNDS,
        "outcome_learner": QuasiBinomialGLM(),
        "pseudo_learner": tuning.SplineFirst(),
        "treatment_learner": clone(learner),
        "n_folds": cell.folds,
        "g_bounds": G_BOUNDS,
        "ratio": cell.route,
        "simultaneous": False,
        "random_state": random_state,
        "max_memory_bytes": max_memory_bytes,
        **dict(cell.options),
    }
    if cell.route == "density":
        settings["density_bins"] = oracle_bins(len(frame))
    if estimator == "ltmle":
        model: Any = LTMLE([regimen(label)], max_iter=100, tol=1e-10, **settings)
    elif estimator == "sdr":
        model = SDR([regimen(label)], **settings)
    else:
        raise ValueError(estimator)
    columns = dict(tuning.COLUMNS)
    if cell.law != "Q":
        columns["dose_atoms"] = {"A2": ATOMS[cell.law]}
    return model.fit(frame, **columns)


# ---------------------------------------------------------------------------- record

PRIMARY_LABEL = "population_quantile_atoms"
SCENARIOS: dict[str, str] = {
    "population_quantile_atoms_ltmle": "ltmle",
    "population_quantile_atoms_sdr": "sdr",
}
ESTIMAND = f"ey_regimen[{LABEL}]"
FOLD_ESTIMAND = f"ey_regimen[{LABEL}, fold average]"
ESTIMANDS: dict[str, tuple[str, ...]] = dict.fromkeys(SCENARIOS, (ESTIMAND,))

MODULES = (
    "tests/studies/canonical_mtp_tuning_extensions.py",
    "tests/studies/mtp_tuning_extensions_properties.py",
    "tests/law_q_tuned_atoms.py",
    "tests/law_q_tuned.py",
    "tests/studies/canonical_mtp_tuning.py",
    "tests/studies/mtp_tuning_properties.py",
    "tests/studies/mtp_pricing_common.py",
    "tests/studies/mtp_pricing_properties.py",
    "tests/studies/mtp_study_tools.py",
    "tests/studies/oracle_density_bins.py",
    "tests/studies/fractional_glm.py",
    "tests/studies/evidence/inference.py",
    "tests/studies/evidence/performance.py",
    "tests/studies/evidence/properties.py",
    "tests/studies/evidence/property_verdicts.py",
    "tests/studies/evidence/schema.py",
    "tests/studies/evidence/seeds.py",
)

STUDY = StudyRecord(
    name="tuned caps at a dose with atoms, fitted policies, stopping rules and repeated splits",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "mtp_tuning_extensions",
    document="docs/technical-reference/method-evidence/mtp-tuning-extensions.md",
    anchor="tuned-caps-at-a-dose-with-atoms-fitted-policies-stopping-rules-and-repeated-splits",
    scenarios=dict(ESTIMANDS),
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    scenario_seed_owners={"population_quantile_atoms_sdr": "population_quantile_atoms_ltmle"},
    margins=Margins(),
    implementation="cleverly-mtp-tuning-extensions",
    modules=MODULES,
    runner_module="tests.studies.canonical_mtp_tuning_extensions",
    properties_module="tests.studies.mtp_tuning_extensions_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="reporting",
    truth_varies_by_replicate=True,
    failure_bound={"cleverly-mtp-tuning-extensions": FAILURE_BOUND},
)

CONFIGURATION = {
    "construction": "LTMLE at n = 2,000; one or five folds by cell",
    "density_bins": "oracle_bins(n): 320 at n = 2,000, index-only oracle design",
    "g_bounds": list(G_BOUNDS),
    "q_bounds": list(Q_BOUNDS),
    "outcome_learner": "QuasiBinomialGLM at node 2; SplineFirst at node 1",
    "treatment_learner": "OracleAtomHazard (exact pooled-hazard bins and atom masses); "
    "law Q's OracleHazardQ; mtp-tuning's boosted classifier on the classifier route",
    "dose_atoms": {law: list(atoms) for law, atoms in ATOMS.items() if atoms},
    "bandwidth": dict(BANDWIDTH),
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return sample(PRIMARY_LABEL, n, seed), {ESTIMAND: population_truth(PRIMARY_LABEL)}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def result_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    estimate = result[ESTIMAND]
    low, high = estimate.ci
    reference = float(truth[ESTIMAND])
    first = result.fits[LABEL].steps[0]
    return [
        {
            "implementation": STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": result.n,
            "estimand": ESTIMAND,
            "truth": reference,
            "estimate": float(estimate.psi),
            "inference_estimate": float(estimate.psi),
            "std_error": float(estimate.std_error),
            "ci_lower": float(low),
            "ci_upper": float(high),
            "inference_scale": "identity",
            "covered": int(low <= reference <= high),
            "initial_estimate": float(np.mean(first.initial)),
        }
    ]


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    result = fit(frame, PRIMARY_LABEL, estimator=SCENARIOS[scenario])
    truths = [
        {
            "scenario": scenario,
            "replicate": replicate,
            "estimand": ESTIMAND,
            "truth": truth[ESTIMAND],
        }
    ]
    return truths, result_rows(result, truth, scenario, replicate)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    outcomes = replication.fit_primary(
        [(scenario, replicate, n) for replicate in range(replicates) for scenario in SCENARIOS],
        _replicate,
        draw=_draw,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        rows_at=1,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    truths = pd.DataFrame([row for rows, _ in outcomes.kept for row in rows])
    estimates = pd.DataFrame([row for _, rows in outcomes.kept for row in rows])
    return replication.result(outcomes, estimates.loc[:, list(REPLICATE_COLUMNS)], truths=truths)


__all__ = ["CELLS", "STUDY", "draw_and_fit", "fit"]
