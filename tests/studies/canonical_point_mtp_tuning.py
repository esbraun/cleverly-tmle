"""Registered evidence for tuned caps and fitted policies at a point treatment (``point-mtp-tuning``).

The subject is ``Shift(1.0, cap=DoseQuantile(q))`` on the point law of
:mod:`tests.law_q_point`, the first node of ``mtp-tuning``'s law Q with its own outcome, fitted
by ``TMLE`` on the population target, and its X75 compositions: baseline strata (part (b)), an
outcome missing at random given the dose (part (c)), a binary intermediate (part (d)), a dose
with a declared atom (part (a)), and a :class:`~cleverly.interventions.FittedPolicy` on the
fold-average target (part (e)).  The laws and their quadrature truths are
:mod:`tests.law_q_point_tuning`; this module holds the oracle densities, the declared learners,
the fit of each cell and the record.  No comparator exists: no other implementation fits a
tuned cap's tuning term or a fitted policy's fold-average target.

=============================  ==========================================================
scenario                       subject
=============================  ==========================================================
``population_quantile_tmle``   ``TMLE`` in sample, population target, ``DoseQuantile(0.5)``
                               cap, the oracle density on the density route
=============================  ==========================================================

1,000 primary replications at n = 2,000, so that the record has a primary table.  The claims
are the property cells of :mod:`tests.studies.point_mtp_tuning_properties`.

**Red-cell reading, declared before any run.**  A positive below the band on a cell whose
term-dropped control reads its expected ratio points to an under-counted term (the atom's
:math:`f_c` normalisation, the stratum share, the respondent weighting).  A stratum row failing
alone points to the stratum normalisation (M75-b2), read against its pilot ratio.  A failing
fitted cell points to the per-fold policy or the fold-average aggregate.  A red positive whose
SE-ratio 99% interval contains 1, whose coverage is consistent with 0.95, and in which the
diagnosis finds no defect is a finite-sample red: it is published red under ``reporting`` with
the owner ``point-mtp-tuning-calibration``, which registration adds to the roadmap's red-cell
owners.  Any other red is a defect suspect: it is diagnosed on the committed replicates and
fixed in code, never by moving the band, under a fresh declaration.  Publication policy is
``reporting``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.stats import norm
from sklearn.base import BaseEstimator, clone

from cleverly.estimators import TMLE
from cleverly.interventions import DoseQuantile, FittedPolicy, Shift
from cleverly.learners.density import bin_edges
from tests import law_q_atoms
from tests import law_q_point_tuning as laws
from tests.parallel import STUDY_JOBS
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed
from tests.studies.fractional_glm import QuasiBinomialGLM
from tests.studies.oracle_density_bins import oracle_bins

PRIMARY_REPLICATES = 1_000
PRIMARY_N = 2_000
SEED = 20267521
RESAMPLING_SEED = 2026752101
Q_BOUNDS = (0.0, 1.0)
FAILURE_BOUND = 0.01
LABEL = "tuned"
NATURAL = "natural course"
#: The point name of the tuned policy, and of each fold-average or stratum row.
ESTIMAND = f"ey_policy[{LABEL}]"
STRATUM_ESTIMAND = f"ey_policy[{LABEL}, stratum caps]"
FITTED_LABEL = "fitted"
FITTED_ESTIMAND = f"ey_policy[{FITTED_LABEL}, fold average]"

#: The declared kernel bandwidth rule of every tuned cap, by the rule of X40 plan section 2.5:
#: Silverman's bandwidth carries a relative bias above the 1% ceiling at the base law's
#: ``f(theta)`` (as ``mtp-tuning``'s node 1), and undersmoothed every kernel quantity of every
#: cell is within it.  :func:`tests.studies.point_mtp_tuning_properties.declared_bandwidth`
#: recomputes the rule per cell and the design test checks it.
BANDWIDTH: Literal["silverman", "undersmoothed"] = "undersmoothed"

#: The cells, each a direction of the base law (the atom cell tunes at level 0.8).
CELLS: tuple[str, ...] = ("base", "strata", "missing", "intermediate", "atoms", "fitted")


def tuned(q: float = laws.LEVEL) -> Shift:
    return Shift(1.0, cap=DoseQuantile(q, bandwidth=BANDWIDTH), target="population", name=LABEL)


def natural() -> Shift:
    return Shift(0.0, cap=None, name=NATURAL)


def sample(cell: str, n: int, seed: int) -> pd.DataFrame:
    """The draw of a cell: the base law, or the base law extended in the cell's direction."""
    if cell in ("base", "fitted"):
        return laws.base_sample(n, seed)
    if cell == "strata":
        return laws.sample_strata(n, seed)
    if cell == "missing":
        return laws.sample_missing(n, seed)
    if cell == "intermediate":
        return laws.sample_intermediate(n, seed)
    if cell == "atoms":
        law = laws.ATOM_LAW
        return law_q_atoms.sample(n, seed, law.atoms, law.mean)
    raise KeyError(cell)


# ---------------------------------------------------------------------------- learners


class OracleDose(BaseEstimator):
    """The exact pooled-hazard probabilities of the dose (``bin_design = "index"``).

    The dose given ``W`` (the design's first column) is a declared atom with probability
    ``atom_mass`` and otherwise :math:`N(\\mu_0 + \\mu_1 W, \\sigma^2)` truncated to
    ``[-4, 4]``.  A design of width ``n_covariates`` is the atom classifier's, which returns
    the class probabilities ``[1 - p, p]``; a wider design is the continuous part's pooled
    hazard, whose last column is the bin index.

    Parameters
    ----------
    edges : tuple of float
        The bin edges of the continuous part.
    mean : tuple of float
        :math:`(\\mu_0, \\mu_1)`.
    sd : float
        :math:`\\sigma`.
    atom_mass : float
        The atom's mass, zero for a law without one.
    n_covariates : int
        The width of the covariate design.
    """

    #: The exact density of the law, read by the support key (X121).
    cleverly_density = "known"
    #: The oracle reads only the bin index, so the density layer omits the indicator block.
    bin_design = "index"

    def __init__(
        self,
        edges: tuple[float, ...] = (),
        mean: tuple[float, float] = (0.0, 0.5),
        sd: float = 1.0,
        atom_mass: float = 0.0,
        n_covariates: int = 1,
    ) -> None:
        self.edges = edges
        self.mean = mean
        self.sd = sd
        self.atom_mass = atom_mass
        self.n_covariates = n_covariates

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleDose:
        del X, y, sample_weight
        self.classes_ = np.array([0.0, 1.0])
        return self

    def _cdf(self, x: np.ndarray, centre: np.ndarray) -> np.ndarray:
        lo, hi = law_q_atoms.A_RANGE
        low = norm.cdf((lo - centre) / self.sd)
        top = norm.cdf((hi - centre) / self.sd)
        return np.asarray((norm.cdf((np.clip(x, lo, hi) - centre) / self.sd) - low) / (top - low))

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        if design.shape[1] == self.n_covariates:
            if not self.atom_mass:
                raise ValueError("the oracle has no atom, so it has no atom classifier")
            p = np.full(len(design), float(self.atom_mass))
            return np.column_stack([1.0 - p, p])
        if design.shape[1] != self.n_covariates + 1:
            raise ValueError(f"unexpected oracle design width {design.shape[1]}")
        centre = self.mean[0] + self.mean[1] * design[:, 0]
        index = np.rint(design[:, -1]).astype(int)
        edges = np.asarray(self.edges, dtype=float)
        last = len(edges) - 2
        lower = np.where(index == 0, -np.inf, edges[index])
        top = np.where(index == last, np.inf, edges[np.minimum(index + 1, last + 1)])
        below = self._cdf(lower, centre)
        survived = 1.0 - below
        hazard = np.divide(
            self._cdf(top, centre) - below,
            survived,
            out=np.ones_like(below),
            where=survived > 1e-15,
        )
        hazard = np.clip(hazard, 1e-12, 1.0 - 1e-12)
        return np.column_stack([1.0 - hazard, hazard])


def oracle_density(cell: str, frame: pd.DataFrame) -> OracleDose:
    """The cell's oracle, on the bin edges the fit reads: those of every dose, or of the doses
    off the declared atom."""
    bins = oracle_bins(len(frame))
    dose = frame["A"].to_numpy(dtype=float)
    if cell == "atoms":
        law = laws.ATOM_LAW
        ((value, mass),) = law.atoms
        edges = bin_edges(dose[dose != value], bins)
        return OracleDose(
            tuple(float(v) for v in edges), mean=law.mean, sd=law_q_atoms.SD, atom_mass=mass
        )
    width = 2 if cell == "strata" else 1
    edges = bin_edges(dose, bins)
    return OracleDose(tuple(float(v) for v in edges), n_covariates=width)


class LogisticResponse(BaseEstimator):
    """The correctly specified logistic regression of a binary indicator on its design."""

    #: A fixed finite-dimensional fit, or cell means on a discrete design (X129).
    cleverly_learner_family = "donsker"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LogisticResponse:
        self.model_ = QuasiBinomialGLM().fit(
            np.asarray(X, dtype=float), np.asarray(y, dtype=float), sample_weight=sample_weight
        )
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p = np.clip(np.asarray(self.model_.predict(np.asarray(X, dtype=float))), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(np.asarray(X, dtype=float)), dtype=float)


# ---------------------------------------------------------------------------- Q6's fitter


def root_shift(frame: Any) -> Shift:
    """Q6's fitting step on one fold's training rows: a quasibinomial GLM of ``Y`` on
    ``[W, A]`` and the shift :math:`\\delta_v` that solves the plug-in equation
    :math:`P_v Q_v(\\min\\{A + \\delta, c\\}, W) = \\tau` for the declared target
    :math:`\\tau` (a shift above ``c`` is held, as the policy holds it).  A root rather than
    an optimum, so the fold policies differ at order :math:`n^{-1/2}`.
    """
    w = np.asarray(frame["W"], dtype=float)
    a = np.asarray(frame["A"], dtype=float)
    y = np.asarray(frame["Y"], dtype=float)
    model = QuasiBinomialGLM().fit(np.column_stack([w, a]), y)
    cap = laws.FITTED_CAP

    def gap(delta: float) -> float:
        moved = np.where(a + delta <= cap, a + delta, a)
        return float(np.mean(model.predict(np.column_stack([w, moved])))) - laws.FITTED_TARGET

    delta = optimize.brentq(gap, *laws.FITTED_BRACKET, xtol=1e-12)
    return Shift(float(delta), cap=cap)


def fitted_policy() -> FittedPolicy:
    return FittedPolicy(FITTED_LABEL, fit=root_shift, target="fold_average")


def fold_average_truth(result: Any) -> float:
    """The mean over folds of :math:`\\Phi(\\delta_v)` at each fold's fitted shift."""
    maps = result.nuisance.policies.fold_policies[0]
    if not maps:
        raise ValueError("the fold-average truth needs every fold's fitted policy")
    return float(np.mean([laws.phi_shift(float(policy.delta)) for policy in maps]))


# ---------------------------------------------------------------------------- fits

POINT_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": "A",
    "covariates": ["W"],
    "treatment_kind": "continuous",
}


def fit(
    cell: str,
    frame: pd.DataFrame,
    *,
    treatment_learner: Any = None,
    random_state: int = 0,
) -> Any:
    """The cell's ``TMLE`` fit with its declared learners.

    Every cell but ``fitted`` fits in sample (a missing outcome refuses a cross-fitted policy
    target, X53, so every tuned cell is in sample alike); ``fitted`` fits five cross-fitted
    folds.  ``intermediate`` returns the result over both levels of ``Z``; every other cell
    returns its single result.
    """
    folds = 5 if cell == "fitted" else 2
    level = laws.ATOM_LAW.q if cell == "atoms" else laws.LEVEL
    policies = [fitted_policy() if cell == "fitted" else tuned(level), natural()]
    settings: dict[str, Any] = {
        "policies": policies,
        "q_bounds": Q_BOUNDS,
        "outcome_learner": QuasiBinomialGLM(),
        "treatment_learner": clone(
            oracle_density(cell, frame) if treatment_learner is None else treatment_learner
        ),
        "density_bins": oracle_bins(len(frame)),
        "n_folds": folds,
        "cross_fit": cell == "fitted",
        "simultaneous": False,
        "max_iter": 100,
        "tol": 1e-10,
        "random_state": random_state,
    }
    columns = dict(POINT_COLUMNS)
    extra: dict[str, Any] = {}
    if cell == "strata":
        columns["covariates"] = ["W", "S"]
        extra["strata"] = ["S"]
    elif cell == "missing":
        settings["missingness_learner"] = LogisticResponse()
        extra["delta"] = "D"
    elif cell == "intermediate":
        settings["intermediate_learner"] = LogisticResponse()
        extra["intermediate"] = "Z"
    elif cell == "atoms":
        extra["dose_atoms"] = tuple(value for value, _ in laws.ATOM_LAW.atoms)
    result = TMLE(**settings).fit(frame, **columns, **extra)
    return result if cell == "intermediate" else result.single()


# ---------------------------------------------------------------------------- record

SCENARIOS: tuple[str, ...] = ("population_quantile_tmle",)
ESTIMANDS: dict[str, tuple[str, ...]] = dict.fromkeys(SCENARIOS, (ESTIMAND,))

#: Each calibration label: ``(cell, the row it reads)``.  A stratum row reads
#: ``ey_policy[tuned, stratum caps][S=s]``, a level row the result at ``Z = z``.
CALIBRATION_LABELS: dict[str, tuple[str, str]] = {
    "population_quantile_tau2": ("base", ESTIMAND),
    "population_quantile_stratum0_tau2": ("strata", f"{STRATUM_ESTIMAND}[S=0]"),
    "population_quantile_stratum1_tau2": ("strata", f"{STRATUM_ESTIMAND}[S=1]"),
    "population_quantile_stratum2_tau2": ("strata", f"{STRATUM_ESTIMAND}[S=2]"),
    "population_quantile_strata_marginal_tau2": ("strata", STRATUM_ESTIMAND),
    "population_quantile_missing_tau2": ("missing", ESTIMAND),
    "population_quantile_level0_tau2": ("intermediate", ESTIMAND),
    "population_quantile_level1_tau2": ("intermediate", ESTIMAND),
    "population_quantile_atoms_tau2": ("atoms", ESTIMAND),
    "fold_average_fitted_tau2": ("fitted", FITTED_ESTIMAND),
}
#: Each calibration label's targeted controls beyond the shared two.
EXTRA_CONTROLS: dict[str, tuple[str, ...]] = {
    "population_quantile_tau2": ("term_dropped_control",),
    "population_quantile_stratum0_tau2": ("term_dropped_control", "pooled_tuner_truth_control"),
    "population_quantile_stratum1_tau2": ("term_dropped_control",),
    "population_quantile_stratum2_tau2": ("term_dropped_control", "pooled_tuner_truth_control"),
    "population_quantile_strata_marginal_tau2": ("term_dropped_control",),
    "population_quantile_missing_tau2": ("term_dropped_control", "respondent_truth_control"),
    "population_quantile_level0_tau2": ("term_dropped_control",),
    "population_quantile_level1_tau2": ("term_dropped_control",),
    "population_quantile_atoms_tau2": ("term_dropped_control",),
    "fold_average_fitted_tau2": (),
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

STUDY = StudyRecord(
    name="tuned caps and fitted policies at a point treatment",
    slug="point-mtp-tuning",
    artifacts=ROOT / "tests" / "canonical" / "point_mtp_tuning",
    document="docs/technical-reference/method-evidence/point-mtp-tuning.md",
    anchor="tuned-caps-and-fitted-policies-at-a-point-treatment",
    scenarios=dict(ESTIMANDS),
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-point-mtp-tuning",
    modules=(
        "tests/studies/canonical_point_mtp_tuning.py",
        "tests/studies/point_mtp_tuning_properties.py",
        "tests/studies/mtp_study_tools.py",
        "tests/studies/mtp_tuning_properties.py",
        "tests/studies/canonical_mtp_tuning.py",
        "tests/studies/mtp_pricing_properties.py",
        "tests/studies/mtp_pricing_common.py",
        "tests/law_q_point_tuning.py",
        "tests/law_q_point.py",
        "tests/law_q_atoms.py",
        "tests/law_q_tuned.py",
        "tests/studies/oracle_density_bins.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.canonical_point_mtp_tuning",
    properties_module="tests.studies.point_mtp_tuning_properties",
    property_cells=PROPERTY_CELLS,
    calibration_efficiency_ratio=False,
    publication_policy="reporting",
    truth_varies_by_replicate=True,
    failure_bound={"cleverly-point-mtp-tuning": FAILURE_BOUND},
)

CONFIGURATION = {
    "construction": "TMLE in sample; the fitted cell five cross-fitted folds",
    "sample_sizes": "2,000 per cell; the strata cell 6,000, about 2,000 rows a stratum",
    "density_bins": "oracle_bins(n): 320 at n = 2,000, index-only oracle design",
    "g_bounds": "auto (the point default)",
    "q_bounds": list(Q_BOUNDS),
    "outcome_learner": "QuasiBinomialGLM (correctly specified on [W, A], [W, S, A], [W, A, Z])",
    "treatment_learner": "OracleDose (exact pooled-hazard bins; the atom's mass)",
    "missingness_learner": "logistic on [W, A]",
    "intermediate_learner": "logistic on [W, A]",
    "plan": "Shift(1.0, cap=DoseQuantile(0.5, bandwidth='undersmoothed'), target='population')",
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    if scenario not in SCENARIOS:
        raise KeyError(scenario)
    return sample("base", n, seed), {ESTIMAND: laws.population_truth()}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def result_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    estimate = result.estimates[ESTIMAND]
    low, high = estimate.ci
    reference = float(truth[ESTIMAND])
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
            "initial_estimate": initial_estimate(result),
        }
    ]


def initial_estimate(result: Any) -> float:
    """The tuned policy's untargeted plug-in: the mean of the initial regression under it."""
    nuisance = result.nuisance
    return float(np.mean(nuisance.scaler.unscale_levels(nuisance.outcome.arms[0.0])))


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    result = fit("base", frame)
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


__all__ = ["STUDY", "draw_and_fit", "fit"]
