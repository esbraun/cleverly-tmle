r"""Registered evidence for the dose-response pair interval near the support floor (X290).

The subject is the interval every pair of :class:`cleverly.estimators.DoseResponseTMLE` ships:
the skew-widened t of the pair's own influence curve (``ParameterEstimate.skew_interval``).
Before it, a binary pair took the normal Wald interval, which an external audit measured at
93.3% to 94.0% on supported pairs whose Kish size sits just above the floor (EFA-107).  The
registered ``dose-response`` study scored the Wald interval against a 0.90 floor, so it could
not see that shortfall.  This record measures the shipped interval at those pairs against a
0.940 floor.

**Law.**  The registered law :mod:`tests.studies.dose_response_law` at n = 2,000, and the four
pairs :data:`PAIRS`, written ``(bandwidth, dose)``: (1, 0.1), (1, 4.9), (0.5, 0.25) and
(0.5, 4.75).  Their expected Kish size is 73 to 74 against the floor of 60.  A declaration is a
grid of doses by bandwidths, so one fit declares the four doses by the two bandwidths, and the
study reads the four pairs.  The other four pairs of the grid are fitted and not read.  The
band of a fit covers all eight.

**Learners.**  The gated arms use the true outcome regression and the true bin hazards on the
fit's own bin edges (:class:`OracleOutcome`, :class:`OracleMean`, :class:`OracleHazard`), so a
miss is the interval's and not a nuisance's.  They license nothing about learned nuisances: the
descriptive ``sieve`` arm fits the first 4,000 samples of the ``binary`` arm, so what learning
adds is a paired difference.  Every row stores the RMS error of its fit's outcome regression and
of its log density over the pair's window (:func:`nuisance_errors`), so a learner's miss can be
told from the interval's.

============  ======  ======  ===========  ====================================================
arm           n       draws   role         what it fits
============  ======  ======  ===========  ====================================================
``binary``    2,000   32,000  gated        the binary law, logistic fluctuation, true nuisances
``gaussian``  2,000   8,000   gated        the Gaussian law, linear fluctuation with
                                           ``q_bounds=(-15, 15)``, true nuisances
``sieve``     2,000   4,000   descriptive  the binary law with the ``dose-response`` study's
                                           learners
``strata``    8,000   4,000   descriptive  the pair (1, 0.25) in ``V = 1``, the lowest supported
                                           pair of the ``dose-response`` study, its learners
``heavy``     2,000   8,000   descriptive  the pairs (0.8, 3.8) and (1.2, 3.8) of a law outside
                                           the overlap condition, true nuisances
============  ======  ======  ===========  ====================================================

``StudyRecord.replicates`` is one number for every primary scenario, so the arms are property
cells (:mod:`tests.studies.dose_response_near_floor_properties`).  The primary scenario is the
binary arm's fit at 4,000 draws of its own, under the framework's default gates.

**Gate.**  At each of the eight gated cells the lower end of the exact 99% coverage interval is
at least :data:`COVERAGE_FLOOR` = 0.940.  It rejects every binary Wald reading and cannot tell
0.945 from 0.950.

**Controls**, on the same draws.  The Wald interval at both bandwidth-1 binary pairs must have
its exact 99% upper end below :data:`CONTROL_CEILING` = 0.945.  If it does not, the arm cannot
see the defect and its positives license nothing.  The shipped interval at a quarter of its
width must fall below the same ceiling at all eight gated pairs.  The Gaussian arm has no Wald
control, because the Wald interval can pass there.

**Reported beside the gate:** whether the exact 99% upper end lies below :data:`ALARM` = 0.948,
the audit's own alarm, and :func:`reading` of the two.  Both count a lost fit as a miss, and a
red Wald control leaves the arm's passing pairs ``not licensed``.  ``near-floor-intervals.csv``
also holds both miss directions, the coverage among supported fits, the df, the acceleration, the
Wald and the plain t coverage, the nuisance errors and how often a pair reaches past its band.

**What the gate does not show.**  It shows that the shipped interval covers, not why.  In
exploratory draws an interval with the skew on the wrong side would pass the gate too.
``tests/unit/test_skew_interval.py`` holds the direction.

**Size** (declared before any run).  :data:`PILOT` holds the exploratory pilot's counts: 60,000
binary and 30,000 Gaussian draws of the same estimator with the exact density.
``tests/unit/test_dose_response_near_floor_design.py`` integrates each gate over the pilot's own
error.  The gates and controls all pass with probability at least 0.90, by the sum of the
misses, because pairs share draws.  A sample's seed has 32 bits, so two of the 32,000 binary
samples are the same one.

**The heavy law.**  :math:`W_1 \sim N(0, 1)`, :math:`W_2 \sim \mathrm{Bernoulli}(0.4)`,
:math:`A = 2.5 + 0.6 W_1 - 0.5 W_2 + N(0, 1)` and
:math:`\operatorname{logit}\bar Q_0 = -0.5 + 0.6\sin(a) + 0.5 W_1 - 0.4 W_2`, read on
:math:`D = [0.5, 4.5]`.  :math:`1/g_0` has a heavy tail there (X158).

**Not covered.**  Learned nuisances under a gate, other sizes, other pairs, strata under a gate,
the simultaneous band, other kernels and observation weights.

The readings and the red-cell routes are declared in
``tests/canonical/dose_response_near_floor/regenerate.py``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal
from unittest import mock

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from cleverly.dose_response import DoseResponse, equivalent_kernel, pair_name
from cleverly.estimators import DoseResponseTMLE
from cleverly.estimators import dose_response as dose_engine
from cleverly.learners.density import bin_edges, default_density_bins
from tests.parallel import STUDY_JOBS
from tests.studies import dose_response as registered
from tests.studies import dose_response_law as law
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

Pair = tuple[float, float]

PRIMARY_REPLICATES = 4_000
PRIMARY_N = 2_000
STRATA_N = 8_000
SEED = 2026129001
RESAMPLING_SEED = 2026129002
#: The declared share of replicates one cell may lose to recordable fitting failures.
FAILURE_BOUND = 0.01

#: The gated pairs, ``(bandwidth, dose)``, and the grid that declares them.
PAIRS: tuple[Pair, ...] = ((1.0, 0.1), (1.0, 4.9), (0.5, 0.25), (0.5, 4.75))
CURVE = DoseResponse((0.1, 0.25, 4.75, 4.9), (0.5, 1.0), law.SUPPORT)
Q_BOUNDS = registered.Q_BOUNDS

#: The least lower end of a gated pair's exact 99% coverage interval.
COVERAGE_FLOOR = 0.940
#: What the upper end of a control's exact 99% coverage interval must fall below.
CONTROL_CEILING = 0.945
#: The audit's alarm: the interval undercovers when the exact 99% upper end lies below it.
ALARM = 0.948

# ------------------------------------------------------------------------------ the heavy law

HEAVY_SUPPORT = (0.5, 4.5)
HEAVY_PAIRS: tuple[Pair, ...] = ((0.8, 3.8), (1.2, 3.8))
HEAVY_COVARIATES = ("W1", "W2")
HEAVY_P2 = 0.4


def heavy_dose_mean(w: np.ndarray) -> np.ndarray:
    """:math:`E(A \\mid W)` of the heavy law."""
    return np.asarray(2.5 + 0.6 * w[:, 0] - 0.5 * w[:, 1])


def heavy_q_bar(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """:math:`\\bar Q_0(a, W)` of the heavy law."""
    return np.asarray(expit(-0.5 + 0.6 * np.sin(a) + 0.5 * w[:, 0] - 0.4 * w[:, 1]))


def heavy_sample(n: int, seed: int) -> pd.DataFrame:
    """``n`` rows of the heavy law."""
    rng = np.random.default_rng(seed)
    w = np.column_stack([rng.normal(size=n), rng.binomial(1, HEAVY_P2, n)]).astype(float)
    a = heavy_dose_mean(w) + rng.normal(size=n)
    y = rng.binomial(1, heavy_q_bar(a, w)).astype(float)
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


@cache
def heavy_smoothed(h: float, a0: float) -> float:
    """:math:`\\theta_h(a_0)` of the heavy law, by Gauss-Hermite and Gauss-Legendre rules."""
    z, z_mass = np.polynomial.hermite_e.hermegauss(80)
    z_mass = z_mass / z_mass.sum()
    x, x_mass = np.polynomial.legendre.leggauss(64)
    lower, upper = HEAVY_SUPPORT
    breaks = sorted({lower, upper, *(e for e in (a0 - h, a0 + h) if lower < e < upper)})
    total = 0.0
    for left, right in itertools.pairwise(breaks):
        half = 0.5 * (right - left)
        a = left + half * (x + 1.0)
        weight = half * x_mass * equivalent_kernel(a, a0, h, HEAVY_SUPPORT)
        for w2, mass in ((0.0, 1.0 - HEAVY_P2), (1.0, HEAVY_P2)):
            w = np.column_stack([z, np.full(z.size, w2)])
            values = np.array([heavy_q_bar(np.full(z.size, dose), w) @ z_mass for dose in a])
            total += mass * float(weight @ values)
    return total


# ------------------------------------------------------------------------- the true nuisances


class OracleOutcome(ClassifierMixin, BaseEstimator):
    """A law's true binary regression, on design columns ``A, W``.

    Parameters
    ----------
    q_bar : Callable
        ``q_bar(a, w)``, the regression.
    """

    def __init__(self, q_bar: Callable[..., np.ndarray] = law.q_bar) -> None:
        self.q_bar = q_bar

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        p = self.q_bar(design[:, 0], design[:, 1:])
        return np.column_stack([1.0 - p, p])


class OracleMean(RegressorMixin, BaseEstimator):
    """The registered law's true Gaussian regression, on design columns ``A, W``.

    The fit hands its learner the outcome scaled from :data:`Q_BOUNDS` to [0, 1], so the
    regression is returned on that scale.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleMean:
        self.fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        lower, upper = Q_BOUNDS
        mean = law.q_bar(design[:, 0], design[:, 1:], gaussian=True)
        return np.asarray((mean - lower) / (upper - lower))


class OracleHazard(ClassifierMixin, BaseEstimator):
    """A normal location law's true bin hazards on the fit's own edges.

    The pooled-hazard design holds the ``p`` covariates and then the bin index.

    Parameters
    ----------
    edges : numpy.ndarray
        The fit's bin edges.
    p : int
        The number of covariates.
    dose_mean : Callable
        ``dose_mean(w)``, the dose's conditional mean.
    sigma : float
        The dose's conditional SD.
    """

    def __init__(
        self,
        edges: Any = None,
        p: int = 3,
        dose_mean: Callable[[np.ndarray], np.ndarray] = law.dose_mean,
        sigma: float = law.SIGMA,
    ) -> None:
        self.edges = edges
        self.p = p
        self.dose_mean = dose_mean
        self.sigma = sigma

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleHazard:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        edges = np.asarray(self.edges)
        k = design[:, self.p].astype(int)
        mean = self.dose_mean(design[:, : self.p])
        low = np.where(k == 0, -np.inf, edges[k])
        hazard = -np.expm1(
            norm.logsf((edges[k + 1] - mean) / self.sigma) - norm.logsf((low - mean) / self.sigma)
        )
        return np.column_stack([1.0 - hazard, hazard])


def fit_edges(frame: pd.DataFrame) -> np.ndarray:
    """The bin edges the default density reads off ``frame``."""
    return bin_edges(frame["A"].to_numpy(), default_density_bins(len(frame)))


# ------------------------------------------------------------------------------------ the arms


@dataclass(frozen=True)
class Arm:
    """One set of fits.

    Parameters
    ----------
    curve : DoseResponse
        The declaration.
    pairs : tuple of (float, float)
        The ``(bandwidth, dose)`` pairs the study reads.
    n : int
        The sample size.
    draws : int
        The declared replications.
    gated : bool
        Whether the pairs answer to :data:`COVERAGE_FLOOR`.
    law : {"registered", "heavy"}
        The law.
    gaussian : bool
        Whether the outcome is the Gaussian one.
    oracle : bool
        Whether both nuisances are the true ones, else the ``dose-response`` study's learners.
    stratum : int or None
        The stratum of ``V`` the pairs are read in, or ``None`` for an unstratified fit.
    samples : str or None
        The arm whose sample stream this one draws from, or ``None`` for its own.
    """

    curve: DoseResponse
    pairs: tuple[Pair, ...]
    n: int
    draws: int
    gated: bool = False
    law: Literal["registered", "heavy"] = "registered"
    gaussian: bool = False
    oracle: bool = True
    stratum: int | None = None
    samples: str | None = None

    @property
    def covariates(self) -> tuple[str, ...]:
        """The covariate columns of the fit."""
        if self.law == "heavy":
            return HEAVY_COVARIATES
        return registered.COVARIATES if self.stratum is None else registered.STRATA_COVARIATES

    def estimand(self, pair: Pair) -> str:
        """The name the fit reports for ``pair``."""
        suffix = "" if self.stratum is None else f"[V={self.stratum}]"
        return f"{pair_name(*pair)}{suffix}"

    def truth(self, pair: Pair) -> float:
        """The pair's truth."""
        if self.law == "heavy":
            return heavy_smoothed(*pair)
        return law.smoothed(*pair, gaussian=self.gaussian, stratum=self.stratum)

    def sample(self, seed: int) -> pd.DataFrame:
        """One sample of the arm's law."""
        if self.law == "heavy":
            return heavy_sample(self.n, seed)
        return law.sample(self.n, seed, gaussian=self.gaussian)

    def true_nuisances(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """The law's outcome regression and dose density at each row's own dose."""
        a = frame["A"].to_numpy(dtype=float)
        if self.law == "heavy":
            w = frame[list(HEAVY_COVARIATES)].to_numpy(dtype=float)
            return heavy_q_bar(a, w), norm.pdf(a - heavy_dose_mean(w))
        w = frame[list(registered.COVARIATES)].to_numpy(dtype=float)
        return law.q_bar(a, w, gaussian=self.gaussian), law.density(a, w)

    def window(self, pair: Pair, frame: pd.DataFrame) -> np.ndarray:
        """Which rows the pair's kernel loads: its bandwidth, the dose range and the stratum."""
        h, a0 = pair
        a = frame["A"].to_numpy(dtype=float)
        lower, upper = self.curve.support
        inside = (np.abs(a - a0) < h) & (a >= lower) & (a <= upper)
        return inside if self.stratum is None else inside & (frame["V"] == self.stratum).to_numpy()

    def learners(self, frame: pd.DataFrame) -> dict[str, Any]:
        """The arm's outcome regression and hazard classifier for ``frame``."""
        p = len(self.covariates)
        if not self.oracle:
            return {
                "outcome_learner": registered.outcome_learner(gaussian=self.gaussian),
                "treatment_learner": registered.hazard_learner(p),
            }
        edges = fit_edges(frame)
        if self.law == "heavy":
            return {
                "outcome_learner": OracleOutcome(heavy_q_bar),
                "treatment_learner": OracleHazard(edges, p, heavy_dose_mean, 1.0),
            }
        return {
            "outcome_learner": OracleMean() if self.gaussian else OracleOutcome(),
            "treatment_learner": OracleHazard(edges, p),
        }

    def fit(self, frame: pd.DataFrame) -> Any:
        """The arm's one fit of ``frame``."""
        return DoseResponseTMLE(
            self.curve,
            **self.learners(frame),
            fluctuation="linear" if self.gaussian else "logistic",
            q_bounds=Q_BOUNDS if self.gaussian else None,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(self.covariates),
            strata=None if self.stratum is None else ["V"],
        )


def nuisance_errors(arm: Arm, frame: pd.DataFrame) -> tuple[Any, dict[Pair, dict[str, float]]]:
    """The arm's fit of ``frame``, and each pair's RMS nuisance errors over its window.

    ``outcome_error`` is the RMS error of the out-of-fold outcome regression on the outcome's
    scale, and ``log_density_error`` that of the log dose density, both at the observed doses.
    The fit publishes no density, so the errors read the nuisances the engine was handed.
    """
    seen: list[Any] = []
    fit_nuisances = dose_engine.fit_nuisances

    def kept(*args: Any, **kwargs: Any) -> Any:
        seen.append(fit_nuisances(*args, **kwargs))
        return seen[-1]

    with mock.patch.object(dose_engine, "fit_nuisances", kept):
        result = arm.fit(frame)
    (nuisance,) = seen
    regression, density = arm.true_nuisances(frame)
    lower, upper = Q_BOUNDS if arm.gaussian else (0.0, 1.0)
    fitted = lower + (upper - lower) * np.asarray(result.nuisance_record.predictions)
    log_ratio = np.log(nuisance.density.density_at(frame["A"].to_numpy(dtype=float)) / density)
    errors = {}
    for pair in arm.pairs:
        rows = arm.window(pair, frame)
        errors[pair] = {
            "outcome_error": float(np.sqrt(np.mean((fitted - regression)[rows] ** 2))),
            "log_density_error": float(np.sqrt(np.mean(log_ratio[rows] ** 2))),
        }
    return result, errors


BINARY = "binary"
GAUSSIAN = "gaussian"
SIEVE = "sieve"
STRATA = "strata"
HEAVY = "heavy"

ARMS: dict[str, Arm] = {
    BINARY: Arm(CURVE, PAIRS, PRIMARY_N, 32_000, gated=True),
    GAUSSIAN: Arm(CURVE, PAIRS, PRIMARY_N, 8_000, gated=True, gaussian=True),
    SIEVE: Arm(CURVE, PAIRS, PRIMARY_N, 4_000, oracle=False, samples=BINARY),
    STRATA: Arm(
        DoseResponse((0.25,), (1.0,), law.SUPPORT),
        ((1.0, 0.25),),
        STRATA_N,
        4_000,
        oracle=False,
        stratum=1,
    ),
    HEAVY: Arm(
        DoseResponse((3.8,), (0.8, 1.2), HEAVY_SUPPORT),
        HEAVY_PAIRS,
        PRIMARY_N,
        8_000,
        law="heavy",
    ),
}
#: The binary pairs whose Wald interval is a control: the bandwidth-1 ones.
WALD_CONTROL_PAIRS: tuple[Pair, ...] = tuple(pair for pair in PAIRS if pair[0] == 1.0)


def cell_name(arm: str, pair: Pair) -> str:
    """``binary__h1_a0_1`` for the pair ``(1.0, 0.1)`` of ``binary``."""
    h, a0 = (f"{value:g}".replace(".", "_") for value in pair)
    return f"{arm}__h{h}_a{a0}"


#: One family per gated arm, so a red pair of one arm leaves the other's joint verdict alone.
GATED_FAMILIES = {name: f"near_floor_{name}" for name, arm in ARMS.items() if arm.gated}
REPORTED_FAMILY = "near_floor_reported"
WALD_CONTROL = "wald_control"
QUARTER_CONTROL = "quarter_width_control"

GATED_CELLS = tuple(
    cell_name(name, pair) for name, arm in ARMS.items() if arm.gated for pair in arm.pairs
)
CONTROL_CELLS = (
    *(f"{cell_name(BINARY, pair)}__{WALD_CONTROL}" for pair in WALD_CONTROL_PAIRS),
    *(f"{cell}__{QUARTER_CONTROL}" for cell in GATED_CELLS),
)
REPORTED_CELLS = tuple(
    cell_name(name, pair) for name, arm in ARMS.items() if not arm.gated for pair in arm.pairs
)
PROPERTY_CELLS: dict[str, tuple[str, ...]] = {
    **{
        family: tuple(
            cell for cell in (*GATED_CELLS, *CONTROL_CELLS) if cell.startswith(f"{name}__")
        )
        for name, family in GATED_FAMILIES.items()
    },
    REPORTED_FAMILY: REPORTED_CELLS,
}

#: The pilot's counts per gated cell: draws, shipped-interval hits, Wald hits.
PILOT: dict[str, tuple[int, int, int]] = {
    "binary__h1_a0_1": (60_000, 57_013, 56_041),
    "binary__h1_a4_9": (60_000, 56_810, 56_113),
    "binary__h0_5_a0_25": (60_000, 57_111, 56_283),
    "binary__h0_5_a4_75": (60_000, 56_965, 56_320),
    "gaussian__h1_a0_1": (30_000, 28_708, 28_276),
    "gaussian__h1_a4_9": (30_000, 28_741, 28_329),
    "gaussian__h0_5_a0_25": (30_000, 28_715, 28_325),
    "gaussian__h0_5_a4_75": (30_000, 28_707, 28_380),
}


def reading(
    gate: bool,
    alarm: bool,
    *,
    within: bool = True,
    void: bool = False,
    licensed: bool = True,
    gaussian: bool = False,
) -> str:
    """The declared reading of a gated pair.

    Parameters
    ----------
    gate : bool
        Whether the pair passes :data:`COVERAGE_FLOOR`.
    alarm : bool
        Whether its upper end lies below :data:`ALARM`.
    within : bool
        Whether the pair lost no more fits than :data:`FAILURE_BOUND`.
    void : bool
        Whether a quarter-width control of any arm is red, which voids the run.
    licensed : bool
        Whether every Wald control of the arm is green.
    gaussian : bool
        Whether the pair is a Gaussian one, which has no defect to repair.

    Returns
    -------
    str
        The reading.
    """
    if void:
        return "void"
    if not within:
        return "too many lost fits"
    if not gate:
        return "below the floor" if gaussian else "not repaired"
    if not licensed:
        return "not licensed"
    if alarm:
        return "above the floor, still below nominal"
    return "above the floor" if gaussian else "repaired"


SCENARIOS = {BINARY: tuple(ARMS[BINARY].estimand(pair) for pair in PAIRS)}
TRUTH = {BINARY: {ARMS[BINARY].estimand(pair): ARMS[BINARY].truth(pair) for pair in PAIRS}}
#: The descriptive artifact: every arm's pairs, one row each.
INTERVALS = "near-floor-intervals.csv"

STUDY = StudyRecord(
    name="dose-response pair interval near the support floor",
    slug="dose-response-near-floor",
    artifacts=ROOT / "tests" / "canonical" / "dose_response_near_floor",
    document="docs/technical-reference/method-evidence/dose-response-near-floor.md",
    anchor="dose-response-pair-interval-near-the-support-floor",
    scenarios=dict(SCENARIOS),
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-dose-response-near-floor",
    reference=None,
    failure_bound={"cleverly-dose-response-near-floor": FAILURE_BOUND},
    modules=(
        "tests/studies/dose_response.py",
        "tests/studies/dose_response_law.py",
        "tests/studies/dose_response_near_floor.py",
        "tests/studies/dose_response_near_floor_properties.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.dose_response_near_floor",
    properties_module="tests.studies.dose_response_near_floor_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(INTERVALS,),
)

CONFIGURATION = {
    "construction": "CV-TMLE of the kernel-smoothed curve, skew-widened t interval per pair",
    "kernel": "epanechnikov",
    "nodes_per_piece": 8,
    "n_folds": 5,
    "density_bins": "default: max(20, ceil(2 n^(1/3)))",
    "coverage_floor": COVERAGE_FLOOR,
    "control_ceiling": CONTROL_CEILING,
    "alarm": ALARM,
    "arms": {
        name: {
            "doses": list(arm.curve.doses),
            "bandwidths": list(arm.curve.bandwidths),
            "support": list(arm.curve.support),
            "pairs_read": [list(pair) for pair in arm.pairs],
            "n": arm.n,
            "draws": arm.draws,
            "gated": arm.gated,
            "law": arm.law,
            "outcome": "gaussian" if arm.gaussian else "binary",
            "fluctuation": "linear" if arm.gaussian else "logistic",
            "q_bounds": list(Q_BOUNDS) if arm.gaussian else None,
            "nuisances": "true" if arm.oracle else "the dose-response study's learners",
            "stratum": arm.stratum,
            "samples": arm.samples or name,
        }
        for name, arm in ARMS.items()
    },
    "initial_estimate": "the untargeted plug-in of the same cross-fitted regression",
    "variance_method": "ic",
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return law.sample(n, seed), dict(TRUTH[scenario])


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def result_rows(
    result: Any,
    truth: Mapping[str, float],
    scenario: str,
    replicate: int,
    initial: Mapping[str, float],
    n: int,
) -> list[dict[str, Any]]:
    """One row per read pair, on the identity scale."""
    rows = []
    for name in SCENARIOS[scenario]:
        estimate = result[name]
        std_error, low, high = reported_inference(estimate)
        reference = float(truth[name])
        rows.append(
            {
                "implementation": STUDY.implementation,
                "scenario": scenario,
                "replicate": replicate,
                "n": n,
                "estimand": name,
                "truth": reference,
                "estimate": float(estimate.psi),
                "inference_estimate": float(estimate.psi),
                "std_error": std_error,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "identity",
                "covered": int(low <= reference <= high),
                "initial_estimate": float(initial[name]),
            }
        )
    return rows


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, n = key
    frame, truth = drawn
    result, initial = registered.with_initials(lambda: ARMS[scenario].fit(frame), (0.0, 1.0))
    return result_rows(result, truth, scenario, replicate, initial, n)


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Every primary row.  No sample is kept."""
    outcomes = replication.fit_primary(
        [(scenario, replicate, n) for scenario in SCENARIOS for replicate in range(replicates)],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for result in outcomes.kept for row in result])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])
