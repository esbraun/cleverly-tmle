r"""Evidence for SNMM intervals near the information floor (``snmm-near-floor``, audit row X231).

The subject is the reported interval of :class:`~cleverly.longitudinal.StructuralNestedMean` where a
coefficient rests on a few rows. Its influence curves carry the leverage correction
:math:`(I - M_i)^{-1/2}` of ``docs/technical-reference/structural-dynamic-effects.md``. The study
asks whether the 95% interval covers 0.95 there, with a gate narrow enough that the uncorrected
curve, which covers about 0.93, fails it.

**Fits.** One split of five folds, a Gaussian outcome and ``GLM`` nuisances unless stated. A *kept
fit* is a fit that returns on a draw inside its cell's class. Replicate ``r`` of a cell draws attempts
``0, 1, ...`` from its own stream until one is kept (:func:`kept_fit`), so the kept fits are
independent draws from the law given that the fit returns, and their number is fixed in advance.
Coverage is conditional on that event, and ``attempts.csv`` publishes what it leaves out.

===============  ==============================================================  ======  =========
cell             law                                                             n       kept fits
===============  ==============================================================  ======  =========
``rare0``        the audit's in-class law: A2 = 0 rare where A1 = 1, K >= 6      2,000   60,000
``rare1``        its mirror: A2 = 1 rare where A1 = 1, K >= 6                    2,000   60,000
``r04b``         the X165-F10 law: normal W, a logistic A2 with a shift, K >= 6  2,000   60,000
``dense``        the in-class law with A2 balanced everywhere                    2,000   20,000
bands, GLM       the six laws of the cell-floor study, information in [5, 10)    500     10,000
                                                                                 2,000   each;
                                                                                         ``balanced``
                                                                                         40,000
bands, spline    the same twelve on the same draws, additive spline learners     both    2,400 each
``weighted``     ``rare0`` with lognormal weights                                2,000   10,000
``clustered_*``  ``rare0`` in 200 clusters with a shared outcome intercept,      2,000   10,000
                 equal and unequal                                                       each
===============  ==============================================================  ======  =========

K is the number of rows with A1 = 1 at the rare level. The three rare laws fix it first, from its
binomial distribution given K >= 6, and then draw the rows.

**Gates** (:func:`gate_table`, published as ``gates.csv``). They were fixed in the plan before the
second pilot ran.

* *coverage*: the exact 99% interval lies inside :data:`COVERAGE_BANDS`, which is [0.94, 0.97] for the
  two targets of each rare law, [0.935, 0.965] for the four targets of ``dense``, and the cell-floor
  study's [0.92, 0.98] for the GLM bands.
* *se_ratio*: the 99% bootstrap interval of the root-mean-square SE over the SD of the estimate lies
  inside :data:`SE_RATIO_BAND`, for the same cells. The mean SE would read low on a calibrated thin
  cell, because the square root of a variance on 5 degrees of freedom averages 0.952 of its scale.
* *mutation*: on the same fits, the interval of the uncorrected curve fails the coverage gate of each
  rare target. Its coverage interval must also lie wholly below 0.95 and its point below the
  corrected coverage, so an arm that covers too much, or a study too small to tell, does not pass.
* *width* and *silence*: on ``dense`` the corrected interval is less than 0.5% wider than the
  uncorrected one on average, and no fit warns of a thin cell.
* *refusals*: at most :data:`UNCLASSIFIED_LIMIT` of a gated cell's attempts refuse for a reason
  :func:`refusal_kind` does not name.

Everything else is reported with no verdict: the other estimates of each cell, the spline bands, and
the weighted and clustered cells. A spline band is an adaptive arm, and no cell gates a learner. It
draws the samples of its GLM band, attempt for attempt, and both write the error of their treatment
probabilities against the law (``treatment_rmse``, and ``thin_rmse`` on the rows of the thin cell), so a
difference between the two arms can be set beside the learner's error. The weighted and clustered cells
support the limits of the weighted and clustered support rows; nothing here claims nominal coverage for
them.

**Size.** The two excluded pilots pool to coverage 0.9482 to 0.9498 on the six rare targets, and
60,000 kept fits per rare law is the least the plan allows. The bands are projected from the
cell-floor study's committed draws, with the widening of the correction and the change from ten
folds to five measured on 3,840 smoke fits. On those values every coverage and SE-ratio gate passes
together with probability above 0.999, and 0.98 once the error of the projected band ratios is
averaged in (about 0.90 with the error of the pilots' coverages as well, most of it from the 4,000
pilot fits of ``dense``). ``balanced`` sets its own size: both its levels are thin, so the
correction widens by 1.03 there and not by 1.08, and its projected SE ratio is 0.975 at n = 500 and
0.961 at n = 2,000. An interval that covers 0.937 passes one rare target with probability below 1e-6
(``tests/unit/test_snmm_near_floor_design.py``).

**Red reading,** declared before the run. A red coverage gate with a green SE ratio points at the
reference degrees of freedom or the skew term. A red SE ratio points at the correction or at
nuisance error; ``balanced`` at n = 2,000 is the likeliest one, because its projected ratio of 0.961
is nearest the band's edge of 0.93. A red mutation gate means the study cannot see the defect it was
built for. Neither moves a band, a size, a law or a seed, and no rerun buys a pass.

**Truths.** The blips and the regimen contrast are exact under each law. The event K >= 6 and the
information band are functions of the treatments and the history, so they leave the node-2 blips
exactly unchanged. They can move the first blip where A2 depends on L2: under ``r04b`` it and the
ungated contrast move by -0.003, below 1% and about 4% of the standard deviations of those
estimates. The levels are the unconditional law's. Conditioning moves the mean of W a little, so the
level rows read against a slightly shifted target and state no verdict.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom

from cleverly.exceptions import CleverlyError
from cleverly.inference.influence import influence_variance
from cleverly.longitudinal import StructuralNestedMean
from tests.parallel import STUDY_JOBS
from tests.studies import snmm_cell_floor as floor
from tests.studies.evidence import replication
from tests.studies.evidence.inference import (
    Interval,
    clopper_pearson,
    once_per_input,
    percentile_interval,
)
from tests.studies.evidence.properties import bootstrap_index_blocks
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference, reported_pvalue
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SEED: Final[int] = 2026122231
RESAMPLING_SEED: Final[int] = 2026122232
#: The root of the property draws; :func:`sample_rng` spawns every attempt from it.
PROPERTY_SEED: Final[int] = 2026122233
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122234

SUBJECT: Final[str] = "cleverly-snmm-near-floor"
FAMILY: Final[str] = "near_floor_calibration"
N_FOLDS: Final[int] = 5
N: Final[int] = 2_000

# ---- the laws ------------------------------------------------------------------------------------

#: The least rows at the rare level of a rare law.
LEAST_ROWS: Final[int] = 6
#: P(A2 rare | A1 = 1) is twice this in the in-class laws, so K has mean 1.03 at n = 2,000.
RARE_HALF: Final[float] = 0.0005141505829491666
#: P(A1 = 1, A2 = 0) under ``r04b``.
R04B_MASS: Final[float] = 0.000514150583
#: The SD of the log weights, and of the clusters' shared outcome intercept.
LOG_WEIGHT_SD: Final[float] = 0.5
CLUSTER_SD: Final[float] = 0.5
#: Rows per cluster, 200 clusters in each design.
CLUSTER_SIZES: Final[Mapping[str, tuple[int, ...]]] = {
    "clustered_equal": (10,) * 200,
    "clustered_unequal": (30,) * 40 + (5,) * 160,
}

#: Short names of the estimates of the two-node laws, and their truths.
ESTIMATES: Final[Mapping[str, str]] = {
    "first": "blip[A1:1:intercept]",
    "second": "blip[A2:1:intercept]",
    "modifier": "blip[A2:1:A1]",
    "contrast": "ate_regimen[a vs n]",
    "level_n": "ey_reference",
    "level_a": "ey_regimen[a]",
}
TARGETS: Final[tuple[str, ...]] = ("first", "second", "modifier", "contrast")
_BLIPS: Final[Mapping[str, float]] = {"first": 2.0, "second": 0.5, "modifier": 0.7, "contrast": 3.2}


def _states() -> np.ndarray:
    return np.array([(w, a, b) for w in (0, 1) for a in (0, 1) for b in (0, 1)])


def _state_mass(later_treated: float) -> np.ndarray:
    """P(W, A1, A2) of the in-class law, with ``later_treated`` = P(A2 = 1 | A1 = 1)."""
    w, a, b = _states().T
    treated = 0.25 + 0.5 * w
    later = np.where(a == 1, later_treated, 0.5)
    return np.asarray(
        0.5 * np.where(a == 1, treated, 1 - treated) * np.where(b == 1, later, 1 - later)
    )


def rare_mass(law: str) -> float:
    """The probability that a row has A1 = 1 at the rare level of A2."""
    return R04B_MASS if law == "r04b" else RARE_HALF


def _rare_rows(rng: np.random.Generator, mass: float) -> int:
    """K: Binomial(N, mass) given at least :data:`LEAST_ROWS`, by inversion."""
    below = binom.cdf(LEAST_ROWS - 1, N, mass)
    return max(int(binom.ppf(rng.uniform(below, 1.0), N, mass)), LEAST_ROWS)


def _outcome(
    w: np.ndarray, a: np.ndarray, l2: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    y = w + l2 + a + (0.5 + 0.7 * a) * b + rng.normal(size=len(w))
    return pd.DataFrame({"W": w, "A1": a.astype(int), "L2": l2, "A2": b.astype(int), "Y": y})


def _in_class(rng: np.random.Generator, rare: int | None) -> pd.DataFrame:
    """The audit's in-class law; ``rare`` is the rare level of A2 at A1 = 1, ``None`` for dense."""
    states = _states()
    if rare is None:
        chosen = rng.choice(8, N, p=_state_mass(0.5))
    else:
        mass = _state_mass(1 - 2 * RARE_HALF if rare == 0 else 2 * RARE_HALF)
        hit = (states[:, 1] == 1) & (states[:, 2] == rare)
        k = _rare_rows(rng, float(mass[hit].sum()))
        chosen = rng.permutation(
            np.r_[
                rng.choice(8, k, p=mass * hit / mass[hit].sum()),
                rng.choice(8, N - k, p=mass * ~hit / mass[~hit].sum()),
            ]
        )
    w, a, b = states[chosen].T
    return _outcome(w, a, w + a + rng.normal(size=N), b, rng)


def _r04b(rng: np.random.Generator) -> pd.DataFrame:
    """The X165-F10 law given K: rejection draws, split by the rare cell and recombined."""
    k = _rare_rows(rng, R04B_MASS)
    hits: list[np.ndarray] = []
    rest: list[np.ndarray] = []
    while sum(map(len, hits)) < k:
        m = 20_000
        w = rng.normal(size=m)
        a = (rng.uniform(size=m) < expit(w)).astype(float)
        l2 = w + a + rng.normal(size=m)
        b = (rng.uniform(size=m) < expit(0.5 * l2 + 6.4 * a)).astype(float)
        rare, x = (a == 1) & (b == 0), np.c_[w, a, l2, b]
        hits.append(x[rare])
        if not rest:
            rest.append(x[~rare][:N])
    x = rng.permutation(np.r_[np.vstack(hits)[:k], rest[0][: N - k]])
    w, a, l2, b = x.T
    return _outcome(w, a, l2, b, rng)


def _weighted(rng: np.random.Generator) -> pd.DataFrame:
    frame = _in_class(rng, 0)
    frame["weight"] = rng.lognormal(0.0, LOG_WEIGHT_SD, N)
    return frame


def _clustered(rng: np.random.Generator, design: str) -> pd.DataFrame:
    """``rare0`` with rows assigned to clusters at random and a shared intercept in Y."""
    frame = _in_class(rng, 0)
    sizes = CLUSTER_SIZES[design]
    codes = np.repeat(np.arange(len(sizes)), sizes)
    frame["id"] = codes
    frame["Y"] += CLUSTER_SD * rng.normal(size=len(sizes))[codes]
    return frame


#: The tuning value of each (law, n) at the band [5, 10), as the cell-floor study tuned it
#: (``tests/canonical/snmm_cell_floor/tune/tuning.csv``; the design test compares them).
BAND: Final[floor.Band] = floor.Band(5.0)
BAND_TUNING: Final[Mapping[tuple[str, int], float]] = {
    ("r04", 500): -4.5,
    ("complement", 500): 3.9,
    ("three_level", 500): -3.3,
    ("product", 500): -3.6,
    ("additive", 500): -2.4,
    ("balanced", 500): 30.0,
    ("r04", 2_000): -5.8,
    ("complement", 2_000): 5.4,
    ("three_level", 2_000): -5.0,
    ("product", 2_000): -5.2,
    ("additive", 2_000): -4.0,
    ("balanced", 2_000): 30.0,
}

# ---- the cells -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """One fit set.

    Parameters
    ----------
    name : str
        The cell.
    law : str
        A law of this module, or a law of the cell-floor study for a band.
    kind : {"rare", "dense", "band", "reported"}
        What the cell is for.
    n : int
        The sample size.
    kept : int
        Its kept fits.
    learner : str
        ``glm`` or ``spline``.
    gated : tuple of str
        The estimates whose coverage and SE ratio are gated.
    mutated : tuple of str
        The estimates also read on the uncorrected curve.
    code : int
        Its seed key. A spline band has the key of its GLM band, so the two arms share their draws.
    """

    name: str
    law: str
    kind: str
    n: int
    kept: int
    learner: str
    gated: tuple[str, ...]
    mutated: tuple[str, ...]
    code: int

    @property
    def estimates(self) -> tuple[str, ...]:
        """Every estimate the cell reports."""
        return ("target",) if self.kind == "band" else tuple(ESTIMATES)

    def replicates(self, estimate: str) -> int:
        """Kept fits that report ``estimate``: an ungated one reads the first :data:`REPORTED`."""
        read = {*self.gated, *self.mutated}
        return self.kept if estimate in read or self.kind == "band" else min(self.kept, REPORTED)


RARE_KEPT: Final[int] = 60_000
DENSE_KEPT: Final[int] = 20_000
BAND_KEPT: Final[int] = 10_000
#: The GLM bands of ``balanced``, whose projected SE ratio is nearest the edge of its band.
BALANCED_KEPT: Final[int] = 40_000
SPLINE_KEPT: Final[int] = 2_400
REPORTED: Final[int] = 10_000


def _cells() -> dict[str, Cell]:
    early, late = ("first", "modifier"), ("modifier", "contrast")
    cells = [
        Cell("rare0", "rare0", "rare", N, RARE_KEPT, "glm", early, early, 1),
        Cell("rare1", "rare1", "rare", N, RARE_KEPT, "glm", late, late, 2),
        Cell("r04b", "r04b", "rare", N, RARE_KEPT, "glm", early, early, 3),
        Cell("dense", "dense", "dense", N, DENSE_KEPT, "glm", TARGETS, TARGETS, 4),
        Cell("weighted", "weighted", "reported", N, REPORTED, "glm", (), early, 5),
        Cell("clustered_equal", "clustered_equal", "reported", N, REPORTED, "glm", (), early, 6),
        Cell(
            "clustered_unequal", "clustered_unequal", "reported", N, REPORTED, "glm", (), early, 7
        ),
    ]
    for learner in ("glm", "spline"):
        for index, (law, n) in enumerate(BAND_TUNING):
            kept = BALANCED_KEPT if law == "balanced" else BAND_KEPT
            cells.append(
                Cell(
                    f"band_{law}_n{n}_{learner}",
                    law,
                    "band",
                    n,
                    kept if learner == "glm" else SPLINE_KEPT,
                    learner,
                    ("target",) if learner == "glm" else (),
                    ("target",),
                    10 + index,
                )
            )
    return {cell.name: cell for cell in cells}


CELLS: Final[Mapping[str, Cell]] = _cells()

COVERAGE_BANDS: Final[Mapping[str, tuple[float, float]]] = {
    "rare": (0.94, 0.97),
    "dense": (0.935, 0.965),
    "band": floor.MARGINS.calibration_coverage,
}
SE_RATIO_BAND: Final[tuple[float, float]] = (0.93, 1.07)
NOMINAL: Final[float] = 0.95
WIDTH_LIMIT: Final[float] = 1.005
UNCLASSIFIED_LIMIT: Final[float] = 0.01

#: The two readings of a fit: the shipped curve and the deliberate mutation.
SHIPPED: Final[str] = "corrected"
MUTATION: Final[str] = "uncorrected"


def property_cell(cell: str, estimate: str, reading: str = SHIPPED) -> str:
    """The published name of one reading of one estimate."""
    return f"{cell}__{estimate}__{reading}"


def readings_of(cell: Cell) -> tuple[tuple[str, str], ...]:
    """The ``(estimate, reading)`` pairs of a cell, in published order."""
    return (
        *((name, SHIPPED) for name in cell.estimates),
        *((name, MUTATION) for name in cell.mutated),
    )


def role_of(cell: Cell, estimate: str, reading: str) -> str:
    """``positive`` for a gated row, ``control`` for a gated mutation, else ``diagnostic``."""
    if estimate in cell.gated:
        if reading == SHIPPED:
            return "positive"
        if cell.kind == "rare":
            return "control"
    return "diagnostic"


PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        property_cell(cell.name, *reading)
        for cell in CELLS.values()
        for reading in readings_of(cell)
    )
}

# ---- one kept fit --------------------------------------------------------------------------------

#: The refusals a study of thin cells expects, by the text that names each one.
REFUSALS: Final[Mapping[str, tuple[str, ...]]] = {
    "floor": ("rows' worth of information",),
    "training_fold": ("the training rows of fold",),
    "missing_level": ("positivity fails",),
    "separation": (
        "the information matrix is singular",
        "a fitted probability is within",
        "the binomial fit did not converge",
    ),
}
#: Every reason an attempt is not kept. ``outside`` is a band draw whose information left the band
#: (not a refusal: no fit runs), and ``withheld`` a fit that returns without an interval.
LOST: Final[tuple[str, ...]] = ("outside", *REFUSALS, "unclassified", "withheld")
#: Attempts after which a replicate stops the run. ``rare1`` keeps about 39% of its attempts.
MAX_ATTEMPTS: Final[int] = 400


def refusal_kind(error: CleverlyError) -> str:
    """The kind of a refusal, from its message; ``unclassified`` when no entry names it."""
    text = str(error)
    for kind, phrases in REFUSALS.items():
        if any(phrase in text for phrase in phrases):
            return kind
    return "unclassified"


def sample_rng(cell: str, replicate: int, attempt: int, root: int = PROPERTY_SEED) -> Any:
    """The generator of one attempt: a function of its key alone, 128 bits wide."""
    sequence = np.random.SeedSequence(
        entropy=root, spawn_key=(CELLS[cell].code, replicate, attempt)
    )
    return np.random.default_rng(sequence)


def draw(cell: Cell, rng: np.random.Generator) -> pd.DataFrame:
    """One sample of the cell's law."""
    if cell.kind == "band":
        frame = floor.LAWS[cell.law].draw(cell.n, BAND_TUNING[cell.law, cell.n], rng)
        return floor.discrete(frame)
    if cell.law in ("rare0", "rare1", "dense"):
        return _in_class(rng, {"rare0": 0, "rare1": 1, "dense": None}[cell.law])
    if cell.law == "r04b":
        return _r04b(rng)
    return _weighted(rng) if cell.law == "weighted" else _clustered(rng, cell.law)


def truths(cell: Cell) -> dict[str, float]:
    """The truth of each estimate the cell reports."""
    if cell.kind == "band":
        return {"target": floor.LAWS[cell.law].truth}
    # E[W] is 1/2 in class and 0 under r04b; Y(a, a) = 2 W + 3.2 a in mean given W.
    base = 0.0 if cell.law == "r04b" else 1.0
    return {**_BLIPS, "level_n": base, "level_a": base + 3.2}


def fit(cell: Cell, frame: pd.DataFrame, random_state: int) -> Any:
    """The declared fit of ``cell``, with its warnings raised to the caller."""
    if cell.kind == "band":
        spec = floor.LAWS[cell.law]
        regimens, reference, features = spec.regimens, spec.reference, spec.blip_features
        columns, extra = spec.columns(), dict(spec.fit_kwargs)
    else:
        regimens, reference = {"a": 1, "n": 0}, "n"
        features = {1: [], 2: ["A1"]}
        columns = {
            "outcome": "Y",
            "treatment": ["A1", "A2"],
            "baseline": ["W"],
            "time_varying": [[], ["L2"]],
        }
        extra = {name: name for name in ("id",) if name in frame}
        extra |= {"weights": "weight"} if "weight" in frame else {}
    model = StructuralNestedMean(
        None if regimens is None else dict(regimens),
        reference=reference,
        blip_features=dict(features),
        n_folds=N_FOLDS,
        random_state=random_state,
        simultaneous=False,
        **floor.learners(cell.learner),
    )
    return model.fit(frame, family="gaussian", **columns, **extra)


def estimate_names(cell: Cell) -> dict[str, str]:
    """The library's name of each estimate the cell reports."""
    if cell.kind == "band":
        return {"target": floor.LAWS[cell.law].target}
    return dict(ESTIMATES)


def uncorrected(result: Any, name: str, frame: pd.DataFrame) -> Any:
    """The estimate ``name`` on its first-order curve: the deliberate mutation.

    The curve, its variance and its reference change and nothing else. The degrees of freedom and the
    skew term are read off the uncorrected curve by the same code, so ``deciding_df``, the count of
    the rows that decide the corrected estimate, is dropped: a wider t would hide the missing
    correction. The declared run predates that count on unclustered fits, so it is the same control.
    A clustered fit keeps the clustered variance, on the shares of its rows.
    """
    pure = result.repeats[0].pure_curves
    if name in pure:
        curve = pure[name]
    else:
        blips = [key for key in result.estimates if key.startswith("blip[")]
        curve = result.psi_curve[:, blips.index(name)]
    plain = dataclasses.replace(result[name], deciding_df=None)
    return rebuilt(plain, np.asarray(curve, dtype=float), frame)


def rebuilt(estimate: Any, curve: np.ndarray, frame: pd.DataFrame) -> Any:
    """``estimate`` on another influence curve, by the library's own variance."""
    cluster = frame["id"].to_numpy() if "id" in frame else None
    return dataclasses.replace(
        estimate, influence_curve=curve, variance=float(influence_variance(curve, cluster))
    )


@dataclass(frozen=True)
class Kept:
    """One kept fit: its readings, its attempts and what they were lost to."""

    readings: Mapping[tuple[str, str], Mapping[str, float]]
    k: float
    warned: bool
    attempts: int
    lost: Mapping[str, int]
    treatment_rmse: float
    thin_rmse: float


def _information(cell: Cell, frame: pd.DataFrame) -> float:
    """K for a rare law, the least-informed contrast's information for a band, NaN for dense."""
    if cell.kind == "band":
        return floor.information(cell.law, frame)
    if cell.kind == "dense":
        return math.nan
    rare = 1 if cell.law == "rare1" else 0
    return float(((frame["A1"] == 1) & (frame["A2"] == rare)).sum())


def treatment_law(law: str, c: float, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The true P(A2 = l | H) of each level l > 0 in a band law, and the rows of its thin cell."""
    a1, half = frame["A1"].to_numpy(float), 0.5 * frame["L2"].to_numpy(float)
    if law == "three_level":
        weight = np.exp(np.column_stack([np.full(len(half), c), half, np.zeros(len(half))]))
        probability = weight[:, 1:] / weight.sum(axis=1, keepdims=True)
        return probability, np.ones(len(half), dtype=bool)
    thin = {
        "r04": lambda: a1,
        "complement": lambda: 1.0 - a1,
        "product": lambda: frame["A1V"].to_numpy(float),
        "additive": lambda: frame["V"].to_numpy(float),
        "balanced": lambda: frame["A1V"].to_numpy(float),
    }[law]()
    treated = expit(half + (-0.7 if law == "balanced" else c) * thin)
    return treated[:, None], thin == 1.0


def treatment_error(cell: Cell, frame: pd.DataFrame, result: Any) -> tuple[float, float]:
    """The root-mean-square error of the out-of-fold P(A2 | H), over all rows and the thin cell's.

    NaN outside the bands, where the GLM is the law's own model.
    """
    if cell.kind != "band":
        return math.nan, math.nan
    truth, thin = treatment_law(cell.law, BAND_TUNING[cell.law, cell.n], frame)
    fitted = np.asarray(result.repeats[0].structural_diagnostics.class_probabilities[-1])
    if fitted.shape != truth.shape:
        raise AssertionError(f"{cell.name}: probabilities {fitted.shape}, not {truth.shape}")
    error = np.mean((fitted - truth) ** 2, axis=1)
    return float(np.sqrt(error.mean())), float(np.sqrt(error[thin].mean()))


def _reading(estimate: Any) -> dict[str, float]:
    std_error, low, high = reported_inference(estimate)
    return {
        "estimate": float(estimate.psi),
        "std_error": std_error,
        "low": low,
        "high": high,
        "pvalue": reported_pvalue(estimate),
    }


def kept_fit(cell: Cell, rngs: Any) -> Kept:
    """The first attempt that is kept, with a count of the attempts lost before it.

    Parameters
    ----------
    cell : Cell
        The fit set.
    rngs : Callable
        ``rngs(attempt)`` is the generator of that attempt.

    Raises
    ------
    AssertionError
        After :data:`MAX_ATTEMPTS`, which stops the run.
    """
    names = estimate_names(cell)
    lost = dict.fromkeys(LOST, 0)
    for attempt in range(MAX_ATTEMPTS):
        rng = rngs(attempt)
        frame = draw(cell, rng)
        k = _information(cell, frame)
        if cell.kind == "band" and not BAND.contains(k):
            lost["outside"] += 1
            continue
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = fit(cell, frame, int(rng.integers(2**31)))
        except CleverlyError as error:
            lost[refusal_kind(error)] += 1
            continue
        readings = {(short, SHIPPED): _reading(result[name]) for short, name in names.items()}
        shown = [result[name].supplies_inference for name in names.values()]
        finite = all(
            math.isfinite(value[key]) for value in readings.values() for key in ("low", "high")
        )
        if not (all(shown) and finite and all(v["std_error"] > 0 for v in readings.values())):
            lost["withheld"] += 1
            continue
        for short in cell.mutated:
            readings[short, MUTATION] = _reading(uncorrected(result, names[short], frame))
        warned = any("worth of information" in str(entry.message) for entry in caught)
        error = treatment_error(cell, frame, result)
        return Kept(readings, k, warned, attempt + 1, lost, *error)
    raise AssertionError(f"{cell.name}: no attempt of {MAX_ATTEMPTS} was kept; lost {lost}")


# ---- the gates and the readings ------------------------------------------------------------------


def rms_ratio(estimate: np.ndarray, std_error: np.ndarray) -> float:
    """The root-mean-square SE over the SD of the estimate."""
    return float(np.sqrt(np.mean(std_error**2)) / np.std(estimate, ddof=1))


def rms_ratio_interval(estimate: np.ndarray, std_error: np.ndarray, *, seed: int) -> Interval:
    """The percentile bootstrap interval of :func:`rms_ratio`, resampling fits."""
    replicates, level = STUDY.margins.bootstrap_replicates, STUDY.margins.confidence_level

    def interval() -> Interval:
        centred, squared = estimate - estimate.mean(), std_error**2
        second = centred**2
        size = len(centred)
        draws = []
        rng = np.random.default_rng(seed)
        for index in bootstrap_index_blocks(size, 3, replicates=replicates, rng=rng):
            mean = np.take(centred, index).mean(axis=1)
            spread = (np.take(second, index).mean(axis=1) - mean**2) * size / (size - 1)
            draws.append(np.sqrt(np.take(squared, index).mean(axis=1) / spread))
        return percentile_interval(np.concatenate(draws), confidence_level=level)

    settings = (replicates, level, seed)
    return once_per_input("RMS SE ratio", [estimate, std_error], settings, interval)


GATE_COLUMNS: Final[tuple[str, ...]] = (
    "gate", "cell", "value", "ci_lower", "ci_upper", "limit_low", "limit_high", "passed",
)  # fmt: skip


def _split(cell: str) -> tuple[Cell, str, str]:
    name, estimate, reading = cell.split("__")
    return CELLS[name], estimate, reading


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every declared gate on the property rows: one row per gate and property cell.

    Parameters
    ----------
    rows : pandas.DataFrame
        The property rows, with the side columns of the properties module.

    Returns
    -------
    pandas.DataFrame
        :data:`GATE_COLUMNS`. ``cell`` is the property cell the gate decides.
    """
    level = STUDY.margins.confidence_level
    groups = dict(tuple(rows.groupby("cell", sort=False)))
    out: list[tuple[Any, ...]] = []

    def coverage(name: str) -> tuple[float, Interval]:
        hits = groups[name]["covered"].to_numpy()
        interval = clopper_pearson(int(hits.sum()), len(hits), confidence_level=level)
        return float(hits.mean()), interval

    for name, group in groups.items():
        cell, estimate, reading = _split(str(name))
        role = role_of(cell, estimate, reading)
        if role == "diagnostic":
            continue
        low, high = COVERAGE_BANDS[cell.kind]
        value, interval = coverage(str(name))
        if role == "control":
            shipped, _ = coverage(property_cell(cell.name, estimate))
            passed = not interval.within(low, high) and interval.high < NOMINAL and value < shipped
            out.append(("mutation", name, value, interval.low, interval.high, low, high, passed))
            continue
        passed = interval.within(low, high)
        out.append(("coverage", name, value, interval.low, interval.high, low, high, passed))
        psi, se = group["estimate"].to_numpy(float), group["std_error"].to_numpy(float)
        ratio = rms_ratio_interval(psi, se, seed=stream_seed(STUDY, "rms_ratio", str(name)))
        out.append(
            ("se_ratio", name, rms_ratio(psi, se), ratio.low, ratio.high, *SE_RATIO_BAND,
             ratio.within(*SE_RATIO_BAND))
        )  # fmt: skip
        attempts = float(group["fit_attempts"].sum() - group["lost_outside"].sum())
        share = float(group["lost_unclassified"].sum()) / attempts
        out.append(
            ("refusals", name, share, math.nan, math.nan, math.nan, UNCLASSIFIED_LIMIT,
             share <= UNCLASSIFIED_LIMIT)
        )  # fmt: skip
        if cell.kind == "dense":
            plain = groups[property_cell(cell.name, estimate, MUTATION)]
            pair = group[["replicate", "width"]].merge(
                plain[["replicate", "width"]], on="replicate", suffixes=("", "_plain")
            )
            width = float((pair["width"] / pair["width_plain"]).mean())
            out.append(
                ("width", name, width, math.nan, math.nan, math.nan, WIDTH_LIMIT,
                 width < WIDTH_LIMIT)
            )  # fmt: skip
            warned = float(group["warned"].mean())
            out.append(("silence", name, warned, math.nan, math.nan, math.nan, 0.0, warned == 0.0))
    return pd.DataFrame(out, columns=list(GATE_COLUMNS))


def attempt_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What each fit set's coverage leaves out, one row per fit set.

    ``share_<reason>`` is over the attempts that were fitted, ``outside`` excepted, which is over
    all draws, and ``warned``, which is over the kept fits; each ``se_`` column is the binomial Monte
    Carlo error of its share, and ``se_information`` that of the mean. ``in_class`` is the
    exact chance that an unconditioned sample of a rare law has K >= 6, so ``in_class * share_kept``
    is the chance that such a sample is in class and returns.
    """
    out = []
    for cell in CELLS.values():
        widest = max(readings_of(cell), key=lambda pair: cell.replicates(pair[0]))
        group = rows.loc[rows["cell"] == property_cell(cell.name, *widest)]
        if group.empty:
            raise RuntimeError(f"no rows for {cell.name}")
        kept, draws = len(group), int(group["fit_attempts"].sum())
        fitted = draws - int(group["lost_outside"].sum())
        record: dict[str, Any] = {
            "cell": cell.name,
            "kept": kept,
            "draws": draws,
            "fitted": fitted,
        }

        def add(name: str, count: float, total: int, record: dict[str, Any] = record) -> None:
            value = count / total
            record[f"share_{name}"] = value
            record[f"se_{name}"] = math.sqrt(value * (1 - value) / total)

        add("kept", kept, fitted)
        for reason in LOST:
            add(
                reason, int(group[f"lost_{reason}"].sum()), draws if reason == "outside" else fitted
            )
        add("warned", int(group["warned"].sum()), kept)
        information = group["information"]
        record["mean_information"] = float(information.mean())
        record["se_information"] = float(information.std(ddof=1)) / math.sqrt(kept)
        for name in ("treatment_rmse", "thin_rmse"):
            record[name] = float(np.sqrt((group[name] ** 2).mean()))
        rare = cell.kind in ("rare", "reported")
        record["in_class"] = (
            float(binom.sf(LEAST_ROWS - 1, N, rare_mass(cell.law))) if rare else math.nan
        )
        out.append(record)
    return pd.DataFrame(out)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: the four targets of each unclustered, unweighted two-node cell, on this study's
#: replicate seeds. It reads the shared truth gates (bias, a 0.90 coverage floor), as every study does.
PRIMARY_CELLS: Final[tuple[str, ...]] = ("rare0", "rare1", "r04b", "dense")
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = N
GATES_FILE: Final[str] = "gates.csv"
ATTEMPTS_FILE: Final[str] = "attempts.csv"
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {
    name: tuple(ESTIMATES[target] for target in TARGETS) for name in PRIMARY_CELLS
}

STUDY = StudyRecord(
    name="structural nested mean model near the information floor",
    slug="snmm-near-floor",
    artifacts=ROOT / "tests" / "canonical" / "snmm_near_floor",
    document="docs/technical-reference/method-evidence/snmm-near-floor.md",
    anchor="structural-nested-mean-model-near-the-information-floor",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.0},
    calibration_efficiency_ratio=False,
    modules=(
        "tests/studies/snmm_near_floor.py",
        "tests/studies/snmm_near_floor_properties.py",
        "tests/studies/snmm_cell_floor.py",
        "tests/studies/known_sample_weights_law.py",
        "tests/studies/known_sample_weights_pilot.py",
        "tests/studies/repeated_sizing.py",
    ),
    runner_module="tests.studies.snmm_near_floor",
    properties_module="tests.studies.snmm_near_floor_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, ATTEMPTS_FILE),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": f"StructuralNestedMean, n_folds={N_FOLDS}, one split, gaussian outcome, simultaneous=False",
    "learners": "GLM outcome and treatment; the spline bands take the cell-floor study's spline arm",
    "kept_fit": "the first attempt of the replicate's stream that is in class and returns",
    "mutation": "the same fit read on psi_curve and pure_curves, without the leverage correction",
    "cells": {
        cell.name: {"law": cell.law, "n": cell.n, "kept": cell.kept, "gated": list(cell.gated)}
        for cell in CELLS.values()
    },
    "coverage_bands": {kind: list(band) for kind, band in COVERAGE_BANDS.items()},
    "se_ratio_band": list(SE_RATIO_BAND),
    "width_limit": WIDTH_LIMIT,
    "unclassified_limit": UNCLASSIFIED_LIMIT,
}


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt's sample under one replicate seed, and the scenario's truths.

    A replicate whose first attempt refuses goes on to the attempts that :func:`primary_rows`
    spawns from the same seed.
    """
    cell = CELLS[scenario]
    if n != cell.n:
        raise ValueError(f"{scenario} is declared at n = {cell.n}, not {n}")
    values = truths(cell)
    return draw(cell, _primary_rng(seed, 0)), {ESTIMATES[name]: values[name] for name in TARGETS}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def _primary_rng(seed: int, attempt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(attempt,)))


def primary_rows(scenario: str, replicate: int) -> list[dict[str, Any]]:
    """The replication rows of one primary kept fit."""
    cell = CELLS[scenario]
    seed = replicate_seed(STUDY, scenario, replicate)
    kept = kept_fit(cell, functools.partial(_primary_rng, seed))
    values = truths(cell)
    rows = []
    for name in TARGETS:
        reading = kept.readings[name, SHIPPED]
        rows.append(
            {
                "implementation": SUBJECT,
                "scenario": scenario,
                "replicate": replicate,
                "n": cell.n,
                "estimand": ESTIMATES[name],
                "truth": values[name],
                "estimate": reading["estimate"],
                "inference_estimate": reading["estimate"],
                "std_error": reading["std_error"],
                "ci_lower": reading["low"],
                "ci_upper": reading["high"],
                "inference_scale": "identity",
                "covered": int(reading["low"] <= values[name] <= reading["high"]),
                "initial_estimate": math.nan,
            }
        )
    return rows


def _primary_draw(key: tuple[str, int, int]) -> pd.DataFrame:
    """The first attempt's sample, drawn outside the fit so that a defect of the law stops the run."""
    return draw_from_seed(key[0], key[2], replicate_seed(STUDY, key[0], key[1]))[0]


def _primary_fit(key: tuple[str, int, int], drawn: Any) -> list[dict[str, Any]]:
    return primary_rows(key[0], key[1])


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Fit every declared primary replication, one checkpoint per key."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in SCENARIOS for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=SUBJECT,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])


__all__ = ["CELLS", "PROPERTY_CELLS", "STUDY", "attempt_table", "draw_and_fit", "gate_table"]
