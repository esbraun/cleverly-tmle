r"""Evidence for the interval of a clustered inverse-propensity arm (``clustered-arm-reference``, X313).

The subject is the reported interval of a clustered :class:`~cleverly.estimators.TMLE`. Its variance
is the delete-one-cluster jackknife of the influence curve with each arm's own part multiplied by one
over the level that part reads, between 1 and 2, and it reads a Student t at the smallest of the
cluster reference, the row count of the arm's weights, the Bell-McCaffrey degrees of freedom and
those of the clusters that decide the estimate (:class:`~cleverly.inference.cluster.ClusterForm`). The
study asks whether that interval covers 0.95 and whether its standard error is the size of the
estimate's spread, neither short nor wide, where the weight of an arm sits on few clusters. It reads
the fits on both sides of the count floor apart, where one cluster holds half of an arm's weight.

**Laws.** Cluster covariate X, row covariate W and cluster effect ``u`` are normal and
``logit P(Y = 1) = -0.3 + 0.6 A + 0.6 X + 0.5 W + u``.

==============  ============================================  ==================================  ======
cell            clusters                                      treatment                           kept
==============  ============================================  ==================================  ======
``site``        80 of 25, ``u`` SD 0.4                        by cluster, logit ``1.4 X``         80,000
``siteu``       80 of lognormal size (mean 25, log SD 0.8,    by cluster, logit ``1.4 X``         80,000
                at least 5), ``u`` SD 0.8
``site24``      24 of 30, ``u`` SD 0.4                        by cluster, logit ``0.7 X``         80,000
``within14``    14 of 10 to 50, ``u`` SD 0.6, ``u`` by A      by row, logit ``0.6 W + 0.3 X``     40,000
                SD 0.8
``insample14``  as ``within14``, in sample                    as ``within14``                     40,000
``fold15``      15 of 30, else as ``within14``,               as ``within14``                     40,000
                fold-evaluated (the fit refuses the ATT)
``thin``        150 of 12, ``u`` SD 0.4, no X in the outcome  by row, 0.7 in 40 clusters and      40,000
                                                              0.03 in the others
``weights``     60 of 20, ``u`` SD 0.4, one lognormal weight  as ``within14``                     40,000
                a cluster, log SD 0.7
``drtmle14``    as ``within14``, ``DRTMLE`` with the          as ``within14``                     4,000
                treatment probabilities declared
==============  ============================================  ==================================  ======

The propensity is a ``GLM`` that holds the law, and the outcome regression a main-effects ``GLM``, which
the logistic-normal margin meets only approximately. The truths are quadratures (:func:`truths`). A
``TMLE`` is cross-fitted on five grouped folds and stacked, unless the table says otherwise.

**Kept fits.** A fit is kept when it returns with an interval on every estimate. Replicate ``r`` of a cell
draws attempts ``0, 1, ...`` from its own stream until one is kept, and every attempt before it counts as
a miss in the lower coverage gate. Lost attempts have no count of clusters and enter no other gate.

**Gates** (:func:`gate_table`, published as ``gates.csv``), on the ATE, both arm means and the ATT of
every cell but the last, which is reported with no verdict. Intervals are two-sided 99%, exact for a
proportion and a bootstrap otherwise.

* *coverage_low*: over the attempts, the lower end of the coverage's interval is at least 0.935.
* *coverage_high*: over the kept fits, where a lost attempt cannot hide over-coverage, its upper end is
  at most 0.98.
* *se_ratio*: the interval of the root-mean-square SE over the SD of the estimate lies in [0.93, 1.07].
* *below* and *above*, on the ``site`` cells: coverage over the fits with a count under 2, and over those
  with a count in [2, 3), each has a lower end of at least 0.935. The count of an arm is ``1 / (2A - B)``,
  and the label's count floor is 2.
* *jump*, on the same cells: the median width over the uncorrected normal width in [1.7, 2), over that in
  [2, 2.3), has an upper end of at most 1.3.
* *label*: in every fit the shipped label is there exactly when the arm's row count is under its floor or
  its cluster count under 2, both recomputed from the fitted propensity (:func:`expected_label`).
* *lost*: at most :data:`LOST_LIMIT` of the attempts are lost.

**Controls.** Each reads the same fits (:data:`CONTROLS`), and the study is red if one passes the gate it
must fail. A control fails its gate when the interval passes the bar on the declared side and lies wholly on
that side of 1, for the SE ratio, or of 0.95, for the coverage.

=============  ======================================================  ==================================
control        what it changes                                         gate it must fail
=============  ======================================================  ==================================
``former``     the rule this one replaced                              SE ratio, high, and jump
``plain``      no factor, and the reference and row counts alone       SE ratio and coverage, low
``reference``  the reference and row counts alone                      coverage, low
``matched``    the Bell-McCaffrey degrees of freedom without those of  coverage, low
               the deciding clusters
``arms``       the smallest degrees of freedom over the arms alone     coverage, high
``half``       half the degrees of freedom                             coverage, high
``unlabelled`` the row-count label alone                               label
=============  ======================================================  ==================================

Three readings are published with no verdict. ``plain`` on ``site24`` is the reading with no factor beside
the shipped one: it lies outside its bar there, as a control would. ``whole``, the factor on the whole variance, sits at the bar on the arm means of ``site24``
(SE ratio 1.066 to 1.069 in the sizing pilot, against 1.07), so a gate on it would decide nothing, and the study
does not separate it from the shipped rule. The exact tests of ``tests/unit/test_cluster_form.py`` do.
``arms`` on the ATT of ``site`` covers 0.977 in the pilot and would pass its gate, so the study does not
separate it from the shipped rule on that estimate.

**Sizes.** A pilot of 20,000 fits a cell, on its own seeds, set them. With the pilot's own error in it, the
misses of every gate but the expected red sum to 0.003, and the control passes to 0.001.

**What the coverage gates do not say.** They read the average over the designs of a law, not the coverage at a
given count. The pilot already shows a shortfall that the average hides: at counts of 3 or more the ATT covers
0.924 on ``site`` (57% of its fits; 0.910 in [5, 8), at an SE of 0.83 of the SD), against 0.97 to 0.98 below 3,
and 0.931 on ``siteu``. The former rule is as short on ``site`` (0.920) and less short on ``siteu`` (0.940). At
counts of 8 or more the arm means of ``site`` cover 0.934 and 0.929. The count reads the fitted propensity, so a
high one partly means a slope that came out flat. No gate reads these bins, because one added now would be
chosen from the pilot. F44 in ``docs/roadmap.md`` owns the shortfall, in part (d) for the ATT, and takes the arm
means with the evidence page, which gives the coverage at counts of 3 or more beside the overall figure
(``counts.csv``).

**Expected red.** *below* on the ATT of ``site24``. With 24 clusters over half of the fits below the floor
rest the reference arm on one cluster that holds over 87% of it. That cluster sets the arm's mean, so
its residual is close to 0, the bound of 2 on the factor binds and the SE is about 0.83 of the SD. The
gate stays. In the pilot that coverage is 0.935, so the gate passes with probability 0.11. A red there is
read under this diagnosis only if the ATE and the arm means pass the same gate, the shortfall sits in
counts under 1.3, and the coverage over counts in [1.3, 2) has a lower end of at least 0.935
(``counts.csv``). A clustered ATT is experimental whatever this study reads, so a study red on this gate alone,
under this diagnosis, does not stop the rule. The study is published as gated: its record then reads FAIL.

**Red reading,** declared before the run. *se_ratio* low on ``siteu`` alone: the working covariance
misstates the correlation inside a cluster. Low elsewhere: the factor. High on ``fold15`` alone: the
blocks of a fold. High on an arm mean alone: the factor reaches the plug-in part. Coverage red with a
green SE ratio: the degrees of freedom, or the skew of a binary mean. *below* alone: the bound of 2.
A control that passes: the study cannot show its claim. No red gate moves a band, a size, a law or a
seed.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import expit, stdtrit

from cleverly._inference_status import SPARSE_ARM_STATUS
from cleverly.estimators import DRTMLE, TMLE
from cleverly.estimators.tmle import _stored_variance
from cleverly.exceptions import CleverlyError
from cleverly.inference.cluster import (
    ClusterForm,
    ClusterInput,
    cluster_sums,
    deciding_clusters_df,
    fold_codes,
)
from cleverly.learners import GLM
from tests.parallel import STUDY_JOBS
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

SEED: Final[int] = 2026122461
RESAMPLING_SEED: Final[int] = 2026122462
#: The root of the property draws; :func:`sample_rng` spawns every attempt from it.
PROPERTY_SEED: Final[int] = 2026122463
#: The root of a smoke's property draws, so a smoke never draws a declared sample.
SMOKE_SEED: Final[int] = 2026122464
#: The root of the sizing pilot, which is no part of the evidence.
PILOT_SEED: Final[int] = 2026122465

SUBJECT: Final[str] = "cleverly-clustered-arm-reference"
FAMILY: Final[str] = "clustered_arm_calibration"
N_FOLDS: Final[int] = 5

# ---- the laws ------------------------------------------------------------------------------------

ESTIMATES: Final[tuple[str, ...]] = ("ate", "att", "ey1", "ey0")
NO_ATT: Final[tuple[str, ...]] = ("ate", "ey1", "ey0")
#: The clusters of ``thin`` with the high treatment probability, and the two probabilities.
THIN_HIGH: Final[int] = 40
THIN_SHARES: Final[tuple[float, float]] = (0.7, 0.03)


@dataclass(frozen=True)
class Cell:
    """One fit set.

    Parameters
    ----------
    name : str
        The cell.
    code : int
        Its seed key.
    kept : int
        Its kept fits.
    clusters : int
        Clusters of one sample.
    rows : tuple of int
        The least and the most rows of a cluster, drawn uniformly.
    treatment : {"cluster", "row", "thin"}
        How the treatment is assigned.
    slope : float
        The log odds ratio of treatment in X (by cluster) or in W (by row).
    shared, shared_by_arm : float
        The SD of the cluster effect, and of the effect a cluster adds under treatment.
    size_spread : float
        The log SD of lognormal cluster sizes, 0 for uniform ones.
    weight_spread : float
        The log SD of one lognormal weight a cluster, 0 for an unweighted fit.
    fit : {"stacked", "in_sample", "fold_evaluated", "declared"}
        The estimator's configuration; ``declared`` is a ``DRTMLE``.
    estimates : tuple of str
        The estimates of the fit.
    """

    name: str
    code: int
    kept: int
    clusters: int
    rows: tuple[int, int]
    treatment: str
    slope: float = 0.0
    shared: float = 0.4
    shared_by_arm: float = 0.0
    size_spread: float = 0.0
    weight_spread: float = 0.0
    fit: str = "stacked"
    estimates: tuple[str, ...] = ESTIMATES

    @property
    def gated(self) -> bool:
        """Whether the cell carries gates."""
        return self.fit != "declared"

    @property
    def by_cluster(self) -> bool:
        """Whether treatment is assigned by cluster, where the gates at the count floor read."""
        return self.treatment == "cluster"

    @property
    def n(self) -> int:
        """The mean rows of a sample, before the least size of a lognormal cluster."""
        return self.clusters * sum(self.rows) // 2


SITE_KEPT: Final[int] = 80_000
ROW_KEPT: Final[int] = 40_000
REPORTED: Final[int] = 4_000
#: Lognormal sizes are floored here.
LEAST_ROWS: Final[int] = 5

_WITHIN: Final[Mapping[str, Any]] = {
    "clusters": 14,
    "rows": (10, 50),
    "treatment": "row",
    "slope": 0.6,
    "shared": 0.6,
    "shared_by_arm": 0.8,
}
CELLS: Final[Mapping[str, Cell]] = {
    cell.name: cell
    for cell in (
        Cell("site", 1, SITE_KEPT, 80, (25, 25), "cluster", 1.4),
        Cell("siteu", 2, SITE_KEPT, 80, (25, 25), "cluster", 1.4, shared=0.8, size_spread=0.8),
        Cell("site24", 3, SITE_KEPT, 24, (30, 30), "cluster", 0.7),
        Cell("within14", 4, ROW_KEPT, **_WITHIN),
        Cell("insample14", 5, ROW_KEPT, **_WITHIN, fit="in_sample"),
        Cell(
            "fold15",
            6,
            ROW_KEPT,
            **{**_WITHIN, "clusters": 15, "rows": (30, 30)},
            fit="fold_evaluated",
            estimates=NO_ATT,
        ),
        Cell("thin", 7, ROW_KEPT, 150, (12, 12), "thin"),
        Cell("weights", 8, ROW_KEPT, 60, (20, 20), "row", 0.6, weight_spread=0.7),
        Cell("drtmle14", 9, REPORTED, **_WITHIN, fit="declared", estimates=NO_ATT),
    )
}


def outcome_logit(cell: Cell, a: Any, x: Any, w: Any, u: Any) -> Any:
    """The outcome's log odds. ``thin`` has no term in X."""
    return -0.3 + 0.6 * a + (0.0 if cell.treatment == "thin" else 0.6) * x + 0.5 * w + u


def treatment_logit(cell: Cell, x: Any, w: Any) -> Any:
    """The log odds of treatment of a law that assigns it by cluster or by row."""
    return cell.slope * x if cell.by_cluster else cell.slope * w + 0.3 * x


def draw(cell: Cell, rng: np.random.Generator) -> pd.DataFrame:
    """One sample of the cell's law."""
    clusters = cell.clusters
    sizes = rng.integers(cell.rows[0], cell.rows[1] + 1, clusters)
    if cell.size_spread:
        spread = cell.size_spread
        drawn = cell.rows[0] * np.exp(spread * rng.normal(size=clusters) - spread**2 / 2)
        sizes = np.maximum(np.rint(drawn).astype(int), LEAST_ROWS)
    code = np.repeat(np.arange(clusters), sizes)
    n = len(code)
    x, w = rng.normal(size=clusters), rng.normal(size=n)
    u = cell.shared * rng.normal(size=clusters)
    by_arm = cell.shared_by_arm * rng.normal(size=clusters)
    seen = x
    if cell.by_cluster:
        a = (rng.random(clusters) < expit(treatment_logit(cell, x, 0.0)))[code]
    elif cell.treatment == "row":
        a = rng.random(n) < expit(treatment_logit(cell, x[code], w))
    else:
        seen = np.zeros(clusters)
        seen[rng.permutation(clusters)[:THIN_HIGH]] = 1.0
        a = rng.random(n) < np.where(seen[code] == 1.0, *THIN_SHARES)
    logit = outcome_logit(cell, a, x[code], w, u[code] + a * by_arm[code])
    y = rng.random(n) < expit(logit)
    frame = pd.DataFrame(
        {"Y": y.astype(float), "A": a.astype(int), "V": seen[code], "W": w, "id": code}
    )
    if cell.weight_spread:
        weight = np.exp(cell.weight_spread * rng.normal(size=clusters))[code]
        frame["weight"] = weight / weight.mean()
    if cell.fit == "declared":
        frame["g1"] = expit(treatment_logit(cell, x[code], w))
        frame["g0"] = 1.0 - frame["g1"]
    return frame


@functools.cache
def truths(name: str) -> Mapping[str, float]:
    """The cell's four targets, by Gauss-Hermite quadrature.

    An arm mean is the logistic-normal integral of the outcome's log odds. The ATT weighs X and W
    by the treatment probability. In ``thin`` that probability depends on nothing in the outcome,
    so the ATT is the ATE.
    """
    cell = CELLS[name]
    node, mass = hermegauss(80)
    mass = mass / mass.sum()
    x, w = np.meshgrid(node, node)
    both = np.outer(mass, mass)

    def mean(a: int) -> Any:
        """``E[Y(a) | X, W]`` on the grid."""
        spread = math.hypot(cell.shared, a * cell.shared_by_arm)
        return sum(
            weight * expit(outcome_logit(cell, a, x, w, spread * point))
            for point, weight in zip(node, mass, strict=True)
        )

    one, zero = mean(1), mean(0)
    treated = both if cell.treatment == "thin" else both * expit(treatment_logit(cell, x, w))
    ey1, ey0 = float((both * one).sum()), float((both * zero).sum())
    att = float((treated * (one - zero)).sum() / treated.sum())
    return {"ate": ey1 - ey0, "att": att, "ey1": ey1, "ey0": ey0}


# ---- the readings --------------------------------------------------------------------------------

SHIPPED: Final[str] = "shipped"
_SITES: Final = ("site", "siteu", "site24")
#: Each control reading, and the ``(cell, estimates)`` where it must fail its gate.
CONTROLS: Final[Mapping[str, Mapping[str, tuple[str, ...]]]] = {
    "former": dict.fromkeys(_SITES, ESTIMATES),
    "plain": {"site": ESTIMATES, "siteu": ESTIMATES},
    "reference": {"site": ("att",), "siteu": ("att", "ey1")},
    "matched": {"siteu": ("att",)},
    "arms": {"site": ("ate",), "siteu": ("ate", "att"), "site24": ("ate", "att")},
    "half": {"siteu": ("ate",), "site24": ("ate",)},
}
#: The readings that are published with no verdict. The docstring of the module says why.
REPORTED_READINGS: Final[Mapping[str, Mapping[str, tuple[str, ...]]]] = {
    "plain": {"site24": ESTIMATES},
    "arms": {"site": ("att",)},
    "whole": {"site24": ("ey1", "ey0")},
}
#: The side of the gate on which each control must fail.
FAILS: Final[Mapping[str, tuple[str, ...]]] = {
    "former": ("se_ratio_high", "jump"),
    "plain": ("se_ratio_low", "coverage_low"),
    "reference": ("coverage_low",),
    "matched": ("coverage_low",),
    "arms": ("coverage_high",),
    "half": ("coverage_high",),
}


def property_cell(cell: str, estimate: str, reading: str = SHIPPED) -> str:
    """The published name of one reading of one estimate."""
    return f"{cell}__{estimate}__{reading}"


def readings_of(cell: Cell) -> tuple[tuple[str, str], ...]:
    """The ``(estimate, reading)`` pairs of a cell, in published order."""
    out = [(estimate, SHIPPED) for estimate in cell.estimates]
    for reading in dict.fromkeys((*CONTROLS, *REPORTED_READINGS)):
        held = [
            *CONTROLS.get(reading, {}).get(cell.name, ()),
            *REPORTED_READINGS.get(reading, {}).get(cell.name, ()),
        ]
        out += [(estimate, reading) for estimate in cell.estimates if estimate in held]
    return tuple(out)


def role_of(cell: Cell, estimate: str, reading: str) -> str:
    """``positive`` for a gated estimate, ``control`` for a gated control, else ``diagnostic``."""
    if reading == SHIPPED:
        return "positive" if cell.gated else "diagnostic"
    held = CONTROLS.get(reading, {}).get(cell.name, ())
    return "control" if estimate in held else "diagnostic"


PROPERTY_CELLS: Final[Mapping[str, tuple[str, ...]]] = {
    FAMILY: tuple(
        property_cell(cell.name, *reading)
        for cell in CELLS.values()
        for reading in readings_of(cell)
    )
}

# ---- one kept fit --------------------------------------------------------------------------------

#: The refusal a sparse treatment design expects, by the text that names it.
SEPARATION: Final[tuple[str, ...]] = (
    "the information matrix is singular",
    "a fitted probability is within",
    "the binomial fit did not converge",
    "positivity fails",
)
#: Every reason an attempt is lost; ``withheld`` is a fit that returns without every interval.
LOST: Final[tuple[str, ...]] = ("separation", "unclassified", "withheld")
#: Attempts after which a replicate stops the run.
MAX_ATTEMPTS: Final[int] = 50

#: The label's floors on the row count: a cross-fitted arm, an ATT, and an in-sample arm. Written
#: here, so that a moved library constant fails the label gate.
ROW_FLOOR: Final[float] = 20.0
ATT_FLOOR: Final[float] = 24.0
IN_SAMPLE_FLOOR: Final[float] = 160.0
#: The label's floor on the cluster count ``1 / (2A - B)``.
COUNT_FLOOR: Final[float] = 2.0
#: The start of each note that a label leaves in the support reason, which is where a label reads
#: that another status outranks.
LABEL_NOTES: Final[tuple[str, ...]] = (
    "The inverse-propensity weight of an arm it reads sits on about",
    "One row or cluster holds more than half the variance share of an arm it reads",
)


def sample_rng(cell: str, replicate: int, attempt: int, root: int = PROPERTY_SEED) -> Any:
    """The generator of one attempt: a function of its key alone, 128 bits wide."""
    sequence = np.random.SeedSequence(
        entropy=root, spawn_key=(CELLS[cell].code, replicate, attempt)
    )
    return np.random.default_rng(sequence)


def fit(cell: Cell, frame: pd.DataFrame, random_state: int) -> Any:
    """The declared fit of one sample."""
    options: dict[str, Any] = {"weights": "weight"} if "weight" in frame else {}
    shared: dict[str, Any] = {
        "outcome_learner": GLM(family="binomial"),
        "treatment_learner": GLM(family="binomial"),
        "estimands": cell.estimates,
        "n_folds": N_FOLDS,
        "simultaneous": False,
        "random_state": random_state,
    }
    model: Any
    if cell.fit == "declared":
        reduced = ("reduced_outcome_learner", "reduced_mechanism_residual_learner")
        model = DRTMLE(**shared, **{name: GLM(family="gaussian") for name in reduced})
        options["treatment_probabilities"] = {1.0: "g1", 0.0: "g0"}
    else:
        model = TMLE(
            **shared,
            cross_fit=cell.fit != "in_sample",
            cv_evaluation=cell.fit == "fold_evaluated",
        )
    return model.fit(
        frame, outcome="Y", treatment="A", covariates=["V", "W"], id="id", **options
    ).single()


def refusal_kind(error: CleverlyError) -> str:
    """``separation`` or ``unclassified``, from the refusal's message."""
    text = str(error)
    return "separation" if any(phrase in text for phrase in SEPARATION) else "unclassified"


def _variance_count(weight: np.ndarray) -> float:
    """The effective rows of the variance of a weighted sum, ``(sum h^2)^2 / sum h^4``."""
    return float(np.sum(weight**2) ** 2 / np.sum(weight**4))


def expected_label(result: Any, name: str) -> tuple[bool, bool, float]:
    """The label's two rules, recomputed from the fitted propensity.

    Parameters
    ----------
    result : CausalResults
        A fit of this study.
    name : str
        One of its estimates.

    Returns
    -------
    tuple
        Whether the row count of the arm's variance is under its floor, whether an arm's cluster count is under
        :data:`COUNT_FLOOR`, and the smallest cluster count over the arms.
    """
    data, repeat, config = result.data, result.repeats[0], result.config
    cluster = np.unique(np.asarray(data.cluster), return_inverse=True)[1].reshape(-1)
    a, w = np.asarray(data.treatment, dtype=float), np.asarray(data.weights, dtype=float)
    conditional = name == "att"
    mechanism = _stored_variance(repeat.fluctuations)
    if mechanism is None:
        bounds = config.g_bounds_conditional if conditional else config.g_bounds
        g = np.asarray(repeat.nuisance.bounded_propensity(bounds))
    else:
        g = np.asarray(mechanism.conditional if conditional else mechanism.mean)
    column = repeat.nuisance.propensity.column_for
    g1, g0 = g[:, column(1.0)], g[:, column(0.0)]
    # The clever covariate of each arm the estimate reads.
    clever = {
        "ey1": {1.0: 1.0 / g1},
        "ey0": {0.0: 1.0 / g0},
        "ate": {1.0: 1.0 / g1, 0.0: 1.0 / g0},
        "att": {1.0: np.ones(len(w)), 0.0: g1 / g0},
    }[name]
    rows, counts, pooled = [], [], []
    for arm, h in clever.items():
        mask = a == arm
        weight = w[mask] * h[mask]
        pooled.append(weight)
        rows.append(_variance_count(weight))
        mass = np.bincount(cluster[mask], weights=weight * h[mask])
        share = np.bincount(cluster[mask], weights=weight**2)
        mass, share = mass / mass.sum(), share / share.sum()
        counts.append(1.0 / (2.0 * float(mass @ share) - float(mass @ mass)))
    row_count, floor = min(rows), ROW_FLOOR
    if conditional:
        every = np.concatenate(pooled)
        row_count, floor = _variance_count(every), ATT_FLOOR
    if not config.cross_fit:
        floor = IN_SAMPLE_FLOOR
    count = min(counts)
    return bool(row_count < floor), bool(count < COUNT_FLOOR), count


def shipped_label(estimate: Any) -> tuple[bool, bool]:
    """Whether the estimate carries the sparse-arm label, and whether another status outranks it."""
    sparse = estimate.inference == SPARSE_ARM_STATUS
    noted = any(note in str(estimate.support.reason) for note in LABEL_NOTES)
    return bool(sparse or noted), bool(noted and not sparse)


def cluster_form(estimate: Any, cluster: Any) -> ClusterForm:
    """The form of the reported variance, rebuilt from the arms the estimate carries."""
    arms = estimate.leverage.arms
    first = arms[0].clusters
    totals = cluster_sums(np.asarray(estimate.influence_curve), cluster)
    folds = None if estimate.partition is None else fold_codes(cluster, estimate.partition.folds)
    return ClusterForm(
        [ClusterInput(1.0, first.centring, first.read, totals=totals)],
        [(arm.gradient, arm.clusters) for arm in arms],
        folds,
    )


@dataclass(frozen=True)
class Terms:
    """What the controls of one estimate read."""

    base: float
    multiplier: float
    whole: float
    former: float
    reference: float
    label: float
    matched: float
    deciding: float
    fewest: float
    former_df: float

    @property
    def outer(self) -> float:
        """The degrees of freedom before the arms' clusters: the reference and the row count."""
        return min(self.reference, max(self.label - 1.0, 1.0))

    @property
    def shipped_df(self) -> float:
        """The degrees of freedom of the reported interval."""
        return max(min(self.outer, self.matched, self.deciding), 1.0)

    def reading(self, name: str) -> tuple[float, float]:
        """``(variance, degrees of freedom)`` of a reading; the shipped one is a check only."""
        shipped = self.base * self.multiplier
        return {
            SHIPPED: (shipped, self.shipped_df),
            "former": (self.base * self.former, self.former_df),
            "plain": (self.base, self.outer),
            "whole": (self.base * self.whole, self.shipped_df),
            "reference": (shipped, self.outer),
            "matched": (shipped, max(min(self.outer, self.matched), 1.0)),
            "arms": (shipped, max(min(self.outer, self.fewest), 1.0)),
            "half": (shipped, max(self.shipped_df / 2.0, 1.0)),
        }[name]


def former_rule(record: Any) -> Any:
    """The record of the replaced rule: each arm's row-level derived factor on its residual share.

    An arm below the count floor was held at it, with one degree of freedom. No cell with a
    ``former`` control is weighted, so the cap of a weighted fit does not enter.
    """
    return dataclasses.replace(
        record,
        cluster_multiplier=None,
        cluster_df=None,
        arms=tuple(dataclasses.replace(arm, clusters=None) for arm in record.arms),
    )


def terms(estimate: Any, cluster: Any) -> Terms:
    """The :class:`Terms` of one clustered estimate."""
    record = estimate.leverage
    form = cluster_form(estimate, cluster)
    parts = np.array([arm.gradient**2 * np.sum(arm.clusters.total**2) for arm in record.arms])
    former = former_rule(record)
    reference = math.inf if estimate.reference_df is None else float(estimate.reference_df)
    return Terms(
        base=float(record.total_variance),
        multiplier=float(record.multiplier),
        whole=1.0 + float(parts @ (np.array(form.factors) - 1.0)) / float(parts.sum()),
        former=float(former.multiplier),
        reference=reference,
        label=float(record.label_count),
        matched=form.reference_df,
        deciding=form.deciding_df,
        fewest=min(deciding_clusters_df(arm.clusters.share) for arm in record.arms),
        former_df=min(reference, float(former.df)),
    )


def critical(df: float) -> float:
    """The two-sided 95% point of the Student t, the normal at infinite degrees of freedom."""
    return float(stdtrit(df if math.isfinite(df) else 1e12, 0.975))


@dataclass(frozen=True)
class Kept:
    """One kept fit: its readings by ``(estimate, reading)``, its attempts and the lost ones."""

    readings: Mapping[tuple[str, str], Mapping[str, float]]
    attempts: int
    lost: Mapping[str, int]


def _shipped(result: Any, name: str, term: Terms) -> dict[str, float]:
    estimate = result[name]
    std_error, low, high = reported_inference(estimate)
    row_floor, count_floor, count = expected_label(result, name)
    labelled, outranked = shipped_label(estimate)
    return {
        "estimate": float(estimate.psi),
        "std_error": std_error,
        "low": low,
        "high": high,
        "rejected": float(reported_pvalue(estimate) < STUDY.margins.alpha),
        "widening": (high - low) / (2.0 * critical(math.inf) * math.sqrt(term.base)),
        "count": count,
        "multiplier": term.multiplier,
        "matched_df": term.matched,
        "deciding_df": term.deciding,
        "outer_df": term.outer,
        "labelled": float(labelled),
        "outranked": float(outranked),
        "row_floor": float(row_floor),
        "count_floor": float(count_floor),
    }


def _control(result: Any, name: str, term: Terms, reading: str, count: float) -> dict[str, float]:
    psi = float(result[name].psi)
    variance, df = term.reading(reading)
    std_error = math.sqrt(variance)
    half = critical(df) * std_error
    return {
        "estimate": psi,
        "std_error": std_error,
        "low": psi - half,
        "high": psi + half,
        "rejected": float(abs(psi) > half),
        "widening": half / (critical(math.inf) * math.sqrt(term.base)),
        "count": count,
    }


def read_fit(cell: Cell, result: Any) -> dict[tuple[str, str], dict[str, float]]:
    """Every reading of one kept fit."""
    cluster = np.asarray(result.data.cluster)
    held = {name: terms(result[name], cluster) for name in cell.estimates}
    out: dict[tuple[str, str], dict[str, float]] = {}
    for name, reading in readings_of(cell):
        if reading == SHIPPED:
            out[name, reading] = _shipped(result, name, held[name])
        else:
            count = out[name, SHIPPED]["count"]
            out[name, reading] = _control(result, name, held[name], reading, count)
    return out


def kept_fit(cell: Cell, rngs: Callable[[int], Any]) -> Kept:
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
    lost = dict.fromkeys(LOST, 0)
    for attempt in range(MAX_ATTEMPTS):
        rng = rngs(attempt)
        frame = draw(cell, rng)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = fit(cell, frame, int(rng.integers(2**31)))
        except CleverlyError as error:
            lost[refusal_kind(error)] += 1
            continue
        if not all(result[name].supplies_inference for name in cell.estimates):
            lost["withheld"] += 1
            continue
        return Kept(read_fit(cell, result), attempt + 1, lost)
    raise AssertionError(f"{cell.name}: no attempt of {MAX_ATTEMPTS} was kept; lost {lost}")


# ---- the gates and the readings ------------------------------------------------------------------

COVERAGE_LOW: Final[float] = 0.935
COVERAGE_HIGH: Final[float] = 0.98
SE_RATIO_BAND: Final[tuple[float, float]] = (0.93, 1.07)
JUMP_LIMIT: Final[float] = 1.3
#: The counts whose coverage the gates *below* and *above* read, and whose widths *jump* compares.
BELOW: Final[tuple[float, float]] = (0.0, 2.0)
ABOVE: Final[tuple[float, float]] = (2.0, 3.0)
JUMP_BINS: Final[tuple[tuple[float, float], tuple[float, float]]] = ((1.7, 2.0), (2.0, 2.3))
LOST_LIMIT: Final[float] = 0.015
NOMINAL: Final[float] = 0.95
#: The bins of ``counts.csv``. The expected red is read on the first two.
COUNT_BINS: Final[tuple[tuple[float, float], ...]] = (
    (0.0, 1.3),
    (1.3, 2.0),
    (0.0, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 8.0),
    (8.0, math.inf),
)
GATE_COLUMNS: Final[tuple[str, ...]] = (
    "gate", "cell", "value", "ci_lower", "ci_upper", "limit_low", "limit_high", "passed",
)  # fmt: skip


def split_name(cell: str) -> tuple[Cell, str, str]:
    """The cell, estimate and reading of a published property cell."""
    name, estimate, reading = cell.split("__")
    return CELLS[name], estimate, reading


def within(count: Any, bounds: tuple[float, float]) -> np.ndarray:
    """Whether each count lies in ``[low, high)``."""
    values = np.asarray(count, dtype=float)
    return np.asarray((values >= bounds[0]) & (values < bounds[1]))


def rms_ratio(estimate: np.ndarray, std_error: np.ndarray) -> float:
    """The root-mean-square SE over the SD of the estimate."""
    return float(np.sqrt(np.mean(std_error**2)) / np.std(estimate, ddof=1))


def rms_ratio_interval(estimate: np.ndarray, std_error: np.ndarray, *, seed: int) -> Interval:
    """The percentile bootstrap interval of :func:`rms_ratio`, resampling fits."""
    replicates, level = STUDY.margins.bootstrap_replicates, STUDY.margins.confidence_level

    def interval() -> Interval:
        centred, squared = estimate - estimate.mean(), std_error**2
        second, size = centred**2, len(centred)
        draws = []
        rng = np.random.default_rng(seed)
        for index in bootstrap_index_blocks(size, 3, replicates=replicates, rng=rng):
            mean = np.take(centred, index).mean(axis=1)
            spread = (np.take(second, index).mean(axis=1) - mean**2) * size / (size - 1)
            draws.append(np.sqrt(np.take(squared, index).mean(axis=1) / spread))
        return percentile_interval(np.concatenate(draws), confidence_level=level)

    settings = (replicates, level, seed)
    return once_per_input("RMS SE ratio", [estimate, std_error], settings, interval)


def median_ratio_interval(below: np.ndarray, above: np.ndarray, *, seed: int) -> Interval:
    """The percentile bootstrap interval of the median of ``below`` over that of ``above``."""
    replicates, level = STUDY.margins.bootstrap_replicates, STUDY.margins.confidence_level

    def interval() -> Interval:
        rng = np.random.default_rng(seed)
        medians = []
        for values in (below, above):
            draws = [
                np.median(np.take(values, index), axis=1)
                for index in bootstrap_index_blocks(len(values), 1, replicates=replicates, rng=rng)
            ]
            medians.append(np.concatenate(draws))
        return percentile_interval(medians[0] / medians[1], confidence_level=level)

    settings = (replicates, level, seed)
    return once_per_input("median ratio", [below, above], settings, interval)


def attempts_of(cell: str, rows: pd.DataFrame) -> int:
    """The attempts of a cell, off its shipped ATE rows, which every cell has."""
    own = rows.loc[rows["cell"] == property_cell(cell, "ate")]
    return int(own["fit_attempts"].sum())


def _coverage(hits: int, trials: int) -> tuple[float, Interval]:
    interval = clopper_pearson(hits, trials, confidence_level=STUDY.margins.confidence_level)
    return hits / trials if trials else math.nan, interval


def gate_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every declared gate on the property rows: one row per gate and property cell.

    A control's row passes when the control fails the gate on the declared side.

    Parameters
    ----------
    rows : pandas.DataFrame
        The property rows, with the side columns of the properties module.

    Returns
    -------
    pandas.DataFrame
        :data:`GATE_COLUMNS`. ``cell`` is the property cell the gate decides.
    """
    attempts = {name: attempts_of(name, rows) for name in CELLS}
    out: list[tuple[Any, ...]] = []
    for name, group in rows.groupby("cell", sort=False):
        cell, estimate, reading = split_name(str(name))
        role = role_of(cell, estimate, reading)
        if role == "diagnostic":
            continue
        covered = group["covered"].to_numpy()
        count = group["count"].to_numpy(float)
        positive = role == "positive"
        fails = () if positive else FAILS[reading]

        def add(gate: str, value: float, ci: Interval, low: float, high: float, ok: bool) -> None:
            out.append((gate, name, value, ci.low, ci.high, low, high, bool(ok)))  # noqa: B023

        if positive or {"coverage_low", "coverage_high"} & set(fails):
            hits = int(covered.sum())
            value, ci = _coverage(hits, attempts[cell.name])
            kept, kept_ci = _coverage(hits, len(covered))
            if positive:
                add("coverage_low", value, ci, COVERAGE_LOW, math.nan, ci.low >= COVERAGE_LOW)
                passed = kept_ci.high <= COVERAGE_HIGH
                add("coverage_high", kept, kept_ci, math.nan, COVERAGE_HIGH, passed)
            if "coverage_low" in fails:
                failed = ci.low < COVERAGE_LOW and ci.high < NOMINAL
                add("coverage_low", value, ci, COVERAGE_LOW, math.nan, failed)
            if "coverage_high" in fails:
                failed = kept_ci.high > COVERAGE_HIGH and kept_ci.low > NOMINAL
                add("coverage_high", kept, kept_ci, math.nan, COVERAGE_HIGH, failed)
        if positive or {"se_ratio_low", "se_ratio_high"} & set(fails):
            psi, se = group["estimate"].to_numpy(float), group["std_error"].to_numpy(float)
            ci = rms_ratio_interval(psi, se, seed=stream_seed(STUDY, "rms_ratio", str(name)))
            low, high = SE_RATIO_BAND
            passed = ci.within(low, high)
            if "se_ratio_low" in fails:
                passed = ci.low < low and ci.high < 1.0
            if "se_ratio_high" in fails:
                passed = ci.high > high and ci.low > 1.0
            add("se_ratio", rms_ratio(psi, se), ci, low, high, passed)
        if cell.by_cluster and positive:
            for gate, bounds in (("below", BELOW), ("above", ABOVE)):
                inside = within(count, bounds)
                value, ci = _coverage(int(covered[inside].sum()), int(inside.sum()))
                add(gate, value, ci, COVERAGE_LOW, math.nan, ci.low >= COVERAGE_LOW)
        if (cell.by_cluster and positive) or "jump" in fails:
            widening = group["widening"].to_numpy(float)
            pair = [widening[within(count, bounds)] for bounds in JUMP_BINS]
            value, ci = math.nan, Interval(math.nan, math.nan)
            if min(len(part) for part in pair) > 1:
                value = float(np.median(pair[0]) / np.median(pair[1]))
                ci = median_ratio_interval(*pair, seed=stream_seed(STUDY, "jump", str(name)))
            passed = ci.high <= JUMP_LIMIT if positive else ci.low > JUMP_LIMIT
            add("jump", value, ci, math.nan, JUMP_LIMIT, passed)
        if positive:
            none = Interval(math.nan, math.nan)
            labelled = group["labelled"].to_numpy() == 1
            row_floor, count_floor = group["row_floor"] == 1, group["count_floor"] == 1
            wrong = float(np.sum(labelled != (row_floor | count_floor).to_numpy()))
            add("label", wrong, none, math.nan, 0.0, wrong == 0)
            if cell.by_cluster:
                dropped = float(np.sum(row_floor.to_numpy() != (row_floor | count_floor)))
                add("unlabelled", dropped, none, math.nan, 0.0, dropped > 0)
            share = 1.0 - len(group) / attempts[cell.name]
            add("lost", share, none, math.nan, LOST_LIMIT, share <= LOST_LIMIT)
    return pd.DataFrame(out, columns=list(GATE_COLUMNS))


def _shipped_groups(rows: pd.DataFrame) -> Mapping[tuple[str, str, str], pd.DataFrame]:
    return {
        (cell.name, estimate, reading): group
        for name, group in rows.groupby("cell", sort=False)
        for cell, estimate, reading in (split_name(str(name)),)
    }


def count_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Coverage and SE ratio by the cluster count of the arm, one row per estimate and bin.

    The ``plain`` reading is given where its rows are written, which is where a correction is
    needed most.
    """
    level = STUDY.margins.confidence_level
    out = []
    for (cell, estimate, reading), group in _shipped_groups(rows).items():
        if reading not in (SHIPPED, "plain"):
            continue
        for low, high in COUNT_BINS:
            part = group.loc[within(group["count"], (low, high))]
            hits, trials = int(part["covered"].sum()), len(part)
            ci = clopper_pearson(hits, trials, confidence_level=level) if trials else None
            psi, se = part["estimate"].to_numpy(float), part["std_error"].to_numpy(float)
            out.append(
                {
                    "cell": cell,
                    "estimate": estimate,
                    "reading": reading,
                    "count_low": low,
                    "count_high": high,
                    "fits": trials,
                    "coverage": hits / trials if trials else math.nan,
                    "ci_lower": math.nan if ci is None else ci.low,
                    "ci_upper": math.nan if ci is None else ci.high,
                    "se_ratio": rms_ratio(psi, se) if trials > 2 else math.nan,
                    "median_widening": float(part["widening"].median()),
                }
            )
    return pd.DataFrame(out)


def reference_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The factor, the terms of the degrees of freedom and the label of each shipped estimate."""
    out = []
    for (cell, estimate, reading), group in _shipped_groups(rows).items():
        if reading != SHIPPED:
            continue
        record: dict[str, Any] = {"cell": cell, "estimate": estimate, "kept": len(group)}
        for column in ("multiplier", "matched_df", "deciding_df", "outer_df", "count"):
            record[f"median_{column}"] = float(group[column].median())
        for column in ("labelled", "outranked", "row_floor", "count_floor"):
            share = float(group[column].mean())
            record[f"share_{column}"] = share
            record[f"se_{column}"] = math.sqrt(share * (1 - share) / len(group))
        out.append(record)
    return pd.DataFrame(out)


def attempt_table(rows: pd.DataFrame) -> pd.DataFrame:
    """What each fit set lost, one row per fit set."""
    out = []
    for cell in CELLS.values():
        group = rows.loc[rows["cell"] == property_cell(cell.name, "ate")]
        attempts = int(group["fit_attempts"].sum())
        record: dict[str, Any] = {"cell": cell.name, "kept": len(group), "attempts": attempts}
        for reason in LOST:
            share = float(group[f"lost_{reason}"].sum()) / attempts
            record[f"share_{reason}"] = share
            record[f"se_{reason}"] = math.sqrt(share * (1 - share) / attempts)
        out.append(record)
    return pd.DataFrame(out)


# ---- the record and the primary phase ------------------------------------------------------------

#: The primary phase: every estimate of each gated cell, on this study's replicate seeds. It reads
#: the shared truth gates (bias, a 0.90 coverage floor), as every study does.
PRIMARY_CELLS: Final[tuple[str, ...]] = tuple(name for name, cell in CELLS.items() if cell.gated)
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = CELLS["site"].n
GATES_FILE: Final[str] = "gates.csv"
ATTEMPTS_FILE: Final[str] = "attempts.csv"
COUNTS_FILE: Final[str] = "counts.csv"
REFERENCES_FILE: Final[str] = "references.csv"
SCENARIOS: Final[Mapping[str, tuple[str, ...]]] = {
    name: CELLS[name].estimates for name in PRIMARY_CELLS
}

STUDY = StudyRecord(
    name="clustered arm interval at few effective clusters",
    slug="clustered-arm-reference",
    artifacts=ROOT / "tests" / "canonical" / "clustered_arm_reference",
    document="docs/technical-reference/method-evidence/clustered-arm-reference.md",
    anchor="clustered-arm-interval-at-few-effective-clusters",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    scenario_n={name: CELLS[name].n for name in PRIMARY_CELLS},
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: 0.0},
    calibration_efficiency_ratio=False,
    modules=(
        "tests/studies/clustered_arm_reference.py",
        "tests/studies/clustered_arm_reference_properties.py",
    ),
    runner_module="tests.studies.clustered_arm_reference",
    properties_module="tests.studies.clustered_arm_reference_properties",
    property_cells=PROPERTY_CELLS,
    property_artifacts=(GATES_FILE, ATTEMPTS_FILE, COUNTS_FILE, REFERENCES_FILE),
    publication_policy="gated",
)

CONFIGURATION: Final[Mapping[str, Any]] = {
    "fit": f"TMLE, id=, n_folds={N_FOLDS}, one split, binomial outcome, simultaneous=False; "
    "drtmle14 is a DRTMLE with declared treatment probabilities",
    "learners": "GLM outcome and treatment",
    "rows": "the mean rows of a sample: siteu, within14 and insample14 draw their cluster sizes",
    "kept_fit": "the first attempt of the replicate's stream that returns with every interval; "
    "a lost attempt is a miss in the lower coverage gate",
    "cells": {
        cell.name: {"clusters": cell.clusters, "n": cell.n, "kept": cell.kept}
        for cell in CELLS.values()
    },
    "controls": {
        reading: {name: list(held) for name, held in cells.items()}
        for reading, cells in CONTROLS.items()
    },
    "reported": {
        reading: {name: list(held) for name, held in cells.items()}
        for reading, cells in REPORTED_READINGS.items()
    },
    "coverage": [COVERAGE_LOW, COVERAGE_HIGH],
    "count_bins": {
        "below": list(BELOW),
        "above": list(ABOVE),
        "jump": [list(b) for b in JUMP_BINS],
    },
    "count_floor": COUNT_FLOOR,
    "row_floors": {"arm": ROW_FLOOR, "att": ATT_FLOOR, "in_sample": IN_SAMPLE_FLOOR},
    "se_ratio_band": list(SE_RATIO_BAND),
    "jump_limit": JUMP_LIMIT,
    "lost_limit": LOST_LIMIT,
}


def _primary_rng(seed: int, attempt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(attempt,)))


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt's sample under one replicate seed, and the scenario's truths.

    ``n`` is the mean size of the law, which the sample meets on average where the cluster sizes
    are drawn. A replicate whose first attempt is lost goes on to the attempts that
    :func:`primary_rows` spawns from the same seed.
    """
    cell = CELLS[scenario]
    if n != cell.n:
        raise ValueError(f"{scenario} is declared at n = {cell.n}, not {n}")
    targets = truths(scenario)
    return draw(cell, _primary_rng(seed, 0)), {name: targets[name] for name in cell.estimates}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """The first attempt of primary replication ``replicate``, from this study's seed."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(scenario: str, replicate: int) -> list[dict[str, Any]]:
    """The replication rows of one primary kept fit."""
    cell = CELLS[scenario]
    seed = replicate_seed(STUDY, scenario, replicate)
    kept = kept_fit(cell, functools.partial(_primary_rng, seed))
    rows = []
    for name in cell.estimates:
        reading, truth = kept.readings[name, SHIPPED], truths(scenario)[name]
        rows.append(
            {
                "implementation": SUBJECT,
                "scenario": scenario,
                "replicate": replicate,
                "n": cell.n,
                "estimand": name,
                "truth": truth,
                "estimate": reading["estimate"],
                "inference_estimate": reading["estimate"],
                "std_error": reading["std_error"],
                "ci_lower": reading["low"],
                "ci_upper": reading["high"],
                "inference_scale": "identity",
                "covered": int(reading["low"] <= truth <= reading["high"]),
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
    """Fit every declared primary replication, one checkpoint per key, at each scenario's size."""
    if n != PRIMARY_N:
        raise ValueError(f"the study is declared at n = {PRIMARY_N}, not {n}")
    outcomes = replication.fit_primary(
        [(name, index, STUDY.n_of(name)) for name in SCENARIOS for index in range(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=SUBJECT,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, rows.loc[:, list(REPLICATE_COLUMNS)])


__all__ = [
    "CELLS",
    "PROPERTY_CELLS",
    "STUDY",
    "attempt_table",
    "count_table",
    "draw_and_fit",
    "gate_table",
    "reference_table",
]
