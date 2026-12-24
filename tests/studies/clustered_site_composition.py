r"""Declared evidence for clustered intervals when only some sites respond to treatment.

A clustered interval describes a population of sites. When a kind of site is rare, a sample of
sites can hold none or few of them, and the standard error then shows no sign of the missing
spread. This study measures how often the reported interval covers the population average under
that design, and under two designs of the same sizes where half or all of the sites respond.

**Subject** (:func:`fit_result`). ``TMLE`` of a point treatment with ``id=``, in-sample and
stacked, main-terms logistic regressions of the outcome on ``W`` and ``A`` and of the treatment
on ``W``, three estimands from one fit (:data:`ESTIMANDS`).

**Law** (:func:`draw`). ``W ~ N(0, 1)`` and ``A ~ Bernoulli(1/2)`` by row, and
``Y(a) = 1[V < 0.10 + effect * a * B_j]`` with ``V`` uniform by row. ``B_j`` says whether
cluster ``j`` responds to treatment, with probability ``share``, independent of its size. Both
regressions are correctly specified given ``W`` and ``A``, and ``ey0`` is 0.10 in every law.

* ``rare``: a tenth of the clusters respond, effect 0.60. The case under study.
* ``common``: half of the clusters respond, effect 0.60. Every sample holds many of both kinds.
* ``constant``: every cluster responds, effect 0.06, the rare law's average effect.

Clusters are of 42 rows each, or unequal: blocks of 13 clusters of 30 to 140 rows and mean 42
(:data:`UNEQUAL_BLOCK`). No registered support row drew clusters above 18 rows.

**What stays unmeasured** (:data:`LIMITS`).

**Primary.** ``common`` with 52 unequal clusters, :data:`PRIMARY_REPLICATES` replications. No
comparator: no implementation claims this interval when a kind of site is rare. The policy is
``reporting``, declared before any run.

:mod:`tests.studies.clustered_site_composition_properties` states the property cells, the gated
rule and the declared reading of a red cell.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from tests.parallel import STUDY_JOBS
from tests.studies.canonical_cvtmle import fitted_rows
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.seeds import draw_replicate
from tests.studies.point_study_helpers import initial_estimates, primary_rows

SEED: Final[int] = 20269411
RESAMPLING_SEED: Final[int] = 20269412

ESTIMANDS: Final[tuple[str, ...]] = ("ate", "ey1", "ey0")
#: The outcome risk without treatment, in every cluster of every law.
BASE_RISK: Final[float] = 0.10


@dataclass(frozen=True)
class SiteLaw:
    """How many clusters respond to treatment, and by how much.

    Parameters
    ----------
    share : float
        The probability that a cluster responds.
    effect : float
        The rise in outcome risk under treatment in a cluster that responds.
    """

    share: float
    effect: float


LAWS: Final[Mapping[str, SiteLaw]] = {
    "rare": SiteLaw(0.10, 0.60),
    "common": SiteLaw(0.50, 0.60),
    "constant": SiteLaw(1.0, 0.06),
}
#: The laws whose clusters differ, so that a row-level standard error is too short on ``ate``
#: and ``ey1``. Under ``constant``, and for ``ey0`` anywhere, rows of one cluster are independent
#: and such a control could not fail.
CLUSTERED_LAWS: Final[tuple[str, ...]] = ("rare", "common")
CONTROLLED_ESTIMANDS: Final[tuple[str, ...]] = ("ate", "ey1")

#: One block of unequal clusters: 13 clusters, 546 rows.
UNEQUAL_BLOCK: Final[tuple[int, ...]] = (140, 70, *(30,) * 5, *(31,) * 6)
#: Rows per cluster of the equal sizes, and the mean of the unequal ones.
CLUSTER_ROWS: Final[int] = 42
SIZES: Final[tuple[str, ...]] = ("equal", "unequal")

#: The cluster counts of each way of fitting: ``in_sample`` or cross-fitted with one pooled
#: targeting step (``stacked``).
CLUSTER_COUNTS: Final[Mapping[str, tuple[int, ...]]] = {
    "in_sample": (26, 52, 104),
    "stacked": (26,),
}

LIMITS: Final[tuple[str, ...]] = (
    "No design of fewer than 26 clusters.",
    "Cluster sizes of 30 to 140 rows, independent of whether the cluster responds.",
    "Binary outcome, two treatments assigned by row with probability 1/2, no weights, no "
    "missing data, no cluster-level covariate.",
    "One share of rare clusters, 10%, and one effect, 0.60.",
)

PRIMARY_DESIGN: Final[tuple[str, str, str, int]] = ("in_sample", "common", "unequal", 52)
SCENARIO: Final[str] = "common_unequal_j52"
#: Sized by ``tests/unit/test_clustered_site_composition_design.py``.
PRIMARY_REPLICATES: Final[int] = 2_000
PRIMARY_N: Final[int] = CLUSTER_ROWS * PRIMARY_DESIGN[3]

#: The equal-size count at which each positive also answers to the calibration band.
BAND_COUNT: Final[int] = 104
#: Draws of a design. The band needs twice the draws of the coverage floor.
PROPERTY_REPLICATES: Final[int] = 10_000
BAND_REPLICATES: Final[int] = 20_000

FAMILY: Final[str] = "few_cluster_reference"
POSITIVE: Final[str] = "reported_interval"
CONTROL: Final[str] = "iid_control"


@dataclass(frozen=True)
class Design:
    """One draw cell: a way of fitting, a law, the cluster sizes and the cluster count."""

    splitting: str
    law: str
    sizes: str
    clusters: int

    @property
    def replicates(self) -> int:
        """The declared draws of the design."""
        return BAND_REPLICATES if self.band else PROPERTY_REPLICATES

    @property
    def band(self) -> bool:
        """Whether the design's positives also answer to the calibration band."""
        return self.sizes == "equal" and self.clusters == BAND_COUNT

    @property
    def expected_responsive(self) -> float:
        """The expected number of clusters that respond."""
        return self.clusters * LAWS[self.law].share

    def arms(self, estimand: str) -> tuple[tuple[str, str], ...]:
        """The arms of ``estimand``, each with its role."""
        if self.law in CLUSTERED_LAWS and estimand in CONTROLLED_ESTIMANDS:
            return ((POSITIVE, "positive"), (CONTROL, "control"))
        return ((POSITIVE, "positive"),)

    def cell(self, estimand: str, arm: str = POSITIVE) -> str:
        """The published name of one property cell."""
        return f"{self.splitting}-{estimand}__{self.law}_{self.sizes}__j{self.clusters}__{arm}"


DESIGNS: Final[tuple[Design, ...]] = tuple(
    Design(splitting, law, sizes, clusters)
    for splitting, counts in CLUSTER_COUNTS.items()
    for clusters in counts
    for sizes in SIZES
    for law in LAWS
)
PUBLISHED_CELLS: Final[tuple[str, ...]] = tuple(
    design.cell(estimand, arm)
    for design in DESIGNS
    for estimand in ESTIMANDS
    for arm, _ in design.arms(estimand)
)

STUDY = StudyRecord(
    name="clustered TMLE when few sites respond to treatment",
    slug="clustered-site-composition",
    artifacts=ROOT / "tests" / "canonical" / "clustered_site_composition",
    document="docs/technical-reference/method-evidence/clustered-site-composition.md",
    anchor="clustered-tmle-when-few-sites-respond-to-treatment",
    scenarios={SCENARIO: ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-clustered-site-composition",
    reference=None,
    failure_bound={"cleverly-clustered-site-composition": 0.01},
    modules=(
        "tests/studies/clustered_site_composition.py",
        "tests/studies/clustered_site_composition_properties.py",
        "tests/studies/clustered_in_sample_properties.py",
        "tests/studies/clustered_in_sample_tmle.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/canonical_cvtmle.py",
        "tests/studies/canonical_tmle.py",
        "tests/studies/point_study_helpers.py",
        "tests/conftest.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.clustered_site_composition",
    properties_module="tests.studies.clustered_site_composition_properties",
    property_cells={FAMILY: PUBLISHED_CELLS},
    property_artifacts=("composition.csv", "readings.csv"),
    publication_policy="reporting",
)

CONFIGURATION: Final[dict[str, Any]] = {
    "clusters_per_draw": PRIMARY_DESIGN[3],
    "cluster_size": "blocks of 13 clusters: 140, 70, five of 30, six of 31 rows; mean 42",
    "law": "half of the clusters respond to treatment, outcome risk 0.10 or 0.70",
    "cross_fit": False,
    "outcome_learner": "logistic regression (C=1) in W and A",
    "treatment_learner": "logistic regression (C=1) in W",
    "variance_method": "influence curve, summed within clusters",
    "simultaneous_intervals": False,
    "property_laws": list(LAWS),
    "property_cluster_counts": {name: list(counts) for name, counts in CLUSTER_COUNTS.items()},
    "property_estimands": list(ESTIMANDS),
}


def law_truth(law: str) -> dict[str, float]:
    """The exact truth of every estimand of ``law``."""
    effect = LAWS[law].share * LAWS[law].effect
    return {"ate": effect, "ey1": BASE_RISK + effect, "ey0": BASE_RISK}


def cluster_sizes(sizes: str, clusters: int) -> np.ndarray:
    """The rows of each cluster of a design."""
    if sizes == "equal":
        return np.full(clusters, CLUSTER_ROWS)
    blocks, rest = divmod(clusters, len(UNEQUAL_BLOCK))
    if rest:
        raise ValueError(f"{clusters} clusters are not whole blocks of {len(UNEQUAL_BLOCK)}")
    return np.array(UNEQUAL_BLOCK * blocks)


def draw(law: str, sizes: str, clusters: int, seed: int) -> pd.DataFrame:
    """One draw. ``responds`` marks the rows of a cluster that responds; no fit reads it."""
    rng = np.random.default_rng(seed)
    responds = rng.binomial(1, LAWS[law].share, size=clusters)
    cluster = np.repeat(np.arange(clusters), cluster_sizes(sizes, clusters))
    rows = cluster.size
    w = rng.normal(size=rows)
    a = rng.binomial(1, 0.5, size=rows)
    risk = BASE_RISK + LAWS[law].effect * a * responds[cluster]
    y = (rng.random(rows) < risk).astype(int)
    return pd.DataFrame({"Y": y, "A": a, "W": w, "cluster": cluster, "responds": responds[cluster]})


def tmle_settings(splitting: str, fold_seed: int = 0) -> dict[str, Any]:
    """The subject's estimator settings."""
    learner = LogisticRegression(max_iter=1000, tol=1e-10)
    return {
        "outcome_learner": learner,
        "treatment_learner": learner,
        "cross_fit": splitting == "stacked",
        "estimands": ESTIMANDS,
        "reference": 0,
        "simultaneous": False,
        "random_state": fold_seed,
        "n_jobs": 1,
    }


def fit_result(frame: pd.DataFrame, splitting: str = "in_sample", fold_seed: int = 0) -> Any:
    """The subject's fitted single result on one draw; its warnings reach the caller."""
    return (
        TMLE(**tmle_settings(splitting, fold_seed))
        .fit(frame, outcome="Y", treatment="A", covariates=["W"], id="cluster")
        .single()
    )


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of ``n // 42`` clusters."""
    if scenario != SCENARIO:
        raise KeyError(scenario)
    _, law, sizes, _ = PRIMARY_DESIGN
    return draw(law, sizes, n // CLUSTER_ROWS, seed), law_truth(law)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario`` from this study's seed stream."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """Fit one primary replication and return its rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_result(frame, PRIMARY_DESIGN[0])
    return primary_rows(
        result=result,
        truth=truth,
        implementation=STUDY.implementation,
        scenario=scenario,
        replicate=replicate,
        estimands=ESTIMANDS,
        initials=initial_estimates(result, ESTIMANDS),
    )


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    return fitted_rows(
        STUDY, draw_scenario, cleverly_rows, replicates=replicates, n=n, n_jobs=n_jobs
    )
