r"""Declared evidence for in-sample clustered TMLE on the normal reference, at 40 to 100 clusters.

At :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` (40) clusters with positive weight
mass and above, a clustered estimate reports its interval on the normal reference, and its
support key reads ``dependence="clustered"``. Below 40 it reads Student t with ``J - 2``
degrees of freedom, ``dependence="t"``, and row ``T11.in_sample`` covers an in-sample fit there
from ``clustered-few-cluster-tmle`` (10, 20 and 30 clusters). No registered cell measures an
in-sample clustered point TMLE of the ``P1`` and ``P2`` families on the normal reference, so
the same fit reads ``supported`` at 39 clusters and ``experimental`` at 40 (audit finding
X182-F8). This study measures that fit, so a support row can cover it. It is a study of its own:
``clustered-few-cluster-tmle`` keeps its registered artifacts.

**Subject** (:func:`fit_result`). In-sample ``TMLE`` with ``id=``: the unpenalized main-terms
logistic outcome regression in ``W1`` and ``W2``, the package ``GLM(family="binomial")``
propensity in ``W1`` and ``W2`` (correctly specified: the law's propensity is
:math:`\operatorname{expit}(0.3 W_1 + 0.6 W_2)`), the default ``g_bounds="auto"``, five
estimands (:data:`ESTIMANDS`) from one fit. It is ``tmle_in_sample_estimated`` of
``few-cluster-arm-means`` (whose ``J = 39`` cells are the nearest committed readings) with
every estimand of the ``P1`` and ``P2`` families. The outcome
law carries a hidden cluster latent and, on the unequal law, the cluster size, so no regression
in ``W1`` and ``W2`` is the true outcome mean; the propensity is correct, so the fit is
consistent and its curve variance is the one the support row licenses.

**Laws** (:data:`LAW_PARAMETERS`, all on :mod:`tests.studies.clustered_unequal_laws`):

* ``equal10_arms``: clusters of 10 rows, the arm-mean law of ``few-cluster-arm-means`` (main
  latent coefficient -4, arm-by-latent 8, no size terms). Its ATE law ``equal10`` is not used:
  there the untreated arm carries almost no cluster dependence, and the IID control of ``ey0``
  could not fail (its IID-to-cluster SE ratio is 0.89, :data:`LAW_IID_RATIOS`).
* ``unequal_informative``: the registered informative law, sizes uniform on 2 to 18, the size in
  the outcome (:math:`\delta = 1`, :math:`\gamma = -3`).
* ``unequal_crt``: the informative law, cluster-randomized (:func:`draw_cluster_randomized`):
  each cluster is treated whole with probability 1/2, independent of every covariate, the size
  and the latent. The propensity is the constant 1/2, which the GLM in ``W1`` and ``W2`` holds
  (zero slopes). The treatment is independent of the outcome's inputs, so the truths are the
  informative law's.

The truths are exact: the row-weighted arm means of
:func:`~tests.studies.clustered_unequal_laws.informative_truth`, their difference, and the
logarithms of the risk ratio and the odds ratio of the two means.

**What stays unmeasured** (:data:`LIMITS`): no observed cluster-level covariate (the only
cluster-level input is the hidden latent); cluster sizes at most 18 with mild imbalance (uniform
on 2 to 18), so a dominant cluster or heavy-tailed sizes are not measured; a binary outcome
only; no weights; an estimated parametric (Donsker-class) propensity only, measured with
``GLM(family="binomial")``; cluster-randomized assignment only at probability 1/2 with sizes 2
to 18, and no stratified or matched cluster-randomized design.

**Primary.** The ATE and arm means of the subject on ``unequal_informative`` at 40 clusters,
:data:`PRIMARY_REPLICATES` replications, nominal ``n = 400``. No comparator: no pinned implementation reports a
cluster-robust in-sample TMLE with these nuisances on the normal reference
(``docs/development/method-benchmarking.md``, the cluster survey). The policy is ``reporting``,
declared before any run.

:mod:`tests.studies.clustered_in_sample_properties` states the property cells, the gated rule
and the declared red-cell readings.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cleverly._inference_status import FEW_CLUSTER_THRESHOLD
from cleverly.estimators import TMLE
from cleverly.learners import GLM
from tests.parallel import STUDY_JOBS
from tests.studies import clustered_unequal_laws as laws
from tests.studies.canonical_cvtmle import fitted_rows
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.seeds import draw_replicate
from tests.studies.point_study_helpers import initial_estimates, primary_rows

SEED: Final[int] = 20261821
RESAMPLING_SEED: Final[int] = 20261822

#: The cluster counts of the property grid: the threshold, and two counts above it.
CLUSTER_COUNTS: Final[tuple[int, ...]] = (FEW_CLUSTER_THRESHOLD, 60, 100)
#: Rows per cluster on the equal law, and the mean size on the unequal law.
CLUSTER_ROWS: Final[int] = 10

#: The keyword arguments of :func:`~tests.studies.clustered_unequal_laws.draw_informative` for
#: each law. ``equal10_arms`` is ``few-cluster-arm-means``'s ``ARM_LATENT`` law on the
#: ``equal10`` base; ``unequal_informative`` is the registered informative law.
LAW_PARAMETERS: Final[Mapping[str, Mapping[str, Any]]] = {
    "equal10_arms": {"delta": 0.0, "gamma": 0.0, "effect_modifier": 8.0, "latent": -4.0},
    "unequal_informative": {
        "delta": laws.DELTA,
        "gamma": laws.GAMMA,
        "effect_modifier": laws.EFFECT_MODIFIER,
        "latent": laws.LATENT,
    },
    "unequal_crt": {
        "delta": laws.DELTA,
        "gamma": laws.GAMMA,
        "effect_modifier": laws.EFFECT_MODIFIER,
        "latent": laws.LATENT,
    },
}
LAWS: Final[tuple[str, ...]] = tuple(LAW_PARAMETERS)
EQUAL_LAWS: Final[frozenset[str]] = frozenset({"equal10_arms"})
#: The laws whose treatment is assigned to whole clusters.
CLUSTER_RANDOMIZED: Final[frozenset[str]] = frozenset({"unequal_crt"})
#: The probability a cluster of a cluster-randomized law is treated.
CLUSTER_TREATMENT_PROBABILITY: Final[float] = 0.5
#: The cluster counts at which the positive cells also answer to the calibration band (SE ratio
#: in ``margins.calibration_se_ratio``, coverage in ``margins.calibration_coverage``). At the
#: other counts the band is reported only (:mod:`tests.studies.clustered_in_sample_properties`).
BAND_COUNTS: Final[tuple[int, ...]] = (100,)
#: What the study does not measure, which the support row's limits quote.
LIMITS: Final[tuple[str, ...]] = (
    "No observed cluster-level covariate: the only cluster-level input of the laws is a hidden "
    "latent.",
    "Cluster sizes at most 18 with mild imbalance (uniform on 2 to 18, or 10 each); a dominant "
    "cluster or heavy-tailed sizes are not measured.",
    "Binary outcome, no weights, an estimated parametric (Donsker-class) propensity, measured "
    'with `GLM(family="binomial")`; a declared mechanism is not measured.',
    "Cluster-randomized assignment measured only at treatment probability 1/2 with sizes 2 to "
    "18; stratified or matched cluster-randomized designs are not measured.",
)

#: The estimands of every fit: the ``P1`` family (the two arm means and their difference) and
#: the ``P2`` family (the risk ratio and the odds ratio).
ESTIMANDS: Final[tuple[str, ...]] = ("ate", "ey1", "ey0", "rr", "or")
#: The estimands a row records on the log scale, the scale of their reported interval.
LOG_SCALE: Final[frozenset[str]] = frozenset({"rr", "or"})
#: The name a property cell reads each estimand under: the log scale is in the name.
TAGS: Final[Mapping[str, str]] = {
    "ate": "ate",
    "ey1": "ey1",
    "ey0": "ey0",
    "rr": "log_rr",
    "or": "log_or",
}
#: The package default, which truncates nothing on these laws: the true propensity reaches
#: 0.01 only at about 6.9 SD of its logit. The estimated configuration of
#: ``few-cluster-arm-means`` ran the same bound.
G_BOUNDS: Final[str] = "auto"

#: The IID-to-cluster standard-error ratio of each law and estimand, from the curve of one fit
#: on 10,000 clusters (seed 5); ``tests/unit/test_clustered_in_sample_design.py`` recomputes
#: it on a fresh draw. Every gated control needs it well under the 0.80 ceiling. On the
#: ``equal10`` ATE law, which this study does not use, ``ey0`` reads 0.89 and ``rr`` 0.77.
LAW_IID_RATIOS: Final[Mapping[str, Mapping[str, float]]] = {
    "equal10_arms": {"ate": 0.409, "ey1": 0.534, "ey0": 0.537, "rr": 0.410, "or": 0.409},
    "unequal_informative": {"ate": 0.590, "ey1": 0.616, "ey0": 0.745, "rr": 0.580, "or": 0.588},
    "unequal_crt": {"ate": 0.515, "ey1": 0.466, "ey0": 0.593, "rr": 0.500, "or": 0.513},
}

PRIMARY_LAW: Final[str] = "unequal_informative"
PRIMARY_CLUSTERS: Final[int] = FEW_CLUSTER_THRESHOLD
#: Sized by ``tests/unit/test_clustered_in_sample_design.py``: at the committed ``J = 39``
#: readings every primary test passes with plug-in probability 0.912 at 1,000 and above 0.999
#: at 2,000.
PRIMARY_REPLICATES: Final[int] = 2_000
#: The nominal row count of the primary: 40 clusters of mean size 10.
PRIMARY_N: Final[int] = CLUSTER_ROWS * PRIMARY_CLUSTERS
SCENARIO: Final[str] = f"{PRIMARY_LAW}_j{PRIMARY_CLUSTERS}"
PRIMARY_ESTIMANDS: Final[tuple[str, ...]] = ("ey0", "ey1", "ate")

#: Replications of every property cell. ``tests/unit/test_clustered_in_sample_design.py``
#: recomputes the sizing: the smallest multiple of 400 at which the gated rule passes as a whole
#: with predictive probability at least 0.95. Every positive is read at its own pilot reading
#: (``pilot-summary.csv``, 6,000 draws per cell) with the pilot's sampling error propagated: G1
#: and G2 over all 45 positives, times the calibration band (``margins.calibration_se_ratio``
#: and ``margins.calibration_coverage``) over the 15 positives at ``J = 100``.
PROPERTY_REPLICATES: Final[int] = 8_000
#: The kurtosis of the estimate that the calibration sizing assumes: the law's cluster totals
#: are light-tailed (excess kurtosis -1.6 to 0.8 per cluster, so -0.04 to 0.02 at J = 40), and
#: 3.5 leaves room for the nonlinearity of the log ratios at 40 clusters.
SIZING_KURTOSIS: Final[float] = 3.5

#: The property family: the registered rule of the clustered interval (``property_verdicts``
#: ``few_cluster_reference_verdicts``), the rule ``T11`` rests on below 40 clusters.
FAMILY: Final[str] = "few_cluster_reference"
#: The fit every cell reads.
FIT: Final[str] = "tmle_in_sample"
#: Each arm of one estimand of one fit, and its role. ``normal_reference`` is the interval the
#: fit reports at 40 clusters and above; ``iid_normal_control`` keeps its point and quantile and
#: takes the IID row standard error; ``t_reference`` is the same point and SE on t with
#: ``J - 2`` degrees of freedom, the reference below 40, reported only.
ARMS: Final[tuple[tuple[str, str], ...]] = (
    ("normal_reference", "positive"),
    ("iid_normal_control", "control"),
    ("t_reference", "diagnostic"),
)


def cell_name(law: str, clusters: int, estimand: str, arm: str) -> str:
    """The published name of one property cell; ``estimand`` is a name of :data:`ESTIMANDS`."""
    return f"{FIT}-{TAGS[estimand]}__{law}__j{clusters}__{arm}"


PUBLISHED_CELLS: Final[tuple[str, ...]] = tuple(
    cell_name(law, clusters, estimand, arm)
    for law in LAWS
    for clusters in CLUSTER_COUNTS
    for estimand in ESTIMANDS
    for arm, _ in ARMS
)

STUDY = StudyRecord(
    name="clustered in-sample TMLE on the normal reference at 40 to 100 clusters",
    slug="clustered-in-sample-tmle",
    artifacts=ROOT / "tests" / "canonical" / "clustered_in_sample_tmle",
    document="docs/technical-reference/method-evidence/clustered-in-sample-tmle.md",
    anchor="clustered-in-sample-tmle-on-the-normal-reference-at-40-to-100-clusters",
    scenarios={SCENARIO: PRIMARY_ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation="cleverly-clustered-in-sample-tmle",
    reference=None,
    failure_bound={"cleverly-clustered-in-sample-tmle": 0.01},
    modules=(
        "tests/studies/clustered_in_sample_tmle.py",
        "tests/studies/clustered_in_sample_properties.py",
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
    runner_module="tests.studies.clustered_in_sample_tmle",
    properties_module="tests.studies.clustered_in_sample_properties",
    property_cells={FAMILY: PUBLISHED_CELLS},
    publication_policy="reporting",
)

CONFIGURATION: Final[dict[str, Any]] = {
    "clusters_per_draw": PRIMARY_CLUSTERS,
    "cluster_size": "uniform on 2 to 18, mean 10, drawn per cluster",
    "realized_rows": "random, mean 400; every row publishes the nominal n = 400",
    "law": (
        f"informative law, delta = {laws.DELTA}, gamma = {laws.GAMMA}, effect modifier "
        f"{laws.EFFECT_MODIFIER}, latent {laws.LATENT}"
    ),
    "cross_fit": False,
    "outcome_learner": "unpenalized logistic regression (C=1e6) in W1 and W2",
    "treatment_learner": "cleverly GLM(family='binomial') in W1 and W2, correctly specified",
    "variance_method": "influence curve, summed within clusters",
    "reference_distribution": "normal: every count is at or above FEW_CLUSTER_THRESHOLD (40)",
    "simultaneous_intervals": False,
    "g_bounds": G_BOUNDS,
    "property_laws": list(LAWS),
    "property_cluster_counts": list(CLUSTER_COUNTS),
    "property_estimands": list(ESTIMANDS),
}


def law_truth(law: str) -> dict[str, float]:
    """The exact truth of every estimand of ``law``, the ratios on the log scale, by tag."""
    truth = laws.informative_truth(**LAW_PARAMETERS[law])
    ey0, ey1 = float(truth["ey0"]), float(truth["ey1"])
    return {
        "ate": ey1 - ey0,
        "ey1": ey1,
        "ey0": ey0,
        "log_rr": float(np.log(ey1 / ey0)),
        "log_or": float(np.log(ey1 / (1.0 - ey1)) - np.log(ey0 / (1.0 - ey0))),
    }


def draw_cluster_randomized(
    clusters: int, rng: np.random.Generator, parameters: Mapping[str, Any]
) -> pd.DataFrame:
    """One draw of the informative law with the treatment assigned to whole clusters.

    The rows of :func:`~tests.studies.clustered_unequal_laws.draw_informative`, except that each
    cluster is treated with probability :data:`CLUSTER_TREATMENT_PROBABILITY`, independently of
    its covariates, size and latent.
    """
    sizes = rng.integers(int(laws.SIZES.min()), int(laws.SIZES.max()) + 1, size=clusters)
    cluster = np.repeat(np.arange(clusters), sizes)
    rows = cluster.size
    w1 = rng.normal(size=rows)
    w2 = rng.normal(size=rows)
    w3 = rng.normal(size=clusters)[cluster]
    a = rng.binomial(1, CLUSTER_TREATMENT_PROBABILITY, size=clusters)[cluster].astype(float)
    size = sizes[cluster].astype(float)
    mean = laws.informative_mean(w1, w2, w3, a, size, **parameters)
    y = rng.binomial(1, mean).astype(float)
    return pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2, "cluster": cluster, "size": size})


def draw(law: str, clusters: int, seed: int) -> pd.DataFrame:
    """One draw of ``clusters`` clusters of ``law``."""
    if law in CLUSTER_RANDOMIZED:
        return draw_cluster_randomized(clusters, np.random.default_rng(seed), LAW_PARAMETERS[law])
    fixed = np.full(clusters, CLUSTER_ROWS) if law in EQUAL_LAWS else None
    return laws.draw_informative(
        clusters, np.random.default_rng(seed), sizes=fixed, **LAW_PARAMETERS[law]
    )


def tmle_settings(estimands: tuple[str, ...] = ESTIMANDS) -> dict[str, Any]:
    """The subject's estimator settings."""
    return {
        "outcome_learner": LogisticRegression(C=1e6, max_iter=1000),
        "treatment_learner": GLM(family="binomial"),
        "cross_fit": False,
        "estimands": estimands,
        "simultaneous": False,
        "g_bounds": G_BOUNDS,
        "max_iter": 100,
        "tol": 1e-10,
        "random_state": 0,
    }


def fit_result(frame: pd.DataFrame, estimands: tuple[str, ...] = ESTIMANDS) -> Any:
    """The subject's fitted single result on one draw."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(**tmle_settings(estimands))
            .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"], id="cluster")
            .single()
        )


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """One primary sample of ``n // 10`` clusters of the primary law."""
    if scenario != SCENARIO:
        raise KeyError(scenario)
    truth = law_truth(PRIMARY_LAW)
    return draw(PRIMARY_LAW, n // CLUSTER_ROWS, seed), {
        name: truth[name] for name in PRIMARY_ESTIMANDS
    }


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Replication ``replicate`` of ``scenario`` from this study's seed stream."""
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def cleverly_rows(
    frame: pd.DataFrame, truth: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """Fit one primary replication and return its rows at the nominal ``n``."""
    result = fit_result(frame, PRIMARY_ESTIMANDS)
    return primary_rows(
        result=result,
        truth=truth,
        implementation=STUDY.implementation,
        scenario=scenario,
        replicate=replicate,
        estimands=PRIMARY_ESTIMANDS,
        initials=initial_estimates(result, PRIMARY_ESTIMANDS),
        n=PRIMARY_N,
    )


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    return fitted_rows(
        STUDY, draw_scenario, cleverly_rows, replicates=replicates, n=n, n_jobs=n_jobs
    )
