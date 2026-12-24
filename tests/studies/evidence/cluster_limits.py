"""The realised cluster imbalance and count of every clustered support row's cells (X182-F13, F14).

A clustered or ``t``-tier support row covers a fit only up to the cluster imbalance its cells
drew (``cleverly._support.CLUSTER_SIZE``) and only down to the fewest clusters they drew
(``cleverly._support.CLUSTER_COUNT``). :data:`REALISED` maps each such row to a function that
recomputes both on every dataset the row's licensing cells drew in their registered runs:
every registered replicate, through the study's own seed scheme and draw. The imbalance,
``(by_rows, by_weight)`` unrounded, is the largest :func:`cleverly._support.cluster_imbalance`;
the row declares :func:`cleverly._support.measured_imbalance` of each number. The count is the
smallest :func:`cleverly.inference.cluster.fewest_clusters`, which the row declares as is. No
licensing cell declares baseline strata, so each draw reads its whole sample.

Two economies keep the recompute fast, and each is checked against the study's full draw at
replicate 0:

* An unequal-size law draws its sizes before any row variable, so :func:`_sizes_checked`
  reproduces only those first draws from the replicate's generator for every replicate, and
  requires the full draw at replicate 0 to hold the same sizes.
* A law with equal sizes by construction is read at replicate 0 only (:func:`_equal`), which
  checks the size rule (every cluster the declared size, the declared number of clusters), so
  every replicate draws the same imbalance and the same count.

A row's cells name scenarios or property families. Where a family name covers fits the row does
not license (the few-cluster grids fit several estimators on one draw), the row reads the fits
of its own estimator; each docstring says which.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import cache, partial
from typing import Any, NamedTuple

import numpy as np

from cleverly._support import cluster_imbalance
from cleverly.inference.cluster import fewest_clusters

Imbalance = tuple[float, float]


class Realised(NamedTuple):
    """What a row's cells drew: the largest imbalance and the fewest clusters."""

    imbalance: Imbalance
    clusters: int


def _labels(sizes: Any) -> np.ndarray:
    """Cluster codes ``0, 1, ...`` repeated by ``sizes``, as the laws lay out their rows."""
    return np.repeat(np.arange(len(sizes)), np.asarray(sizes, dtype=int))


def _realised(cluster: Any, weights: Any = None) -> Realised:
    """The imbalance and the positive-mass cluster count of one draw."""
    labels = np.asarray(cluster)
    return Realised(
        cluster_imbalance(labels, weights=weights), fewest_clusters(labels, weights=weights)
    )


def _largest(parts: Iterable[Realised]) -> Realised:
    """The largest ``by_rows``, the largest ``by_weight`` and the fewest clusters over ``parts``."""
    parts = list(parts)
    by_rows, by_weight = zip(*(part.imbalance for part in parts), strict=True)
    return Realised((max(by_rows), max(by_weight)), min(part.clusters for part in parts))


def _counts(cluster: Any) -> np.ndarray:
    """The rows of each cluster, in label order."""
    _, counts = np.unique(np.asarray(cluster), return_counts=True)
    return counts


def _equal(cluster: Any, clusters: int, size: int) -> Realised:
    """What one draw of an equal-size law drew, after checking the size rule."""
    counts = _counts(cluster)
    if counts.size != clusters or not np.all(counts == size):
        raise AssertionError(
            f"expected {clusters} clusters of {size}; drew {counts.size} of {sorted(set(counts))}"
        )
    return _realised(cluster)


def _sizes_checked(
    sizes_of: Callable[[int], np.ndarray],
    seeds: Iterable[int],
    full_draw: Callable[[int], Any],
    column: str = "cluster",
) -> list[np.ndarray]:
    """``sizes_of(seed)`` for every seed, the first checked against the full draw's clusters."""
    seeds = list(seeds)
    drawn = [sizes_of(seed) for seed in seeds]
    observed = _counts(full_draw(seeds[0])[column])
    if not np.array_equal(observed, drawn[0]):
        raise AssertionError("the size draw does not reproduce the full draw at replicate 0")
    return drawn


def _by_sizes(drawn: Iterable[np.ndarray]) -> Realised:
    """What unweighted draws given by their cluster sizes drew, over all of them."""
    return _largest(_realised(_labels(sizes)) for sizes in drawn)


# ------------------------------------------------------------------ the informative law


def _informative_sizes(clusters: int) -> Callable[[int], np.ndarray]:
    """The sizes ``draw_informative`` draws first, uniform on 2 to 18, from ``seed``."""
    from tests.studies import clustered_unequal_laws as laws

    low, high = int(laws.SIZES.min()), int(laws.SIZES.max())
    return lambda seed: np.random.default_rng(seed).integers(low, high + 1, size=clusters)


@cache
def _unequal_cvtmle_primary(scenario: str) -> tuple[np.ndarray, ...]:
    """The cluster sizes of every primary replicate of ``clustered-unequal-cvtmle``."""
    from tests.studies import clustered_unequal_cvtmle as study
    from tests.studies.evidence.seeds import replicate_seed

    seeds = [replicate_seed(study.STUDY, scenario, r) for r in range(study.PRIMARY_REPLICATES)]
    return tuple(
        _sizes_checked(
            _informative_sizes(study.PRIMARY_N // 10),
            seeds,
            lambda seed: study.draw_from_seed(scenario, study.PRIMARY_N, seed)[0],
        )
    )


def _t10_unweighted() -> Realised:
    """T10.unweighted: ``clustered_binary``, ``unequal_noninformative``, ``unequal_informative``.

    ``clustered-tmle`` ``clustered_binary``: 800 replicates of ``clustered_dgp(cluster_size=10)``
    at n = 2,000, 200 equal clusters of 10 (read at replicate 0). ``clustered-unequal-cvtmle``:
    800 replicates of each scenario, 200 clusters of the informative law's sizes, uniform on 2
    to 18.
    """
    from tests.studies import canonical_clustered_tmle as equal

    frame, _ = equal.draw_scenario(equal.SCENARIO, equal.PRIMARY_N, 0)
    parts = [
        _equal(frame["cluster"], equal.PRIMARY_N // equal.CLUSTER_SIZE, equal.CLUSTER_SIZE),
        _by_sizes(_unequal_cvtmle_primary("unequal_noninformative")),
        _by_sizes(_unequal_cvtmle_primary("unequal_informative")),
    ]
    return _largest(parts)


def _t10_cluster_average() -> Realised:
    """T10.cluster_average: the weighted fits, ``unequal_informative_cluster_average``.

    The row cites ``unequal_noninformative`` and ``unequal_informative``, but only the
    ``unequal_informative_cluster_average`` scenario fits with weights (one over the cluster
    size), on the 800 draws of ``unequal_informative`` (its seed owner): 200 clusters of sizes
    uniform on 2 to 18, every cluster's weight mass 1.
    """
    from tests.studies import clustered_unequal_cvtmle as study

    frame, _ = study.draw_scenario(study.CLUSTER_AVERAGE, study.PRIMARY_N, 0)
    if not np.array_equal(_counts(frame["cluster"]), _unequal_cvtmle_primary(study.INFORMATIVE)[0]):
        raise AssertionError("the cluster-average scenario does not share the informative draws")
    parts = []
    for sizes in _unequal_cvtmle_primary(study.INFORMATIVE):
        labels = _labels(sizes)
        parts.append(_realised(labels, weights=1.0 / sizes[labels]))
    return _largest(parts)


def _t10_fold_evaluated() -> Realised:
    """T10.fold_evaluated: ``cluster_robust_fold_evaluated_cluster_covariate``.

    4,000 replicates of the cluster-level covariate law, 40 equal clusters of 30 (read at
    replicate 0).
    """
    from tests.studies import clustered_unequal_laws as laws
    from tests.studies import clustered_unequal_properties as properties

    seed = properties._seed(properties.CLUSTERED, properties.COVARIATE_STREAM, 0)
    frame = laws.draw_cluster_covariate(properties.COVARIATE_CLUSTERS, np.random.default_rng(seed))
    return _equal(frame["cluster"], properties.COVARIATE_CLUSTERS, laws.COVARIATE_LAW_ROWS)


def _d04() -> Realised:
    """D04: the cross-fitted DR-TMLE fits, ``clustered_inference/cluster_robust_drtmle``.

    The row cites ``unequal_informative``, a TMLE-only primary scenario; the study's DR-TMLE
    fits are the 2,400 replicates of the ``drtmle`` stream of the same law, 200 clusters of
    sizes uniform on 2 to 18.
    """
    from tests.studies import clustered_unequal_cvtmle as study
    from tests.studies import clustered_unequal_properties as properties

    seeds = [
        properties._seed(properties.CLUSTERED, "drtmle", r)
        for r in range(study.PROPERTY_REPLICATES)
    ]
    return _by_sizes(
        _sizes_checked(
            _informative_sizes(study.PRIMARY_N // 10),
            seeds,
            lambda seed: study.draw_from_seed(study.INFORMATIVE, study.PRIMARY_N, seed)[0],
        )
    )


# ------------------------------------------------------------- the few-cluster grids


@cache
def _few_cluster_draws(sizes: str, clusters: int) -> Realised:
    """What was drawn over one ``(sizes, J)`` cell of ``clustered-few-cluster-tmle``."""
    from tests.studies import clustered_few_cluster_properties as properties
    from tests.studies.clustered_few_cluster_tmle import PROPERTY_REPLICATES

    if sizes == "equal10":
        return _equal(
            properties.draw(sizes, clusters, properties._seed(sizes, clusters, 0))["cluster"],
            clusters,
            10,
        )
    seeds = [properties._seed(sizes, clusters, r) for r in range(PROPERTY_REPLICATES)]
    return _by_sizes(
        _sizes_checked(
            _informative_sizes(clusters),
            seeds,
            lambda seed: properties.draw(sizes, clusters, seed),
        )
    )


def _few_cluster(fit: str) -> Realised:
    """What was drawn over every grid cell of ``clustered-few-cluster-tmle`` that fits ``fit``."""
    from tests.studies import clustered_few_cluster_tmle as study

    return _largest(
        _few_cluster_draws(sizes, clusters)
        for clusters in study.CLUSTER_COUNTS
        for sizes in study.SIZE_LAWS
        if fit in study.fits_at(clusters, sizes)
    )


def _t11_in_sample() -> Realised:
    """T11.in_sample: ``few_cluster_reference``, the ``tmle_in_sample`` fits.

    4,000 replicates per cell at J = 10, 20 and 30, on ``equal10`` and on the informative law
    (sizes uniform on 2 to 18).
    """
    return _few_cluster("tmle_in_sample")


def _t11_stacked() -> Realised:
    """T11.stacked: ``few_cluster_reference``, the ``tmle_crossfit`` fits.

    4,000 replicates per cell at J = 10, 20 and 30, on ``equal10`` and on the informative law.
    """
    return _few_cluster("tmle_crossfit")


def _t11_fold_evaluated() -> Realised:
    """T11.fold_evaluated: ``few_cluster_reference``, the ``tmle_cv_evaluation`` fits.

    4,000 replicates per cell at J = 10, 20 and 30 on ``equal10`` only: the package refuses
    the fold-evaluated fit at unequal sizes, so that cell left the grid.
    """
    return _few_cluster("tmle_cv_evaluation")


def _d05() -> Realised:
    """D05: ``few_cluster_reference``, the ``drtmle_crossfit`` fits.

    4,000 replicates per cell at J = 10, 20 and 30, on ``equal10`` and on the informative law.
    """
    return _few_cluster("drtmle_crossfit")


def _g06() -> Realised:
    """G06: ``few_cluster_reference/ltmle_in_sample``.

    4,000 replicates per cell at J = 20 and 30 (``LTMLE_MINIMUM_CLUSTERS``), on ``equal10``
    and on the informative law.
    """
    return _few_cluster("ltmle_in_sample")


def _t12() -> Realised:
    """T12: ``clustered-in-sample-tmle`` ``few_cluster_reference``.

    8,000 replicates per cell at J = 40, 60 and 100 of three laws: ``equal10_arms`` (equal
    clusters of 10), and ``unequal_informative`` and ``unequal_crt`` (sizes uniform on 2 to
    18).
    """
    from tests.studies import clustered_in_sample_properties as properties
    from tests.studies import clustered_in_sample_tmle as study

    def seed(law: str, clusters: int, replicate: int) -> int:
        return properties.sample_seed(properties.PROPERTY_STREAM, law, clusters, replicate)

    parts = []
    for law in study.LAWS:
        for clusters in study.CLUSTER_COUNTS:
            if law in study.EQUAL_LAWS:
                frame = study.draw(law, clusters, seed(law, clusters, 0))
                parts.append(_equal(frame["cluster"], clusters, study.CLUSTER_ROWS))
                continue
            seeds = [seed(law, clusters, r) for r in range(study.PROPERTY_REPLICATES)]
            full_draw = partial(study.draw, law, clusters)
            parts.append(_by_sizes(_sizes_checked(_informative_sizes(clusters), seeds, full_draw)))
    return _largest(parts)


# ------------------------------------------------------------------- learned rules


def _t37_clustered() -> Realised:
    """T37.clustered: ``learned-rule-compositions`` ``clustered``.

    The ``clustered`` law's 4,000 primary replicates and the 8,400 of its gated property cell
    ``interval_calibration/clustered__declared``, all at n = 2,000, 200 equal clusters of 10
    (each read at replicate 0).
    """
    from tests.studies import _learned_rule_compositions_law as law
    from tests.studies import learned_rule_compositions as study
    from tests.studies import learned_rule_compositions_properties as properties

    size = law.CLUSTER_SIZES["clustered"]
    primary, _ = study.draw_scenario("clustered", study.PRIMARY_N, 0)
    (key,) = (
        key
        for key in properties._payloads(properties.STUDY, 1)
        if key[0][1] == "clustered__declared"
    )
    return _largest(
        _equal(frame["cluster"], study.PRIMARY_N // size, size)
        for frame in (primary, properties._draw(key))
    )


def _t37_few_cluster() -> Realised:
    """T37.few_cluster: ``interval_calibration/clustered_few__declared``.

    8,400 replicates at n = 1,020, 30 equal clusters of 34 (read at replicate 0).
    """
    from tests.studies import _learned_rule_compositions_law as law
    from tests.studies import learned_rule_compositions_properties as properties

    (key,) = (
        key
        for key in properties._payloads(properties.STUDY, 1)
        if key[0][1] == "clustered_few__declared"
    )
    size = law.CLUSTER_SIZES["clustered_few"]
    return _equal(properties._draw(key)["cluster"], properties.FEW_CLUSTER_N // size, size)


@cache
def _t42() -> Realised:
    """T42.clustered and T42.clustered_equal_sizes: ``learned-rule-stacked`` ``clustered``.

    The ``clustered`` law's 2,000 primary replicates and the 8,800 of its gated property cell
    ``interval_calibration/clustered__declared``: 200 clusters whose sizes are
    5 + Binomial(10, expit(1.5 z_j)), drawn after the cluster effects z_j from the same
    generator.
    """
    from tests.studies import _learned_rule_stacked_law as law
    from tests.studies import learned_rule_stacked as study
    from tests.studies import learned_rule_stacked_properties as properties
    from tests.studies.evidence.seeds import replicate_seed

    clusters = study.PRIMARY_N // law.MEAN_SIZE

    def sizes_of(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.normal(0.0, 1.0, clusters)
        return np.asarray(law.SIZE_FLOOR + rng.binomial(law.SIZE_TRIALS, law.size_probability(z)))

    def full_draw(seed: int) -> Any:
        return law.draw("clustered", study.PRIMARY_N, seed)

    primary = [replicate_seed(study.STUDY, "clustered", r) for r in range(study.PRIMARY_REPLICATES)]
    # A property key is (family, label, replicate, n, requested, sample seed, fold seed, law).
    declared = [
        key[0][5]
        for key in properties._payloads(properties.STUDY, None)
        if key[0][1] == "clustered__declared"
    ]
    return _largest(
        _by_sizes(_sizes_checked(sizes_of, seeds, full_draw)) for seeds in (primary, declared)
    )


# ------------------------------------------------------------- other point rows


def _t29_clustered() -> Realised:
    """T29.clustered: ``mar-attributable-tmle`` ``binary_mar_attributable_clustered``.

    800 primary replicates at n = 2,000, 100 equal clusters of 20 (read at replicate 0).
    """
    from tests.studies import canonical_mar_attributable as study

    frame, _ = study.draw_scenario(study.CLUSTERED, study.PRIMARY_N, 0)
    return _equal(frame["cluster"], study.CLUSTERS, study.CLUSTER_SIZE)


def _c10_clustered() -> Realised:
    """C10.clustered: ``ctmle-derivative`` ``clustered_inference/cluster_robust``.

    2,400 replicates at n = 2,000, 100 equal clusters of 20 (read at replicate 0).
    """
    from tests.studies import ctmle_derivative_properties as properties

    (cell,) = (
        cell
        for cell in properties.cells()
        if (cell.family, cell.cell) == ("clustered_inference", "cluster_robust")
    )
    size = cell.law.clusters
    assert size is not None
    return _equal(properties._draw((cell, 0))["cluster"], cell.n // size, size)


@cache
def _adaptive_iptw_clustered() -> tuple[np.ndarray, ...]:
    """The cluster sizes of every draw of the ``cl_known`` scene of ``adaptive-iptw``."""
    from tests.studies import adaptive_iptw_properties as properties
    from tests.studies import canonical_adaptive_iptw as study

    scene = study.SCENES["cl_known"]
    seeds = [properties._sample_seed(scene.name, r) for r in range(scene.replicates)]
    return tuple(
        _sizes_checked(
            _informative_sizes(scene.n),
            seeds,
            lambda seed: study.draw_frame(scene.law, scene.n, seed),
        )
    )


def _ai_known_clustered() -> Realised:
    """AI.known_clustered: ``interval_calibration/*__known_clustered__correctly_specified``.

    The ``cl_known`` fit on all 4,400 draws of the ``cl_known`` scene: 200 clusters of the
    informative law's sizes, uniform on 2 to 18.
    """
    return _by_sizes(_adaptive_iptw_clustered())


def _ai_points_clustered() -> Realised:
    """AI.points_clustered: ``bias/*__clustered``.

    The ``cl_estimated`` fit on the first 1,200 draws (``R_BIAS``) of the ``cl_known`` scene.
    """
    from tests.studies import canonical_adaptive_iptw as study

    scene = study.SCENES["cl_known"]
    return _by_sizes(_adaptive_iptw_clustered()[: scene.extra_replicates])


def _t49_clustered() -> Realised:
    """T49.clustered: ``clustered_4k`` and ``band_clustered_4k``.

    ``conditional-projection``: 4,800 replicates; ``projection-evidence``: 2,400. Both at
    n = 4,000, 800 equal clusters of 5 (each read at replicate 0).
    """
    from tests.studies import conditional_projection_properties as projection
    from tests.studies import projection_evidence_properties as evidence

    parts = [
        projection._draw("clustered_4k", 0)[0],
        evidence._draw("band_clustered_4k", 0, "property")[0],
    ]
    return _largest(_equal(frame["cluster"], 800, 5) for frame in parts)


def _t_case_control_design_ii() -> Realised:
    """T-case-control.design-ii: ``case_control_design_ii_j2_*``.

    3,600 replicates of design II at 2,000 cases, matched sets of one case and two controls,
    at the library's design weights: 1 on a case and ``(1 - q(m)) / (q(m) J)`` on a control.
    Every set holds three rows; its weight mass is ``1 / q(m)`` at the case's band ``m``. The
    bands of the first 2,000 cases come from the population stream's first batches, drawn as
    ``_population`` draws them.
    """
    from tests.studies import _case_control_known_prevalence_law as law
    from tests.studies import case_control_known_prevalence_properties as properties
    from tests.studies.evidence.seeds import stream_seed

    design = "design_ii_j2"
    _, controls = law.DESIGNS[design]
    n1 = properties.CALIBRATION_N
    batch = int(4 * n1 / law.PREVALENCE)
    q = np.array([law.PREVALENCE_GIVEN_MATCH[m] for m in range(3)])

    def case_bands(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        bands: list[np.ndarray] = []
        found = 0
        while found < n1:
            w1 = rng.normal(size=batch)
            w2 = rng.binomial(1, law.P_W2, batch).astype(float)
            a = rng.binomial(1, law.treatment(w1, w2)).astype(float)
            y = rng.binomial(1, law.outcome(law.GAMMA, a, w1, w2))
            bands.append(law.band(w1[y == 1]))
            found += int(y.sum())
        return np.concatenate(bands)[:n1]

    def imbalance(bands: np.ndarray) -> Realised:
        labels = np.repeat(np.arange(n1), 1 + controls)
        control = (1.0 - q[bands]) / (q[bands] * controls)
        weights = np.column_stack([np.ones(n1), *([control] * controls)]).reshape(-1)
        return _realised(labels, weights=weights)

    seeds = [
        stream_seed(properties.STUDY, "property_sample", properties.FAMILY, design, r)
        for r in range(properties.CALIBRATION_REPLICATES)
    ]
    first = law.draw(design, n1, seeds[0])
    expected = _realised(first["set"], weights=first["w_own"])
    drawn = imbalance(case_bands(seeds[0]))
    if drawn.clusters != expected.clusters or not np.allclose(
        drawn.imbalance, expected.imbalance, rtol=1e-12, atol=0.0
    ):
        raise AssertionError("the case bands do not reproduce the design-II draw at replicate 0")
    return _largest(imbalance(case_bands(seed)) for seed in seeds)


# ---------------------------------------------------------------- longitudinal rows


def _unequal40(clusters: int, seeds: Sequence[int], full_draw: Callable[[int], Any]) -> Realised:
    """What was drawn in ``unequal40`` draws of the clustered longitudinal laws.

    Their sizes come from the child stream ``[seed, 7, 0]`` (:func:`cluster_sizes`).
    """
    from tests.studies import clustered_longitudinal_laws as law

    return _by_sizes(
        _sizes_checked(
            lambda seed: law.cluster_sizes("unequal40", clusters, seed),
            seeds,
            full_draw,
            column="id",
        )
    )


def _g05_cross_fitted() -> Realised:
    """G05.cross_fitted: the ``clustered_inference`` and ``simultaneous_coverage`` cells at equal40.

    ``clustered-cross-fitted-ltmle``, 100 clusters of 40 per draw: the end-of-study law's static
    and dynamic pairs and the survival law (6,000 replicates each), and the band cell (2,400
    replicates), read at replicate 0. The row licenses the band and the dynamic contrast, which
    only equal40 cells measured, so the gated ``cluster_robust_unequal`` cell (``unequal40``,
    sizes 10 to 70, the static Wald interval alone) does not widen it: a widening cell must gate
    every kind and target the row licenses (X182-F13 plan, Limits).
    """
    from tests.studies import clustered_crossfit_ltmle as study
    from tests.studies import clustered_crossfit_ltmle_properties as properties

    clusters, size = study.CLUSTERS, study.CLUSTER_SIZE
    parts = [
        _equal(
            properties.draw_kind(kind, properties._seed(properties.CLUSTERED, kind, 0))[0]["id"],
            clusters,
            size,
        )
        for kind in ("end_of_study", "survival")
    ]
    parts.append(_equal(properties._draw_band((0, 1))[0]["id"], clusters, size))
    return _largest(parts)


def _g05_in_sample() -> Realised:
    """G05.in_sample: ``full-refit-bootstrap`` ``boot_ey_clustered``.

    4,000 replicates of 60 equal clusters of 25 (read at replicate 0).
    """
    from tests.studies import canonical_full_refit_bootstrap as study
    from tests.studies import full_refit_bootstrap_properties as properties

    (spec,) = (cell for cell in study.CELLS if cell["label"] == "boot_ey_clustered")
    frame = properties._sample(spec["group"], spec, 0)
    return _equal(frame["cluster"], study.CLUSTERS, study.CLUSTER_SIZE)


def _g07() -> Realised:
    """G07: ``few-cluster-cross-fitted-ltmle`` ``few_cluster_reference/ltmle_crossfit``.

    4,000 replicates per cell at J = 20 and 30, of ``equal40`` (read at replicate 0) and of
    ``unequal40`` (sizes uniform on 10 to 70).
    """
    from tests.studies import few_cluster_crossfit_ltmle as study
    from tests.studies import few_cluster_crossfit_properties as properties

    def unequal(clusters: int) -> Realised:
        def full_draw(seed: int) -> Any:
            return properties.draw("unequal40", clusters, seed)[0]

        seeds = [
            properties._seed("unequal40", clusters, r) for r in range(study.PROPERTY_REPLICATES)
        ]
        return _unequal40(clusters, seeds, full_draw)

    parts = []
    for clusters in study.CLUSTER_COUNTS:
        seed = properties._seed("equal40", clusters, 0)
        frame, _ = properties.draw("equal40", clusters, seed)
        parts.append(_equal(frame["id"], clusters, study.CLUSTER_SIZE))
        parts.append(unequal(clusters))
    return _largest(parts)


def _point_survival(module: Any, label: str) -> Realised:
    """One clustered cell of a point-survival study, 25 equal clusters of 80 (replicate 0)."""
    seed = module._seed("clustered_inference", label, 0)
    frame = module.draw(label, module.CLUSTER_N, seed)
    return _equal(frame["id"], module.CLUSTER_N // module.CLUSTER_SIZE, module.CLUSTER_SIZE)


def _g16() -> Realised:
    """G16: ``point-treatment-survival`` ``clustered_t5``.

    1,600 replicates at n = 2,000, 25 equal clusters of 80 (read at replicate 0).
    """
    from tests.studies import point_survival_properties as properties

    return _point_survival(properties, "clustered_t5")


def _g31_clustered() -> Realised:
    """G31.clustered: ``point-survival-curve`` ``clustered_t5``.

    4,800 replicates at n = 2,000, 25 equal clusters of 80 (read at replicate 0).
    """
    from tests.studies import point_survival_curve_properties as properties

    return _point_survival(properties, "clustered_t5")


def _g31_clustered_per_horizon() -> Realised:
    """G31.clustered_per_horizon: ``point-survival-curve`` ``clustered_t5_per_horizon``.

    4,800 replicates at n = 2,000, 25 equal clusters of 80 (read at replicate 0).
    """
    from tests.studies import point_survival_curve_properties as properties

    return _point_survival(properties, "clustered_t5_per_horizon")


def _longitudinal_sdr(label: str) -> Realised:
    """One ``clustered_calibration`` cell of ``longitudinal-sdr``, read at replicate 0."""
    from tests.studies import longitudinal_sdr_properties as properties

    clusters, sizes = properties.CLUSTER_LAYOUT[label]
    frame, _ = properties.clustered_draw(label, properties._seed("clustered_calibration", label, 0))
    return _equal(frame["id"], clusters, int(sizes.removeprefix("equal")))


def _g26_clusters_200() -> Realised:
    """G26.clusters_200: ``longitudinal-sdr`` ``clusters_200``.

    4,000 replicates, 200 equal clusters of 10 (read at replicate 0).
    """
    return _longitudinal_sdr("clusters_200")


def _g26_clusters_20() -> Realised:
    """G26.clusters_20: ``longitudinal-sdr`` ``clusters_20``.

    4,000 replicates, 20 equal clusters of 100 (read at replicate 0).
    """
    return _longitudinal_sdr("clusters_20")


def _g34_clustered() -> Realised:
    """G34.clustered: ``longitudinal-incremental-dropout`` ``mean_x2__cluster_robust``.

    3,000 replicates of law ``Ck`` at n = 8,000, 800 equal clusters of 10 (read at
    replicate 0).
    """
    from tests.studies import longitudinal_incremental_dropout_properties as properties

    frame = properties._draw_fit_set(
        ("clustered_inference", "law_ck", 0, properties.CLUSTER_N, properties.CLUSTER_REPLICATES)
    )
    size = properties.CLUSTER_SIZE
    return _equal(frame["id"], properties.CLUSTER_N // size, size)


def _g42_clustered() -> Realised:
    """G42.clustered: ``structural-nested-mean`` ``interval_calibration/s2c_*``.

    The ``calibration_s2c`` draws, 8,000 replicates at n = 2,000 of setup ``S2C``, 200 equal
    clusters of 10 (read at replicate 0). ``snmm-clustered-thin``: the ``spread0``, ``spread1`` and
    ``packed`` samples, 250 equal clusters of 8 and 200 of 10 (each read at its first attempt).
    """
    from tests.studies import snmm_clustered_thin as thin
    from tests.studies import structural_nested_mean_laws as laws
    from tests.studies import structural_nested_mean_properties as properties

    frame = properties.draw("calibration_s2c", 0)
    n = properties.FIT_SETS["calibration_s2c"].n
    parts = [_equal(frame["id"], n // laws.CLUSTER_SIZE, laws.CLUSTER_SIZE)]
    for name in ("spread0", "spread1", "packed"):
        sizes = thin.CELLS[name].sizes
        drawn = thin.draw(thin.CELLS[name], thin.sample_rng(name, 0, 0))
        parts.append(_equal(drawn["id"], len(sizes), sizes[0]))
    return _largest(parts)


def _g44_law_c() -> Realised:
    """G44.law_c: ``longitudinal-repeated-crossfit`` law C cells.

    ``interval_calibration`` (``calibration_c``, 24,000 replicates) and
    ``simultaneous_coverage`` (``band_c``, 2,400), both law ``Ck`` at n = 8,000, 800 equal
    clusters of 10 (each read at replicate 0).
    """
    from tests.studies import longitudinal_repeated_crossfit as study
    from tests.studies import longitudinal_repeated_crossfit_properties as properties

    parts = []
    for name in ("calibration_c", "band_c"):
        frame = properties.draw((name, 0, 0))
        n = properties.FIT_SETS[name][2]
        parts.append(_equal(frame["id"], n // study.CLUSTER_SIZE, study.CLUSTER_SIZE))
    return _largest(parts)


#: Each clustered or ``t``-tier support row, and the function that recomputes the unrounded
#: ``(by_rows, by_weight)`` maxima and the fewest clusters over every dataset its licensing
#: cells drew.
REALISED: dict[str, Callable[[], Realised]] = {
    "T10.unweighted": _t10_unweighted,
    "T10.cluster_average": _t10_cluster_average,
    "T10.fold_evaluated": _t10_fold_evaluated,
    "T11.in_sample": _t11_in_sample,
    "T11.stacked": _t11_stacked,
    "T11.fold_evaluated": _t11_fold_evaluated,
    "T12": _t12,
    "T37.clustered": _t37_clustered,
    "T37.few_cluster": _t37_few_cluster,
    "T42.clustered": _t42,
    "T42.clustered_equal_sizes": _t42,
    "T29.clustered": _t29_clustered,
    "D04": _d04,
    "D05": _d05,
    "C10.clustered": _c10_clustered,
    "AI.known_clustered": _ai_known_clustered,
    "AI.points_clustered": _ai_points_clustered,
    "T49.clustered": _t49_clustered,
    "T-case-control.design-ii": _t_case_control_design_ii,
    "G05.cross_fitted": _g05_cross_fitted,
    "G05.in_sample": _g05_in_sample,
    "G06": _g06,
    "G07": _g07,
    "G16": _g16,
    "G31.clustered": _g31_clustered,
    "G31.clustered_per_horizon": _g31_clustered_per_horizon,
    "G26.clusters_200": _g26_clusters_200,
    "G26.clusters_20": _g26_clusters_20,
    "G34.clustered": _g34_clustered,
    "G42.clustered": _g42_clustered,
    "G44.law_c": _g44_law_c,
}
