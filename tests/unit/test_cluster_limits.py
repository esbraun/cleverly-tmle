"""Every clustered support row covers only the cluster imbalance and count its cells drew.

A clustered fit's key holds ``cluster_size``, its largest cluster over the mean cluster by rows
and by weight (:func:`cleverly._support.cluster_imbalance`, two decimals), and
``cluster_count``, its fewest positive-mass clusters over the fit and each baseline stratum
(:func:`cleverly.inference.cluster.fewest_clusters`). Each row on the ``clustered`` or ``t``
tier declares the realised maximum imbalance over its licensing cells' draws in
:data:`cleverly._support_rows.CLUSTER_LIMITS`, rounded up, and covers a fit only up to it
(X182-F13); it declares the fewest clusters they drew in
:data:`cleverly._support_rows.CLUSTER_COUNTS`, and covers a fit only down to it (X182-F14).
These tests recompute each declared value from the studies' own draws
(:mod:`tests.studies.evidence.cluster_limits`), check the option rules at their edges, and
witness the label on rows of each key builder with mutation controls.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import _support
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import (
    CLUSTER_COUNT,
    CLUSTER_SIZE,
    _cluster_count,
    _cluster_imbalance,
    cluster_imbalance,
    measured_imbalance,
    option_covered,
    options_covered,
    registered_rows,
)
from cleverly._support_rows import CLUSTER_COUNTS, CLUSTER_LIMITS

CLUSTERED = {row.id: row for row in registered_rows() if row.key.dependence in ("clustered", "t")}


class TestTheTable:
    def test_every_clustered_row_declares_a_limit_and_a_count(self) -> None:
        assert set(CLUSTERED) == set(CLUSTER_LIMITS) == set(CLUSTER_COUNTS)

    @pytest.mark.parametrize("row_id", sorted(CLUSTER_LIMITS))
    def test_the_row_key_holds_its_limit_and_its_text(self, row_id: str) -> None:
        row = CLUSTERED[row_id]
        assert dict(row.key.options)[CLUSTER_SIZE] == CLUSTER_LIMITS[row_id]
        assert dict(row.key.options)[CLUSTER_COUNT] == CLUSTER_COUNTS[row_id]
        assert any("times the mean cluster size" in text for text in row.limits)
        assert any(
            f"no fewer than {CLUSTER_COUNTS[row_id]} clusters" in text for text in row.limits
        )

    def test_no_unclustered_row_holds_the_options(self) -> None:
        for row in registered_rows():
            if row.id not in CLUSTER_LIMITS:
                assert CLUSTER_SIZE not in dict(row.key.options), row.id
                assert CLUSTER_COUNT not in dict(row.key.options), row.id

    def test_no_row_declares_the_old_qualifier(self) -> None:
        assert not any("large_clusters" in row.key.qualifiers for row in registered_rows())


@pytest.mark.parametrize("row_id", sorted(CLUSTER_LIMITS))
def test_the_declared_limit_and_count_are_what_the_cells_drew(row_id: str) -> None:
    # A limit above what the cells drew, or a count below it, would widen the row silently;
    # the other way, narrow it.
    from tests.studies.evidence.cluster_limits import REALISED

    realised = REALISED[row_id]()
    by_rows, by_weight = realised.imbalance
    assert CLUSTER_LIMITS[row_id] == (measured_imbalance(by_rows), measured_imbalance(by_weight))
    assert CLUSTER_COUNTS[row_id] == realised.clusters


class TestTheStatistic:
    def test_equal_clusters_read_one(self) -> None:
        assert cluster_imbalance(np.repeat(np.arange(5), 4)) == (1.0, 1.0)

    def test_zero_weight_rows_and_clusters_do_not_count(self) -> None:
        cluster = np.repeat(np.arange(4), [4, 4, 4, 8])
        weights = np.ones(cluster.size)
        weights[-4:] = 0.0  # the large cluster's extra rows carry no weight
        assert cluster_imbalance(cluster, weights) == (1.0, 1.0)
        weights[:4] = 0.0  # a cluster with no mass does not count toward the mean
        assert cluster_imbalance(cluster, weights) == (1.0, 1.0)

    def test_by_weight_reads_the_mass(self) -> None:
        cluster = np.repeat(np.arange(4), 3)
        weights = np.where(cluster == 0, 3.0, 1.0)
        assert cluster_imbalance(cluster, weights) == (1.0, 2.0)

    def test_strata_take_the_largest(self) -> None:
        # The whole fit reads 8 / 5.5; the second stratum, clusters of 2 and 8, reads 8 / 5.
        cluster = np.repeat(np.arange(4), [6, 6, 2, 8])
        strata = np.repeat([0, 0, 1, 1], [6, 6, 2, 8])
        assert cluster_imbalance(cluster)[0] == pytest.approx(8 / 5.5)
        assert cluster_imbalance(cluster, strata=strata)[0] == pytest.approx(1.6)

    def test_one_dropped_row_keeps_an_equal_fit_at_one(self) -> None:
        sizes = np.full(20, 18)
        sizes[0] = 17
        data = pd.Series(np.repeat(np.arange(20), sizes))
        assert _cluster_imbalance(type("D", (), {"cluster": data})()) == (1.0, 1.0)

    def test_the_fit_rounds_half_up_and_the_row_rounds_up(self) -> None:
        assert measured_imbalance(2.0001) == 2.01
        assert measured_imbalance(2.0) == 2.0
        assert _support._half_up(1.005) == 1.01
        assert _support._half_up(2.6149) == 2.61

    def test_a_replicate_design_holds_no_imbalance_and_no_count(self) -> None:
        data = type("D", (), {"cluster": np.arange(4), "replicates": np.ones((4, 2))})()
        assert _cluster_imbalance(data) is None
        assert _cluster_count(data) is None

    def test_the_count_reads_positive_mass_clusters_and_the_fewest_stratum(self) -> None:
        cluster = np.repeat(np.arange(6), 3)
        weights = np.where(cluster == 0, 0.0, 1.0)
        strata = (cluster >= 4).astype(int)
        data = type(
            "D",
            (),
            {"cluster": cluster, "weights": weights, "is_weighted": True, "strata": strata},
        )()
        # Five clusters carry mass; the second stratum holds two of them.
        assert _cluster_count(data) == 2
        data.strata = None
        assert _cluster_count(data) == 5


class TestTheOptionRule:
    def test_each_number_is_bounded(self) -> None:
        assert option_covered(CLUSTER_SIZE, (2.61, 2.61), (2.61, 2.61))
        assert not option_covered(CLUSTER_SIZE, (2.62, 1.0), (2.61, 2.61))
        assert not option_covered(CLUSTER_SIZE, (1.0, 1.01), (2.0, 1.0))

    def test_the_option_is_required_on_both_sides(self) -> None:
        row = (("n_folds", 5), (CLUSTER_SIZE, (2.0, 2.0)))
        assert options_covered((("n_folds", 5), (CLUSTER_SIZE, (1.0, 1.0))), row)
        assert not options_covered((("n_folds", 5),), row)
        assert not options_covered(row, (("n_folds", 5),))

    def test_the_count_is_a_lower_bound(self) -> None:
        assert option_covered(CLUSTER_COUNT, 200, 200)
        assert option_covered(CLUSTER_COUNT, 5000, 200)
        assert not option_covered(CLUSTER_COUNT, 199, 200)

    def test_the_count_is_required_on_both_sides(self) -> None:
        row = ((CLUSTER_COUNT, 200), (CLUSTER_SIZE, (2.0, 2.0)))
        assert options_covered(((CLUSTER_COUNT, 250), (CLUSTER_SIZE, (1.0, 1.0))), row)
        assert not options_covered(((CLUSTER_SIZE, (1.0, 1.0)),), row)
        assert not options_covered(row, ((CLUSTER_SIZE, (2.0, 2.0)),))

    def test_the_plain_reason_names_the_cluster_count(self) -> None:
        reason = (
            "No registered row covers this configuration. Nearest row: T10.unweighted, "
            "differing on options (cluster_count)."
        )
        assert "differs in cluster count." in plain_support_reason(reason)

    def test_the_plain_reason_names_cluster_sizes(self) -> None:
        reason = (
            "No registered row covers this configuration. Nearest row: T12, differing on "
            "options (cluster_size and n_folds=5)."
        )
        text = plain_support_reason(reason)
        assert "cluster sizes and estimator options (n_folds=5)" in text
        alone = plain_support_reason(reason.replace(" and n_folds=5", ""))
        assert "differs in cluster sizes." in alone
        assert "estimator options" not in alone


def _tmle_fit(sizes: tuple[int, ...], *, cross_fit: bool, weights: Any = None) -> Any:
    """A binary TMLE fit with GLM nuisances on clusters of ``sizes``."""
    from cleverly.estimators import TMLE
    from cleverly.learners import GLM

    rng = np.random.default_rng(3)
    n = sum(sizes)
    w1, w2 = rng.standard_normal(n), rng.standard_normal(n)
    a = rng.binomial(1, 1 / (1 + np.exp(-0.3 * w1)))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.4 * a + 0.3 * w1 - 0.2 * w2))))
    frame = pd.DataFrame({"Y": y, "A": a, "W1": w1, "W2": w2})
    frame["cluster"] = np.repeat(np.arange(len(sizes)), sizes)
    roles: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]}
    if weights is not None:
        frame["w"] = weights(frame["cluster"].to_numpy())
        roles["weights"] = "w"
    settings: dict[str, Any] = {
        "outcome_learner": GLM(family="binomial"),
        "treatment_learner": GLM(family="binomial"),
        "estimands": ("ate",),
        "simultaneous": False,
    }
    if not cross_fit:
        settings["cross_fit"] = False
    return TMLE(**settings).fit(frame, id="cluster", **roles).single()["ate"].support


#: A cross-fitted fit at 200 clusters whose largest holds 60 rows: 5.85 times the mean, where
#: T10.unweighted measured 2.05. (X182-F13's witness held 2000 rows, which now also reads the
#: fold-training floor, so its reason would not isolate this rule.)
DOMINANT_CROSS_FITTED = (60,) + (10,) * 199
#: An in-sample fit at 30 clusters (the t tier) whose largest holds 40 rows: 6.49 times the
#: mean, where T11.in_sample measured 3.34. (X182-F13's witness, (18,) + (2,) * 9, now reads
#: below the in-sample floor in effective clusters, so its reason would not isolate this rule.)
DOMINANT_IN_SAMPLE = (40,) + (5,) * 29


@pytest.mark.usefixtures("without_sparse_arm_label")
class TestTheWitnesses:
    def test_a_dominant_cross_fitted_cluster_reads_experimental(self) -> None:
        support = _tmle_fit(DOMINANT_CROSS_FITTED, cross_fit=True)
        assert support.label == "experimental"
        assert "cluster_size" in support.reason

    def test_a_dominant_in_sample_cluster_reads_experimental(self) -> None:
        support = _tmle_fit(DOMINANT_IN_SAMPLE, cross_fit=False)
        assert support.label == "experimental"
        assert "times the mean cluster size" in support.reason

    @pytest.mark.parametrize(
        ("sizes", "cross_fit"), [(DOMINANT_CROSS_FITTED, True), (DOMINANT_IN_SAMPLE, False)]
    )
    def test_mutation_with_equal_clusters_reads_supported(
        self, sizes: tuple[int, ...], cross_fit: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The label change is the option's alone: read as equal clusters, the fits keep a row.
        monkeypatch.setattr(_support, "_cluster_imbalance", lambda data: (1.0, 1.0))
        support = _tmle_fit(sizes, cross_fit=cross_fit)
        assert support.label == "supported"

    def test_mutation_without_the_option_matches_no_clustered_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A fit key that lacks the option (a builder that skipped it) matches no clustered row.
        monkeypatch.setattr(_support, "_cluster_imbalance", lambda data: None)
        support = _tmle_fit((10,) * 200, cross_fit=True)
        assert support.label == "experimental"

    def test_at_the_limit_the_row_holds_and_one_step_past_it_does_not(self) -> None:
        # T10.unweighted measured up to 2.05. One cluster of 19 beside 76 of 8 and 123 of 10
        # reads 2.0463, which rounds to 2.05; one of 21 beside 23 of 11 and 176 of 10 reads
        # 2.0649, which rounds to 2.06.
        at = (19,) + (8,) * 76 + (10,) * 123
        past = (21,) + (11,) * 23 + (10,) * 176
        for sizes, rounded in ((at, 2.05), (past, 2.06)):
            labels = np.repeat(np.arange(200), sizes)
            assert _support._half_up(cluster_imbalance(labels)[0]) == rounded
        assert _tmle_fit(at, cross_fit=True).row == "T10.unweighted"
        assert _tmle_fit(past, cross_fit=True).label == "experimental"

    def test_a_weight_imbalance_past_the_row_reads_experimental(self) -> None:
        # T10.cluster_average measured equal cluster masses (weights 1/n_j); doubling one
        # cluster's weights leaves the row imbalance but not the weight imbalance.
        sizes = tuple(int(size) for size in np.random.default_rng(0).integers(2, 19, 200))

        def cluster_average(cluster: Any) -> Any:
            return 1.0 / np.bincount(cluster)[cluster]

        def heavier(cluster: Any) -> Any:
            return cluster_average(cluster) * np.where(cluster == 0, 2.0, 1.0)

        fine = _tmle_fit(sizes, cross_fit=True, weights=cluster_average)
        heavy = _tmle_fit(sizes, cross_fit=True, weights=heavier)
        assert (fine.label, fine.row) == ("supported", "T10.cluster_average")
        assert heavy.label == "experimental"


#: The sentence a fit with fewer clusters than the nearest row's cells drew reads (X182-F14).
FEWER_CLUSTERS = "clusters; the nearest row's study measured no fewer than"


@pytest.mark.usefixtures("without_sparse_arm_label")
class TestTheCountWitnesses:
    # T10.unweighted's cells drew 200 clusters (clustered_binary and the informative law).
    def test_at_the_count_the_row_holds(self) -> None:
        support = _tmle_fit((10,) * 200, cross_fit=True)
        assert (support.label, support.row) == ("supported", "T10.unweighted")

    def test_one_cluster_fewer_reads_experimental(self) -> None:
        support = _tmle_fit((10,) * 199, cross_fit=True)
        assert support.label == "experimental"
        assert f"The fit has 199 {FEWER_CLUSTERS} 200." in support.reason
        assert "cluster_count" in support.reason
        assert "cluster_size" not in support.reason

    def test_forty_clusters_on_a_large_j_row_read_experimental(self) -> None:
        # The library-wide clustered floor is 40; the row's own count is 200 (X182-F14).
        support = _tmle_fit((10,) * 40, cross_fit=True)
        assert support.label == "experimental"
        assert f"The fit has 40 {FEWER_CLUSTERS} 200." in support.reason

    @pytest.mark.parametrize("clusters", [199, 40])
    def test_mutation_with_enough_clusters_reads_supported(
        self, clusters: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The label change is the count's alone: read as 200 clusters, the fits keep the row.
        monkeypatch.setattr(_support, "_cluster_count", lambda data: 200)
        support = _tmle_fit((10,) * clusters, cross_fit=True)
        assert (support.label, support.row) == ("supported", "T10.unweighted")

    def test_mutation_without_the_count_matches_no_clustered_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_support, "_cluster_count", lambda data: None)
        assert _tmle_fit((10,) * 200, cross_fit=True).label == "experimental"


@pytest.mark.parametrize("row_id", ["G05.in_sample", "G16", "T49.clustered"])
def test_a_case_below_its_row_count_leaves_the_row(
    row_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A small-count row (G05.in_sample at 60, G16 at 25) and a large-J row (T49 at 800): the
    # case at its row's count reads the row; the same fit read with one cluster fewer reads no
    # row, with the count named, and read with more keeps the row.
    from tests.studies.support_cases import CASES, classification

    case = next(case for case in CASES if case.row == row_id)
    count = CLUSTER_COUNTS[row_id]
    for clusters in (count, count + 1000):
        monkeypatch.setattr(_support, "_cluster_count", lambda data, j=clusters: j)
        held = classification(case)
        assert held.row is not None and held.row.id == row_id
    monkeypatch.setattr(_support, "_cluster_count", lambda data: count - 1)
    moved = classification(case)
    assert moved.row is None
    assert moved.nearest is not None and moved.nearest[0] == row_id
    assert moved.nearest[1] == ("options",)


@pytest.mark.parametrize("row_id", ["G42.clustered", "G26.clusters_200", "G05.cross_fitted"])
def test_a_longitudinal_or_structural_fit_past_its_limit_leaves_the_row(
    row_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The case of the row reads it; the same fit read as more unequal than the row's limit
    # (``longitudinal_key`` and ``structural_key`` hold the option too) reads no row, with the
    # cluster sizes named.
    from tests.studies.support_cases import CASES, classification

    case = next(case for case in CASES if case.row == row_id)
    assert classification(case).row is not None
    assert classification(case).row.id == row_id
    limit = CLUSTER_LIMITS[row_id]
    past = (round(limit[0] + 0.5, 2), round(limit[1] + 0.5, 2))
    monkeypatch.setattr(_support, "_cluster_imbalance", lambda data: past)
    moved = classification(case)
    assert moved.row is None
    assert moved.nearest is not None and moved.nearest[0] == row_id
    assert moved.nearest[1] == ("options",)
