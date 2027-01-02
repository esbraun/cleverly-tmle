"""Clustered fits show a labelled t interval below their floor, and withhold it below 3.

The status table of ``docs/technical-reference/inference.md`` gives two clustered statuses for
``TMLE`` and ``DRTMLE``, and F28 in the roadmap records the measured limits below each floor.

``"few_cluster_plugin"``
    A fit with 3 contributing clusters up to one below its family's floor
    (:data:`~cleverly._inference_status.CLUSTER_INTERVAL_FLOORS`: 9 for in-sample and stacked
    TMLE, 10 for a fit no floor study measures), in sample or cross-fitted, overall or
    in a stratum. Every estimate shows its
    interval on a Student t reference with ``J - 2`` degrees of freedom under the
    experimental label. From 10 to 39 such clusters every estimate keeps the same reference
    and the ordinary status, which ``tests/unit/test_few_cluster_reference.py`` checks.
``"no_cluster_variance_plugin"``
    A fit with fewer than :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS`
    contributing clusters. A t reference has no degree of freedom left, so the fit withholds
    its interval.

The cluster sizes do not enter the status. The cluster total of the curve is
``A_j - N_j psi``, the delta-method curve of the row-weighted mean, so unequal sizes keep the
interval in sample and cross-fitted. ``tests/unit/test_cluster_ratio_variance.py`` checks that
algebra. The unequal fit here is the RM20 probe: ``make_clustered(n=400, cluster_size=10,
seed=7)`` with rows removed from half the clusters, which leaves 315 rows in 40 clusters of 2
to 10 rows. It was the witness of the deleted unequal-size status, and it is now a control.

Each mutation in :class:`TestTheStatusIsTheHooksToWithhold` must fail the check its surface
passes.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import (
    ATE,
    CausalStudy,
    CrossFitting,
    Inference,
    ModelSpec,
    PointTreatment,
    Runtime,
    TMLEMethod,
    _inference_status,
)
from cleverly._inference_status import (
    CLUSTER_INTERVAL_FLOORS,
    DEFAULT_POINT_INTERVAL_CLUSTERS,
    FEW_CLUSTER_ESTIMAND_STATUS,
    FEW_CLUSTER_THRESHOLD,
    POINT_ESTIMAND_FLOORS,
    STATUS_RECORDS,
    UNMEASURED_ESTIMAND_STATUS,
)
from cleverly.datasets import make_clustered
from cleverly.estimators import DRTMLE, TMLE
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.inference import cluster as cluster_module
from cleverly.inference.cluster import cluster_inference_status
from cleverly.sensitivity import marginal as marginal_module
from cleverly.sensitivity import marginal_sensitivity_bounds
from tests.conftest import linear_in_sample
from tests.unit._inference_status_support import (
    ROUTES,
    assert_assessment_note,
    assert_evalue_unavailable,
    assert_keeps_inference,
    assert_rank_exposures_refuses,
    assert_round_trips,
    assert_shows_interval,
    assert_withholds,
    at_or_below,
    restore,
)
from tests.unit._natural_course_support import never_fit_learners

pytestmark = pytest.mark.xdist_group("cluster_status")


@pytest.fixture(scope="module", autouse=True)
def _without_sparse_arm_label() -> Iterator[None]:
    """Set the arm support floors to zero for the whole module, module-scoped fits included.

    The subject here is the cluster floors; the sparse-arm label (X151-F5) would otherwise mask
    the cluster status of a small test fit. ``tests/unit/test_arm_leverage.py`` tests the
    sparse-arm floors, and the ``without_sparse_arm_label`` fixture in ``tests/conftest.py`` does
    the same for one test.
    """
    from cleverly.estimators import _arm_leverage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 0.0)
        patch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)
        yield


#: The estimator module, whose ``cluster_inference_status`` the hook calls. The package
#: re-exports a function named ``tmle``, so the module is imported by its path.
tmle_module = importlib.import_module("cleverly.estimators.tmle")
base_module = importlib.import_module("cleverly.estimators.base")

FEW = "few_cluster_plugin"
NO_CLUSTER = "no_cluster_variance_plugin"

#: A cross-fitted continuous outcome needs its declared range, so every cross-fitted fit
#: here passes one wide enough for ``make_clustered``.
CROSS_FITTED: dict[str, Any] = {"cross_fit": True, "n_folds": 5, "q_bounds": (-15.0, 15.0)}
IN_SAMPLE: dict[str, Any] = {"cross_fit": False}

#: ``ey0`` beside ``ate`` gives the E-value its reported reference-arm mean, so the
#: E-value row of a status fit is unavailable for the status and not for a missing input.
ESTIMANDS = ("ate", "ey0")


def clusters_line(result: Any) -> str:
    """The cluster facts the full summary prints under Settings."""
    (line,) = [
        line
        for line in result.summary(detail="full").section("Settings").lines
        if line.startswith("Clusters: ")
    ]
    return line


def unequal_clusters(frame: Any, seed: int = 7) -> Any:
    """``frame`` with a random 2 to 10 rows kept in each cluster of its first half.

    The RM20 probe's construction. On ``make_clustered(n=400, cluster_size=10, seed=7)``
    it keeps 315 rows in 40 clusters.
    """
    rng = np.random.default_rng(seed)
    clusters = np.sort(frame["cluster"].unique())
    reduced = set(clusters[: len(clusters) // 2].tolist())
    keep: list[int] = []
    for cluster in clusters:
        rows = frame.index[frame["cluster"] == cluster].to_numpy()
        if cluster in reduced:
            rows = rng.choice(rows, size=int(rng.integers(2, 11)), replace=False)
        keep.extend(rows.tolist())
    return frame.loc[sorted(keep)].reset_index(drop=True)


def sizes(frame: Any) -> tuple[int, int, int]:
    """The cluster count and the smallest and largest cluster of ``frame``."""
    counts = frame.groupby("cluster").size()
    return int(counts.size), int(counts.min()), int(counts.max())


def fit(frame: Any, *, estimator: type = TMLE, **settings: Any) -> Any:
    return (
        estimator(**linear_in_sample(estimands=ESTIMANDS, **settings))
        .fit(frame, outcome="Y", treatment="A", id="cluster")
        .single()
    )


@pytest.fixture(scope="module")
def equal_frame() -> Any:
    """40 clusters of 10 rows."""
    return make_clustered(n=400, cluster_size=10, seed=7)[0]


@pytest.fixture(scope="module")
def unequal_frame(equal_frame: Any) -> Any:
    frame = unequal_clusters(equal_frame)
    # The witness that the construction is the probe's: 40 clusters, sizes 2 to 10.
    assert len(frame) == 315
    assert sizes(frame) == (40, 2, 10)
    return frame


#: One below the lowest point-treatment floor the file fits (in-sample TMLE), so every point fit
#: here reads ``few_cluster_plugin`` on it.
FEW_CLUSTERS = CLUSTER_INTERVAL_FLOORS["tmle_in_sample"] - 1


@pytest.fixture(scope="module")
def few_frame() -> Any:
    """5 clusters of 40 rows, one below the in-sample TMLE floor and below every other."""
    frame = make_clustered(n=FEW_CLUSTERS * 40, cluster_size=40, seed=7)[0]
    assert sizes(frame) == (FEW_CLUSTERS, 40, 40)
    return frame


@pytest.fixture(scope="module")
def in_sample_floor_frame() -> Any:
    """6 clusters of 40 rows, at the in-sample TMLE floor."""
    frame = make_clustered(n=(FEW_CLUSTERS + 1) * 40, cluster_size=40, seed=7)[0]
    assert sizes(frame) == (CLUSTER_INTERVAL_FLOORS["tmle_in_sample"], 40, 40)
    return frame


@pytest.fixture(scope="module")
def two_frame() -> Any:
    """2 clusters of 200 rows, one below the smallest count a t reference reads."""
    frame = make_clustered(n=400, cluster_size=200, seed=7)[0]
    assert sizes(frame) == (2, 200, 200)
    return frame


@pytest.fixture(scope="module")
def floor_frame() -> Any:
    """10 clusters of 40 rows, at the floor."""
    frame = make_clustered(n=400, cluster_size=40, seed=7)[0]
    assert sizes(frame) == (DEFAULT_POINT_INTERVAL_CLUSTERS, 40, 40)
    return frame


@pytest.fixture(scope="module", params=[TMLE, DRTMLE], ids=["TMLE", "DRTMLE"])
def unequal_result(request: pytest.FixtureRequest, unequal_frame: Any) -> Any:
    return fit(unequal_frame, estimator=request.param, **CROSS_FITTED)


class TestUnequalCrossFittedClustersKeepTheInterval:
    """The RM20 probe, cross-fitted: once the witness of a status, now a control."""

    def test_the_estimates_keep_their_inference(self, unequal_result: Any) -> None:
        assert_keeps_inference(unequal_result)
        # Forty clusters of 2 to 10 rows hold about 32 effective clusters (X151-F1), so each
        # estimate reads a t reference on its own rows' count, where the raw count of 40 read
        # the normal one.
        dfs = [e.reference_df for e in unequal_result.estimates.values()]
        assert all(df is not None and 28 < df < 38 for df in dfs), dfs

    def test_the_summary_states_the_sizes_it_read(self, unequal_result: Any) -> None:
        assert clusters_line(unequal_result) == "Clusters: 40, sizes 2 to 10."

    def test_the_evalue_is_available(self, unequal_result: Any) -> None:
        assert unequal_result.sensitivity.capability("evalue").available

    @pytest.mark.parametrize(
        "scheme",
        [
            pytest.param({"targeting_scheme": "fold"}, id="fold targeting"),
            pytest.param({"repeats": 2, "simultaneous": False}, id="repeats"),
        ],
    )
    def test_every_cross_fitted_scheme_keeps_the_interval(
        self, unequal_frame: Any, scheme: dict[str, Any]
    ) -> None:
        result = fit(unequal_frame, **{**CROSS_FITTED, **scheme})
        assert_keeps_inference(result)
        report = getattr(result, "cv_targeting", None)
        if report is not None:
            assert report.inference == "influence_curve"
            assert np.all(np.isfinite(list(report.std_error.values())))

    def test_cv_evaluation_refuses_and_redirects_to_the_stacked_report(
        self, unequal_frame: Any
    ) -> None:
        """Unequal sizes make each fold's denominator random, so the equal fold average refuses."""
        with pytest.raises(CapabilityError) as raised:
            fit(unequal_frame, **CROSS_FITTED, cv_evaluation=True)
        assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
        assert "their sizes differ (from 2 to 10 rows across 40 clusters)" in str(raised.value)
        assert "Use the default, cv_evaluation=False" in str(raised.value)


class TestTheNeighbouringFitsKeepTheirInterval:
    """The controls: each differs from a status fit in one setting."""

    def test_equal_sizes_cross_fitted_keep_the_interval(self, equal_frame: Any) -> None:
        result = fit(equal_frame, **CROSS_FITTED)
        assert_keeps_inference(result)
        # Equal sizes print the count alone.
        assert clusters_line(result) == "Clusters: 40."
        assert dict(result.summary().header)["Clusters"] == "40"

    @pytest.mark.parametrize("estimator", [TMLE, DRTMLE], ids=["TMLE", "DRTMLE"])
    def test_unequal_sizes_in_sample_keep_the_interval(
        self, unequal_frame: Any, estimator: type
    ) -> None:
        result = fit(unequal_frame, estimator=estimator, **IN_SAMPLE)
        assert_keeps_inference(result)
        assert result.sensitivity.capability("evalue").available

    @pytest.mark.parametrize(
        "settings",
        [pytest.param(IN_SAMPLE, id="in sample"), pytest.param(CROSS_FITTED, id="cross-fitted")],
    )
    def test_ten_clusters_keep_the_interval(
        self, floor_frame: Any, settings: dict[str, Any]
    ) -> None:
        """The boundary: a count equal to the floor is not below it."""
        result = fit(floor_frame, **settings)
        assert_keeps_inference(result)
        assert {e.reference_df for e in result.estimates.values()} == {8}


class TestFewClustersShowALabelledTInterval:
    @pytest.mark.parametrize(
        ("estimator", "settings"),
        [
            pytest.param(TMLE, IN_SAMPLE, id="TMLE in sample"),
            pytest.param(TMLE, CROSS_FITTED, id="TMLE cross-fitted"),
            pytest.param(DRTMLE, IN_SAMPLE, id="DRTMLE in sample"),
        ],
    )
    def test_the_estimates_show_the_t_interval_of_the_plug_in_curve(
        self, few_frame: Any, estimator: type, settings: dict[str, Any]
    ) -> None:
        """Five clusters read t(3): the interval is the plug-in Wald interval on that quantile."""
        result = fit(few_frame, estimator=estimator, **settings)
        assert_shows_interval(result, FEW, FEW_CLUSTERS - 2)

    def test_the_label_and_the_summary_carry_the_reason(self, few_frame: Any) -> None:
        result = fit(few_frame, **IN_SAMPLE)
        support = result["ate"].support
        assert support.label == "experimental"
        assert STATUS_RECORDS[FEW].shown_reason in support.reason
        assert "F28" in support.evidence
        assert STATUS_RECORDS[FEW].plain_reason in result.summary().note("experimental").text

    def test_the_nuisance_report_and_the_assessment_carry_the_note(self, few_frame: Any) -> None:
        assert_assessment_note(fit(few_frame, **IN_SAMPLE), FEW)

    def test_the_evalue_is_available(self, few_frame: Any) -> None:
        assert fit(few_frame, **IN_SAMPLE).sensitivity.capability("evalue").available

    def test_rank_exposures_runs_and_names_the_status(self, few_frame: Any) -> None:
        """The status reads the prepared cluster labels, and a shown status does not refuse."""
        from cleverly import rank_exposures

        entries = rank_exposures(
            few_frame,
            outcome="Y",
            candidates=["A"],
            covariates=["W1", "W2"],
            estimator=TMLE(**linear_in_sample()),
            id="cluster",
            # The step-down max-T refuses a t reference; Benjamini-Hochberg reads it.
            adjustment="bh",
        )
        frame = entries.to_frame()
        assert set(frame["inference"]) == {"influence_curve"}
        assert {"std_err", "p_value", "p_value_adjusted"} <= set(frame.columns)


class TestFewerThanThreeClustersReportNoInterval:
    @pytest.mark.parametrize(
        ("estimator", "settings"),
        [
            pytest.param(TMLE, IN_SAMPLE, id="TMLE in sample"),
            pytest.param(TMLE, CROSS_FITTED, id="TMLE cross-fitted"),
            pytest.param(DRTMLE, IN_SAMPLE, id="DRTMLE in sample"),
        ],
    )
    def test_the_estimates_withhold_their_inference(
        self, two_frame: Any, estimator: type, settings: dict[str, Any]
    ) -> None:
        result = fit(two_frame, estimator=estimator, **settings)
        assert_withholds(result, NO_CLUSTER)
        # The diagnostic keeps the normal reference.
        assert {e.reference_df for e in result.estimates.values()} == {None}

    def test_the_nuisance_report_and_the_assessment_carry_the_note(self, two_frame: Any) -> None:
        assert_assessment_note(fit(two_frame, **IN_SAMPLE), NO_CLUSTER)

    def test_the_evalue_is_unavailable_with_the_reason(self, two_frame: Any) -> None:
        assert_evalue_unavailable(fit(two_frame, **IN_SAMPLE), NO_CLUSTER)

    def test_rank_exposures_refuses_before_it_fits(self, two_frame: Any) -> None:
        """The status reads the prepared cluster labels, so it refuses before a learner."""
        assert_rank_exposures_refuses(
            NO_CLUSTER,
            two_frame,
            covariates=["W1", "W2"],
            estimator=TMLE(**linear_in_sample(**never_fit_learners())),
            id="cluster",
        )


def stratified_frame(n_clusters: int, small: int) -> Any:
    """``n_clusters`` clusters of 10 rows, with a cluster-level stratum ``S``.

    The first ``small`` clusters hold ``S = "small"`` and the rest ``S = "big"``.
    """
    frame = make_clustered(n=10 * n_clusters, cluster_size=10, seed=7)[0]
    return frame.assign(S=np.where(frame["cluster"] < small, "small", "big"))


def fit_stratified(frame: Any, **settings: Any) -> Any:
    return (
        TMLE(**linear_in_sample(estimands=("ate",), **settings))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "S"],
            id="cluster",
            strata=["S"],
            **({"weights": "w"} if "w" in frame else {}),
        )
        .single()
    )


@pytest.fixture(scope="module")
def few_stratum_frame() -> Any:
    """50 clusters, 3 of them in the stratum ``S = "small"``."""
    frame = stratified_frame(50, small=3)
    assert sizes(frame) == (50, 10, 10)
    assert frame.loc[frame["S"] == "small", "cluster"].nunique() == 3
    return frame


@pytest.fixture(scope="module")
def two_stratum_frame() -> Any:
    """50 clusters, 2 of them in the stratum ``S = "small"``."""
    frame = stratified_frame(50, small=2)
    assert frame.loc[frame["S"] == "small", "cluster"].nunique() == 2
    return frame


class TestAStratumWithFewClustersReadsItsOwnCount:
    """Each stratum's estimate reads only its own clusters, so the count holds per stratum.

    The fit keeps one status. A stratum of 3 clusters inside a fit of 50 shows every
    estimate's interval, each on the degrees of freedom of the rows it reads. A stratum of 2
    clusters withholds every estimate's interval.
    """

    def test_a_three_cluster_stratum_shows_each_estimate_on_its_own_reference(
        self, few_stratum_frame: Any
    ) -> None:
        result = fit_stratified(few_stratum_frame)
        assert set(result.estimates) == {"ate", "ate[S='small']", "ate[S='big']"}
        assert result.inference_status == FEW
        assert {name: e.reference_df for name, e in result.estimates.items()} == {
            "ate": None,
            "ate[S='small']": 1,
            "ate[S='big']": None,
        }
        assert all(e.support.label == "experimental" for e in result.estimates.values())
        assert clusters_line(result) == "Clusters: 50; fewest in a stratum: 3."

    def test_a_two_cluster_stratum_withholds_every_estimate(self, two_stratum_frame: Any) -> None:
        result = fit_stratified(two_stratum_frame)
        assert_withholds(result, NO_CLUSTER)

    def test_a_stratum_at_the_floor_keeps_the_interval(self) -> None:
        """The control: 50 clusters split 10 and 40, the small stratum at the floor."""
        frame = stratified_frame(50, small=DEFAULT_POINT_INTERVAL_CLUSTERS)
        result = fit_stratified(frame)
        assert_keeps_inference(result)
        assert result["ate[S='small']"].reference_df == 8

    def test_a_count_that_ignores_the_strata_fails_the_check(
        self, few_stratum_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(base_module, "effective_clusters", whole_fit_count)
        # The whole-fit count reads 50, so the fit keeps the ordinary status.
        with pytest.raises(AssertionError):
            assert fit_stratified(few_stratum_frame).inference_status == FEW


def within_cluster_strata(frame: Any, first: int, second: int) -> Any:
    """Forty equal ten-row clusters, with two strata inside each cluster."""
    assert first + second == 10
    labels = np.concatenate(
        [
            np.r_[np.zeros(first if j < 20 else second), np.ones(second if j < 20 else first)]
            for j in range(40)
        ]
    )
    return frame.assign(S=labels.astype(int))


class TestUnequalSizesInsideAReportedStratumKeepTheInterval:
    def test_cross_fitted_fit_keeps_the_interval(self, equal_frame: Any) -> None:
        frame = within_cluster_strata(equal_frame, 3, 7)
        result = fit_stratified(frame, **CROSS_FITTED)
        assert sizes(frame) == (40, 10, 10)
        assert_keeps_inference(result)
        assert "within-stratum sizes 3 to 7" in clusters_line(result)


def fit_weighted(frame: Any, **settings: Any) -> Any:
    return (
        TMLE(**linear_in_sample(estimands=ESTIMANDS, **settings))
        .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"], id="cluster", weights="w")
        .single()
    )


class TestUnequalWeightMassKeepsTheInterval:
    def test_equal_rows_and_unequal_mass_cross_fitted_keep_the_interval(
        self, equal_frame: Any
    ) -> None:
        frame = equal_frame.assign(w=np.where(equal_frame["cluster"] % 2 == 0, 0.5, 2.0))
        assert set(frame.groupby("cluster")["w"].sum()) == {5.0, 20.0}
        result = fit_weighted(frame, **CROSS_FITTED)
        assert_keeps_inference(result)
        # Weights are normalised to mean one, so the masses 5 and 20 print as 4 and 16.
        assert clusters_line(result) == "Clusters: 40, weight mass 4 to 16."


class TestThePrecedence:
    def test_estimated_weights_come_before_the_few_cluster_status(self, few_frame: Any) -> None:
        """Both statuses show an interval, so the table order picks the first and names both.

        The label reason carries the reason of each shown status: X50 for the weights and F28
        for the cluster count.
        """
        frame = few_frame.assign(w=np.random.default_rng(3).uniform(0.5, 2.0, len(few_frame)))
        result = (
            DRTMLE(**linear_in_sample(estimands=ESTIMANDS, **IN_SAMPLE))
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                id="cluster",
                weights="w",
                weights_estimated=True,
            )
            .single()
        )
        # The random weights leave the clusters' masses a little unequal, so the effective
        # count, and the reference df, sit a little below J (X151-F1).
        assert_shows_interval(result, "estimated_weight_plugin", FEW_CLUSTERS - 2, df_tolerance=0.1)
        # The witness that the few-cluster status applies to this data on its own.
        assert (
            cluster_inference_status(cluster_module.effective_clusters(result.data.cluster)) == FEW
        )
        support = result["ate"].support
        assert STATUS_RECORDS["estimated_weight_plugin"].shown_reason in support.reason
        assert STATUS_RECORDS[FEW].shown_reason in support.reason
        assert {"X50", "F28"} <= set(support.evidence)

    def test_a_withheld_status_comes_before_a_shown_one(self, two_frame: Any) -> None:
        """Two clusters with estimated weights keep the withheld status, whatever its place."""
        frame = two_frame.assign(w=np.random.default_rng(3).uniform(0.5, 2.0, len(two_frame)))
        result = (
            DRTMLE(**linear_in_sample(estimands=ESTIMANDS, **IN_SAMPLE))
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                id="cluster",
                weights="w",
                weights_estimated=True,
            )
            .single()
        )
        assert_withholds(result, NO_CLUSTER)


def whole_fit_count(cluster: Any, **options: Any) -> Any:
    """The mutant that counts the clusters of the whole fit and never reads the strata."""
    return cluster_module.effective_clusters(cluster, **{**options, "strata": None})


def every_label_count(cluster: Any, **options: Any) -> Any:
    """The mutant that counts every cluster label, whatever its weight mass."""
    return cluster_module.effective_clusters(cluster, **{**options, "weights": None})


def withholds_unequal_sizes(effective: Any, **settings: Any) -> str:
    """The deleted size branch: withhold every fit whose clusters differ in mass."""
    if effective is not None and effective.effective < effective.count:
        return FEW
    return cluster_inference_status(effective, **settings)


class TestZeroWeightClusters:
    def test_only_positive_mass_clusters_count(self, equal_frame: Any) -> None:
        frame = equal_frame.assign(w=(equal_frame["cluster"] < 3).astype(float))
        result = (
            TMLE(**linear_in_sample(estimands=("ate",), **IN_SAMPLE))
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2"],
                id="cluster",
                weights="w",
            )
            .single()
        )
        assert result.data.n_clusters == 40
        assert_shows_interval(result, FEW, 1)
        assert "positive weight mass in 3" in dict(result.summary().header)["Clusters"]

    def test_all_positive_clusters_keep_the_interval(self, equal_frame: Any) -> None:
        frame = equal_frame.assign(w=np.ones(len(equal_frame)))
        assert_keeps_inference(fit_weighted(frame, **IN_SAMPLE))

    def test_counting_zero_mass_clusters_fails(
        self, equal_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame = equal_frame.assign(w=(equal_frame["cluster"] < 3).astype(float))
        monkeypatch.setattr(base_module, "effective_clusters", every_label_count)
        with pytest.raises(AssertionError):
            assert_shows_interval(
                TMLE(**linear_in_sample(estimands=("ate",), **IN_SAMPLE))
                .fit(
                    frame,
                    outcome="Y",
                    treatment="A",
                    covariates=["W1", "W2"],
                    id="cluster",
                    weights="w",
                )
                .single(),
                FEW,
                1,
            )


class TestTheStatusIsTheHooksToWithhold:
    """The mutation controls: each wrong rule fails the check its surface passes."""

    def test_restoring_the_size_branch_fails_the_unequal_control(
        self, unequal_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tmle_module, "cluster_inference_status", withholds_unequal_sizes)
        with pytest.raises(AssertionError):
            assert_keeps_inference(fit(unequal_frame, **CROSS_FITTED))

    def test_a_floor_of_zero_fails_the_few_cluster_check(
        self, few_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fit's family floor read as zero: the in-sample TMLE floor drives the status."""
        monkeypatch.setattr(
            _inference_status,
            "CLUSTER_INTERVAL_FLOORS",
            {**_inference_status.CLUSTER_INTERVAL_FLOORS, "tmle_in_sample": 0},
        )
        with pytest.raises((AssertionError, ValueError)):
            assert_shows_interval(fit(few_frame, **IN_SAMPLE), FEW, FEW_CLUSTERS - 2)

    def test_an_at_or_below_comparison_fails_the_boundary_control(
        self, few_frame: Any, in_sample_floor_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tmle_module, "cluster_inference_status", at_or_below)
        assert_shows_interval(fit(few_frame, **IN_SAMPLE), FEW, FEW_CLUSTERS - 2)
        with pytest.raises(AssertionError):
            assert_keeps_inference(fit(in_sample_floor_frame, **IN_SAMPLE))


def assert_floor_holds_for_the_ate(result: Any) -> None:
    """At the in-sample floor the ATE is ordinary and the arm mean shows a labelled interval."""
    assert result["ate"].inference == "influence_curve"
    mean = result["ey0"]
    assert mean.inference == FEW_CLUSTER_ESTIMAND_STATUS
    assert mean.support.label == "experimental"
    assert "F28" in mean.support.evidence
    assert mean.reference_df == CLUSTER_INTERVAL_FLOORS["tmle_in_sample"] - 2
    low, high = mean.ci
    assert low < high
    assert result.inference_status == "influence_curve"


class TestTheFloorHoldsForTheMeasuredAte:
    """R1 of the X54 post-run ruling: a point family's floor certifies the ATE alone.

    Every cell of ``few-cluster-floor-tmle`` reads the ATE. An arm mean, an ATT, an ATC or a
    ratio keeps the default floor of 10: from the family's floor up to it, such an estimate shows
    its interval under :data:`~cleverly._inference_status.FEW_CLUSTER_ESTIMAND_STATUS`.
    """

    def test_at_the_floor_only_the_ate_is_ordinary(self, in_sample_floor_frame: Any) -> None:
        assert_floor_holds_for_the_ate(fit(in_sample_floor_frame, **IN_SAMPLE))

    def test_the_arm_mean_floor_clears_the_label(self) -> None:
        clusters = POINT_ESTIMAND_FLOORS[("tmle_in_sample", "arm_mean")]
        frame = make_clustered(n=clusters * 40, cluster_size=40, seed=7)[0]
        assert sizes(frame) == (clusters, 40, 40)
        result = fit(frame, **IN_SAMPLE)
        assert {e.inference for e in result.estimates.values()} == {"influence_curve"}

    def test_an_arm_mean_read_at_the_ate_floor_fails(
        self, in_sample_floor_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            tmle_module, "unmeasured_estimand_status", lambda status, *args, **kwargs: status
        )
        with pytest.raises(AssertionError):
            assert_floor_holds_for_the_ate(fit(in_sample_floor_frame, **IN_SAMPLE))

    def test_the_ate_read_at_the_default_floor_fails(
        self, in_sample_floor_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tmle_module, "MEASURED_POINT_ESTIMAND", "no estimand")
        with pytest.raises(AssertionError):
            assert_floor_holds_for_the_ate(fit(in_sample_floor_frame, **IN_SAMPLE))


#: The estimates of an arm-mean fit: the measured ATE, both arm means, and the ATT, which no
#: arm-mean study measures.
ARM_ESTIMANDS = ("ate", "ey0", "ey1", "att")
#: Arm-mean floors on either side of the default: one between the in-sample contrast floor
#: (6) and 10, and one above 10, as a measured failure at the default would ship it.
LOWERED_ARM_FLOOR = 8
RAISED_ARM_FLOOR = 12


def fit_arms(clusters: int, **settings: Any) -> Any:
    """In-sample TMLE of :data:`ARM_ESTIMANDS` on ``clusters`` clusters of 40 rows."""
    frame = make_clustered(n=clusters * 40, cluster_size=40, seed=7)[0]
    assert sizes(frame) == (clusters, 40, 40)
    return (
        TMLE(**linear_in_sample(estimands=ARM_ESTIMANDS, **settings))
        .fit(frame, outcome="Y", treatment="A", id="cluster")
        .single()
    )


@pytest.fixture
def mechanism_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tables these mechanism tests are written on: an in-sample contrast floor of 6 and the
    arm-mean entry alone, so a floor below the default exists and the ATT has no entry. The
    registered values (``few-cluster-point-estimands``) are checked against their study, not
    here."""
    monkeypatch.setattr(
        _inference_status,
        "CLUSTER_INTERVAL_FLOORS",
        MappingProxyType({**CLUSTER_INTERVAL_FLOORS, "tmle_in_sample": 6}),
    )
    monkeypatch.setattr(
        _inference_status,
        "POINT_ESTIMAND_FLOORS",
        MappingProxyType({("tmle_in_sample", "arm_mean"): DEFAULT_POINT_INTERVAL_CLUSTERS}),
    )


def ship_arm_floor(monkeypatch: pytest.MonkeyPatch, floor: int) -> None:
    """Ship ``floor`` as in-sample TMLE's arm-mean floor. ``estimand_interval_floor`` reads the
    table from its module at each call, so the fit reads the patched entry."""
    monkeypatch.setattr(
        _inference_status,
        "POINT_ESTIMAND_FLOORS",
        MappingProxyType(
            {**_inference_status.POINT_ESTIMAND_FLOORS, ("tmle_in_sample", "arm_mean"): floor}
        ),
    )


def assert_arm_floor(result: Any, floor: int) -> None:
    """Each estimate reads its own floor: the ATE the family's, the two arm means ``floor``, the
    ATT, which has no floor in these tests, 40 (X54 (l)). A labelled estimate shows its interval on the
    fit's t reference."""
    clusters = result.data.n_clusters
    own = {
        "ate": _inference_status.CLUSTER_INTERVAL_FLOORS["tmle_in_sample"],
        "ey0": floor,
        "ey1": floor,
        "att": FEW_CLUSTER_THRESHOLD,
    }
    for name, estimand_floor in own.items():
        estimate = result[name]
        if clusters < estimand_floor:
            below = UNMEASURED_ESTIMAND_STATUS if name == "att" else FEW_CLUSTER_ESTIMAND_STATUS
            assert estimate.inference == below, name
            assert estimate.support.label == "experimental"
            # The frame's rows do not divide into equal clusters: K is a hair below J.
            assert estimate.reference_df == pytest.approx(clusters - 2, abs=0.01)
        else:
            assert estimate.inference == "influence_curve", name
    assert result.inference_status == "influence_curve"


@pytest.mark.usefixtures("mechanism_tables")
class TestTheArmMeansReadTheirOwnFloor:
    """X54 part (k): a family's arm means read its arm-mean floor
    (:data:`~cleverly._inference_status.POINT_ESTIMAND_FLOORS`). An estimate without a floor
    of its own, the ATT here, reads 40 (X54 (l)). The tests ship a floor in the table."""

    def test_one_below_a_lowered_floor_the_arm_means_are_labelled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ship_arm_floor(monkeypatch, LOWERED_ARM_FLOOR)
        result = fit_arms(LOWERED_ARM_FLOOR - 1)
        assert result["ey1"].inference == FEW_CLUSTER_ESTIMAND_STATUS
        assert result["ate"].inference == "influence_curve"
        assert_arm_floor(result, LOWERED_ARM_FLOOR)

    def test_at_a_lowered_floor_the_arm_means_clear_and_the_att_reads_forty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ship_arm_floor(monkeypatch, LOWERED_ARM_FLOOR)
        result = fit_arms(LOWERED_ARM_FLOOR)
        assert {result[name].inference for name in ("ate", "ey0", "ey1")} == {"influence_curve"}
        assert result["att"].inference == UNMEASURED_ESTIMAND_STATUS
        assert result.estimand_floor_reasons == {"att": "no floor study"}
        assert_arm_floor(result, LOWERED_ARM_FLOOR)

    def test_a_raised_floor_labels_the_arm_means_at_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ship_arm_floor(monkeypatch, RAISED_ARM_FLOOR)
        result = fit_arms(DEFAULT_POINT_INTERVAL_CLUSTERS)
        assert {result[name].inference for name in ("ey0", "ey1")} == {FEW_CLUSTER_ESTIMAND_STATUS}
        assert result["ate"].inference == "influence_curve"
        assert result["att"].inference == UNMEASURED_ESTIMAND_STATUS
        assert_arm_floor(result, RAISED_ARM_FLOOR)

    def test_arm_means_read_at_the_contrast_floor_fail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation that reads the family's contrast floor for an arm mean clears it one
        below its own floor."""
        ship_arm_floor(monkeypatch, LOWERED_ARM_FLOOR)
        monkeypatch.setattr(
            tmle_module,
            "estimand_interval_floor",
            lambda family, kind, **_: (
                _inference_status.CLUSTER_INTERVAL_FLOORS[family],
                FEW_CLUSTER_ESTIMAND_STATUS,
                None,
            ),
        )
        with pytest.raises(AssertionError):
            assert_arm_floor(fit_arms(LOWERED_ARM_FLOOR - 1), LOWERED_ARM_FLOOR)

    @staticmethod
    def bootstrap_floors(result: Any) -> dict[str, tuple[bool, int | None]]:
        return {
            name: (estimate.bootstrap.below_floor, estimate.bootstrap.cluster_floor)
            for name, estimate in result.estimates.items()
        }

    def test_a_bootstrap_summary_names_the_arm_mean_floor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Review F5: a labelled arm mean's bootstrap stamps its own floor, not the default."""
        ship_arm_floor(monkeypatch, RAISED_ARM_FLOOR)
        result = fit_arms(DEFAULT_POINT_INTERVAL_CLUSTERS, n_bootstrap=20)
        assert self.bootstrap_floors(result) == {
            "ate": (False, None),
            "att": (True, FEW_CLUSTER_THRESHOLD),
            "ey0": (True, RAISED_ARM_FLOOR),
            "ey1": (True, RAISED_ARM_FLOOR),
        }

    def test_a_bootstrap_that_reads_the_default_floor_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation that drops the estimate's own floor stamps the default."""
        ship_arm_floor(monkeypatch, RAISED_ARM_FLOOR)
        attach = tmle_module.attach_bootstrap

        def default_floor(result: Any, *args: Any, **settings: Any) -> Any:
            for name, estimate in result.estimates.items():
                result.estimates[name] = replace(estimate, estimand_floor=None)
            return attach(result, *args, **settings)

        monkeypatch.setattr(tmle_module, "attach_bootstrap", default_floor)
        result = fit_arms(DEFAULT_POINT_INTERVAL_CLUSTERS, n_bootstrap=20)
        assert self.bootstrap_floors(result)["ey1"] == (True, DEFAULT_POINT_INTERVAL_CLUSTERS)


class TestTheMarginalBoundsReadTheEstimandStatus:
    """B1 of the X54 implementation review: the marginal bounds refuse an estimate under
    :data:`~cleverly._inference_status.FEW_CLUSTER_ESTIMAND_STATUS`, by its record's reason,
    as they refuse a fit under ``few_cluster_plugin``. The measured ATE of the same fit keeps
    its bounds."""

    def test_the_arm_mean_refuses_and_the_ate_answers(self, in_sample_floor_frame: Any) -> None:
        result = fit(in_sample_floor_frame, **IN_SAMPLE)
        with pytest.raises(CapabilityError) as raised:
            marginal_sensitivity_bounds(result, estimand="ey0")
        record = STATUS_RECORDS[FEW_CLUSTER_ESTIMAND_STATUS]
        assert record.reason in str(raised.value)
        assert raised.value.refusal is not None
        assert raised.value.refusal.roadmap == record.reopened_by == "F28"
        bounds = marginal_sensitivity_bounds(result, estimand="ate")
        assert len(bounds.to_frame()) > 0

    def test_a_check_blind_to_the_estimand_status_serves_a_bound(
        self, in_sample_floor_frame: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation: without the estimand check the arm mean gets a bound."""
        monkeypatch.setattr(marginal_module, "ESTIMAND_FLOOR_STATUSES", frozenset())
        result = fit(in_sample_floor_frame, **IN_SAMPLE)
        assert len(marginal_sensitivity_bounds(result, estimand="ey0").to_frame()) > 0


class TestTheWorkflowPageRunsOnUnequalClusters:
    """``docs/workflow.md`` fits a cross-fitted weighted clustered TMLE and assesses it.

    The page's practice table has equal households; a reader's households usually differ in
    size. On unequal households the fit keeps its interval, and every call the page makes after
    the fit must answer.
    """

    def test_the_page_calls_answer(self, tmp_path: Any) -> None:
        base = make_clustered(n=400, cluster_size=10, seed=7, family="binomial")[0]
        data = unequal_clusters(base)
        data = data.assign(sampling_weight=np.random.default_rng(7).uniform(0.5, 1.5, len(data)))
        study = CausalStudy(
            data,
            design=PointTreatment(
                outcome="Y",
                treatment="A",
                adjustment=("W1", "W2"),
                weights="sampling_weight",
                cluster="cluster",
            ),
        )
        method = TMLEMethod(
            models=ModelSpec(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
            ),
            cross_fitting=CrossFitting(n_folds=5, learner_folds=3, repeats=1),
            inference=Inference(alpha=0.05, simultaneous=False),
            runtime=Runtime(random_state=17, n_jobs=1),
        )
        result = study.identify(ATE(reference=0)).estimate(method=method)
        assert result.inference_status == "influence_curve"
        for report in (
            result.diagnostics.support(),
            result.diagnostics.nuisance_models(),
            result.diagnostics.score_equations(),
            result.sensitivity.run_all(),
        ):
            assert report.summary()
        result.save(tmp_path / "analysis.joblib")


class TestASavedResultLoadsAsSaved:
    @pytest.mark.parametrize("route", ROUTES)
    def test_a_cv_evaluation_fit_keeps_its_interval(self, equal_frame: Any, route: str) -> None:
        # Equal sizes: at unequal sizes the fold-evaluated report refuses.
        result = fit(equal_frame, **CROSS_FITTED, cv_evaluation=True)
        assert result["ate"].reference_df == 35
        assert_round_trips(result, "influence_curve", route)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_few_cluster_fit_keeps_its_status(self, few_frame: Any, route: str) -> None:
        assert_round_trips(fit(few_frame, **IN_SAMPLE), FEW, route)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_no_cluster_fit_keeps_its_status(self, two_frame: Any, route: str) -> None:
        assert_round_trips(fit(two_frame, **IN_SAMPLE), NO_CLUSTER, route)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_t_reference_round_trips(self, floor_frame: Any, route: str) -> None:
        result = fit(floor_frame, **IN_SAMPLE)
        restored = restore(result, route)
        for name, estimate in restored.estimates.items():
            assert estimate.reference_df == result[name].reference_df == 8
            assert estimate.ci == result[name].ci
