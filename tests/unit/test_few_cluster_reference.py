"""A clustered estimate takes a Student t reference with J - 2 degrees of freedom below 40.

Nugent, Marquez, Charlebois, Abbott and Balzer (2024), Section 2.2, last paragraph, give the
rule. ``J`` counts the clusters with positive weight mass among the rows the estimate reads:
the whole fit for a marginal estimate, and the stratum for a stratum estimate. A derived
estimate takes the smallest degrees of freedom of its inputs. At 40 clusters or more the normal
reference stays, bit for bit, except for an estimate averaged over V cross-fitting folds, which
takes J - V at every cluster count. Below 10, the smallest count a registered study measures, the fit takes ``"few_cluster_plugin"``, and every
estimate keeps the normal reference of its diagnostic.

Each class names its nonzero witness and its mutation control. The fits use explicit linear
learners and in-sample nuisances unless a class says otherwise.
"""

from __future__ import annotations

import ast
import importlib
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import rank_exposures
from cleverly._inference_status import (
    CLUSTER_INTERVAL_FLOORS,
    NO_T_REFERENCE_BANDS,
    T_REFERENCE_NOTE,
    T_REFERENCE_STRATUM,
)
from cleverly.datasets import (
    make_binary_outcome,
    make_clustered,
    make_linear_ate,
    make_missing_outcome,
    make_missing_outcome_binary,
    make_multi_arm,
    make_shift_dose,
)
from cleverly.estimators import DRTMLE, TMLE
from cleverly.exceptions import CapabilityError
from cleverly.inference import cluster as cluster_module
from cleverly.inference import influence as influence_module
from cleverly.inference import make_estimate, median_estimates, simultaneous_bands, wald_ci
from cleverly.inference.multiplier import T_REFERENCE_BAND_REFUSAL
from cleverly.inference.results import ratio_contrast, smooth_contrast
from cleverly.interventions import Incremental, Shift
from cleverly.longitudinal import LTMLE
from cleverly.msm import MSM
from cleverly.sensitivity.missingness import missingness_tilt
from cleverly.sensitivity.omitted_variable import omitted_variable_bounds
from tests import discrete_law, regimes
from tests.conftest import linear_in_sample
from tests.unit._inference_status_support import (
    LONGITUDINAL_NODES,
    assert_shows_interval,
    longitudinal_learners,
)
from tests.unit._inference_status_support import cluster_labels as labels
from tests.unit.test_longitudinal_cluster_status import fit_one_node
from tests.unit.test_longitudinal_msm import DOSE
from tests.unit.test_sequential_design import COLUMNS, multivalue_panel

pytestmark = pytest.mark.xdist_group("few_cluster_reference")

tmle_module = importlib.import_module("cleverly.estimators.tmle")
longitudinal_estimator = importlib.import_module("cleverly.longitudinal.estimator")

ROOT = Path(__file__).resolve().parents[2]

#: The rows of the longitudinal fits (and, as ``n=396``, of the point fits): a multiple of 12 and
#: 22, so each cluster count the module fits (12 point, 22 longitudinal) holds clusters of equal
#: size. At equal masses the effective number of clusters is exactly J (X151-F1), and the
#: reference is exactly t(J - 2).
PANEL_N = 396


def with_clusters(frame: Any, k: int) -> Any:
    """``frame`` with ``k`` clusters of consecutive rows."""
    return frame.assign(cluster=labels(len(frame), k))


def fit_clustered(frame: Any, k: int, **settings: Any) -> Any:
    roles = settings.pop("roles", {})
    return (
        TMLE(**linear_in_sample(**settings))
        .fit(with_clusters(frame, k), outcome="Y", treatment="A", id="cluster", **roles)
        .single()
    )


def reference_dfs(result: Any) -> dict[str, int | None]:
    return {name: estimate.reference_df for name, estimate in result.estimates.items()}


@pytest.fixture(scope="module")
def twelve() -> Any:
    """``make_binary_outcome(396, 17)`` in 12 equal clusters: J - 2 = 10."""
    frame, _ = make_binary_outcome(n=396, seed=17)
    return fit_clustered(frame, 12, estimands=("ey0", "ey1", "ate", "rr"), n_bootstrap=0)


class TestTheReferenceQuantile:
    """Nonzero witness: the t(10) interval is 2.2281 / 1.9600 times the normal one.

    The degrees of freedom of the arms' clusters can hold the interval below the ten of the
    reference (``test_clustered_leverage.py`` checks them)."""

    def test_the_interval_and_the_pvalue_read_t_with_at_most_ten_degrees_of_freedom(
        self, twelve: Any
    ) -> None:
        for name in ("ey0", "ey1", "ate"):
            estimate = twelve[name]
            assert estimate.reference_df == 10
            df = estimate.effective_df
            assert df == pytest.approx(min(10.0, estimate.leverage.df), rel=1e-15)
            assert 8.0 < df <= 10.0
            critical = float(stats.t.ppf(0.975, df))
            low, high = estimate.ci
            assert low == pytest.approx(estimate.psi - critical * estimate.std_error, rel=1e-12)
            assert high == pytest.approx(estimate.psi + critical * estimate.std_error, rel=1e-12)
            z = estimate.psi / estimate.std_error
            assert estimate.pvalue == pytest.approx(2.0 * stats.t.sf(abs(z), df), rel=1e-9)
            assert estimate.plugin_interval == estimate.ci
            assert estimate.to_dict()["reference_df"] == 10
            assert estimate.wald_test().reference_df == pytest.approx(df)
            width = (high - low) / (2.0 * 1.959963984540054 * estimate.std_error)
            assert width >= 2.228138851986274 / 1.959963984540054 - 1e-12

    def test_a_ratio_is_exponentiated_from_the_log_scale(self, twelve: Any) -> None:
        rr = twelve["rr"]
        assert rr.reference_df == 10
        critical = float(stats.t.ppf(0.975, 10))
        assert rr.log_psi is not None
        assert rr.ci == pytest.approx(
            (
                float(np.exp(rr.log_psi - critical * rr.std_error)),
                float(np.exp(rr.log_psi + critical * rr.std_error)),
            ),
            rel=1e-12,
        )

    @pytest.mark.parametrize(
        "mutant", [lambda count: count - 1, lambda count: None], ids=["J - 1", "normal"]
    )
    def test_another_reference_fails(self, mutant: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        def rule(effective: Any) -> int | None:
            return mutant(effective.count)

        monkeypatch.setattr(influence_module, "cluster_reference_df", rule)
        frame, _ = make_binary_outcome(n=396, seed=17)
        mutated = fit_clustered(frame, 12, estimands=("ate",))
        with pytest.raises(AssertionError):
            self.test_the_interval_and_the_pvalue_read_t_with_at_most_ten_degrees_of_freedom(
                _with_names(mutated)
            )


def _with_names(result: Any) -> Any:
    """``result`` with ``ey0`` and ``ey1`` aliased to ``ate``, for a one-estimate mutant fit."""

    class View:
        def __getitem__(self, name: str) -> Any:
            return result["ate"]

    return View()


def equal_clusters(k: int, size: int = 10) -> Any:
    return make_clustered(n=size * k, cluster_size=size, seed=7)[0]


def fit_k(k: int) -> Any:
    return (
        TMLE(**linear_in_sample(estimands=("ate", "ey0")))
        .fit(equal_clusters(k), outcome="Y", treatment="A", id="cluster")
        .single()
    )


def below_or_at(threshold_name: str) -> Any:
    """The mutant of ``cluster_reference_df`` that compares with ``<=`` at one constant."""

    original = cluster_module.cluster_reference_df

    def mutant(effective: Any) -> float | None:
        if threshold_name == "FEW_CLUSTER_THRESHOLD" and effective.rounded == 40:
            return effective.rounded - 2
        return original(effective)

    return mutant


class TestTheBoundaries:
    def test_thirty_nine_clusters_give_thirty_seven(self) -> None:
        assert set(reference_dfs(fit_k(39)).values()) == {37}

    def test_forty_clusters_read_only_the_leverage_cap(self) -> None:
        # No few-cluster reference: the interval reads only the arm leverage cap (X151-F5).
        result = fit_k(40)
        for estimate in result.estimates.values():
            assert estimate.reference_df is None
            assert estimate.leverage is not None
            assert estimate.effective_df == estimate.leverage.df
            assert estimate.ci == wald_ci(
                estimate.psi, estimate.std_error, 0.05, df=estimate.effective_df
            )

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_ten_clusters_give_eight(self) -> None:
        result = fit_k(10)
        assert result.inference_status == "influence_curve"
        assert set(reference_dfs(result).values()) == {8}

    def test_one_below_the_in_sample_floor_takes_the_status(self) -> None:
        below = CLUSTER_INTERVAL_FLOORS["tmle_in_sample"] - 1
        result = fit_k(below)
        assert set(reference_dfs(result).values()) == {below - 2}
        assert_shows_interval(result, "few_cluster_plugin", below - 2)

    def test_an_at_or_below_threshold_fails_the_forty_cluster_control(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            influence_module, "cluster_reference_df", below_or_at("FEW_CLUSTER_THRESHOLD")
        )
        with pytest.raises(AssertionError):
            self.test_forty_clusters_read_only_the_leverage_cap()


class TestThePositiveMassCount:
    def test_zero_weight_clusters_do_not_count(self) -> None:
        frame = with_clusters(make_binary_outcome(n=420, seed=3)[0], 14)
        frame = frame.assign(w=np.where(frame["cluster"] < 2, 0.0, 1.0))
        result = (
            TMLE(**linear_in_sample(estimands=("ate",)))
            .fit(frame, outcome="Y", treatment="A", id="cluster", weights="w")
            .single()
        )
        # The witness: the labels alone would give 12.
        assert result.data.n_clusters == 14
        assert result["ate"].reference_df == 10

    def test_counting_every_label_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = cluster_module.effective_clusters
        monkeypatch.setattr(
            influence_module,
            "effective_clusters",
            lambda cluster, **options: original(cluster, **{**options, "weights": None}),
        )
        with pytest.raises(AssertionError):
            self.test_zero_weight_clusters_do_not_count()


def stratified(k: int, small: int, seed: int = 7) -> Any:
    """``k`` clusters of 10 rows, with the first ``small`` clusters in stratum ``S = "small"``."""
    frame = make_clustered(n=10 * k, cluster_size=10, seed=seed)[0]
    return frame.assign(S=np.where(frame["cluster"] < small, "small", "big"))


def fit_strata(frame: Any) -> Any:
    return (
        TMLE(**linear_in_sample(estimands=("ate",)))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "S"],
            id="cluster",
            strata=["S"],
        )
        .single()
    )


class TestTheStratumCount:
    def test_a_small_stratum_inside_a_large_fit(self) -> None:
        result = fit_strata(stratified(44, small=12))
        assert reference_dfs(result) == {"ate": None, "ate[S='small']": 10, "ate[S='big']": 30}

    def test_two_strata_below_forty(self) -> None:
        result = fit_strata(stratified(32, small=12))
        assert reference_dfs(result) == {"ate": 30, "ate[S='small']": 10, "ate[S='big']": 18}

    def test_a_dropped_stratum_mapping_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = tmle_module.TMLE._stratum_estimates

        def no_mapping(self: Any, *args: Any, **kwargs: Any) -> Any:
            estimates, _ = original(self, *args, **kwargs)
            return estimates, {}

        monkeypatch.setattr(tmle_module.TMLE, "_stratum_estimates", no_mapping)
        with pytest.raises(AssertionError):
            self.test_two_strata_below_forty()


class TestAFewClusterStratumDoesNotCrash:
    def test_a_three_cluster_stratum_shows_a_t_interval_on_its_own_degrees_of_freedom(
        self,
    ) -> None:
        """Each estimate reads its own rows: the three-cluster stratum has one degree left. The
        clusters of its arms can hold an estimate below its reference."""
        from scipy import stats

        result = fit_strata(stratified(13, small=3))
        assert result.inference_status == "few_cluster_plugin"
        assert set(reference_dfs(result).values()) == {1, 8, 11}
        for estimate in result.estimates.values():
            assert 1.0 <= estimate.effective_df <= estimate.reference_df
            quantile = stats.t.ppf(0.975, estimate.effective_df)
            low, high = estimate.ci
            assert low == pytest.approx(estimate.psi - quantile * estimate.plugin_std_error)
            assert high == pytest.approx(estimate.psi + quantile * estimate.plugin_std_error)

    def test_a_stamp_that_drops_the_reference_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = influence_module.stamp_inference

        def normal_reference(
            estimates: Any, status: Any, reference: Any = None, classification: Any = None
        ) -> Any:
            return original(estimates, status, None, classification)

        monkeypatch.setattr(tmle_module, "stamp_inference", normal_reference)
        with pytest.raises(AssertionError):
            self.test_a_three_cluster_stratum_shows_a_t_interval_on_its_own_degrees_of_freedom()


def curve_estimate(name: str, df: int | None, psi: float = 0.4) -> Any:
    curve = np.array([0.1, -0.1, 0.2, -0.2, 0.05, -0.05])
    return make_estimate(name, psi, curve, n=6, scale="level", reference_df=df, rule_widened=False)


class TestDerivedEstimatesTakeTheMinimum:
    @pytest.mark.parametrize(
        ("left", "right", "expected"), [(6, 9, 6), (None, 6, 6), (None, None, None)]
    )
    def test_a_smooth_contrast(self, left: Any, right: Any, expected: Any) -> None:
        estimates = {"a": curve_estimate("a", left), "b": curve_estimate("b", right, 0.3)}
        derived = smooth_contrast(estimates, lambda p: p[0] - p[1], ["a", "b"], n=6)
        assert derived.reference_df == expected
        ratio = ratio_contrast(estimates, "a", "b", n=6, name="rr[a vs b]")
        assert ratio.reference_df == expected

    def test_a_median_over_repeats(self) -> None:
        reports = [{"a": curve_estimate("a", 9)}, {"a": curve_estimate("a", 6)}]
        assert median_estimates(reports)["a"].reference_df == 6

    def test_the_fit_conveniences(self, twelve: Any) -> None:
        assert twelve.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"]).reference_df == 10
        assert twelve.ratio("ey1", "ey0").reference_df == 10
        assert twelve.ratio("ey1", "ey0", kind="or").reference_df == 10

    def test_a_maximum_rule_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            influence_module,
            "minimum_reference_df",
            lambda estimates: max(
                (e.reference_df for e in estimates if e.reference_df is not None), default=None
            ),
        )
        import cleverly.inference.results as results_module

        monkeypatch.setattr(
            results_module, "minimum_reference_df", influence_module.minimum_reference_df
        )
        with pytest.raises(AssertionError):
            self.test_a_smooth_contrast(6, 9, 6)


def _binary(k: int, **settings: Any) -> Any:
    return fit_clustered(make_binary_outcome(n=396, seed=17)[0], k, **settings)


def _linear(k: int, **settings: Any) -> Any:
    return fit_clustered(make_linear_ate(n=396, seed=2)[0], k, **settings)


def _missing(k: int, **settings: Any) -> Any:
    return fit_clustered(
        make_missing_outcome(n=396, seed=4)[0], k, roles={"delta": "Delta"}, **settings
    )


def _missing_binary(k: int, **settings: Any) -> Any:
    return fit_clustered(
        make_missing_outcome_binary(n=396, seed=4)[0], k, roles={"delta": "Delta"}, **settings
    )


def _shift(k: int) -> Any:
    return fit_clustered(make_shift_dose(n=300, seed=0)[0], k, policies=[Shift(0.5, cap=5.0)])


def _regime(k: int) -> Any:
    # The law's rows are sorted by cell, so consecutive clusters would each hold one treatment
    # arm and the arm count would set K (X151-F1). Interleaved labels keep both arms in every
    # cluster, and 996 rows keep the 12 clusters equal.
    frame = discrete_law.frame().iloc[:996]
    return (
        TMLE(**linear_in_sample(interventions=regimes.interventions()))
        .fit(
            frame.assign(cluster=np.arange(len(frame)) % k),
            outcome="Y",
            treatment="A",
            id="cluster",
            covariates=("W",),
        )
        .single()
    )


def _multi_arm(k: int) -> Any:
    return fit_clustered(make_multi_arm(n=600, seed=0)[0], k)


def _drtmle(k: int) -> Any:
    frame = with_clusters(make_linear_ate(n=396, seed=2)[0], k)
    return (
        DRTMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(max_iter=1000),
            learner_folds=2,
            n_folds=3,
            q_bounds=(-20.0, 20.0),
            estimands=("ey0", "ey1", "ate"),
            random_state=0,
            simultaneous=False,
        )
        .fit(frame, outcome="Y", treatment="A", id="cluster")
        .single()
    )


def _ltmle_end_of_study(k: int) -> Any:
    frame = multivalue_panel(n=PANEL_N, seed=43).assign(cluster=labels(PANEL_N, k))
    return LTMLE({"never": 0, "always": 1}, reference="never", **longitudinal_learners()).fit(
        frame, **COLUMNS, id="cluster"
    )


def _ltmle_msm(k: int) -> Any:
    from cleverly.datasets import make_longitudinal

    frame, _ = make_longitudinal(n=PANEL_N, seed=0)
    frame = frame.assign(cluster=labels(PANEL_N, k))
    return LTMLE({"always": 1, "never": 0}, msm=DOSE, **longitudinal_learners()).fit(
        frame, outcome="Y", **LONGITUDINAL_NODES, id="cluster"
    )


SWEEP = {
    "binary means, contrasts and ratios": lambda k: _binary(
        k, estimands=("ey0", "ey1", "ate", "att", "atc", "rr", "or")
    ),
    "attributable effects": lambda k: _binary(k, estimands=("ey0", "par", "paf")),
    "continuous shift": _shift,
    "incremental": lambda k: _linear(k, incremental=[Incremental(2.0)]),
    "regimes": _regime,
    "working model": lambda k: _linear(k, msm=MSM.linear()),
    "missing outcome": _missing,
    "natural course": lambda k: _missing_binary(k, estimands=("ey_obs", "ey0", "par", "paf")),
    "multi-arm": _multi_arm,
    "DRTMLE": _drtmle,
    "LTMLE end of study": _ltmle_end_of_study,
    "LTMLE working model": _ltmle_msm,
}


class TestEveryEstimateCarriesItsReference:
    """Every estimate a clustered fit reports at J = 12 carries exactly 10 degrees of freedom."""

    @pytest.mark.parametrize("kind", list(SWEEP))
    def test_every_estimate_reads_ten(self, kind: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # An LTMLE fit needs 20 clusters for an interval, so its kinds read 22 clusters.
        clusters = 22 if kind.startswith("LTMLE") else 12
        result = SWEEP[kind](clusters)
        # An estimate whose floor lies above 12 clusters (S-l1 measured the IPSI, regime and
        # three-arm floors there, X54 (l)), or that no study measured, shows its interval under
        # its label; the reference is the same.
        assert result.inference_status in (
            "influence_curve",
            "unmeasured_estimand_plugin",
            "few_cluster_estimand_plugin",
        )
        assert all(estimate.supplies_inference for estimate in result.estimates.values())
        assert result.estimates
        if kind == "LTMLE working model":
            # Fewer clusters decide a coefficient, whose own df is smaller than the design's.
            assert {e.design_df for e in result.estimates.values()} == {clusters - 2}
            assert all(1.0 < df < clusters - 2 for df in reference_dfs(result).values())
            return
        assert set(reference_dfs(result).values()) == {clusters - 2}, reference_dfs(result)
        report = getattr(result, "cv_targeting", None)
        if report is not None:
            for estimates in (report.pooled, report.fold_evaluated):
                assert {e.reference_df for e in estimates.values()} == {10}

    def test_retarget_and_the_truncation_curve_keep_the_reference(self, twelve: Any) -> None:
        estimates, _ = twelve.estimator.retarget(
            twelve.data, twelve.nuisance, estimands=("ate",), g_bounds=(0.02, 0.98)
        )
        assert estimates["ate"].reference_df == 10
        curve = twelve.diagnostics.truncation_curve(bounds=[0.05])
        fitted = curve[curve["is_fitted_bound"]]
        for row in fitted.itertuples():
            assert (row.ci_lower, row.ci_upper) == pytest.approx(twelve[row.estimand].ci)

    def test_a_longitudinal_replay_keeps_the_reference(self) -> None:
        result = _ltmle_end_of_study(22)
        curve = result.diagnostics.truncation_curve(bounds=[0.05])
        assert len(curve) == len(result.estimates)


def _equal(k: int, n: int = 600, **settings: Any) -> Any:
    """``make_binary_outcome(n, 17)`` in ``k`` clusters of equal size, so no cluster mass differs."""
    assert n % k == 0, (n, k)
    return fit_clustered(make_binary_outcome(n=n, seed=17)[0], k, **settings)


def _fold_evaluated(k: int, folds: int, **settings: Any) -> Any:
    n = 1200 if k > 100 else 600
    settings.setdefault("estimands", ("ey1", "ate"))
    return _equal(k, n, cross_fit=True, n_folds=folds, cv_evaluation=True, **settings)


def drop_the_rule_from_forty(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mutant that gives a fold-evaluated estimate the normal reference from 40 clusters."""
    original = cluster_module.fold_evaluated_reference_df

    def mutant(
        cluster: Any, folds: int, weights: Any = None, rows: Any = None, effective: Any = None
    ) -> float | None:
        if np.unique(np.asarray(cluster)).size >= 40:
            return None
        return original(cluster, folds, weights, rows=rows, effective=effective)

    monkeypatch.setattr(influence_module, "fold_evaluated_reference_df", mutant)


class TestTheFoldEvaluatedReference:
    """A fold-evaluated estimate over V folds takes J - V at every cluster count.

    The fold-evaluated variance centres the cluster totals inside each fold, so it estimates
    one mean per fold and has J - V degrees of freedom, the pooled within-group count. The
    stacked report beside it keeps J - 2 below 40 clusters and the normal reference from 40.
    Nonzero witness: at 40 clusters in 5 folds the half-width is t(35), 0.07 wider than the
    normal quantile. Mutation control: a rule that drops to the normal reference from 40
    clusters fails the 40- and 200-cluster cases.
    """

    @pytest.mark.parametrize(
        ("clusters", "folds", "expected"),
        [(10, 5, 5), (12, 3, 9), (20, 4, 16), (30, 10, 20), (40, 5, 35), (200, 10, 190)],
    )
    def test_the_fold_evaluated_report_reads_j_minus_v(
        self, clusters: int, folds: int, expected: int
    ) -> None:
        result = _fold_evaluated(clusters, folds)
        assert set(reference_dfs(result).values()) == {expected}
        report = result.cv_targeting
        assert {e.reference_df for e in report.fold_evaluated.values()} == {expected}
        stacked = clusters - 2 if clusters < 40 else None
        assert {e.reference_df for e in report.pooled.values()} == {stacked}

    def test_two_folds_keep_j_minus_2(self) -> None:
        result = _fold_evaluated(12, 2, estimands=("ate",))
        assert result["ate"].reference_df == 10

    def test_fold_targeting_keeps_j_minus_2_on_its_headline(self) -> None:
        result = _equal(
            12, cross_fit=True, n_folds=3, targeting_scheme="fold", estimands=("ey1", "ate")
        )
        assert set(reference_dfs(result).values()) == {10}
        assert {e.reference_df for e in result.cv_targeting.fold_evaluated.values()} == {9}

    def test_forty_clusters_take_j_minus_v(self) -> None:
        result = _fold_evaluated(40, 5, estimands=("ate",))
        estimate = result["ate"]
        assert estimate.reference_df == 35
        assert 30.0 < estimate.effective_df <= 35.0
        critical = (estimate.ci[1] - estimate.psi) / estimate.std_error
        expected = float(stats.t.ppf(0.975, estimate.effective_df))
        assert critical == pytest.approx(expected, abs=1e-12)
        # The witness: a df stamped but not used would leave the normal quantile.
        assert critical - float(stats.norm.ppf(0.975)) > 0.02
        # The stacked report of the same fit keeps the normal reference.
        assert result.cv_targeting.pooled["ate"].reference_df is None

    def test_zero_weight_clusters_do_not_count(self) -> None:
        """44 clusters, 4 of them with zero weight, in 5 folds: 40 - 5 = 35, not 39."""
        frame = with_clusters(make_binary_outcome(n=440, seed=17)[0], 44)
        frame = frame.assign(w=np.where(frame["cluster"] < 4, 0.0, 1.0))
        result = (
            TMLE(
                **linear_in_sample(
                    cross_fit=True, n_folds=5, cv_evaluation=True, estimands=("ate",)
                )
            )
            .fit(frame, outcome="Y", treatment="A", id="cluster", weights="w")
            .single()
        )
        assert result.data.n_clusters == 44
        assert result["ate"].reference_df == 35

    def test_dropping_the_fold_rule_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            influence_module.ClusterReference,
            "with_fold_evaluated",
            lambda self, names, folds: self,
        )
        with pytest.raises(AssertionError):
            self.test_the_fold_evaluated_report_reads_j_minus_v(10, 5, 5)

    @pytest.mark.parametrize(("clusters", "folds", "expected"), [(40, 5, 35), (200, 10, 190)])
    def test_a_normal_reference_from_forty_clusters_fails(
        self, clusters: int, folds: int, expected: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        drop_the_rule_from_forty(monkeypatch)
        with pytest.raises(AssertionError):
            self.test_the_fold_evaluated_report_reads_j_minus_v(clusters, folds, expected)

    def test_a_normal_reference_at_forty_fails_the_quantile_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        drop_the_rule_from_forty(monkeypatch)
        with pytest.raises(AssertionError):
            self.test_forty_clusters_take_j_minus_v()


class TestTheFoldEvaluatedCount:
    """``fold_evaluated_reference_df`` counts positive-mass clusters and guards its inputs."""

    @pytest.mark.parametrize(
        ("clusters", "folds", "expected"), [(40, 10, 30), (12, 3, 9), (40, 5, 35), (200, 10, 190)]
    )
    def test_j_minus_v(self, clusters: int, folds: int, expected: int) -> None:
        cluster = np.repeat(np.arange(clusters), 3)
        assert cluster_module.fold_evaluated_reference_df(cluster, folds) == expected

    def test_zero_weight_clusters_and_rows_outside_the_estimate_do_not_count(self) -> None:
        cluster = np.repeat(np.arange(44), 2)
        weights = np.where(cluster < 4, 0.0, 1.0)
        assert cluster_module.fold_evaluated_reference_df(cluster, 5, weights) == 35
        rows = cluster < 20
        assert cluster_module.fold_evaluated_reference_df(cluster, 5, weights, rows=rows) == 11

    def test_counting_every_label_fails(self) -> None:
        """The mutant that ignores the weights gives 39."""

        def mutant(cluster: Any, folds: int, weights: Any = None, rows: Any = None) -> int:
            return cluster_module.fold_evaluated_reference_df(cluster, folds)

        cluster = np.repeat(np.arange(44), 2)
        weights = np.where(cluster < 4, 0.0, 1.0)
        assert mutant(cluster, 5, weights) == 39
        assert mutant(cluster, 5, weights) != cluster_module.fold_evaluated_reference_df(
            cluster, 5, weights
        )

    @pytest.mark.parametrize("folds", [0, 1])
    def test_fewer_than_two_folds_raise(self, folds: int) -> None:
        with pytest.raises(ValueError, match="at least 2 validation folds"):
            cluster_module.fold_evaluated_reference_df(np.repeat(np.arange(10), 2), folds)

    @pytest.mark.parametrize(("clusters", "folds"), [(3, 3), (4, 5)])
    def test_no_degree_of_freedom_left_raises(self, clusters: int, folds: int) -> None:
        with pytest.raises(ValueError, match="needs more than"):
            cluster_module.fold_evaluated_reference_df(np.repeat(np.arange(clusters), 2), folds)

    def test_one_degree_of_freedom_is_returned(self) -> None:
        assert cluster_module.fold_evaluated_reference_df(np.repeat(np.arange(4), 2), 3) == 1


class TestAFortyClusterFoldEvaluatedFit:
    """At 40 clusters a fold-evaluated fit carries a t reference, with what follows from it."""

    @pytest.fixture(scope="class")
    def forty(self) -> Any:
        return _fold_evaluated(40, 5, estimands=("ey0", "ey1", "ate"), simultaneous=True)

    def test_the_summary_prints_the_note_and_skips_the_band(self, forty: Any) -> None:
        settings = forty.summary(detail="full").section("Settings").lines
        assert forty.simultaneous is None
        assert T_REFERENCE_NOTE.format(clusters=40, stratum="") in settings
        assert NO_T_REFERENCE_BANDS in settings
        assert "t_reference" in forty.summary().note_codes

    def test_an_explicit_band_raises(self, forty: Any) -> None:
        with pytest.raises(CapabilityError) as raised:
            simultaneous_bands(forty.estimates, cluster=forty.data.cluster)
        assert str(raised.value) == T_REFERENCE_BAND_REFUSAL.message()

    def test_the_stacked_fit_keeps_its_band(self) -> None:
        result = _equal(
            40, cross_fit=True, n_folds=5, estimands=("ey0", "ey1", "ate"), simultaneous=True
        )
        settings = result.summary(detail="full").section("Settings").lines
        assert result.simultaneous is not None
        assert NO_T_REFERENCE_BANDS not in settings
        assert not any(line.startswith(T_REFERENCE_NOTE[:40]) for line in settings)

    def test_a_derived_contrast_reads_at_most_t_35(self, forty: Any) -> None:
        contrast = forty.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
        assert contrast.reference_df == 35
        assert 30.0 < contrast.effective_df <= 35.0
        assert contrast.effective_df == pytest.approx(forty["ate"].effective_df, rel=1e-9)
        critical = float(stats.t.ppf(0.975, contrast.effective_df))
        assert contrast.ci == pytest.approx(
            (
                contrast.psi - critical * contrast.std_error,
                contrast.psi + critical * contrast.std_error,
            ),
            rel=1e-12,
        )

    def test_the_support_row_licenses_the_t_reference(self, forty: Any) -> None:
        """T10.fold_evaluated licenses wald_t, so the fit reads supported."""
        support = forty["ate"].support
        assert support.row == "T10.fold_evaluated"
        assert support.label == "supported"
        assert "licenses no" not in support.reason

    def test_a_row_without_wald_t_licenses_no_interval(
        self, forty: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import dataclasses

        from cleverly import _support

        rows = [
            dataclasses.replace(row, kinds=frozenset({"point", "wald"}))
            if row.id == "T10.fold_evaluated"
            else row
            for row in _support.registered_rows()
        ]
        monkeypatch.setattr(_support, "registered_rows", lambda: tuple(rows))
        result = _fold_evaluated(40, 5, estimands=("ate",))
        assert "licenses no" in result["ate"].support.reason

    def test_the_omitted_variable_quantile_reads_t_35(
        self, forty: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        t_bounds = omitted_variable_bounds(forty, "ate", cf_y=0.02, cf_d=0.02)

        from cleverly.sensitivity import _limits

        real = _limits.interval_reference
        monkeypatch.setattr(
            _limits,
            "interval_reference",
            lambda estimate, **options: real(
                replace(estimate, reference_df=None, leverage=None), **options
            ),
        )
        normal_bounds = omitted_variable_bounds(forty, "ate", cf_y=0.02, cf_d=0.02)
        ratio = (t_bounds.lower - t_bounds.ci_lower) / (
            normal_bounds.lower - normal_bounds.ci_lower
        )
        # The limit reads the t at the reference df, or at the arm leverage cap (X151-F5)
        # where that is smaller.
        df = forty["ate"].effective_df
        assert df == min(35, forty["ate"].leverage.df)
        assert ratio == pytest.approx(stats.t.ppf(0.95, df) / stats.norm.ppf(0.95), rel=1e-10)


class TestTheSummaryNamesEachCount:
    def test_a_small_stratum_inside_a_large_fit(self) -> None:
        """44 clusters, 12 in one stratum: the note names both counts."""
        result = fit_strata(stratified(44, small=12))
        summary = result.summary(detail="full")
        settings = summary.section("Settings").lines
        note = T_REFERENCE_NOTE.format(clusters=44, stratum=T_REFERENCE_STRATUM.format(fewest=12))
        assert note in settings
        assert ("Clusters", "44") in summary.header
        assert ("Fewest in a stratum", "12 clusters") in summary.header
        # The fit asks for no bands, so the full summary does not explain their absence.
        assert result.simultaneous is None
        assert NO_T_REFERENCE_BANDS not in settings


class TestTheLongitudinalDerivedEstimates:
    def test_rmst_contrast_and_ratio_take_twenty(self) -> None:
        from cleverly.datasets import make_longitudinal_survival

        frame, _ = make_longitudinal_survival(n=PANEL_N, seed=2)
        frame = frame.assign(cluster=labels(PANEL_N, 22))
        result = LTMLE({"always": 1, "never": 0}, reference="never", **longitudinal_learners()).fit(
            frame, outcome=["Y1", "Y2"], **LONGITUDINAL_NODES, id="cluster"
        )
        assert set(reference_dfs(result).values()) == {20}
        assert result.rmst("always", 2).reference_df == 20
        assert result.rmst("always", 2, versus="never").reference_df == 20
        names = [name for name in result.estimates if name.startswith("risk_regimen[")][:2]
        assert result.contrast(lambda p: p[0] - p[1], names).reference_df == 20
        risks = sorted(n for n in result.estimates if n.startswith("risk_regimen[") and "t=2" in n)
        assert result.ratio(risks[0], risks[1]).reference_df == 20

    @pytest.mark.parametrize(
        ("clusters", "status"),
        [
            (CLUSTER_INTERVAL_FLOORS["ltmle_in_sample"] - 1, "few_cluster_plugin"),
            (CLUSTER_INTERVAL_FLOORS["ltmle_in_sample"], "influence_curve"),
        ],
    )
    def test_the_in_sample_longitudinal_floor(self, clusters: int, status: str) -> None:
        # The family floor holds on its measured design alone (IN_SAMPLE_LTMLE_DESIGN, CROSS_FITTED_LTMLE_DESIGN).
        result = fit_one_node(clusters)
        assert result.inference_status == status
        # The panel's rows do not divide into equal clusters, so K is a hair below J (X151-F1).
        for df in reference_dfs(result).values():
            assert df == pytest.approx(clusters - 2, abs=1e-3)


class TestBandsRefuseTheTReference:
    def test_the_default_band_is_skipped_and_named(self) -> None:
        result = _binary(12, estimands=("ey0", "ey1", "ate"), simultaneous=True)
        assert result.simultaneous is None
        assert NO_T_REFERENCE_BANDS in result.summary(detail="full").section("Settings").lines

    def test_an_explicit_band_raises(self, twelve: Any) -> None:
        with pytest.raises(CapabilityError) as raised:
            simultaneous_bands(twelve.estimates, cluster=twelve.data.cluster)
        assert str(raised.value) == T_REFERENCE_BAND_REFUSAL.message()

    def test_forty_clusters_keep_the_default_band(self) -> None:
        result = _binary(40, estimands=("ey0", "ey1", "ate"), simultaneous=True)
        assert result.simultaneous is not None
        assert NO_T_REFERENCE_BANDS not in result.summary(detail="full").section("Settings").lines


def bootstrap_interval_column(summary: Any) -> str:
    """The label of the bootstrap table's interval column."""
    (table,) = [table for table in summary.tables if (table.title or "").startswith("Bootstrap")]
    return table.columns[-1]


class TestTheBootstrapIsADiagnosticBelowTen:
    def test_five_clusters_print_a_percentile_range(self) -> None:
        result = _binary(5, estimands=("ate",), n_bootstrap=20)
        assert bootstrap_interval_column(result.summary()).startswith("percentile range")
        row = result["ate"].to_dict()
        assert {"bootstrap_sd", "bootstrap_range_lower", "bootstrap_range_upper"} <= set(row)
        assert "bootstrap_ci_lower" not in row

    def test_twelve_clusters_keep_the_percentile_interval_as_experimental(self) -> None:
        result = _binary(12, estimands=("ate",), n_bootstrap=20)
        summary = result.summary()
        assert bootstrap_interval_column(summary) == "percentile 95% CI"
        assert result["ate"].bootstrap.diagnostic is False
        assert "bootstrap_ci_lower" in result["ate"].to_dict()
        # The t note and the df column appear with the table.
        assert "t_reference" in summary.note_codes
        assert summary.table("estimates").column("df")[0].value == 10
        assert (
            T_REFERENCE_NOTE.format(clusters=12, stratum="")
            in result.summary(detail="full").section("Settings").lines
        )

    def test_forty_clusters_keep_the_percentile_interval(self) -> None:
        result = _binary(40, estimands=("ate",), n_bootstrap=20)
        assert bootstrap_interval_column(result.summary()) == "percentile 95% CI"
        assert "bootstrap_ci_lower" in result["ate"].to_dict()

    def test_a_rule_that_ignores_the_few_cluster_status_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(influence_module, "bootstrap_is_diagnostic", lambda estimate: False)
        with pytest.raises(AssertionError):
            self.test_five_clusters_print_a_percentile_range()


class TestTheConsumersReadTheReference:
    def test_the_missingness_tilt_interval(self) -> None:
        result = _missing(12, estimands=("ey0", "ey1", "ate"))
        frame = missingness_tilt(result, [0.0], estimands=["ate"]).to_frame()
        row = frame.iloc[0]
        critical = float(stats.t.ppf(0.975, 10))
        assert row["ci_lower"] == pytest.approx(row["psi"] - critical * row["std_err"], rel=1e-12)

    def test_the_omitted_variable_limits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The limit's half-width is the t(10) quantile times its standard error."""
        result = _linear(12, estimands=("ate",))
        t_bounds = omitted_variable_bounds(result, "ate", cf_y=0.02, cf_d=0.02)

        from cleverly.sensitivity import _limits

        real = _limits.interval_reference
        monkeypatch.setattr(
            _limits,
            "interval_reference",
            lambda estimate, **options: real(
                replace(estimate, reference_df=None, leverage=None), **options
            ),
        )
        normal_bounds = omitted_variable_bounds(result, "ate", cf_y=0.02, cf_d=0.02)
        ratio = (t_bounds.lower - t_bounds.ci_lower) / (
            normal_bounds.lower - normal_bounds.ci_lower
        )
        df = result["ate"].effective_df
        assert df == min(10, result["ate"].leverage.df)
        assert ratio == pytest.approx(stats.t.ppf(0.95, df) / stats.norm.ppf(0.95), rel=1e-10)

    def test_the_wald_test(self, twelve: Any) -> None:
        test = twelve["ate"].wald_test(null=0.05)
        assert test.pvalue == pytest.approx(2.0 * stats.t.sf(abs(test.statistic), 10), rel=1e-12)

    def test_rank_exposures(self) -> None:
        frame = with_clusters(make_binary_outcome(n=396, seed=17)[0], 12)
        result = rank_exposures(
            frame,
            outcome="Y",
            candidates=["A"],
            covariates=["W1", "W2"],
            estimator=TMLE(**linear_in_sample(estimands=("ate",))),
            id="cluster",
            # The step-down max-T refuses a t reference; Benjamini-Hochberg reads it.
            adjustment="bh",
        )
        (entry,) = result.entries
        z = entry.estimate.psi / entry.estimate.std_error
        assert entry.estimate.reference_df == 10
        assert entry.adjusted_pvalue == pytest.approx(2.0 * stats.t.sf(abs(z), 10), rel=1e-12)


#: The modules allowed to read a normal or t quantile directly, and why.
ALLOWED = {
    "inference/delta.py": "the one home of the reference quantile",
    "inference/multiplier.py": "the pointwise critical value of a band, which refuses a t estimate",
    "validation/nuisance.py": "a Bonferroni calibration screen, not an interval",
    "survival/_pit.py": (
        "the one-sided p-values of the local calibration split test and the per-step path test, "
        "studentized means (Kim and Ramdas 2024, Lemma 2.1): diagnostics, not intervals"
    ),
    "validation/_reassignment_test.py": (
        "the planned false-alarm rate of the reassignment verdicts, a design calculation, not "
        "an interval"
    ),
    "datasets/synthetic.py": "a data generator",
    "datasets/pricing.py": "a data generator",
    "datasets/two_decisions.py": "a data generator's truth quadrature on the normal scale",
    "longitudinal/gformula.py": "an inverse-CDF draw of a Gaussian covariate, not an interval",
    "sensitivity/simulated_confounding.py": "a latent perturbation threshold",
    "riesz/min_distance.py": (
        "the Lasso penalty level Phi^{-1}(1 - c2 / (2p)) of the direct representer, not an interval"
    ),
    "validation/_learner_assessment.py": (
        "the drift flag's power at a stated drift, a normal tail probability, not an interval"
    ),
    "exposure_ranking.py": (
        "the step-down max-T statistic, the normal quantile of each row's own p-value, which "
        "refuses a row on a t reference"
    ),
}

FORBIDDEN_ATTRIBUTES = {"ppf", "sf", "cdf", "isf"}
FORBIDDEN_NAMES = {"ndtr", "ndtri", "erfinv", "NormalDist"}


def quantile_reads(source: str) -> list[str]:
    """Every normal or t quantile, tail, ``NormalDist`` or ``1.96`` literal in ``source``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                owner = node.value
                owner_name = (
                    owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", "")
                )
                if owner_name in {"norm", "t"}:
                    found.append(f"{owner_name}.{node.attr}")
            if node.attr in FORBIDDEN_NAMES:
                found.append(node.attr)
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            found.append(node.id)
        elif isinstance(node, ast.Constant) and node.value == 1.96:
            found.append("1.96")
    return found


class TestNoSecondNormalQuantile:
    def test_only_the_allowed_modules_read_a_quantile(self) -> None:
        package = ROOT / "src" / "cleverly"
        offenders = {}
        for path in sorted(package.rglob("*.py")):
            relative = path.relative_to(package).as_posix()
            if relative in ALLOWED:
                continue
            reads = quantile_reads(path.read_text(encoding="utf-8"))
            if reads:
                offenders[relative] = reads
        assert not offenders

    def test_every_allowed_module_still_reads_one(self) -> None:
        package = ROOT / "src" / "cleverly"
        for relative in ALLOWED:
            assert quantile_reads((package / relative).read_text(encoding="utf-8")), relative

    def test_a_stray_call_is_found(self) -> None:
        stray = "from scipy import stats\nz = stats.norm.ppf(0.975)\nw = 1.96\n"
        assert sorted(quantile_reads(stray)) == ["1.96", "norm.ppf"]


def test_the_frame_stays_pandas() -> None:
    """The sweep frames carry the cluster column the fits declare."""
    assert isinstance(with_clusters(pd.DataFrame({"x": range(4)}), 2), pd.DataFrame)
