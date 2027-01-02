"""A cross-fitted clustered ``LTMLE`` fit: whole-cluster folds and a cluster-summed curve.

Díaz, Williams, Hoffman and Schenck (2023), Section 5.2 and Theorem 3, give the cross-fitted
TMLE over a random partition of iid units. With the cluster as the unit, the partition is
whole-cluster, every inner Super Learner split is grouped on the same labels, the targeting
is the shipped pooled fluctuation, and the variance is
:math:`J\\,\\widehat{\\mathrm{var}}(S_c)/n^2` over the cluster sums :math:`S_c` of the row
curve. Each class below pairs a witness with a mutation control that must fail it.

The fits use the clustered study law of ``tests/studies/clustered_longitudinal_laws.py``,
whose outcome is correlated within a cluster, and the ``canonical-ltmle-crossfit`` subject
(quasi-binomial node regressions and the law's own mechanism), which fits in about 0.1 s.
"""

from __future__ import annotations

import importlib
import warnings
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import (
    AssessmentStatus,
    CausalStudy,
    CrossFitting,
    LongitudinalTreatment,
    RegimeMean,
    TMLEMethod,
)
from cleverly._inference_status import (
    CLUSTER_INTERVAL_FLOORS,
    DEFAULT_POINT_INTERVAL_CLUSTERS,
    FEW_CLUSTER_THRESHOLD,
    NO_T_REFERENCE_BANDS,
    STATUS_RECORDS,
    UNMEASURED_ESTIMAND_STATUS,
)
from cleverly.datasets import make_longitudinal_competing
from cleverly.exceptions import DataError
from cleverly.inference import cluster as cluster_module
from cleverly.inference import influence as influence_module
from cleverly.inference import results as results_module
from cleverly.learners import _cost
from cleverly.learners.crossfit import Folds, random_partition
from cleverly.longitudinal import LTMLE
from tests.studies import canonical_ltmle_crossfit as subject_study
from tests.studies import clustered_longitudinal_laws as law
from tests.unit._inference_status_support import assert_shows_interval, cluster_labels
from tests.unit.test_longitudinal_msm import DOSE
from tests.unit.test_sequential_design import COLUMNS, multivalue_panel

pytestmark = pytest.mark.xdist_group("clustered_crossfit_ltmle")

longitudinal_estimator = importlib.import_module("cleverly.longitudinal.estimator")
sequential_module = importlib.import_module("cleverly.longitudinal.sequential")

NODES: dict[str, Any] = {
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}
SURVIVAL: dict[str, Any] = {"outcome": ["Y1", "Y2"], **NODES}
COMPETING: dict[str, Any] = {"outcome": {"relapse": ["R1", "R2"], "death": ["D1", "D2"]}, **NODES}
CONTRAST = "ate_regimen[always vs never]"
#: Seeds of the law draws below. Each one draws a split whose training folds support every
#: node, which is a property of the draw and not a choice of result.
SEED = 1
UNEQUAL_SEED = 20261101


def _bootstrap_table(summary: Any) -> Any:
    """The bootstrap table of a summary."""
    return next(t for t in summary.tables if (t.title or "").startswith("Bootstrap ("))


def subject(regimens: Any = None, **settings: Any) -> LTMLE:
    """The ``canonical-ltmle-crossfit`` subject at five whole-cluster folds."""
    configuration: dict[str, Any] = {
        "reference": subject_study.REFERENCE,
        "outcome_learner": subject_study.QuasiBinomialGLM(),
        "pseudo_learner": subject_study.QuasiBinomialGLM(),
        "treatment_learner": subject_study.KnownLongitudinalMechanism("treatment"),
        "censoring_learner": subject_study.KnownLongitudinalMechanism("censoring"),
        "n_folds": 5,
        "learner_folds": 2,
        # The floors were measured under the default bound (``measured_cumulative_bounds``).
        "g_bounds": "auto",
        "simultaneous": False,
        "max_iter": 100,
        "tol": 1e-10,
        "random_state": 0,
        **settings,
    }
    return LTMLE(subject_study.REGIMENS if regimens is None else regimens, **configuration)


def fit_law(clusters: int, sizes: str = "equal40", seed: int = SEED, **settings: Any) -> Any:
    """One cross-fitted clustered fit on the end-of-study study law."""
    frame, _ = law.draw_end_of_study(clusters, sizes, seed)
    return subject(**settings).fit(frame, outcome="Y", id="id", **NODES)


def cluster_variance(curve: Any, cluster: Any, centring: Any = None) -> float:
    """The leveraged cluster variance (CV3, X151-F1), written out without the package.

    :math:`\\frac{J-1}{J}\\sum_c ((S_c - s_c \\sum S)/(1 - s_c))^2 / n^2`, with :math:`s_c` the
    cluster's share of the centring mass (the subject weights of a weighted fit, one per row
    otherwise). At equal shares it is :math:`J\\,\\widehat{\\mathrm{var}}(S_c)/n^2`. A cluster of
    zero mass and a zero curve is not in the estimate, so ``J`` leaves it out.
    """
    curve = np.asarray(curve, dtype=float)
    codes = np.asarray(cluster)
    sums = np.bincount(codes, weights=curve)
    mass = np.ones(codes.size) if centring is None else np.asarray(centring, dtype=float)
    totals = np.bincount(codes, weights=mass)
    shares = totals / totals.sum()
    j = np.count_nonzero((totals > 0) | (np.bincount(codes, weights=np.abs(curve)) > 0))
    leveraged = (sums - shares * sums.sum()) / (1.0 - shares)
    return float((j - 1) / j * np.sum(leveraged**2) / curve.size**2)


def assert_cluster_summed(estimates: Any, cluster: Any, weights: Any = None) -> None:
    """Every estimate's variance is the cluster-sum variance of its own curve."""
    assert estimates
    for name, estimate in estimates.items():
        assert estimate.variance == pytest.approx(
            cluster_variance(estimate.influence_curve, cluster, weights), rel=1e-12
        ), name


def assert_whole_clusters(folds: Folds, cluster: Any) -> None:
    frame = pd.DataFrame({"cluster": np.asarray(cluster), "fold": np.asarray(folds.assignment)})
    assert frame.groupby("cluster")["fold"].nunique().max() == 1


class CountingClassifier(LogisticRegression):
    """A logistic regression that counts its fits, to show a refusal came first."""

    calls: ClassVar[int] = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CountingClassifier:
        CountingClassifier.calls += 1
        return super().fit(X, y, sample_weight=sample_weight)


#: The offset of the ``site`` column: the cluster code plus this value, so that a learner can
#: find the column by its range without knowing its position in a node's design.
SITE_OFFSET = 1000.0
_GROUPS_SEEN: list[tuple[np.ndarray, np.ndarray | None]] = []


class SiteMean(BaseEstimator):
    """The training mean of the rows that share a row's ``site``, or the training mean.

    It records, at every ``fit``, the site codes of the rows it received and the ``groups``
    the package passed. A learner that names ``groups`` is the one the package routes the
    cluster codes to.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None, groups: Any = None) -> SiteMean:
        del sample_weight
        site = self._site(X)
        _GROUPS_SEEN.append((site, None if groups is None else np.asarray(groups)))
        target = np.asarray(y, dtype=float)
        self.classes_ = np.array([0.0, 1.0])
        self.fallback_ = float(target.mean())
        self.means_ = pd.Series(target).groupby(site).mean().to_dict()
        return self

    @staticmethod
    def _site(X: Any) -> np.ndarray:
        matrix = np.asarray(X, dtype=float)
        columns = [j for j in range(matrix.shape[1]) if np.all(matrix[:, j] >= SITE_OFFSET)]
        assert len(columns) == 1, "the site column is not in this design"
        return matrix[:, columns[0]] - SITE_OFFSET

    def predict(self, X: Any) -> np.ndarray:
        site = self._site(X)
        return np.array([self.means_.get(code, self.fallback_) for code in site])

    def predict_proba(self, X: Any) -> np.ndarray:
        p = np.clip(self.predict(X), 0.01, 0.99)
        return np.column_stack([1.0 - p, p])


def site_frame(clusters: int = 40, sizes: str = "equal10", seed: int = SEED) -> pd.DataFrame:
    frame, _ = law.draw_end_of_study(clusters, sizes, seed)
    return frame.assign(site=frame["id"] + SITE_OFFSET)


SITE_NODES = {**NODES, "baseline": ["W1", "W2", "site"]}


class TestTheFoldsKeepEveryClusterWhole:
    def test_the_split_is_the_grouped_draw(self) -> None:
        result = fit_law(40, "equal10", random_state=7)
        assert result.folds.origin.scheme == "grouped"
        assert_whole_clusters(result.folds, result.data.cluster)
        expected = random_partition(result.n, 5, cluster=result.data.cluster, seed=7)
        assert np.array_equal(result.folds.assignment, expected.assignment)

    def test_few_clusters_cap_the_fold_count_at_the_cluster_count(self) -> None:
        with pytest.warns(UserWarning, match="reducing n_folds from 10 to 4"):
            result = fit_law(4, "equal100", n_folds=10)
        assert result.folds.n_folds == 4
        assert_whole_clusters(result.folds, result.data.cluster)

    @pytest.fixture(autouse=True)
    def _reset_counter(self) -> None:
        CountingClassifier.calls = 0

    def test_a_split_that_drops_the_clusters_is_refused_before_any_learner(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation: the draw forgets ``cluster=``. The check at the call site refuses it."""

        def rows(n: int, n_folds: int, *, cluster: Any = None, seed: Any = None) -> Folds:
            del cluster
            return random_partition(n, n_folds, seed=seed)

        monkeypatch.setattr(longitudinal_estimator, "random_partition", rows)
        with pytest.raises(DataError, match="have rows in more than one fold"):
            fit_law(40, "equal10", outcome_learner=CountingClassifier(max_iter=1000))
        assert CountingClassifier.calls == 0

    def test_an_overridden_draw_is_held_to_the_same_rule(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation: ``_folds`` itself draws rows. The check sits outside it, so it still runs."""

        def row_folds(self: LTMLE, data: Any, seed: int | None = None) -> Folds:
            return random_partition(data.n, self.n_folds, seed=0)

        monkeypatch.setattr(LTMLE, "_folds", row_folds)
        with pytest.raises(DataError, match="have rows in more than one fold"):
            fit_law(40, "equal10", outcome_learner=CountingClassifier(max_iter=1000))
        assert CountingClassifier.calls == 0


def _site_subject(**settings: Any) -> LTMLE:
    return LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        outcome_learner=SiteMean(),
        pseudo_learner=SiteMean(),
        treatment_learner=settings.pop("treatment_learner", SiteMean()),
        censoring_learner=settings.pop("censoring_learner", SiteMean()),
        n_folds=5,
        simultaneous=False,
        random_state=0,
        **settings,
    )


class TestTheInnerFoldsAreGrouped:
    """Every nuisance fit receives the cluster codes of exactly the rows it trains on."""

    @staticmethod
    def recorded(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray | None]]:
        _GROUPS_SEEN.clear()
        result = _site_subject().fit(frame, outcome="Y", id="id", **SITE_NODES)
        assert result.folds.n_folds == 5
        return list(_GROUPS_SEEN)

    def test_every_fit_receives_the_codes_of_its_rows(self) -> None:
        frame = site_frame()
        seen = self.recorded(frame)
        # Two mechanisms at two nodes and two regimens at two nodes, five folds each, and
        # nothing else would receive the codes.
        assert len(seen) >= 4 * 5
        codes = pd.factorize(frame["id"], sort=True)[0]
        mapping = dict(zip(frame["id"].to_numpy(), codes, strict=True))
        for site, groups in seen:
            assert groups is not None
            expected = np.array([mapping[value] for value in site])
            assert np.array_equal(groups, expected)

    def test_dropping_the_codes_at_the_fold_fits_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        nuisance = importlib.import_module("cleverly.estimators._nuisance")
        original = nuisance.fit_on_rows

        def without_groups(*args: Any, **kwargs: Any) -> Any:
            args = (*args[:6], None) if len(args) > 6 else args
            kwargs.pop("groups", None)
            if len(args) == 6:
                kwargs["groups"] = None
            return original(*args, **kwargs)

        monkeypatch.setattr(nuisance, "fit_on_rows", without_groups)
        for module in (sequential_module, longitudinal_estimator):
            if hasattr(module, "fit_on_rows"):
                monkeypatch.setattr(module, "fit_on_rows", without_groups)
        seen = self.recorded(site_frame())
        assert any(groups is None for _, groups in seen)


class TestAHeldOutClusterIsUnseen:
    """The leakage witness: a learner that memorizes a site cannot see its own cluster."""

    @staticmethod
    def final_initial(frame: pd.DataFrame, **settings: Any) -> tuple[Any, np.ndarray]:
        result = _site_subject(
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            **settings,
        ).fit(frame, outcome="Y", id="id", **SITE_NODES)
        return result, np.asarray(result.fits["always"].steps[-1].initial)

    @staticmethod
    def pair(result: Any, *, same_fold: bool) -> tuple[int, int]:
        """Two followers of ``always`` with an observed outcome in one cluster."""
        step = result.fits["always"].steps[-1]
        followers = np.flatnonzero(step.trained_on)
        cluster = np.asarray(result.data.cluster)
        fold = np.asarray(result.folds.assignment)
        for i in followers:
            for j in followers:
                if i != j and cluster[i] == cluster[j] and (fold[i] == fold[j]) == same_fold:
                    return int(i), int(j)
        raise AssertionError("no such pair in this draw")

    def test_the_flip_of_a_cluster_mate_does_not_reach_the_prediction(self) -> None:
        frame = site_frame()
        result, before = self.final_initial(frame)
        i, j = self.pair(result, same_fold=True)
        flipped = frame.copy()
        flipped.loc[j, "Y"] = 1.0 - flipped.loc[j, "Y"]
        _, after = self.final_initial(flipped)
        assert after[i] == before[i]
        # Row i's site is unseen in its training fold, so it gets the training mean.
        step = result.fits["always"].steps[-1]
        fold = np.asarray(result.folds.assignment)
        training = step.trained_on & (fold != fold[i])
        assert before[i] == pytest.approx(
            np.clip(frame["Y"].to_numpy()[training].mean(), 0.01, 0.99), abs=1e-15
        )
        # The nonzero witness: the same flip moves every row of another fold, whose
        # training set holds row j, so the learner does read the outcome.
        other = step.trained_on & (fold != fold[j])
        assert np.all(after[other] != before[other])

    def test_a_row_level_split_lets_the_cluster_leak(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Mutation: the post-condition and the grouping both removed."""

        def row_folds(self: LTMLE, data: Any, seed: int | None = None) -> Folds:
            return random_partition(data.n, self.n_folds, seed=0)

        monkeypatch.setattr(LTMLE, "_folds", row_folds)
        monkeypatch.setattr(longitudinal_estimator, "check_integrity", lambda *a, **k: None)
        frame = site_frame()
        result, before = self.final_initial(frame)
        i, j = self.pair(result, same_fold=False)
        flipped = frame.copy()
        flipped.loc[j, "Y"] = 1.0 - flipped.loc[j, "Y"]
        _, after = self.final_initial(flipped)
        assert after[i] != before[i]


@pytest.fixture(scope="module")
def unequal() -> Any:
    """60 clusters of 10 to 70 rows: the size term and the clustering both matter here."""
    return fit_law(60, "unequal40", UNEQUAL_SEED)


class TestTheCurveIsClusterSummed:
    def test_every_estimate_reads_the_cluster_sums(self, unequal: Any) -> None:
        assert unequal.inference_status == "influence_curve"
        assert_cluster_summed(unequal.estimates, unequal.data.cluster)

    def test_the_cluster_variance_exceeds_the_row_variance(self, unequal: Any) -> None:
        """Measured 4.62 on the contrast at this seed; the floor sits well below it."""
        curve = unequal[CONTRAST].influence_curve
        row = float(np.var(curve, ddof=1) / curve.size)
        assert unequal[CONTRAST].variance > 3.0 * row

    @pytest.mark.parametrize("rule", ["rows", "means"])
    def test_another_aggregation_fails(self, rule: str, monkeypatch: pytest.MonkeyPatch) -> None:
        original = cluster_module.cluster_sums

        def mutated(curve: Any, cluster: Any) -> Any:
            if rule == "rows":
                return np.asarray(curve, dtype=float)
            sizes = np.bincount(np.asarray(cluster))
            return original(curve, cluster) / sizes[sizes > 0]

        monkeypatch.setattr(cluster_module, "cluster_sums", mutated)
        result = fit_law(60, "unequal40", UNEQUAL_SEED)
        with pytest.raises(AssertionError):
            assert_cluster_summed(result.estimates, result.data.cluster)


def _uncentred_sums(result: Any, regimen: str) -> tuple[np.ndarray, np.ndarray, float]:
    """The cluster sums :math:`A_c` of the uncentred curve, rebuilt from the steps."""
    fit = result.fits[regimen]
    steps = fit.steps
    uncentred = np.asarray(steps[0].targeted, dtype=float).copy()
    for step in steps:
        uncentred += step.clever * (step.pseudo_outcome - step.targeted)
    cluster = np.asarray(result.data.cluster)
    sums = np.bincount(cluster, weights=uncentred)
    sizes = np.bincount(cluster).astype(float)
    return sums, sizes, float(fit.psi_scaled)


class TestTheSizeTermIsCarried:
    """At unequal sizes the curve carries :math:`-N_c\\hat\\psi`, the ratio-of-sums term."""

    NAME = "ey_regimen[always]"

    def test_the_variance_reads_the_centred_sums(self, unequal: Any) -> None:
        sums, sizes, psi = _uncentred_sums(unequal, "always")
        n, j = unequal.n, sums.size
        # The leveraged variance of the centred sums (X151-F1); its re-centring on the row
        # shares would itself restore the size term, so the control reads the de-meaned
        # variance of the uncentred sums, the rule that drops the term.
        shares = sizes / sizes.sum()
        totals = sums - sizes * psi
        leveraged = (totals - shares * totals.sum()) / (1.0 - shares)
        centred = (j - 1) / j * np.sum(leveraged**2) / n**2
        uncentred = j * np.var(sums, ddof=1) / n**2
        assert unequal[self.NAME].variance == pytest.approx(centred, rel=1e-10)
        assert abs(uncentred / centred - 1.0) > 0.10
        # The share of the size term in the cluster sums.
        assert np.var(sizes * psi) / np.var(sums - sizes * psi) > 0.05

    def test_a_curve_without_the_size_term_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = sequential_module._finish_regimen_fit

        def uncentred(*args: Any, **kwargs: Any) -> Any:
            fit = original(*args, **kwargs)
            curve = fit.influence_curve_scaled + fit.obs_weights * fit.psi_scaled
            return replace(fit, influence_curve_scaled=curve)

        monkeypatch.setattr(sequential_module, "_finish_regimen_fit", uncentred)
        result = fit_law(60, "unequal40", UNEQUAL_SEED)
        sums, sizes, psi = _uncentred_sums(result, "always")
        centred = sums.size * np.var(sums - sizes * psi, ddof=1) / result.n**2
        assert result[self.NAME].variance != pytest.approx(centred, rel=1e-10)


class TestPooledTargetingSolvesTheClusteredScore:
    def test_the_score_equations_pass(self, unequal: Any) -> None:
        assert unequal.validate()["score_equations"].status is AssessmentStatus.PASSED
        for estimate in unequal.estimates.values():
            if estimate.scale == "level":
                assert abs(float(np.mean(estimate.influence_curve))) < 1e-8


# ---------------------------------------------------------------- every target kind


def _end_of_study(clusters: int, **settings: Any) -> Any:
    return fit_law(clusters, **settings)


def _categorical(clusters: int, **settings: Any) -> Any:
    frame = multivalue_panel(n=1200, seed=43).assign(cluster=cluster_labels(1200, clusters))
    return LTMLE(
        {"never": 0, "always": 1, "high": (2, 1)},
        reference="never",
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=5,
        random_state=0,
        **{"simultaneous": False, **settings},
    ).fit(frame, **COLUMNS, id="cluster")


def _survival(clusters: int, **settings: Any) -> Any:
    frame, _ = law.draw_survival(clusters, "equal40", SEED)
    return LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        outcome_learner=LogisticRegression(max_iter=1000),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=5,
        random_state=0,
        **{"simultaneous": False, **settings},
    ).fit(frame, **SURVIVAL, id="id")


def _competing(clusters: int, **settings: Any) -> Any:
    frame, _ = make_longitudinal_competing(n=40 * clusters, seed=3)
    frame = frame.assign(cluster=cluster_labels(len(frame), clusters))
    return LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        outcome_learner=LogisticRegression(max_iter=1000),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=5,
        random_state=0,
        **{"simultaneous": False, **settings},
    ).fit(frame, **COMPETING, id="cluster")


def _weighted(clusters: int, *, varying: bool = True, **settings: Any) -> Any:
    """One zero-mass cluster: code 0. Its rows stay in their fold and add nothing.

    ``varying=False`` gives every other row weight 1, so the positive-mass clusters hold equal
    mass and the effective count is exactly their number (X151-F1).
    """
    frame, _ = law.draw_end_of_study(clusters, "equal40", SEED)
    level = 1.0 + 0.5 * (frame["W1"] > 0) if varying else 1.0
    frame = frame.assign(w=np.where(frame["id"] == 0.0, 0.0, level))
    return subject(**settings).fit(frame, outcome="Y", id="id", weights="w", **NODES)


def _msm(clusters: int, **settings: Any) -> Any:
    """A cross-fitted working model over three regimens: ``msm_regimen[...]`` names."""
    frame, _ = law.draw_end_of_study(clusters, "equal40", SEED)
    regimens = {"always": 1, "never": 0, "early": (1, 0)}
    return subject(regimens, reference=None, msm=DOSE, **settings).fit(
        frame, outcome="Y", id="id", **NODES
    )


#: The kinds whose every estimate no floor study measured below 40 clusters on the shipped code.
_UNMEASURED_KINDS = frozenset(
    {"end of study, categorical", "msm_regimen", "survival", "competing risks"}
)
KINDS = {
    "end of study, static and dynamic": _end_of_study,
    "end of study, categorical": _categorical,
    "survival": _survival,
    "competing risks": _competing,
    "weighted": _weighted,
    "msm_regimen": _msm,
}


def derived(result: Any) -> dict[str, Any]:
    """Every derived estimate the result's builders report, keyed by a label."""
    out: dict[str, Any] = {}
    levels = [name for name, e in result.estimates.items() if e.scale == "level"]
    out["contrast"] = result.contrast(lambda psi: psi[0] - psi[1], levels[:2])
    if result.msm is not None:
        # A working model reports coefficients, so no regimen ratio or survival summary.
        return out
    if result.data.is_survival:
        index = result.parameter_index
        horizon = max(h for _, _, h in index.values())
        if not result.data.is_competing:
            name = f"risk_regimen[always @ t={horizon}]"
            reference = f"risk_regimen[never @ t={horizon}]"
            out["ratio"] = result.ratio(name, reference)
        out["rmst"] = result.rmst("always", horizon, versus="never")
        cause = result.config.causes[0] if result.data.is_competing else None
        out["rmtl"] = result.rmtl("always", horizon, **({"cause": cause} if cause else {}))
    elif result.data.family == "binomial" and not result.data.is_weighted:
        out["ratio"] = result.ratio("ey_regimen[always]", "ey_regimen[never]", kind="or")
    return out


def assert_incidence_total_clustered(result: Any) -> None:
    """Each ``incidence_total()`` standard error is the cluster-sum SE of the summed curve."""
    total = result.incidence_total()
    assert len(total) > 0
    for row in total.itertuples(index=False):
        names = [
            f"cif_regimen[{row.regimen}, {cause} @ t={row.time}]" for cause in result.config.causes
        ]
        summed = np.sum(np.column_stack([result[name].influence_curve for name in names]), axis=1)
        expected = float(np.sqrt(cluster_variance(summed, result.data.cluster)))
        assert row.std_err == pytest.approx(expected, rel=1e-12), (row.regimen, row.time)


def positive_mass_clusters(result: Any) -> int:
    weights = np.asarray(result.data.weights) if result.data.is_weighted else None
    cluster = np.asarray(result.data.cluster)
    if weights is None:
        return int(np.unique(cluster).size)
    return int(np.count_nonzero(np.bincount(cluster, weights=weights) > 0))


class TestEveryTargetKind:
    """Every name a cross-fitted clustered fit reports, and every derived one, is clustered."""

    @pytest.mark.parametrize("clusters", [FEW_CLUSTER_THRESHOLD, 21])
    @pytest.mark.parametrize("kind", list(KINDS))
    def test_every_reported_estimate(self, kind: str, clusters: int) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = KINDS[kind](clusters)
        assert result.folds.origin.scheme == "grouped"
        assert_whole_clusters(result.folds, result.data.cluster)
        # Below 40 clusters a design no floor study measured reads 40 under the unmeasured
        # label on every estimate, which the fit then reports; the measured designs keep theirs.
        unmeasured = clusters < FEW_CLUSTER_THRESHOLD and kind in _UNMEASURED_KINDS
        assert result.inference_status == (
            UNMEASURED_ESTIMAND_STATUS if unmeasured else "influence_curve"
        )
        everything = {**result.estimates, **derived(result)}
        weights = result.data.weights if result.data.is_weighted else None
        assert_cluster_summed(everything, result.data.cluster, weights)
        count = positive_mass_clusters(result)
        dfs = {e.reference_df for e in everything.values()}
        if kind == "msm_regimen":
            # Fewer clusters decide a coefficient of the working model than the fit holds, so
            # each reads a smaller df of its own.  The design's df follows the count.
            assert all(df is None or 2.0 <= df <= count - 2 for df in dfs), dfs
            dfs = {e.design_df for e in everything.values()}
        if count >= FEW_CLUSTER_THRESHOLD:
            assert dfs == {None}
        else:
            # Unequal masses (the weighted kind, or 21 clusters that the rows do not divide
            # evenly) put the effective count a little below the count (X151-F1).
            assert all(df == pytest.approx(count - 2, abs=0.25) for df in dfs), dfs
        if kind == "weighted":
            assert count == clusters - 1
        if result.data.is_competing:
            assert_incidence_total_clustered(result)

    def test_the_band_at_forty_clusters_draws_cluster_multipliers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[Any] = []
        original = longitudinal_estimator.simultaneous_bands

        def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs.get("cluster"))
            return original(*args, **kwargs)

        monkeypatch.setattr(longitudinal_estimator, "simultaneous_bands", spy)
        result = fit_law(FEW_CLUSTER_THRESHOLD, simultaneous=True)
        assert result.simultaneous is not None
        assert seen and all(np.array_equal(c, result.data.cluster) for c in seen)

    def test_the_band_below_forty_clusters_is_skipped_and_named(self) -> None:
        result = fit_law(21, simultaneous=True)
        assert result.simultaneous is None
        assert NO_T_REFERENCE_BANDS in result.summary(detail="full").section("Settings").lines
        assert {e.reference_df for e in result.estimates.values()} == {19}

    def test_the_cross_fitted_floor_is_the_smallest_measured_count(self) -> None:
        """The family floor keeps t(J - 2), and one below shows a labelled t, in both splits.

        ``few-cluster-cross-fitted-ltmle`` and ``clustered-few-cluster-tmle`` measure
        ``LTMLE`` from 20 clusters; ``few-cluster-floor-cross-fitted-ltmle`` and
        ``few-cluster-floor-tmle`` set each family's floor at or below it. A point-treatment
        fit keeps its own floor.
        """
        crossed = CLUSTER_INTERVAL_FLOORS["ltmle_cross_fitted"]
        kept = fit_law(crossed)
        assert kept.inference_status == "influence_curve"
        assert {e.reference_df for e in kept.estimates.values()} == {crossed - 2}
        with warnings.catch_warnings():
            # At 3 clusters the study GLM separates and keeps its last iterate.
            warnings.simplefilter("ignore")
            withheld = fit_law(crossed - 1)
        assert withheld.inference_status == "few_cluster_plugin"
        assert_shows_interval(withheld, "few_cluster_plugin", crossed - 3)
        reason = STATUS_RECORDS["few_cluster_plugin"].reason
        assert f"cross-fitted LTMLE {crossed}" in reason
        assert "F28" in reason
        in_sample = CLUSTER_INTERVAL_FLOORS["ltmle_in_sample"]
        assert fit_law(in_sample - 1, n_folds=1).inference_status == "few_cluster_plugin"
        kept_in_sample = fit_law(in_sample, n_folds=1)
        assert {e.reference_df for e in kept_in_sample.estimates.values()} == {in_sample - 2}

    def test_the_point_treatment_floor_fails_the_longitudinal_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation: the cross-fitted fit reads the point-treatment floor of 10."""
        original = cluster_module.cluster_inference_status
        monkeypatch.setattr(
            longitudinal_estimator,
            "cluster_inference_status",
            lambda cluster, **kwargs: original(
                cluster, **{**kwargs, "minimum": DEFAULT_POINT_INTERVAL_CLUSTERS}
            ),
        )
        assert fit_law(19).inference_status == "influence_curve"
        with pytest.raises(AssertionError):
            self.test_the_cross_fitted_floor_is_the_smallest_measured_count()

    def test_a_zero_mass_cluster_does_not_count_toward_the_cross_fitted_floor(self) -> None:
        """Labels at the floor, one with zero weight mass: one fewer count, so the fit labels its
        interval."""
        crossed = CLUSTER_INTERVAL_FLOORS["ltmle_cross_fitted"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _weighted(crossed, varying=False)
        assert result.data.n_clusters == crossed
        assert positive_mass_clusters(result) == crossed - 1
        assert result.inference_status == "few_cluster_plugin"

    def test_a_status_that_counts_labels_fails_the_zero_mass_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation: the cross-fitted status counts every label, not positive mass."""
        original = cluster_module.effective_clusters

        def label_count(cluster: Any, **kwargs: Any) -> Any:
            return original(cluster, **{**kwargs, "weights": None})

        # The fit's status and each estimate's own restamped status both read the count, so
        # the mutant reaches both readers.
        monkeypatch.setattr(longitudinal_estimator, "effective_clusters", label_count)
        monkeypatch.setattr(influence_module, "effective_clusters", label_count)
        with pytest.raises(AssertionError):
            self.test_a_zero_mass_cluster_does_not_count_toward_the_cross_fitted_floor()

    @pytest.mark.parametrize("mutation", ["J - 1", "label count"])
    def test_another_reference_fails(self, mutation: str, monkeypatch: pytest.MonkeyPatch) -> None:
        if mutation == "J - 1":
            original = cluster_module.cluster_reference_df

            def shifted(effective: Any) -> Any:
                df = original(effective)
                return None if df is None else df + 1

            # The fit's reference and each estimate's restamped reference both read the rule.
            monkeypatch.setattr(longitudinal_estimator, "cluster_reference_df", shifted)
            monkeypatch.setattr(influence_module, "cluster_reference_df", shifted)
        else:
            original_count = cluster_module.effective_clusters

            def label_count(cluster: Any, **kwargs: Any) -> Any:
                return original_count(cluster, **{**kwargs, "weights": None})

            # The status, the fit's reference and each estimate's restamped reference all read
            # the count, so every reader takes the label count.
            monkeypatch.setattr(longitudinal_estimator, "effective_clusters", label_count)
            monkeypatch.setattr(influence_module, "effective_clusters", label_count)
        with pytest.raises(AssertionError):
            self.test_every_reported_estimate("weighted", 21)


class TestTheIncidenceTotalIsClustered:
    def test_the_total_reads_the_cluster_sums(self) -> None:
        assert_incidence_total_clustered(_competing(FEW_CLUSTER_THRESHOLD))

    def test_a_total_without_the_clusters_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Mutation: the total is built without ``cluster=``."""
        result = _competing(FEW_CLUSTER_THRESHOLD)
        original = results_module.make_estimate

        def unclustered(*args: Any, **kwargs: Any) -> Any:
            return original(*args, **{**kwargs, "cluster": None})

        monkeypatch.setattr(results_module, "make_estimate", unclustered)
        with pytest.raises(AssertionError):
            assert_incidence_total_clustered(result)


class TestTheTruncationReplayKeepsTheClusters:
    def test_the_replay_is_clustered_at_every_bound(self, unequal: Any) -> None:
        curve = unequal.diagnostics.truncation_curve(bounds=[0.3])
        fitted = curve[curve["is_fitted_bound"]]
        for row in fitted.itertuples():
            assert row.psi == unequal[row.estimand].psi
        seen: list[Any] = []
        original = longitudinal_estimator._run_recursion

        def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs["folds"])
            return original(*args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(longitudinal_estimator, "_run_recursion", spy)
            replay = longitudinal_estimator._refit_bound(
                unequal, unequal.repeats[0], (0.3, subject_study.G_BOUNDS[1])
            )
        # The replay holds the fit's grouped folds rather than drawing a new split.
        assert seen
        for folds in seen:
            assert np.array_equal(folds.assignment, unequal.folds.assignment)
            assert folds.origin.scheme == "grouped"
        assert_cluster_summed(replay.estimates, unequal.data.cluster)
        moved = [name for name, e in replay.estimates.items() if e.psi != unequal[name].psi]
        assert moved, "a bound of 0.3 truncates no weight, so the replay tests nothing"


class TestTheClusteredCrossFitBootstrapIsADiagnostic:
    @staticmethod
    def bootstrapped() -> tuple[Any, list[Any]]:
        seen: list[Any] = []
        original = longitudinal_estimator.random_partition

        def spy(n: int, n_folds: int, *, cluster: Any = None, seed: Any = None) -> Folds:
            seen.append(np.asarray(cluster))
            return original(n, n_folds, cluster=cluster, seed=seed)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(longitudinal_estimator, "random_partition", spy)
            # The cost check off: its plan step repeats the draw this spy counts (X138).
            patch.setattr(_cost, "COSTS", {})
            result = fit_law(
                FEW_CLUSTER_THRESHOLD, regimens={"always": 1, "never": 0}, n_bootstrap=4
            )
        return result, seen

    def test_the_percentile_interval_is_experimental(self) -> None:
        result, seen = self.bootstrapped()
        summary = result.summary()
        assert "percentile 95% CI" in _bootstrap_table(summary).columns
        assert (
            "the theory does not establish the error rate of this interval for the cross-fitted bootstrap"
            in summary.note("bootstrap_cautions").text
        )
        for estimate in result.estimates.values():
            assert estimate.bootstrap.support.label == "experimental", (
                "missing internal bootstrap status"
            )
            assert "experimental" in estimate.to_dict()["bootstrap_cautions"]
            assert {"bootstrap_ci_lower", "bootstrap_ci_upper"} <= set(estimate.to_dict())
        # The fit's own draw, then one per replicate: each replicate gives every drawn
        # occurrence of a cluster its own code, so two copies can land in different folds.
        assert len(seen) == 1 + 4
        for codes in seen[1:]:
            assert np.unique(codes).size == FEW_CLUSTER_THRESHOLD

    def test_a_bootstrap_support_that_is_always_supported_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mutation: the internal status is lost even though the public caution remains."""
        finalize = results_module._finalize_bootstrap

        def always_supported(*args: Any, **kwargs: Any) -> influence_module.BootstrapSummary:
            summary = finalize(*args, **kwargs)
            return replace(summary, support=replace(summary.support, label="supported"))

        monkeypatch.setattr(results_module, "_finalize_bootstrap", always_supported)
        with pytest.raises(AssertionError, match="missing internal bootstrap status"):
            self.test_the_percentile_interval_is_experimental()


class TestTheStudyWorkflowCrossFits:
    def test_the_study_matches_the_engine(self) -> None:
        frame, _ = law.draw_end_of_study(FEW_CLUSTER_THRESHOLD, "equal40", SEED)
        frame = frame.assign(team=frame["id"])
        learners = {
            "outcome_learner": LogisticRegression(max_iter=1000),
            "pseudo_learner": LinearRegression(),
            "treatment_learner": LogisticRegression(max_iter=1000),
        }
        study = (
            CausalStudy(
                frame,
                design=LongitudinalTreatment(
                    outcome="Y",
                    treatment=("A1", "A2"),
                    baseline=("W1", "W2"),
                    time_varying=((), ("L2",)),
                    censoring=("C1", "C2"),
                    cluster="team",
                ),
            )
            .identify(RegimeMean({"always": 1, "never": 0}, reference="never"))
            .estimate(
                method=TMLEMethod(cross_fitting=CrossFitting(n_folds=5)),
                random_state=0,
                simultaneous=False,
                **learners,
            )
        )
        assert study.folds.origin.scheme == "grouped"
        engine = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            censoring_learner=LogisticRegression(max_iter=1000),
            n_folds=5,
            random_state=0,
            simultaneous=False,
            **learners,
        ).fit(frame, outcome="Y", id="team", **NODES)
        assert np.array_equal(study.folds.assignment, engine.folds.assignment)
        assert set(study.estimates) <= set(engine.estimates)
        for name in study.estimates:
            estimate = engine[name]
            assert study[name].psi == pytest.approx(estimate.psi, abs=1e-12)
            assert study[name].std_error == pytest.approx(estimate.std_error, rel=1e-10)


class TestOneClusterCannotBeSplit:
    def test_one_label_is_refused_before_any_learner(self) -> None:
        """The container refuses one cluster before a split is drawn, in sample or not."""
        CountingClassifier.calls = 0
        frame, _ = law.draw_end_of_study(1, "equal200", SEED)
        with pytest.raises(
            DataError, match="id identifies a single cluster; cluster-robust variance is undefined"
        ):
            subject(outcome_learner=CountingClassifier(max_iter=1000)).fit(
                frame, outcome="Y", id="id", **NODES
            )
        assert CountingClassifier.calls == 0
