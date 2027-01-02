"""The effective number of clusters, the delete-one-cluster variance and the reference (X151-F1).

A clustered estimate reads three design quantities and one curve quantity
(:func:`cleverly.inference.cluster.effective_clusters`): ``K``, the effective number of clusters
(CSS's ``G*(0)`` on the summed squared weights, or the arm count where treatment assignment
varies by cluster), ``I``, the inflation of the delete-one-cluster variance under the working
model, and ``Kdf``, the count the reference reads, which falls to the random-effects
Satterthwaite count where the within-cluster test of the curve rejects. Its variance is the
delete-one-cluster jackknife of the linearised estimate on each cluster's share of the centring
mass (V3, :func:`cleverly.inference.influence_variance`).

Every identity here has a term that is nonzero at unequal masses and vanishes at equal ones, so
each test pairs the identity with a witness at unequal masses, and each component of the rule
with the mutation that a test of it must catch. The reference implementation the library is
checked against is D2's candidate "lead" (``rows/X151/fixes/F1/d2/family.py`` and ``rules.py``
in the plans repository), transcribed below as :func:`_lead_reference`.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly import ReplicateDesign
from cleverly._inference_status import DOMINANCE_INFLATION
from cleverly.data.replicates import resolve_replicates
from cleverly.datasets import make_longitudinal
from cleverly.estimators import TMLE
from cleverly.estimators.base import treatment_arms
from cleverly.inference import cluster as cluster_module
from cleverly.inference.cluster import (
    EffectiveClusters,
    _satterthwaite_count,
    _within_test,
    cluster_inference_status,
    cluster_reference_df,
    effective_clusters,
    fold_evaluated_reference_df,
    influence_covariance,
    influence_variance,
    rounded_clusters,
)
from cleverly.inference.replicate import concentrated_psus
from cleverly.longitudinal import LTMLE, DynamicRegimen, Regimen
from cleverly.longitudinal import estimator as longitudinal_estimator
from tests.conftest import linear_in_sample
from tests.unit._inference_status_support import LONGITUDINAL_NODES, longitudinal_learners

pytestmark = pytest.mark.xdist_group("effective_clusters")


def labels_of(sizes: Any) -> np.ndarray:
    """Cluster codes ``0..J-1`` with the given row counts."""
    return np.repeat(np.arange(len(sizes)), np.asarray(sizes, dtype=int))


def giant(share: float, n: int = 2000) -> np.ndarray:
    """S1's giant design: one cluster of ``share * n`` rows among singletons."""
    big = round(n * share)
    return labels_of(np.r_[big, np.ones(n - big, int)])


def fewlarge() -> np.ndarray:
    """S1's fewlarge design: four clusters of 300 rows and 96 of about 8."""
    small = np.full(96, 800 // 96)
    small[: 800 - small.sum()] += 1
    return labels_of(np.r_[np.full(4, 300), small])


def tenlarge() -> np.ndarray:
    """S1's tenlarge design: ten clusters of 100 rows and 100 of 10."""
    return labels_of(np.r_[np.full(10, 100), np.full(100, 10)])


def b2_design() -> tuple[np.ndarray, np.ndarray]:
    """100 clusters of 100 rows, one weighted 10."""
    cluster = labels_of(np.full(100, 100))
    return cluster, np.where(cluster == 0, 10.0, 1.0)


def ctk_design(treated: int = 4, clusters: int = 40, size: int = 50) -> tuple[np.ndarray, list]:
    """``clusters`` equal clusters, the first ``treated`` of them treated whole."""
    cluster = labels_of(np.full(clusters, size))
    a = cluster < treated
    return cluster, [a, ~a]


def correlated_curve(cluster: np.ndarray, icc: float, seed: int = 0) -> np.ndarray:
    """A curve with an exchangeable cluster effect, centred to sum to zero."""
    rng = np.random.default_rng(seed)
    effect = rng.normal(size=int(cluster.max()) + 1) * math.sqrt(icc / (1.0 - icc))
    curve = rng.normal(size=cluster.size) + effect[cluster]
    return curve - curve.mean()


# ------------------------------------------------------------------------- the reference rule
def _gstar(g: np.ndarray) -> float:
    g = g[g > 0]
    return float(g.sum() ** 2 / (g**2).sum())


def _satt_reference(v: np.ndarray, s: np.ndarray, a: np.ndarray) -> float:
    total = v.sum()
    cross = -2 * s * v + total * s * s
    first = np.sum(a * (v + cross))
    sav, sas2, sav2 = np.sum(a * s * v), np.sum(a * s * s), np.sum(a * v * v)
    second = (
        np.sum(a * a * (v * v + 2 * v * cross))
        + 2 * sav2 * sas2
        + total * total * sas2**2
        + 2 * sav**2
        - 4 * total * sav * sas2
    )
    return float(first * first / second)


def _icc_reference(ic: np.ndarray, cl: np.ndarray, m: np.ndarray) -> float:
    J = m.size
    n = m.sum()
    if J < 2 or n - J < 1:
        return 0.0
    tot = np.bincount(cl, ic, minlength=J)
    grand = ic.mean()
    msb = np.sum(m * (tot / m - grand) ** 2) / (J - 1)
    msw = (np.sum(ic**2) - np.sum(tot**2 / m)) / (n - J)
    n0 = (n - np.sum(m**2) / n) / (J - 1)
    den = msb + (n0 - 1) * msw
    return float(max(0.0, (msb - msw) / den)) if den > 0 else 0.0


def _arm_kish_reference(
    arm: np.ndarray, w: np.ndarray, cl: np.ndarray, m: np.ndarray, J: int
) -> float:
    na = np.bincount(cl, w * arm, minlength=J)
    cnt = np.bincount(cl, arm.astype(float), minlength=J)
    corr = (
        np.where(m > 1, cnt * (m - cnt) / np.maximum(m - 1, 1), 0.0)
        * (na / np.maximum(cnt, 1)) ** 2
    )
    sq = na**2 - corr
    return float(na.sum() ** 2 / sq.sum()) if sq.sum() > 0 else math.inf


def _chi2_reference(arm: np.ndarray, cl: np.ndarray, m: np.ndarray, J: int) -> bool:
    multi = m >= 2
    if multi.sum() < 2:
        return True
    n1 = np.bincount(cl, arm.astype(float), minlength=J)[multi]
    mm = m[multi].astype(float)
    p = n1.sum() / mm.sum()
    if not 0 < p < 1:
        return False
    chi = np.sum((n1 - mm * p) ** 2 / (mm * p * (1 - p)))
    return bool(stats.chi2.sf(chi, multi.sum() - 1) < 0.001)


def _lead_reference(
    ic: np.ndarray,
    cl: np.ndarray,
    w: np.ndarray,
    centring: np.ndarray,
    a: np.ndarray,
    floor: int,
) -> tuple[int, float, float]:
    """D2's candidate "lead" on one estimate: (label, variance, df); label 0/1/2 as there."""
    n = ic.size
    J = int(cl.max()) + 1
    m = np.bincount(cl, minlength=J)
    mass = np.bincount(cl, w, minlength=J)
    s = np.bincount(cl, centring, minlength=J) / centring.sum()
    S = np.bincount(cl, ic, minlength=J)
    S = S - s * S.sum()
    q = np.bincount(cl, w * w, minlength=J)
    Q = np.bincount(cl, ic * ic, minlength=J)
    v3 = (J - 1) / J * np.sum((S / (1 - s)) ** 2) / n**2
    k0 = _gstar(q)
    arms = [a, ~a]
    kish = min(_arm_kish_reference(arm, w, cl, m, J) for arm in arms)
    k = min(k0, kish) if _chi2_reference(a, cl, m, J) else k0
    rho = _icc_reference(ic, cl, m.astype(float))
    kr = _satt_reference(q + rho * (mass**2 - q), s, (J - 1) / J / (1 - s) ** 2) + 1
    tq = q / q.sum()
    inflation = math.sqrt((J - 1) / J * np.sum((tq * (1 - 2 * s) + s * s) / (1 - s) ** 2))
    multi = m >= 2
    e = (Q * (1 - 2 * s) + s * s * Q.sum())[multi]
    T = np.sum(S[multi] ** 2)
    pw = 1.0
    if multi.any() and e.sum() > 0:
        c = np.sum(e**2) / e.sum()
        pw = float(stats.chi2.sf(T / c, e.sum() ** 2 / np.sum(e**2)))
    kdf = min(k, kr) if pw < 0.001 else k
    df = max(kdf - 2, 1.0)
    if math.floor(k + 0.5) >= 40 and math.floor(kdf + 0.5) >= 40:
        df = math.inf
    if not k >= 3:
        return 0, v3, math.nan
    label = 2 if math.floor(k + 0.5) >= floor and inflation <= 1.07 else 1
    return label, v3, df


STATUS_CODE = {"no_cluster_variance_plugin": 0, "few_cluster_plugin": 1, "influence_curve": 2}


class TestTheLibraryReproducesTheLead:
    """The library's label, variance and df equal D2's candidate "lead" on small designs."""

    @pytest.mark.parametrize("seed", range(60))
    def test_label_variance_and_df(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        J = int(rng.integers(3, 14))
        sizes = rng.integers(1, 9, size=J)
        if seed % 3 == 0:
            sizes[0] = rng.integers(10, 60)
        cl = labels_of(sizes)
        n = cl.size
        w = rng.uniform(0.3, 2.0, n) if seed % 2 else np.ones(n)
        p = 0.5 if seed % 4 else np.repeat(rng.uniform(0.05, 0.95, J), sizes)
        a = rng.random(n) < p
        b = rng.normal(size=J) * (2.0 if seed % 5 == 0 else 0.0)
        ic = w * (rng.normal(size=n) + b[cl])
        ic = ic - w * ic.sum() / w.sum() + 0.01 * rng.normal(size=n)
        centring = w * a if seed % 7 == 0 and a.any() else w
        if np.bincount(cl, centring).max() >= centring.sum() * (1 - 1e-9):
            centring = w
        label, v3, df = _lead_reference(ic, cl, w, centring, a, floor=9)
        effective = effective_clusters(cl, weights=w, centring=centring, curve=ic, arms=[a, ~a])
        assert STATUS_CODE[cluster_inference_status(effective, minimum=9)] == label
        assert influence_variance(ic, cl, centring=centring) == pytest.approx(v3, rel=1e-10)
        if label > 0:
            shown = cluster_reference_df(effective)
            assert (shown is None and math.isinf(df)) or shown == pytest.approx(df, rel=1e-10)


# ------------------------------------------------------------------------------ (E1) and (E5)
def _centring_matrix(shares: np.ndarray) -> np.ndarray:
    """``P`` with ``P S`` the re-centred cluster sums ``S - s sum S``."""
    return np.eye(shares.size) - np.outer(shares, np.ones(shares.size))


SIZE_DESIGNS = [
    (np.array([1, 2, 3, 4, 5, 6]), None),
    (np.array([6, 1, 1, 1, 1]), None),
    (np.array([2, 2, 3, 6]), np.array([0.5, 2.0, 1.0, 1.5])),
    (np.array([1, 6, 2, 5, 3]), np.array([1.0, 0.3, 2.5, 1.0, 0.7])),
]


def _design_shares(
    sizes: np.ndarray, per_row: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The labels, the row weights, and each cluster's share of the mass and squared mass."""
    cluster = labels_of(sizes)
    w = np.ones(cluster.size) if per_row is None else per_row[cluster] * (1.0 + 0.1 * cluster)
    mass = np.bincount(cluster, w)
    squares = np.bincount(cluster, w * w)
    return cluster, w, mass / mass.sum(), squares / squares.sum()


class TestTheExactTraces:
    """(E1) and (E5) as exact traces under a diagonal covariance of the cluster totals."""

    @pytest.mark.parametrize(("sizes", "per_row"), SIZE_DESIGNS)
    def test_the_centring_bias(self, sizes: np.ndarray, per_row: np.ndarray | None) -> None:
        _, _, s, _ = _design_shares(sizes, per_row)
        rng = np.random.default_rng(int(sizes.sum()))
        v = rng.uniform(0.5, 3.0, s.size)
        P = _centring_matrix(s)
        trace = float(np.trace(P @ np.diag(v) @ P.T))
        V = v.sum()
        tv = v / V
        assert trace == pytest.approx(V * (1 - 2 * np.sum(s * tv) + np.sum(s * s)), rel=1e-12)
        # The witness: today's J/(J-1) factor is exact only at equal shares.
        J = s.size
        assert J / (J - 1) * trace != pytest.approx(V, rel=1e-3)

    @pytest.mark.parametrize(("sizes", "per_row"), SIZE_DESIGNS)
    def test_the_inflation_is_the_v3_trace(
        self, sizes: np.ndarray, per_row: np.ndarray | None
    ) -> None:
        cluster, w, s, t = _design_shares(sizes, per_row)
        J = s.size
        P = _centring_matrix(s)
        D = np.diag(1.0 / (1.0 - s))
        trace = (J - 1) / J * float(np.trace(D @ P @ np.diag(t) @ P.T @ D))
        effective = effective_clusters(cluster, weights=w)
        assert effective.inflation**2 == pytest.approx(trace, rel=1e-12)
        assert effective.inflation != pytest.approx(1.0, abs=1e-3)

    def test_one_dominant_cluster_meets_the_bound_at_its_share(self) -> None:
        # I^2 = s/(1-s) + 1 - s for one cluster among singletons: I = 1.07 at s = 0.315.
        for share, inside in ((0.30, True), (0.33, False)):
            effective = effective_clusters(giant(share))
            assert (effective.inflation <= DOMINANCE_INFLATION) is inside


# ------------------------------------------------------------------------------- (E2): V3
def _brute_jackknife(phi: np.ndarray, c: np.ndarray, cluster: np.ndarray) -> float:
    """CV3 (MNW eq. 18) of the ratio ``sum phi / sum c``, centred at the full estimate.

    ``J`` counts the clusters the ratio reads: deleting one with no mass and a zero numerator
    changes nothing, so it is not one of the deletions.
    """
    read = [
        g for g in np.unique(cluster) if np.any(c[cluster == g] > 0) or np.any(phi[cluster == g])
    ]
    J = len(read)
    psi = phi.sum() / c.sum()
    deleted = np.array([phi[cluster != g].sum() / c[cluster != g].sum() for g in read], dtype=float)
    return float((J - 1) / J * np.sum((deleted - psi) ** 2))


class TestTheDeleteOneClusterVariance:
    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("att", [False, True])
    def test_it_is_the_brute_force_jackknife(self, seed: int, att: bool) -> None:
        rng = np.random.default_rng(seed)
        sizes = rng.integers(1, 7, size=int(rng.integers(3, 9)))
        cluster = labels_of(sizes)
        n = cluster.size
        w = rng.uniform(0.5, 2.0, n)
        a = np.arange(n) % 2 == 0
        c = w * a if att else w
        phi = c * rng.normal(1.0, 1.0, n) + rng.normal(0, 0.2, n) * (c > 0)
        psi = phi.sum() / c.sum()
        curve = (phi - c * psi) * n / c.sum()
        expected = _brute_jackknife(phi, c, cluster)
        assert influence_variance(curve, cluster, centring=c) == pytest.approx(expected, rel=1e-12)
        # The count of every cluster, for the clusters read, misses it where the two differ.
        today = cluster.max() + 1
        read = np.unique(cluster[c > 0]).size
        whole = expected * (read / (read - 1)) * ((today - 1) / today)
        assert (whole == pytest.approx(expected, rel=1e-3)) == (read == today)
        # V0 for V3: the de-meaned variance misses the jackknife at unequal masses.
        v0 = float(today * np.var(np.bincount(cluster, curve), ddof=1) / n**2)
        assert v0 != pytest.approx(expected, rel=1e-3)

    def test_equal_masses_give_todays_variance_with_unequal_weights_inside(self) -> None:
        cluster = labels_of(np.full(8, 4))
        rng = np.random.default_rng(3)
        w = rng.uniform(0.5, 1.5, cluster.size)
        w = w / np.bincount(cluster, w)[cluster]  # every cluster's mass is one
        curve = rng.normal(size=cluster.size) + 0.4  # does not sum to zero
        n = cluster.size
        today = 8 * np.var(np.bincount(cluster, curve), ddof=1) / n**2
        assert influence_variance(curve, cluster, centring=w) == pytest.approx(today, rel=1e-12)

    def test_the_covariance_diagonal_reads_each_columns_centring(self) -> None:
        rng = np.random.default_rng(5)
        cluster = labels_of([1, 3, 2, 6, 4])
        n = cluster.size
        w = rng.uniform(0.5, 2.0, n)
        a = np.arange(n) % 3 != 0
        curves = rng.normal(size=(n, 2))
        centring = np.column_stack([w, w * a])
        matrix = influence_covariance(curves, cluster, centring=centring)
        assert matrix[0, 0] == pytest.approx(influence_variance(curves[:, 0], cluster, w))
        assert matrix[1, 1] == pytest.approx(influence_variance(curves[:, 1], cluster, w * a))


# ------------------------------------------------------------------------------ (E4), (E6)
def _matrix_df(gamma: np.ndarray, s: np.ndarray, a: np.ndarray) -> float:
    J = s.size
    V = gamma.sum()
    B = np.diag(gamma) - np.outer(gamma, s) - np.outer(s, gamma) + V * np.outer(s, s)
    first = float(np.sum(a * np.diag(B)))
    second = float(np.sum(np.outer(a, a) * B**2))
    del J
    return first * first / second


class TestTheSatterthwaiteCount:
    @pytest.mark.parametrize("seed", range(5))
    def test_the_closed_form_is_the_matrix_form(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        J = int(rng.integers(3, 12))
        rows = rng.integers(1, 9, J).astype(float)
        q = rows * rng.uniform(0.5, 2.0, J)
        mass = rows * 1.1
        s = mass / mass.sum()
        a = (J - 1) / J / (1 - s) ** 2
        for gamma in (q, q + 0.3 * (mass**2 - q)):
            assert _satterthwaite_count(gamma, s, a) == pytest.approx(
                _matrix_df(gamma, s, a), rel=1e-12
            )

    @pytest.mark.parametrize("icc", [0.1, 0.5])
    def test_equal_masses_read_j_whatever_the_correlation(self, icc: float) -> None:
        cluster = labels_of(np.full(12, 30))
        effective = effective_clusters(cluster, curve=correlated_curve(cluster, icc))
        assert effective.within_p < 0.001
        assert effective.df_count == 12.0
        assert cluster_reference_df(effective) == 10


# ------------------------------------------------------------------------------------- K
class TestTheEffectiveCount:
    def test_equal_masses_read_the_cluster_count(self) -> None:
        effective = effective_clusters(labels_of(np.full(17, 6)))
        assert (effective.count, effective.effective, effective.inflation) == (17, 17.0, 1.0)

    @pytest.mark.parametrize(
        ("cluster", "expected"),
        [(giant(0.5), 4.0), (fewlarge(), 10.9), (tenlarge(), 36.4)],
        ids=["giant0.5", "fewlarge", "tenlarge"],
    )
    def test_s1_designs(self, cluster: np.ndarray, expected: float) -> None:
        assert effective_clusters(cluster).effective == pytest.approx(expected, abs=0.05)

    def test_the_weighted_cluster_reads_its_squared_weights(self) -> None:
        cluster, w = b2_design()
        effective = effective_clusters(cluster, weights=w)
        assert effective.effective == pytest.approx(3.9, abs=0.05)
        assert cluster_inference_status(effective) == "few_cluster_plugin"
        # The mutation sum w for sum w^2 reads 59.7 and the normal reference, unlabelled.
        mass = np.bincount(cluster, w)
        assert cluster_module._kish(mass) == pytest.approx(59.7, abs=0.05)

    def test_the_strata_minimum(self) -> None:
        cluster = labels_of(np.full(40, 10))
        strata = (cluster < 6).astype(int)
        effective = effective_clusters(cluster, strata=strata)
        assert effective.count == 6
        assert effective.effective == 6.0

    def test_zero_mass_clusters_do_not_count(self) -> None:
        cluster = labels_of(np.full(14, 5))
        w = np.where(cluster < 2, 0.0, 1.0)
        assert effective_clusters(cluster, weights=w).effective == 12.0
        assert effective_clusters(cluster).effective == 14.0

    def test_a_float_df_reaches_scipy(self) -> None:
        effective = effective_clusters(fewlarge())
        df = cluster_reference_df(effective)
        assert isinstance(df, float)
        assert stats.t.ppf(0.975, df) > stats.t.ppf(0.975, math.ceil(df))

    @pytest.mark.parametrize(("count", "rounded"), [(8.5, 9), (9.5, 10), (8.49, 8)])
    def test_rounding_is_half_up(self, count: float, rounded: int) -> None:
        assert rounded_clusters(count) == rounded

    def test_the_slack_design_reaches_the_floor_by_half_a_cluster(self) -> None:
        effective = effective_clusters(labels_of(np.r_[250, np.full(9, 100)]))
        assert effective.effective == pytest.approx(8.67, abs=0.01)
        assert cluster_inference_status(effective, minimum=9) == "influence_curve"


class TestTheArmCount:
    def test_four_treated_clusters_of_forty_read_four(self) -> None:
        cluster, arms = ctk_design()
        effective = effective_clusters(cluster, arms=arms)
        assert effective.effective == 4.0
        assert effective.effective <= min(4, 36)
        assert cluster_inference_status(effective, minimum=9) == "few_cluster_plugin"

    def test_raw_j_and_total_mass_mutations_read_forty(self) -> None:
        # Raw J for K, or K0 for the arm count: the same design reads 40 and is unlabelled.
        cluster, _ = ctk_design()
        effective = effective_clusters(cluster)
        assert effective.effective == 40.0
        assert cluster_inference_status(effective, minimum=9) == "influence_curve"

    def test_the_chi_square_on_a_hand_case(self) -> None:
        cluster = labels_of(np.full(6, 20))
        rows = np.full(6, 20.0)
        codes = cluster.astype(np.int64)
        varying = np.isin(cluster, (0, 1, 2))
        assert cluster_module.arms_vary_by_cluster([varying, ~varying], codes, rows)
        alternating = np.arange(cluster.size) % 2 == 0
        assert not cluster_module.arms_vary_by_cluster([alternating, ~alternating], codes, rows)

    def test_the_fallback_below_two_multi_row_clusters(self) -> None:
        cluster = giant(0.5, n=200)
        rows = np.bincount(cluster).astype(float)
        a = np.arange(cluster.size) % 2 == 0
        assert cluster_module.arms_vary_by_cluster([a, ~a], cluster.astype(np.int64), rows)

    def test_the_arm_count_is_at_most_the_smaller_arm(self) -> None:
        for treated in (4, 12, 36):
            cluster, arms = ctk_design(treated)
            effective = effective_clusters(cluster, arms=arms)
            assert effective.effective <= min(treated, 40 - treated) + 1e-9

    def test_row_level_treatment_at_equal_masses_keeps_k0(self) -> None:
        cluster = labels_of(np.full(30, 20))
        a = np.random.default_rng(1).random(cluster.size) < 0.4
        assert effective_clusters(cluster, arms=[a, ~a]).effective == 30.0


# ------------------------------------------------------------------------------------- Tw
class TestTheWithinClusterTest:
    def test_a_hand_case(self) -> None:
        sums = np.array([2.0, -1.0, -1.0])
        squares = np.array([3.0, 2.0, 1.0])
        shares = np.array([0.5, 0.25, 0.25])
        rows = np.array([3.0, 2.0, 1.0])
        e = squares * (1 - 2 * shares) + shares**2 * squares.sum()
        e = e[:2]
        T = 4.0 + 1.0
        c = np.sum(e**2) / e.sum()
        nu = e.sum() ** 2 / np.sum(e**2)
        assert _within_test(sums, squares, shares, rows) == pytest.approx(
            stats.chi2.sf(T / c, nu), rel=1e-12
        )

    def test_singletons_do_not_enter(self) -> None:
        # Three multi-row clusters and 40 singletons, shares held fixed. A singleton's own
        # term is not in the statistic or the reference: any singleton sums leave the p-value
        # unchanged, and their squares enter only through the s_g^2 sum Q_h part of e_g.
        rng = np.random.default_rng(2)
        rows = np.r_[5.0, 7.0, 6.0, np.ones(40)]
        shares = rows / rows.sum()
        sums = np.r_[rng.normal(size=3) * 3, np.zeros(40)]
        squares = np.r_[rng.uniform(4, 8, 3), np.ones(40)]
        reference = _within_test(sums, squares, shares, rows)
        for tail in (rng.normal(size=40) * 0.1, rng.normal(size=40) * 10.0):
            moved = np.r_[sums[:3], tail]
            assert _within_test(moved, squares, shares, rows) == reference
        heavy = np.r_[squares[:3], np.full(40, 50.0)]
        e = (heavy * (1 - 2 * shares) + shares**2 * heavy.sum())[:3]
        T = float(np.sum(sums[:3] ** 2))
        expected = stats.chi2.sf(T / (np.sum(e**2) / e.sum()), e.sum() ** 2 / np.sum(e**2))
        assert _within_test(sums, heavy, shares, rows) == pytest.approx(expected, rel=1e-12)

    def test_one_large_cluster_reads_about_chi2_1(self) -> None:
        rng = np.random.default_rng(11)
        cluster = np.r_[np.zeros(200, int), np.arange(1, 201)]
        rows = np.bincount(cluster).astype(float)
        shares = rows / rows.sum()
        ratios = []
        for _ in range(20000):
            curve = rng.normal(size=cluster.size)
            sums = np.bincount(cluster, curve)
            sums = sums - shares * sums.sum()
            squares = np.bincount(cluster, curve * curve)
            e = squares[0] * (1 - 2 * shares[0]) + shares[0] ** 2 * squares.sum()
            ratios.append(sums[0] ** 2 / e)
        quantile = float(np.quantile(ratios, 0.999))
        assert quantile == pytest.approx(stats.chi2.ppf(0.999, 1), rel=0.25)


# ------------------------------------------------------------------------------- reference
def _counts(effective: float, df_count: float, count: int = 100) -> EffectiveClusters:
    return EffectiveClusters(count, effective, df_count, 0.05, 1.0, 0.0)


class TestTheReference:
    @pytest.mark.parametrize(("kdf", "df"), [(4.5, 2.5), (2.2, 1.0), (12.0, 10)])
    def test_max_kdf_minus_two_and_one(self, kdf: float, df: float) -> None:
        assert cluster_reference_df(_counts(12.0, kdf)) == df

    def test_the_normal_reference_needs_both_counts(self) -> None:
        assert cluster_reference_df(_counts(50.0, 50.0)) is None
        assert cluster_reference_df(_counts(50.0, 30.0)) == 28
        assert cluster_reference_df(_counts(39.4, 50.0)) == 48

    @pytest.mark.parametrize("icc", [0.0, 0.5])
    def test_equal_masses_keep_todays_reference_and_variance(self, icc: float) -> None:
        cluster = labels_of(np.full(15, 20))
        curve = (
            correlated_curve(cluster, icc, seed=4)
            if icc
            else np.random.default_rng(4).normal(size=cluster.size)
        )
        effective = effective_clusters(cluster, curve=curve)
        assert (effective.within_p < 0.001) is bool(icc)
        assert cluster_reference_df(effective) == 13
        n = cluster.size
        today = 15 * np.var(np.bincount(cluster, curve), ddof=1) / n**2
        assert influence_variance(curve, cluster) == pytest.approx(today, rel=1e-12)

    def test_the_minus_two_convention_on_a_correlated_five_cluster_design(self) -> None:
        cluster = labels_of([600, 400, 400, 400, 200])
        effective = effective_clusters(cluster, curve=correlated_curve(cluster, 0.3, seed=1))
        assert effective.within_p < 0.001
        assert effective.df_count < effective.effective
        df = cluster_reference_df(effective)
        # Krho_ik - 1 (rev 4's convention) would read a df one larger.
        assert df == pytest.approx(max(effective.df_count - 2.0, 1.0))
        assert df != pytest.approx(max(effective.df_count - 1.0, 1.0))


# --------------------------------------------------------------------------------- labels
class TestTheLabels:
    def test_below_the_floor_is_labelled(self) -> None:
        effective = effective_clusters(fewlarge())
        assert cluster_inference_status(effective, minimum=20) == "few_cluster_plugin"

    def test_fewer_than_three_withholds(self) -> None:
        effective = effective_clusters(giant(0.7))
        assert effective.effective < 3
        assert cluster_inference_status(effective) == "no_cluster_variance_plugin"

    def test_a_dominant_cluster_is_labelled_at_a_low_floor(self) -> None:
        effective = effective_clusters(giant(0.5))
        assert effective.rounded >= 4
        assert effective.inflation == pytest.approx(1.22, abs=0.01)
        assert cluster_inference_status(effective, minimum=4) == "few_cluster_plugin"

    def test_without_the_condition_the_giant_reads_supported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cluster_module, "DOMINANCE_INFLATION", math.inf)
        effective = effective_clusters(giant(0.5))
        assert cluster_inference_status(effective, minimum=4) == "influence_curve"

    def test_a_near_equal_design_keeps_todays_label(self) -> None:
        cluster = labels_of(np.r_[np.full(6, 33), np.full(6, 34)])
        effective = effective_clusters(cluster)
        assert effective.effective < 12
        assert effective.rounded == 12
        assert cluster_inference_status(effective) == "influence_curve"

    def test_the_label_never_reads_the_test(self) -> None:
        cluster = fewlarge()
        rejecting = effective_clusters(cluster, curve=correlated_curve(cluster, 0.3))
        quiet = effective_clusters(
            cluster, curve=np.random.default_rng(0).normal(size=cluster.size)
        )
        assert rejecting.within_p < 0.001 < quiet.within_p
        assert cluster_inference_status(rejecting, minimum=9) == "influence_curve"
        assert cluster_inference_status(quiet, minimum=9) == "influence_curve"
        # A label that read Kdf would mark the correlated draw few_cluster_plugin.
        assert rejecting.rounded_df < 9

    def test_fold_evaluated_three_to_v_effective_clusters_does_not_raise(self) -> None:
        cluster = labels_of(np.r_[np.full(2, 60), np.full(10, 4)])
        effective = effective_clusters(cluster)
        assert 3 <= effective.effective <= 5
        df = fold_evaluated_reference_df(cluster, 5, effective=effective)
        assert df == pytest.approx(max(effective.df_count - 2.0, 1.0))
        assert df >= 1


class TestTheConcentratedPsuStatus:
    @staticmethod
    def jk1(groups: np.ndarray, weights: np.ndarray) -> Any:
        J = int(groups.max()) + 1
        columns = np.column_stack(
            [np.where(groups == g, 0.0, J / (J - 1)) * weights for g in range(J)]
        )
        design = ReplicateDesign(columns=tuple(f"jk{g}" for g in range(J)), type="JK1")
        return resolve_replicates(columns, weights, design, groups.astype(np.int64))

    def test_a_dominant_psu_is_labelled(self) -> None:
        groups = np.r_[np.zeros(400, int), np.repeat(np.arange(1, 41), 10)]
        weights = np.ones(groups.size)
        rw = self.jk1(groups, weights)
        curve = np.random.default_rng(0).normal(size=groups.size)
        assert concentrated_psus(curve, rw, weights)

    def test_equal_psu_mass_is_not(self) -> None:
        groups = np.repeat(np.arange(8), 25)
        weights = np.ones(groups.size)
        rw = self.jk1(groups, weights)
        curve = np.random.default_rng(0).normal(size=groups.size)
        assert not concentrated_psus(curve, rw, weights)

    def test_only_the_groups_the_curve_reads(self) -> None:
        groups = np.r_[np.zeros(400, int), np.repeat(np.arange(1, 41), 10)]
        rw = SimpleNamespace(groups=groups)
        for off in (0.0, 1e-17):  # rounding noise is no reading
            curve = np.where(groups == 0, off, 1.0)
            assert not concentrated_psus(curve, rw, None)  # type: ignore[arg-type]


def _clustered_panel(treated: np.ndarray | None, *, seed: int = 11) -> pd.DataFrame:
    """One binary node on 360 rows in 20 equal clusters; ``treated`` fixes the arm per cluster.

    ``None`` draws the arm per row instead, so its shares do not vary by cluster.
    """
    n = 360
    cluster = np.arange(n) * 20 // n
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal(n)
    a = treated[cluster] if treated is not None else (rng.random(n) < 0.5).astype(float)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(0.3 * w1 + 0.5 * a)))).astype(float)
    return pd.DataFrame({"W1": w1, "A": a, "Y": y, "cluster": cluster})


#: Five of the 20 clusters treated, so the treated arm's count is five.
FIVE_TREATED = (np.arange(20) % 4 == 0).astype(float)


class TestEachFamilyTakesItsArms:
    """Each estimand family of plan section 3 reads its declared arms, or none.

    The witnesses assign the arm by cluster, where the arm count (five treated clusters of 20)
    lies far below the weight count (20); each control draws the arm by row, where the gate
    does not fire and every estimate reads 20.
    """

    def test_a_binary_point_fit_reads_both_arms(self) -> None:
        for treated, expected in ((FIVE_TREATED, 5.0), (None, 20.0)):
            frame = _clustered_panel(treated).rename(columns={"W1": "W"})
            frame["Y"] = frame["Y"] + frame["W"]
            result = (
                TMLE(**linear_in_sample(estimands=("ate", "att", "ey1")))
                .fit(frame, outcome="Y", treatment="A", id="cluster")
                .single()
            )
            for estimate in result.estimates.values():
                assert estimate.effective_clusters == pytest.approx(expected)

    def test_point_families_declare_one_arm_per_level_or_none(self) -> None:
        treatment = np.array([0.0, 1.0, 2.0, 1.0, np.nan])
        coded = SimpleNamespace(treatment=treatment, has_arms=True)
        arms = treatment_arms(coded)  # type: ignore[arg-type]
        assert [arm.tolist() for arm in arms] == [
            [True, False, False, False, False],
            [False, True, False, True, False],
            [False, False, True, False, False],
        ]
        # A continuous treatment, or a vector with a dose. A categorical vector has arms
        # (tests/unit/test_arm_label_invariance.py).
        without = SimpleNamespace(treatment=treatment, has_arms=False)
        assert treatment_arms(without) == ()  # type: ignore[arg-type]

    @staticmethod
    def ltmle(frame: pd.DataFrame) -> Any:
        return LTMLE({"never": 0, "always": 1}, reference="never", **longitudinal_learners()).fit(
            frame, outcome="Y", treatment=["A"], baseline=["W1"], id="cluster"
        )

    def test_an_ltmle_estimate_reads_the_follow_indicators_of_its_regimens(self) -> None:
        result = self.ltmle(_clustered_panel(FIVE_TREATED))
        # The always regimen is followed in five clusters, the never regimen in fifteen; the
        # contrast reads both and takes the smaller.
        assert result["ey_regimen[always]"].effective_clusters == pytest.approx(5.0)
        assert result["ey_regimen[never]"].effective_clusters == pytest.approx(15.0)
        assert result["ate_regimen[always vs never]"].effective_clusters == pytest.approx(5.0)
        assert result["ate_regimen[always vs never]"].reference_df == pytest.approx(3.0)
        assert result["ate_regimen[always vs never]"].inference != "influence_curve"

    def test_row_level_treatment_keeps_the_weight_count(self) -> None:
        result = self.ltmle(_clustered_panel(None))
        for estimate in result.estimates.values():
            assert estimate.effective_clusters == pytest.approx(20.0)

    def test_without_the_follow_indicators_the_witness_reads_twenty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(longitudinal_estimator, "_follow_arms", lambda data, fits: ())
        result = self.ltmle(_clustered_panel(FIVE_TREATED))
        assert result["ate_regimen[always vs never]"].effective_clusters == pytest.approx(20.0)

    def test_the_follow_indicator_is_d2s(self) -> None:
        # D2's ltmle_inputs: [A1 == a, (A1 == a) & (C1 == 1) & (A2 == a)].
        frame, _ = make_longitudinal(n=360, seed=5)
        frame = frame.assign(cluster=np.arange(360) * 20 // 360)
        result = LTMLE(
            {"never": [0, 0], "always": [1, 1]}, reference="never", **longitudinal_learners()
        ).fit(frame, outcome="Y", id="cluster", **LONGITUDINAL_NODES)
        a1, c1, a2 = (frame[c].to_numpy() for c in ("A1", "C1", "A2"))
        assert np.any(c1 == 0)
        for value in (0.0, 1.0):
            fit = SimpleNamespace(
                regimen=Regimen("fixed", (value, value)),
                policy=(),
                node_ratio=None,
                horizon=2,
                assignment=np.full((360, 2), value),
            )
            first, second = longitudinal_estimator._follow_arms(
                result.data,
                (fit,),  # type: ignore[arg-type]
            )
            assert first.tolist() == (a1 == value).tolist()
            assert second.tolist() == ((a1 == value) & (c1 == 1) & (a2 == value)).tolist()

    def test_a_policy_node_reads_no_arms(self) -> None:
        result = self.ltmle(_clustered_panel(FIVE_TREATED))
        from tests.unit._unseen_history_support import drawn, share_of

        half = drawn(lambda h: share_of(0.5, h), "half")
        stochastic = SimpleNamespace(
            regimen=DynamicRegimen("mix", (half,)),
            policy=(np.full((360, 2), 0.5),),
            node_ratio=None,
            horizon=1,
            assignment=np.ones((360, 1)),
        )
        arms = longitudinal_estimator._follow_arms(
            result.data,
            (stochastic,),  # type: ignore[arg-type]
        )
        assert arms == ()
