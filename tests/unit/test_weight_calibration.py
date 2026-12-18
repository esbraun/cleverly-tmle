"""The inverse-weight calibration of point TMLE fits (roadmap X132, Part A).

The member tests the binned moments ``M_g = sum_g w (D/s - 1)`` of each score a point TMLE
fit divides by, with the null variance of independent Bernoulli rows plus the within-cluster
cross-products, and joins the calibration slopes' Bonferroni family. This module pins:

* the statistic against a hand computation, unclustered, clustered and weighted (plan test 1),
  and the grouping rule (12);
* exact-law identities on frequency-weighted discrete laws, where population moments hold
  exactly: a calibrated but wrong score passes (2), the inverse scale is load-bearing (3), and
  the descriptive size is the coarsened eq. (1) (4);
* the arm column, the arm-1 denominator, the realised arm, the intermediate level, the
  recorded-treatment mask, the cluster cross term and the weights, each with a nonzero witness
  and a deliberate-mutation control that fails when that component is wrong (5-11);
* contradictions, the clip, the first draw, the family, the roles, the omissions, the
  refusals, ``passed`` and the printing on real fits (13-21).

Exact laws compare at ``ATOL = 1e-12`` relative to the law's scale ``N``, never at 0.
"""

from __future__ import annotations

import functools
import math
import warnings
import zlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._refusal import RefusalReason
from cleverly._summary import vocabulary
from cleverly.datasets import make_binary_outcome, make_missing_outcome, make_multi_arm
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.estimators._nuisance import NuisanceEstimates, Propensity
from cleverly.exceptions import CapabilityError
from cleverly.fluctuation.iterative import InitialFit
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler
from cleverly.validation import (
    InverseWeightCalibration,
    InverseWeightTest,
    inverse_weight_calibration,
)
from cleverly.validation import _weight_calibration as iw
from cleverly.validation import nuisance as nuisance_module
from cleverly.validation._weight_refusals import weight_tools_refusal

#: Absolute tolerance of an exact-law identity, relative to the law's scale.
ATOL = 1e-12

#: The size of an exact law: each cell holds exactly ``N`` times its mass in unit-weight rows,
#: so every sum is an exact population quantity times ``N`` and the null variance is the
#: variance of ``N`` independent rows.
N = 100_000

#: The redraws the exact-law helpers run: at least ``20 m`` for the families they build, and
#: enough to give a finding at ``k = 0``; the laws' rows make the default 2,000 slow.
DRAWS = 200


# ---------------------------------------------------------------------------- helpers


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=1000, tol=1e-12)


def _quiet(build: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


def _expand(mass: np.ndarray, **columns: np.ndarray) -> dict[str, np.ndarray]:
    """Each cell repeated ``N`` times its mass, which must be a whole number of rows."""
    counts = N * np.asarray(mass, dtype=float)
    whole = np.rint(counts).astype(int)
    assert np.allclose(counts, whole, rtol=0.0, atol=1e-6), counts
    out = {name: np.repeat(np.asarray(values), whole, axis=0) for name, values in columns.items()}
    out["weights"] = np.ones(int(whole.sum()))
    return out


def _law(mass: np.ndarray, truth: np.ndarray, score: np.ndarray) -> dict[str, np.ndarray]:
    """Rows of a discrete law, one block per covariate cell and arm, ``N`` rows per unit mass.

    ``truth`` and ``score`` are ``(cells, arms)``: ``pi_0(a | w)`` and the score of each arm.
    Every block has the cell's score row, so ``law["score"][:, a]`` is arm ``a``'s score.
    """
    cells, arms = truth.shape
    cell = np.repeat(np.arange(cells), arms)
    arm = np.tile(np.arange(arms), cells)
    return _expand(
        mass[cell] * truth[cell, arm],
        cell=cell,
        treatment=arm.astype(float),
        score=score[cell],
    )


def _hand(
    d: np.ndarray, s: np.ndarray, w: np.ndarray, cluster: np.ndarray | None, floor: float
) -> dict[str, Any]:
    """The moments, the null covariance, the Wald statistic and its p-value, by loops."""
    codes = iw.groups(s, w, floor)
    count = int(codes.max()) + 1
    moment = np.zeros(count)
    variance = np.zeros((count, count))
    for i in range(s.size):
        g = codes[i]
        moment[g] += w[i] * (d[i] / s[i] - 1.0)
        variance[g, g] += w[i] ** 2 * (1.0 - s[i]) / s[i]
    if cluster is not None:
        for i in range(s.size):
            for k in range(s.size):
                if i != k and cluster[i] == cluster[k]:
                    variance[codes[i], codes[k]] += (
                        w[i] * w[k] * (d[i] / s[i] - 1.0) * (d[k] / s[k] - 1.0)
                    )
    values, vectors = np.linalg.eigh(variance)
    keep = values > 1e-10 * values.max()
    statistic = float(np.sum((vectors[:, keep].T @ moment) ** 2 / values[keep]))
    df = int(keep.sum())
    return {
        "codes": codes,
        "moment": moment,
        "variance": variance,
        "statistic": statistic,
        "df": df,
        "p": float(stats.chi2.sf(statistic, df)),
    }


def _member(
    d: Any, s: Any, w: Any = None, cluster: Any = None, floor: float = iw.IW_FLOOR, **kw: Any
) -> InverseWeightTest:
    if cluster is None:
        kw.setdefault("draws", DRAWS)
        kw.setdefault("seed", 0)
    s = np.asarray(s, dtype=float)
    w = np.ones_like(s) if w is None else np.asarray(w, dtype=float)
    return iw.member(
        "propensity[1]",
        "propensity",
        "1",
        "estimated",
        np.asarray(d, dtype=float),
        s,
        w,
        cluster,
        bound=(0.0, 1.0),
        clipped=np.zeros(s.size, dtype=bool),
        floor=floor,
        **kw,
    )


def _nuisance(
    values: np.ndarray,
    arms: tuple[float, ...],
    *,
    folds: int = 2,
    missingness: np.ndarray | None = None,
    intermediate: np.ndarray | None = None,
    observation: np.ndarray | None = None,
) -> NuisanceEstimates:
    n = values.shape[0]
    zero = np.zeros(n)
    return NuisanceEstimates(
        propensity=Propensity(values, arms, simplex=len(arms) == 2),
        outcome=InitialFit(observed=zero, arms=dict.fromkeys(arms, zero)),
        scaler=OutcomeScaler(0.0, 1.0),
        folds=Folds.single(n) if folds == 1 else Folds(np.arange(n) % folds, folds),
        missingness=missingness,
        intermediate=intermediate,
        treatment_observation=observation,
    )


def _result(
    nuisance: NuisanceEstimates,
    treatment: np.ndarray,
    weights: np.ndarray,
    *,
    observed: np.ndarray | None = None,
    intermediate: np.ndarray | None = None,
    intermediate_value: float | None = None,
    recorded: np.ndarray | None = None,
    cluster: np.ndarray | None = None,
    g_bounds: tuple[float, float] = (0.0, 1.0),
    missingness_bound: float = 0.0,
) -> Any:
    """A stand-in for a point fit: the attributes :func:`members` reads, and nothing else."""
    n = treatment.size
    data = SimpleNamespace(
        treatment=treatment,
        n=n,
        has_missing_treatment=recorded is not None and not bool(np.all(recorded)),
        treatment_recorded=np.ones(n, dtype=bool) if recorded is None else recorded,
        cluster=cluster,
        weights=weights,
        arm_label=lambda code: f"{code:g}",
        observed=np.ones(n, dtype=bool) if observed is None else observed,
        intermediate=intermediate,
        backend=None,
    )
    return SimpleNamespace(
        data=data,
        nuisance=nuisance,
        config=SimpleNamespace(g_bounds=g_bounds, missingness_bound=missingness_bound),
        intermediate_value=intermediate_value,
        n_repeats=1,
        fitted_method="tmle",
        estimator=SimpleNamespace(random_state=0),
    )


def _members(result: Any, slopes: int = 0, **kw: Any) -> InverseWeightCalibration:
    if result.data.cluster is None:
        kw.setdefault("draws", DRAWS)
    return iw.members(result, treatment_role="estimated_treatment_law", slopes=slopes, **kw)


def _fit(frame: pd.DataFrame | None = None, *, estimator: Any = None, **fit: Any) -> Any:
    frame = make_binary_outcome(n=600, seed=3)[0] if frame is None else frame
    estimator = (
        TMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            simultaneous=False,
            estimands=("ate",),
            random_state=0,
        )
        if estimator is None
        else estimator
    )
    return _quiet(lambda: estimator.fit(frame, outcome="Y", treatment="A", **fit).single())


@functools.cache
def _binary_fit() -> Any:
    return _fit()


@functools.cache
def _three_arm_missing_fit() -> Any:
    """A real fit with four inverse-weight members: three arms and the response model."""
    frame = make_multi_arm(600, seed=0, family="binomial")[0]
    observed = np.random.default_rng(5).random(len(frame)) < 0.85
    frame["Delta"] = observed.astype(int)
    frame["Y"] = frame["Y"].where(observed)
    return _fit(frame, delta="Delta")


@functools.cache
def _missing_fit() -> Any:
    frame = make_missing_outcome(n=600, seed=4)[0]
    frame["Y"] = (frame["Y"] > frame["Y"].median()).astype(float).where(frame["Delta"] == 1)
    return _fit(frame, delta="Delta")


# ------------------------------------------------------------------ 1. the statistic


@pytest.mark.parametrize("form", ["unclustered", "clustered", "weighted"])
def test_moments_variance_and_wald_equal_a_hand_computation(form: str) -> None:
    rng = np.random.default_rng(1)
    n = 400
    s = rng.uniform(0.05, 0.95, n)
    d = (rng.random(n) < np.clip(s + 0.1 * np.sin(8 * s), 0.01, 0.99)).astype(float)
    w = rng.uniform(0.5, 2.0, n) if form == "weighted" else np.ones(n)
    cluster = np.repeat(np.arange(n // 5), 5) if form == "clustered" else None
    test = _member(d, s, w, cluster)
    hand = _hand(d, s, w, cluster, iw.IW_FLOOR)

    assert test.tested and test.omission is None
    np.testing.assert_allclose([g.moment for g in test.groups], hand["moment"], rtol=1e-12)
    np.testing.assert_allclose(
        [g.z for g in test.groups],
        hand["moment"] / np.sqrt(np.diag(hand["variance"])),
        rtol=1e-12,
    )
    assert test.df == hand["df"] == len(test.groups)
    assert test.statistic == pytest.approx(hand["statistic"], rel=1e-10)
    if cluster is None:
        # The redraw reference: the same stream's draws in the same groups, by hand.
        rng = iw.iw_stream(0, "propensity[1]")
        codes = hand["codes"]
        order = np.argsort(codes, kind="stable")
        uniforms = rng.random((DRAWS, s.size))
        drawn = uniforms < s[order]
        moments = np.stack(
            [
                np.bincount(
                    codes[order], weights=w[order] * (row / s[order] - 1.0), minlength=test.df
                )
                for row in drawn
            ]
        )
        statistics = np.sum(moments**2 / np.diag(hand["variance"]), axis=1)
        k = int(np.sum(statistics >= hand["statistic"] * (1 - 1e-9)))
        assert test.reference == "redraw" and test.draws == DRAWS and test.exceedances == k
        assert test.p_value == (1 + k) / (DRAWS + 1)
    else:
        assert test.reference == "chi_square_clustered" and test.draws is None
        assert test.p_value == pytest.approx(hand["p"], rel=1e-8)
    mass = np.array([w[hand["codes"] == g].sum() for g in range(test.df)])
    share = mass / mass.sum()
    assert test.chi_square_error == pytest.approx(
        np.sum(share * (hand["moment"] / mass) ** 2), rel=1e-12
    )
    assert test.chi_square_error_null == pytest.approx(
        np.sum(share * np.diag(hand["variance"]) / mass**2), rel=1e-12
    )
    expected = [float(np.sum((w * s)[hand["codes"] == g])) for g in range(test.df)]
    np.testing.assert_allclose([g.expected for g in test.groups], expected, rtol=1e-12)


# ------------------------------------------------------------------ 2-4. exact laws


def test_a_calibrated_but_wrong_score_has_zero_moments_and_a_nonzero_smd() -> None:
    """The null is calibration, not correctness (plan sec. 2.1).

    ``s = E[pi_0 | partition]`` over the partition {0, 1}, {2, 3} of a law where ``pi_0``
    varies within each part: every population moment and the binned error are 0, while the
    weighted SMD of ``W``, which varies within the parts, is not, so tested balance tests a
    stronger null.
    """
    mass = np.full(4, 0.25)
    pi1 = np.array([0.2, 0.4, 0.6, 0.8])
    coarse = np.array([0.3, 0.3, 0.7, 0.7])
    law = _law(mass, np.column_stack([1 - pi1, pi1]), np.column_stack([1 - coarse, coarse]))
    treated = law["treatment"] == 1.0
    test = _member(treated, law["score"][:, 1], law["weights"])

    assert len(test.groups) == 2
    assert max(abs(g.moment) for g in test.groups) < ATOL * N
    assert test.chi_square_error < ATOL

    covariate = law["cell"].astype(float)
    weight = np.where(treated, 1 / coarse[law["cell"]], 1 / (1 - coarse[law["cell"]]))
    weight = weight * law["weights"]
    treated_mean = np.average(covariate[treated], weights=weight[treated])
    control_mean = np.average(covariate[~treated], weights=weight[~treated])
    assert abs(treated_mean - control_mean) > 0.1


def test_the_inverse_scale_is_load_bearing() -> None:
    """Inside one group ``pi_0 - s`` is ``+delta`` at the smaller score and ``-delta`` at the
    larger, with equal mass: the unweighted residual's moment is exactly 0 and the inverse-
    weight moment is ``N m (delta/s1 - delta/s2)``. The mutation that replaces ``1/s`` by 1
    reads the unweighted moment, 0."""
    delta, s1, s2 = 0.05, 0.2, 0.4
    mass = np.array([0.5, 0.5])
    pi1 = np.array([s1 + delta, s2 - delta])
    score = np.array([s1, s2])
    law = _law(mass, np.column_stack([1 - pi1, pi1]), np.column_stack([1 - score, score]))
    treated = (law["treatment"] == 1.0).astype(float)
    s = score[law["cell"]]
    w = law["weights"]
    # Each score's bin alone holds N/2 * s expected rows (10,000 and 20,000); a floor of
    # 15,000 closes the first group only once both are in it.
    test = _member(treated, s, w, floor=15_000)

    assert len(test.groups) == 1
    expected = N * 0.5 * (delta / s1 - delta / s2)
    assert test.groups[0].moment == pytest.approx(expected, abs=ATOL * N)
    assert abs(expected) > 0.01 * N
    unweighted = float(np.sum(w * (treated - s)))
    assert abs(unweighted) < ATOL * N


def test_the_binned_error_is_the_coarsened_eq_1() -> None:
    """On a miscalibrated law the error is ``sum_g p_g (E[pi_0/s - 1 | g])^2`` exactly, the null
    expectation falls as ``1/N`` (the law repeated twice halves it), and with one score value
    per group it is eq. (1)."""
    mass = np.array([0.2, 0.3, 0.1, 0.4])
    pi1 = np.array([0.15, 0.35, 0.55, 0.85])
    score = np.array([0.2, 0.3, 0.6, 0.8])
    law = _law(mass, np.column_stack([1 - pi1, pi1]), np.column_stack([1 - score, score]))
    treated = (law["treatment"] == 1.0).astype(float)
    s = score[law["cell"]]
    test = _member(treated, s, law["weights"])

    assert len(test.groups) == 4
    eq_1 = float(np.sum(mass * (pi1 / score - 1.0) ** 2))
    assert test.chi_square_error == pytest.approx(eq_1, abs=ATOL)
    larger = _member(np.tile(treated, 2), np.tile(s, 2), np.tile(law["weights"], 2))
    assert larger.chi_square_error == pytest.approx(eq_1, abs=ATOL)
    assert larger.chi_square_error_null == pytest.approx(test.chi_square_error_null / 2, rel=1e-10)

    # Two cells per group: the coarsened form, below eq. (1) by Jensen.
    # Expected rows of the level by cell: 4,000, 9,000, 6,000 and 32,000; of its complement,
    # 16,000, 21,000, 4,000 and 8,000. A floor of 11,000 closes a group after cells 0-1 and 2-3.
    coarse = _member(treated, s, law["weights"], floor=11_000)
    assert len(coarse.groups) == 2
    part = [law["cell"] < 2, law["cell"] >= 2]
    coarsened = 0.0
    for rows in part:
        p_g = mass[np.unique(law["cell"][rows])].sum()
        ratio = np.average(treated[rows] / s[rows] - 1.0, weights=law["weights"][rows])
        coarsened += p_g * ratio**2
    assert coarse.chi_square_error == pytest.approx(coarsened, abs=ATOL)
    assert coarse.chi_square_error < eq_1


# ------------------------------------------------------------------ 5-9. columns and masks


def _three_arm_law() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mass = np.array([0.25, 0.25, 0.25, 0.25])
    truth = np.array(
        [[0.5, 0.3, 0.2], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5], [0.4, 0.2, 0.4]], dtype=float
    )
    law = _law(mass, truth, truth)
    return law["treatment"], law["weights"], truth[law["cell"]], law["cell"]


def test_only_the_miscalibrated_arm_column_moves() -> None:
    """Arm 2's column is 0.7 times the truth; arms 0 and 1 are the truth. Only
    ``propensity[2]`` has nonzero moments."""
    treatment, weights, truth, _ = _three_arm_law()
    score = truth.copy()
    score[:, 2] *= 0.7
    reading = _members(_result(_nuisance(score, (0.0, 1.0, 2.0)), treatment, weights))

    moments = {t.name: max(abs(g.moment) for g in t.groups) for t in reading.tests}
    assert moments["propensity[0]"] < ATOL * N and moments["propensity[1]"] < ATOL * N
    assert moments["propensity[2]"] > 0.1 * N
    assert reading["propensity[2]"].finding


def test_reading_the_arm_column_off_by_one_fails_the_arm_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliberate mutation: ``column_for(arm)`` off by one moves the miscalibration off arm 2."""
    treatment, weights, truth, _ = _three_arm_law()
    score = truth.copy()
    score[:, 2] *= 0.7
    monkeypatch.setattr(
        Propensity,
        "arm",
        lambda self, arm: np.asarray(self.values)[:, (self.column_for(arm) + 1) % 3],
    )
    reading = _members(_result(_nuisance(score, (0.0, 1.0, 2.0)), treatment, weights))
    assert max(abs(g.moment) for g in reading["propensity[0]"].groups) > 0.1 * N


def test_the_arm_one_denominator_is_its_own_score() -> None:
    """On a correct two-arm law both arms read 0; the mutation ``1/s -> 1/(1 - s)`` in arm 1
    (the complement column) gives a finding."""
    mass = np.array([0.3, 0.3, 0.4])
    pi1 = np.array([0.2, 0.5, 0.7])
    truth = np.column_stack([1 - pi1, pi1])
    law = _law(mass, truth, truth)
    treated = (law["treatment"] == 1.0).astype(float)
    s = pi1[law["cell"]]
    right = _member(treated, s, law["weights"])
    wrong = _member(treated, 1 - s, law["weights"])
    assert right.statistic < ATOL
    # No redraw reaches the mutated statistic: p is the redraw floor and a finding.
    assert wrong.exceedances == 0 and wrong.p_value == 1 / (DRAWS + 1) and wrong.finding


def _missingness_law(arms: int) -> dict[str, np.ndarray]:
    """Rows over (cell, arm, recorded), with ``P(Delta = 1 | A, W) = 0.5 + 0.1 cell`` at every
    arm and a fitted column that is right at arms below ``arms - 1`` and 0.8 times the truth at
    the last, so arm 0's column read for every row (the old defect) is calibrated."""
    share = {2: (0.4, 0.6), 3: (0.2, 0.3, 0.5)}[arms]
    rows = []
    for cell, mass in enumerate((0.3, 0.3, 0.4)):
        for arm in range(arms):
            response = 0.5 + 0.1 * cell
            fitted = [response * (0.8 if a == arms - 1 else 1.0) for a in range(arms)]
            for delta in (0.0, 1.0):
                p = response if delta else 1 - response
                rows.append((mass * share[arm] * p, float(arm), delta == 1.0, fitted))
    mass_, arm_, delta_, fitted_ = zip(*rows, strict=True)
    law = _expand(
        np.array(mass_),
        treatment=np.array(arm_),
        observed=np.array(delta_),
        missingness=np.array(fitted_),
    )
    return law


@pytest.mark.parametrize("arms", [2, 3])
def test_the_response_member_reads_the_realised_arm(arms: int) -> None:
    law = _missingness_law(arms)
    codes = tuple(float(a) for a in range(arms))
    propensity = np.full((law["treatment"].size, arms), 1.0 / arms)
    nuisance = _nuisance(propensity, codes, missingness=law["missingness"])
    reading = _members(
        _result(nuisance, law["treatment"], law["weights"], observed=law["observed"])
    )
    member = reading["missingness"]
    assert member.finding

    # Deliberate mutation: the defect of 1.1 item 5, column 0 for every row, reads a
    # calibrated column and loses the witness.
    column_zero = replace(nuisance, missingness=np.repeat(law["missingness"][:, :1], arms, axis=1))
    blind = _members(
        _result(column_zero, law["treatment"], law["weights"], observed=law["observed"])
    )
    assert max(abs(g.moment) for g in blind["missingness"].groups) < ATOL * N


def test_the_report_reads_every_arms_own_column() -> None:
    """``_at_realised_treatment`` reads arm 2's column on a three-arm fit, where it once read
    arm 0's, and gives ``NaN`` at an unrecorded treatment."""
    values = np.array([[0.1, 0.2, 0.3]] * 4)
    nuisance = _nuisance(
        np.full((4, 3), 1 / 3), (0.0, 1.0, 2.0), missingness=values, intermediate=values + 0.5
    )
    data = SimpleNamespace(has_arms=True, treatment=np.array([0.0, 1.0, 2.0, np.nan]))
    read = nuisance_module._at_realised_treatment(data, nuisance, "missingness")
    np.testing.assert_array_equal(read[:3], [0.1, 0.2, 0.3])
    assert np.isnan(read[3])
    read = nuisance_module._at_realised_treatment(data, nuisance, "intermediate")
    np.testing.assert_allclose(read[:3], [0.6, 0.7, 0.8])
    assert np.isnan(read[3])
    zero = nuisance.intermediate_at_realised_arm(data.treatment, 0.0)
    assert zero is not None
    np.testing.assert_allclose(zero[:3], [0.4, 0.3, 0.2])
    assert np.isnan(zero[3])


def test_the_intermediate_member_reads_the_targeted_level() -> None:
    """Level 0 reads ``1 - P(Z = 1 | A, W)``; reading ``P(Z = 1)`` there gives a finding."""
    rows = []
    for cell, mass in enumerate((0.4, 0.6)):
        for arm in (0.0, 1.0):
            pz = 0.3 + 0.2 * cell + 0.2 * arm
            # The fitted P(Z = 1 | A = a, W) at both arms of the cell: the truth.
            fitted = [0.3 + 0.2 * cell, 0.5 + 0.2 * cell]
            for z in (0.0, 1.0):
                rows.append((mass * 0.5 * (pz if z else 1 - pz), arm, z, fitted))
    mass_, arm_, z_, fitted_ = zip(*rows, strict=True)
    law = _expand(np.array(mass_), arm=np.array(arm_), z=np.array(z_), fitted=np.array(fitted_))
    arm, z, weight, fitted = law["arm"], law["z"], law["weights"], law["fitted"]
    nuisance = _nuisance(np.full((arm.size, 2), 0.5), (0.0, 1.0), intermediate=fitted)
    right = _members(_result(nuisance, arm, weight, intermediate=z, intermediate_value=0.0))
    assert right["intermediate[0]"].statistic < ATOL
    wrong = replace(nuisance, intermediate=1.0 - fitted)
    flipped = _members(_result(wrong, arm, weight, intermediate=z, intermediate_value=0.0))
    assert flipped["intermediate[0]"].finding


def test_the_recorded_treatment_mask() -> None:
    """Unrecorded rows leave the arm and response members and stay in the recording member;
    including them (the mutation) changes the moments, and the response accessor's old fill
    of 0 there adds contradictions."""
    rng = np.random.default_rng(5)
    n = 600
    p = rng.uniform(0.2, 0.8, n)
    recorded = rng.random(n) < 0.8
    treatment = np.where(recorded, (rng.random(n) < p).astype(float), np.nan)
    response = rng.uniform(0.4, 0.9, n)
    observed = rng.random(n) < response
    observation = np.full(n, 0.8)
    nuisance = _nuisance(
        np.column_stack([1 - p, p]),
        (0.0, 1.0),
        missingness=np.column_stack([response, response]),
        observation=observation,
    )
    reading = _members(
        _result(nuisance, treatment, np.ones(n), observed=observed, recorded=recorded)
    )
    arm = reading["propensity[1]"]
    assert sum(g.n for g in arm.groups) == recorded.sum()
    assert sum(g.n for g in reading["treatment_observation"].groups) == n
    assert sum(g.n for g in reading["missingness"].groups) == recorded.sum()
    assert reading["missingness"].contradictions == 0

    unmasked = _member(treatment == 1.0, p, np.ones(n))
    assert unmasked.statistic != pytest.approx(arm.statistic)
    filled = _member(observed, np.where(recorded, response, 0.0), np.ones(n))
    assert filled.contradictions == int(np.sum(~recorded & observed)) > 0
    assert filled.boundary == int(np.sum(~recorded))


# ------------------------------------------------------------------ 10-13. variance and rule


def test_the_cluster_cross_term_on_duplicated_pairs() -> None:
    """Each cluster holds one row twice: the covariance is the diagonal plus ``2 w^2 x^2`` per
    pair in its group, exactly. Dropping the cross term (the mutation) changes the statistic."""
    rng = np.random.default_rng(7)
    half = 300
    s = np.repeat(rng.uniform(0.1, 0.9, half), 2)
    d = np.repeat((rng.random(half) < rng.uniform(0.1, 0.9, half)).astype(float), 2)
    cluster = np.repeat(np.arange(half), 2)
    clustered = _member(d, s, None, cluster)
    plain = _member(d, s)
    hand = _hand(d, s, np.ones_like(s), cluster, iw.IW_FLOOR)
    codes = hand["codes"]
    x = d / s - 1.0
    cross = np.array([np.sum(x[codes == g] ** 2) for g in range(codes.max() + 1)])
    diagonal = np.array([np.sum(((1 - s) / s)[codes == g]) for g in range(codes.max() + 1)])
    np.testing.assert_allclose(np.diag(hand["variance"]), diagonal + cross, rtol=1e-12)
    np.testing.assert_allclose(hand["variance"] - np.diag(np.diag(hand["variance"])), 0.0)
    assert clustered.statistic == pytest.approx(
        float(np.sum(hand["moment"] ** 2 / (diagonal + cross))), rel=1e-10
    )
    assert abs(clustered.statistic - plain.statistic) > 0.1 * plain.statistic


def test_integer_weights_keep_the_moment_and_square_the_weight_in_the_variance() -> None:
    """With integer weights the moment equals the expanded rows', and the null variance takes
    ``w^2`` where the expansion takes ``w``, so the two members' ``z`` differ by that factor.

    Five distinct scores and a floor of 1 give each score its own group in both forms, so the
    groups match one for one.
    """
    rng = np.random.default_rng(9)
    n = 300
    s = rng.choice([0.2, 0.35, 0.5, 0.65, 0.8], n)
    d = (rng.random(n) < s).astype(float)
    w = rng.integers(1, 4, n).astype(float)
    weighted = _member(d, s, w, floor=1.0)
    expanded = _member(np.repeat(d, w.astype(int)), np.repeat(s, w.astype(int)), floor=1.0)
    assert len(weighted.groups) == len(expanded.groups) == 5
    for one, other in zip(weighted.groups, expanded.groups, strict=True):
        rows = s == one.lower
        assert one.lower == one.upper == other.lower
        assert one.moment == pytest.approx(other.moment, rel=1e-12)
        assert one.z == pytest.approx(
            one.moment / np.sqrt(np.sum((w**2 * (1 - s) / s)[rows])), rel=1e-12
        )
        assert other.z == pytest.approx(
            one.moment / np.sqrt(np.sum((w * (1 - s) / s)[rows])), rel=1e-12
        )
        assert abs(one.z) < abs(other.z) or one.moment == 0.0


def test_the_grouping_rule() -> None:
    rng = np.random.default_rng(11)
    # Low deciles below the floor merge from the lowest score up until both counts reach it.
    s = np.concatenate([np.full(200, 0.01), rng.uniform(0.3, 0.7, 800)])
    codes = iw.groups(s, np.ones_like(s))
    low = codes[s == 0.01]
    assert np.unique(low).size == 1 and low[0] == 0
    expected = np.sum(s[codes == 0])
    assert expected >= iw.IW_FLOOR and np.sum(1 - s[codes == 0]) >= iw.IW_FLOOR
    # The two lowest deciles alone hold 2 expected rows, so the first group reaches past them.
    assert np.any(s[codes == 0] > 0.01)

    # Tied scores never split.
    tied = np.concatenate([np.full(500, 0.4), rng.uniform(0.1, 0.9, 500)])
    codes = iw.groups(tied, np.ones_like(tied))
    assert np.unique(codes[tied == 0.4]).size == 1
    # A constant score is one group.
    assert set(iw.groups(np.full(300, 0.3), np.ones(300))) == {0}

    # A last short run joins the group below: the top decile's complement count is short.
    top = np.concatenate([rng.uniform(0.3, 0.6, 900), np.full(100, 0.995)])
    codes = iw.groups(top, np.ones_like(top))
    assert np.all(codes[top == 0.995] == codes.max())
    assert np.any(top[codes == codes.max()] < 0.995)
    assert np.sum(1 - top[codes == codes.max()]) >= iw.IW_FLOOR

    # The rule reads no label: permuting D leaves the groups.
    d = (rng.random(top.size) < top).astype(float)
    one, other = _member(d, top), _member(rng.permutation(d), top)
    assert [(g.lower, g.upper, g.n) for g in one.groups] == [
        (g.lower, g.upper, g.n) for g in other.groups
    ]
    # No group forms below the floor.
    assert set(iw.groups(np.full(20, 0.1), np.ones(20))) == {-1}


def test_cross_fitted_scores_are_binned_within_their_folds() -> None:
    """Each fold's out-of-fold score of a discrete covariate cell is the other fold's cell
    mean, so the two folds' scores of one cell differ, against each fold's own labels. Deciles
    cut on the pooled scores split such a cell by fold; cut within folds (``fold_key``), every
    cell lands in one group whatever fold its rows are in."""
    rng = np.random.default_rng(3)
    n = 4000
    cell = (np.arange(n) // 2) % 8
    fold = np.arange(n) % 2
    truth = 0.1 + 0.1 * cell
    treated = rng.random(n) < truth
    score = np.empty(n)
    for f in (0, 1):
        train = fold != f
        means = np.array([treated[train & (cell == c)].mean() for c in range(8)])
        score[fold == f] = means[cell[fold == f]]
    weights = np.ones(n)
    pooled = iw.groups(score, weights)
    within = iw.groups(score, weights, fold=fold)
    assert all(np.unique(within[cell == c]).size == 1 for c in range(8))
    # The mutation the witness guards: pooled edges split some cell by its rows' fold.
    assert any(np.unique(pooled[cell == c]).size > 1 for c in range(8))
    # One fold, or none, keys on the score itself.
    np.testing.assert_array_equal(iw.fold_key(score, None), score)
    np.testing.assert_array_equal(iw.fold_key(score, np.zeros(n, dtype=int)), score)


def test_a_contradicting_row_is_a_finding_with_p_zero() -> None:
    rng = np.random.default_rng(13)
    n = 500
    p = rng.uniform(0.2, 0.8, n)
    treatment = (rng.random(n) < p).astype(float)
    base = _members(
        _result(_nuisance(np.column_stack([1 - p, p]), (0.0, 1.0)), treatment, np.ones(n))
    )
    for score, arm in ((0.0, 1.0), (1.0, 0.0)):
        moved = p.copy()
        row = int(np.flatnonzero(treatment == arm)[0])
        moved[row] = score
        reading = _members(
            _result(
                _nuisance(np.column_stack([1 - moved, moved]), (0.0, 1.0)), treatment, np.ones(n)
            )
        )
        member = reading["propensity[1]"]
        assert member.contradictions == 1 and member.boundary == 1
        assert member.p_value == 0.0 and member.finding
        assert sum(g.n for g in member.groups) == n - 1
        without = _member(
            np.delete(treatment == 1.0, row),
            np.delete(p, row),
            fold=np.delete(np.arange(n) % 2, row),
        )
        assert member.statistic == pytest.approx(without.statistic, rel=1e-12)
        assert base["propensity[1]"].contradictions == 0
        assert "rules out" in iw.weight_finding(member, reading.level)


# ------------------------------------------------------------------ 14-16. fits


def test_the_member_reads_the_unclipped_score() -> None:
    estimator = TMLE(
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        n_folds=3,
        g_bounds=(0.35, 0.65),
        simultaneous=False,
        estimands=("ate",),
        random_state=0,
    )
    result = _fit(estimator=estimator)
    reading = inverse_weight_calibration(result)
    member = reading["propensity[1]"]
    propensity = result.nuisance.propensity
    treated = result.data.treatment == 1.0
    fold = np.asarray(result.nuisance.folds.assignment)
    unclipped = _member(treated, propensity.arm(1.0), result.data.weights, fold=fold)
    clipped = _member(
        treated, propensity.bounded((0.35, 0.65))[:, 1], result.data.weights, fold=fold
    )
    assert member.statistic == pytest.approx(unclipped.statistic, rel=1e-12)
    assert member.statistic != pytest.approx(clipped.statistic)
    assert member.clipped_share == pytest.approx(propensity.truncate((0.35, 0.65)).fraction)
    assert 0 < member.clipped_share < 1
    assert member.bound == (0.35, 0.65)
    assert iw.IW_CLIPPED in reading.cannot_show
    assert iw.IW_CLIPPED not in inverse_weight_calibration(_binary_fit()).cannot_show


def test_a_repeated_fit_reads_the_first_draw() -> None:
    estimator = TMLE(
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        n_folds=3,
        repeats=2,
        simultaneous=False,
        estimands=("ate",),
        random_state=0,
    )
    result = _fit(estimator=estimator)
    reading = inverse_weight_calibration(result)
    assert reading.n_repeats == 2 and reading.reported_repeat == 1
    stand_in = SimpleNamespace(
        data=result.data,
        config=result.config,
        intermediate_value=None,
        n_repeats=2,
        fitted_method="tmle",
        estimator=SimpleNamespace(random_state=0),
    )
    first = _members(replace_namespace(stand_in, nuisance=result.repeats[0].nuisance), 2)
    second = _members(replace_namespace(stand_in, nuisance=result.repeats[1].nuisance), 2)
    assert reading["propensity[1]"].statistic == first["propensity[1]"].statistic
    assert reading["propensity[1]"].statistic != second["propensity[1]"].statistic


def replace_namespace(namespace: SimpleNamespace, **changes: Any) -> SimpleNamespace:
    return SimpleNamespace(**{**vars(namespace), **changes})


def test_the_family_counts_slopes_and_members() -> None:
    """Two slopes and two arms make 4 (z 2.4977, 98.8%); a missingness model makes 6
    (z 2.6383). The mutation that counts the slopes alone prints 97.5% and 2 models."""
    report = _binary_fit().diagnostics.nuisance_models()
    assert len(report._calibration_tested) == 2
    assert report._family_size == 4
    assert nuisance_module._critical_value(4) == pytest.approx(2.4977, abs=1e-4)
    assert report.weight_calibration.family_size == 4
    assert report.weight_calibration.level == pytest.approx(0.05 / 4)
    calibration = report.summary().note("calibration").text
    assert "98.8% interval" in calibration and "over 4 tested models" in calibration
    assert nuisance_module._level_label(len(report._calibration_tested)) == "97.5%"
    assert "97.5% interval" not in calibration and "2 tested models" not in calibration

    missing = _missing_fit().diagnostics.nuisance_models()
    assert [t.name for t in missing.weight_calibration.tests] == [
        "propensity[0]",
        "propensity[1]",
        "missingness",
    ]
    assert missing._family_size == 6
    assert nuisance_module._critical_value(6) == pytest.approx(2.6383, abs=1e-4)


def test_an_in_sample_family_counts_declared_members_only() -> None:
    frame, _ = make_binary_outcome(n=600, seed=3)
    probabilities = np.full((len(frame), 2), 0.5)
    estimator = TMLE(
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        cross_fit=False,
        simultaneous=False,
        estimands=("ate",),
        random_state=0,
    )
    declared = _fit(frame, estimator=estimator, treatment_probabilities=probabilities)
    report = declared.diagnostics.nuisance_models()
    assert report._calibration_tested == ()
    reading = report.weight_calibration
    assert [t.role for t in reading.tests] == ["declared", "declared"]
    assert all(t.tested for t in reading.tests) and report._family_size == 2
    assert (
        "declared treatment probabilities are tested"
        in report.summary().note("inverse_weight").text
    )

    fitted = _fit(
        frame,
        estimator=TMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            cross_fit=False,
            simultaneous=False,
            estimands=("ate",),
            random_state=0,
        ),
    )
    reading = inverse_weight_calibration(fitted)
    assert all(t.omission == iw.IW_IN_SAMPLE and not t.tested for t in reading.tests)
    assert all(np.isfinite(t.statistic) and not t.finding for t in reading.tests)
    assert fitted.diagnostics.nuisance_models()._family_size == 0


def _not_psd_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each of 60 clusters pairs a treated row at score 0.05 with an untreated row at 0.5, so
    the cross-group term ``2 * 19 * (-1)`` per cluster outweighs the diagonal."""
    clusters = 60
    s = np.tile([0.05, 0.5], clusters)
    d = np.tile([1.0, 0.0], clusters)
    return d, s, np.repeat(np.arange(clusters), 2)


def test_a_non_psd_member_stays_in_the_family_with_no_finding() -> None:
    d, s, cluster = _not_psd_inputs()
    member = _member(d, s, None, cluster, floor=1.0)
    assert member.omission == iw.IW_NOT_PSD and member.tested
    assert np.isnan(member.statistic) and member.df == 0

    nuisance = _nuisance(np.column_stack([1 - s, s]), (0.0, 1.0))
    reading = _members(_result(nuisance, d, np.ones_like(s), cluster=cluster), slopes=1)
    arm = reading["propensity[1]"]
    assert arm.omission == iw.IW_NOT_PSD and arm.tested and not arm.finding
    assert reading.family_size == 1 + len(reading.tested)
    assert arm in reading.tested


def test_the_omissions() -> None:
    rng = np.random.default_rng(17)
    s = rng.uniform(0.2, 0.8, 400)
    d = (rng.random(400) < s).astype(float)
    few = _member(d, s, None, np.arange(400) % 30)
    assert few.omission == iw.IW_FEW_CLUSTERS and not few.tested and np.isnan(few.statistic)
    enough = _member(d, s, None, np.arange(400) % 40)
    assert enough.omission is None and enough.tested
    tiny = _member(d[:15], s[:15])
    assert tiny.omission == iw.IW_TOO_FEW and not tiny.tested and tiny.groups == ()
    selected = _member(d, s, omission=iw.IW_SELECTED)
    assert not selected.tested and np.isfinite(selected.statistic)


def _miscalibrated(n: int = 2_000) -> tuple[np.ndarray, np.ndarray]:
    """Scores spread over (0.1, 0.9) and treatments drawn at twice their odds: p near 0."""
    rng = np.random.default_rng(23)
    s = rng.uniform(0.1, 0.9, n)
    truth = 2 * s / (1 + s)
    return (rng.random(n) < truth).astype(float), s


@pytest.mark.parametrize("omission", ["selected", "in_sample"])
def test_an_untested_member_is_never_a_finding(omission: str) -> None:
    """Witness for the guard on ``finding``: a selected or in-sample member whose p is far below
    the cut is described, not a finding, and the reading does not fail."""
    d, s = _miscalibrated()
    folds = 1 if omission == "in_sample" else 2
    nuisance = _nuisance(np.column_stack([1 - s, s]), (0.0, 1.0), folds=folds)
    role = "collaborative_working_model" if omission == "selected" else "estimated_treatment_law"
    reading = iw.members(_result(nuisance, d, np.ones_like(s)), treatment_role=role, slopes=1)
    expected = iw.IW_SELECTED if omission == "selected" else iw.IW_IN_SAMPLE
    assert reading.tests and all(t.omission == expected for t in reading.tests)
    assert all(t.exceedances == 0 for t in reading.tests), "the score must be miscalibrated"
    assert not any(t.finding for t in reading.tests)
    assert reading.tested == () and reading.passed is None
    # The same score as a tested member is a finding: the guard, not the data, keeps it out.
    tested = _members(
        _result(_nuisance(np.column_stack([1 - s, s]), (0.0, 1.0)), d, np.ones_like(s))
    )
    assert tested.passed is False


# ------------------------------------------------------------------ 17. roles


def test_a_collaborative_mechanism_is_described_and_c_tmle0_is_tested() -> None:
    greedy = _fit(
        estimator=CTMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            random_state=0,
            strategy="greedy",
            estimands=("ate",),
        )
    )
    reading = inverse_weight_calibration(greedy)
    assert all(t.role == "collaborative_working_model" for t in reading.tests)
    assert all(t.omission == iw.IW_SELECTED and not t.tested for t in reading.tests)
    assert all(np.isfinite(t.statistic) for t in reading.tests)
    derivative = _fit(
        estimator=CTMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            random_state=0,
            strategy="derivative",
            estimands=("ate",),
        )
    )
    reading = inverse_weight_calibration(derivative)
    assert all(t.role == "estimated" and t.tested for t in reading.tests)


def test_drtmle_cv_tmle_and_tmle_give_one_member() -> None:
    def settings(**extra: Any) -> dict[str, Any]:
        return {
            "outcome_learner": _logistic(),
            "treatment_learner": _logistic(),
            "n_folds": 3,
            "simultaneous": False,
            "estimands": ("ate",),
            "random_state": 0,
            **extra,
        }

    plain = inverse_weight_calibration(_fit(estimator=TMLE(**settings())))
    others = [
        inverse_weight_calibration(_fit(estimator=TMLE(**settings(cv_evaluation=True)))),
        inverse_weight_calibration(
            _fit(
                estimator=DRTMLE(
                    **settings(
                        reduced_outcome_learner=LinearRegression(),
                        reduced_mechanism_residual_learner=LinearRegression(),
                    )
                )
            )
        ),
    ]
    for other in others:
        for one, two in zip(plain.tests, other.tests, strict=True):
            assert (one.name, one.statistic, one.df, one.p_value) == (
                two.name,
                two.statistic,
                two.df,
                two.p_value,
            )
    assert iw.IW_DRTMLE in others[1].cannot_show
    assert iw.IW_DRTMLE not in plain.cannot_show


# ------------------------------------------------------------------ 19. refusals


def _stand_in(family: str, method: str = "tmle", axis: str | None = None, **data: Any) -> Any:
    return SimpleNamespace(
        assessment_family=family,
        fitted_method=method,
        config=SimpleNamespace(estimator=method, parameter_axis=axis),
        data=SimpleNamespace(two_phase=None, case_control=None, replicates=None, has_arms=True)
        if not data
        else SimpleNamespace(**data),
        nuisance=SimpleNamespace(riesz=None),
    )


_NO_DESIGN = {"two_phase": None, "case_control": None, "replicates": None, "has_arms": True}

#: One stand-in per row of the plan's refusal table that its family or method decides:
#: the record reads nothing else, so no fit is needed (a pre-fit-style refusal).
FAMILY_REFUSALS = {
    "SequentialIPW": (_stand_in("longitudinal", "ipw"), RefusalReason.API_REDIRECTION, None),
    "SNMM": (_stand_in("structural", "snmm"), RefusalReason.API_REDIRECTION, None),
    "g-computation": (
        _stand_in("longitudinal", "gcomp"),
        RefusalReason.INVALID_DECLARATION,
        None,
    ),
    "parametric g-formula": (
        _stand_in("longitudinal", "parametric_gformula"),
        RefusalReason.INVALID_DECLARATION,
        None,
    ),
    # R-C1: a ranking divides by no weight of its own; each kept fit has its reading.
    "exposure_ranking": (
        SimpleNamespace(assessment_family="exposure_ranking", fitted_method="tmle", keep_fits=True),
        RefusalReason.API_REDIRECTION,
        None,
    ),
    "exposure_ranking without fits": (
        SimpleNamespace(
            assessment_family="exposure_ranking", fitted_method="tmle", keep_fits=False
        ),
        RefusalReason.API_REDIRECTION,
        None,
    ),
    # A curve reads its producing fit's weights; one that keeps none is redirected.
    "effect curve without a fit": (
        SimpleNamespace(assessment_family="effect_modification", fitted_method="tmle", fit=None),
        RefusalReason.API_REDIRECTION,
        None,
    ),
    "dose_response": (_stand_in("dose_response"), RefusalReason.INVALID_DECLARATION, None),
    "longitudinal case-control": (
        _stand_in("longitudinal", "tmle", **{**_NO_DESIGN, "case_control": object()}),
        RefusalReason.IMPLEMENTATION_GAP,
        "X132",
    ),
    "longitudinal replicate design": (
        _stand_in("longitudinal", "tmle", **{**_NO_DESIGN, "replicates": object()}),
        RefusalReason.IMPLEMENTATION_GAP,
        "X132",
    ),
    "longitudinal two-phase": (
        _stand_in("longitudinal", "tmle", **{**_NO_DESIGN, "two_phase": object()}),
        RefusalReason.IMPLEMENTATION_GAP,
        "X132",
    ),
    "blip replicate design": (
        _stand_in("blip", "tmle", **{**_NO_DESIGN, "replicates": object()}),
        RefusalReason.IMPLEMENTATION_GAP,
        "X132",
    ),
    "blip node-fit replicate design": (
        SimpleNamespace(
            assessment_family="blip",
            data=None,
            node_fits=[
                SimpleNamespace(data=SimpleNamespace(**_NO_DESIGN)),
                SimpleNamespace(data=SimpleNamespace(**{**_NO_DESIGN, "replicates": object()})),
            ],
        ),
        RefusalReason.IMPLEMENTATION_GAP,
        "X132",
    ),
    "continuous treatment": (
        _stand_in("point", **{**_NO_DESIGN, "has_arms": False}),
        RefusalReason.API_REDIRECTION,
        None,
    ),
}

#: The condition text of each refusal, keyed as above (plan sec. 1.2).
TEXTS = {
    "SequentialIPW": "refuses an ipw fit: the inverse-weight calibration and the balance tests "
    "cover TMLE estimators only",
    "SNMM": "refuses a snmm fit: the inverse-weight calibration and the balance tests cover "
    "TMLE estimators only",
    "g-computation": "reads a fit's treatment model; a g-computation or parametric g-formula "
    "fit estimates none.",
    "parametric g-formula": "a g-computation or parametric g-formula fit estimates none.",
    "exposure_ranking": "an exposure ranking compares candidates' fits without dividing by a "
    "weight of its own",
    "exposure_ranking without fits": "This exposure-ranking run used keep_fits=False",
    "effect curve without a fit": "this curve keeps no producing fit",
    "dose_response": "reads the probability of a treatment arm, and a dose-response fit has a "
    "continuous treatment.",
    "longitudinal case-control": "refuses a fit with a sampling design (two-phase or case-control)",
    "longitudinal replicate design": "refuses a replicate-weight design",
    "longitudinal two-phase": "refuses a fit with a sampling design (two-phase or case-control)",
    "blip replicate design": "refuses a replicate-weight design",
    "blip node-fit replicate design": "refuses a replicate-weight design",
    "continuous treatment": "reads the probability of a treatment arm, and a continuous "
    "treatment has none: its weight is a density ratio.",
}


@pytest.mark.parametrize("name", sorted(FAMILY_REFUSALS))
def test_each_refusal_raises_with_its_record(name: str) -> None:
    result, reason, roadmap = FAMILY_REFUSALS[name]
    with pytest.raises(CapabilityError) as caught:
        inverse_weight_calibration(result)
    refusal = caught.value.refusal
    assert refusal.reason is reason
    assert refusal.roadmap == roadmap
    if name != "exposure_ranking without fits":  # the ranking's own shared record
        assert refusal.condition.startswith("inverse_weight_calibration() ")
    assert TEXTS[name] in refusal.condition
    if reason is not RefusalReason.INVALID_DECLARATION:
        assert refusal.alternative


def test_a_projection_fit_and_its_curves_read_the_point_members() -> None:
    """Plan C 2.7: a projection fit is a point fit, so A's members run on it; a projection
    curve and an EP curve read the fit whose weights they divide by, with its p-values."""
    from tests.unit._capability_sweep_support import fit_curve_ep, fit_curve_projection

    projection = fit_curve_projection()
    fit = projection.fit
    assert fit.assessment_family == "point"
    assert fit.config.parameter_axis == "effect_modification"
    direct = inverse_weight_calibration(fit)
    assert [test.name for test in direct.tests] == ["propensity[0]", "propensity[1]"]
    assert all(test.tested for test in direct.tests)
    routed = inverse_weight_calibration(projection)
    assert [t.p_value for t in routed.tests] == [t.p_value for t in direct.tests]
    ep = fit_curve_ep()
    nuisance_fit = ep.fit.nuisance_fit
    via_curve = inverse_weight_calibration(ep)
    via_fit = inverse_weight_calibration(nuisance_fit)
    assert [t.p_value for t in via_curve.tests] == [t.p_value for t in via_fit.tests]
    # EP divides by its nuisance fit's bounded g (ep.nuisance_pieces at fit.config.g_bounds),
    # which is the bound the members print.
    assert all(
        test.bound == tuple(map(float, nuisance_fit.config.g_bounds)) for test in via_fit.tests
    )


#: Every division in the adaptive TMLE engine, by function and divisor (plan C 2.5). The
#: mechanism divisors are g and 1 - g in the trial-membership covariates and the missingness
#: probability in the augmented outcome; the rest divide by counts, sums and scales. A new
#: divisor fails this pin, so a weight the members do not read cannot enter silently.
ATMLE_MECHANISM_DIVISIONS = {
    ("source_covariates", "1.0 - g"),
    ("source_covariates", "g"),
    ("_augmented", "nuisances.g_delta"),
}
ATMLE_OTHER_DIVISIONS = {
    ("_accept", "self.tolerance()"),
    ("_assemble", "n"),
    # X141 F2 stage B: the lasso problem is standardized from combined fold moments
    # (_RLoss._assemble), each fold's mean divides its sums by its weight total, and the
    # between-fold spread divides by the union's weight total. All are sums of observation
    # weights, none a membership probability.
    ("_assemble", "np.outer(self.scale, self.scale)"),
    ("_assemble", "self.scale"),
    ("_assemble", "self.total"),
    ("__init__", "weight"),
    ("spread", "total"),
    # X141 F2 stage C: n_jobs's route counts rounds of selections and of fold paths.
    ("_parallel_route", "count"),
    ("_parallel_route", "selection_workers"),
    ("_parallel_route", "path_workers"),
    ("_parallel_route", "inner_folds"),
    # X141 F2's homotopy: the entering times' denominators 1 - v and 1 + v, the leaving
    # times' direction, a new factor row's pivot and a Givens rotation's norm.
    ("_entering_times", "above"),
    ("_entering_times", "below"),
    ("_leaving_times", "w"),
    ("add", "root"),
    ("remove", "h"),
    ("_feature_sign", "direction[moving]"),
    ("_feature_sign", "gram[entering, entering]"),
    # X141's streamed lasso: the Newton proximal step sigma, and bytes to MiB or GiB in a
    # refusal message.
    ("_pooled_mean", "len(units)"),
    ("_population_weights", "share"),
    ("_shifted_factor", "sigma"),
    ("_size", "1024.0 ** 2"),
    ("_size", "1024.0 ** 3"),
    ("_source_epsilon", "count"),
    ("_source_step", "float(np.sum(unit.weights * unit.source))"),
    ("_stopped", "np.sqrt(n) * np.log(n)"),
    ("_unit", "rows.size"),
    ("coefficients", "self.scale"),
    ("kkt", "self.scale"),
    ("kkt", "self.total"),
    ("pooled_epsilon", "denominator"),
    ("relaxed_refit", "scale"),
    ("select_working_model", "total"),
    ("target_source", "2.0"),
    ("target_source", "curvature"),
    ("value", "2.0 * sigma"),
}


def test_the_adaptive_trial_engine_divides_only_by_the_pinned_weights() -> None:
    """Plan C 2.5: nothing in ``atmle.py`` divides by a trial-membership probability, so the
    members are g, 1 - g and the missingness probability, and the list is pinned."""
    import ast
    import inspect

    from cleverly.estimators import atmle

    found: set[tuple[str | None, str]] = set()

    def visit(node: ast.AST, function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, ast.FunctionDef) else function
            if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Div):
                found.add((name, ast.unparse(child.right)))
            if isinstance(child, ast.AugAssign) and isinstance(child.op, ast.Div):
                found.add((name, ast.unparse(child.value)))
            visit(child, name)

    visit(ast.parse(inspect.getsource(atmle)), None)
    assert found == ATMLE_MECHANISM_DIVISIONS | ATMLE_OTHER_DIVISIONS


@functools.cache
def _trial_fit(form: str, controls_only: bool, missing: bool) -> Any:
    from cleverly import (
        AdaptiveTMLEMethod,
        CausalStudy,
        CrossFitting,
        ModelSpec,
        TrialATE,
        TrialWithExternalData,
    )

    rng = np.random.default_rng(1)
    n = 1200
    s = rng.binomial(1, 0.5, n)
    w = rng.normal(size=n)
    external = 0 if controls_only else rng.binomial(1, 1.0 / (1.0 + np.exp(-0.6 * w)))
    a = np.where(s == 1, rng.binomial(1, 0.5, n), external)
    y = 1.0 + a + w + 0.5 * (1 - s) * (1 + a) + rng.normal(size=n)
    frame = pd.DataFrame({"A": a, "W": w, "S": s})
    extra: dict[str, Any] = {}
    if missing:
        seen = rng.binomial(1, 1.0 / (1.0 + np.exp(-(1.0 + 0.5 * w))), n)
        y = np.where(seen == 1, y, np.nan)
        frame["D"] = seen
        extra = {"missingness": "D"}
    frame["Y"] = y
    models = ModelSpec(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        **({"missingness_learner": LogisticRegression()} if missing else {}),
    )
    method = AdaptiveTMLEMethod(
        form=form, models=models, cross_fitting=CrossFitting(enabled=True, learner_folds=3)
    ).with_overrides(random_state=7)
    design = TrialWithExternalData(
        outcome="Y", treatment="A", adjustment=("W",), source="S", **extra
    )
    effect = CausalStudy(frame, design=design).identify(TrialATE(population="trial"))
    return effect.estimate(method=method)


def test_an_augmented_trial_reads_its_g_and_missingness_members() -> None:
    """Plan C 2.5: the arm members read the unbounded cross-fitted g on every pooled row, the
    response member the unbounded missingness probability at the row's own (S, A), and all
    join the trial's slopes in one family, under the fit's seed."""
    from cleverly.validation._learner_families import atmle_nuisance_report

    result = _trial_fit("pooled", False, True)
    fit = result.fit
    reading = inverse_weight_calibration(result)
    assert [test.name for test in reading.tests] == [
        "propensity[0]",
        "propensity[1]",
        "missingness",
    ]
    assert all(test.tested for test in reading.tests)
    slopes = len(atmle_nuisance_report(result)._calibration_tested)
    assert reading.family_size == slopes + 3
    assert reading.seed == result.provenance.random_state
    low, high = fit.probability_bounds
    assert reading.tests[0].bound == (1.0 - high, 1.0 - low)
    assert reading.tests[1].bound == (low, high)
    assert reading.tests[2].bound == (low, 1.0)
    a = np.asarray(result.data.treatment, dtype=float)
    raw_g = np.asarray(fit.treatment_probability, dtype=float)
    raw_delta = np.asarray(fit.missingness_raw, dtype=float)
    work = sum(group.n for test in reading.tests for group in test.groups)
    shared = {"family": reading.family_size, "seed": reading.seed, "work_rows": work}
    for test, indicator, score, bound in (
        (reading.tests[1], a == 1.0, raw_g, (low, high)),
        (reading.tests[2], np.asarray(result.data.observed, dtype=bool), raw_delta, (low, 1.0)),
    ):
        expected = iw.member(
            test.name,
            test.mechanism,
            test.level,
            "estimated",
            indicator.astype(float),
            score,
            np.ones(a.size),
            None,
            bound=bound,
            clipped=(score < bound[0]) | (score > bound[1]),
            fold=np.asarray(fit.folds.assignment),
            **shared,
        )
        assert (test.statistic, test.p_value) == (expected.statistic, expected.p_value)
    check = result.diagnostics.learners(checks=("calibration",)).checks[0]
    assert check.values["family_size"] == reading.family_size
    for test in reading.tests:
        assert check.values[f"{test.name}_iw_p"] == test.p_value
    assert inverse_weight_calibration(result).tests == reading.tests
    assert iw.IW_LEARNED_NO_TABLE in reading.cannot_show


def test_an_augmented_trial_with_external_controls_omits_the_treated_member() -> None:
    """R-C4: with external controls only nothing divides by g(1 | W); the cross-validated form
    says which training-unit weights it does not read."""
    from cleverly.validation._learner_families import atmle_nuisance_report
    from cleverly.validation._weight_families import ATMLE_CONTROLS_ONLY, ATMLE_PAIR_UNITS

    result = _trial_fit("cv", True, False)
    assert result.fit.diagnostics.controls_only
    reading = inverse_weight_calibration(result)
    assert [test.name for test in reading.tests] == ["propensity[0]", "propensity[1]"]
    assert reading.tests[0].tested
    assert not reading.tests[1].tested and reading.tests[1].omission == ATMLE_CONTROLS_ONLY
    assert ATMLE_PAIR_UNITS in reading.cannot_show
    slopes = len(atmle_nuisance_report(result)._calibration_tested)
    assert reading.family_size == slopes + 1


def test_an_in_sample_augmented_trial_omits_its_learned_members() -> None:
    """R-C2: with cross-fitting off the scores are read on the rows they were fitted to."""
    from tests.unit._capability_sweep_support import fit_atmle

    reading = inverse_weight_calibration(fit_atmle())
    assert reading.evaluation == "in_sample"
    assert all(test.omission == iw.IW_IN_SAMPLE for test in reading.tests)
    assert weight_tools_refusal(fit_atmle()) is None


def test_point_refusals_carry_their_text_in_the_model_check() -> None:
    """AdaptiveIPTW, a policy fit of a dose and a direct Riesz fit: the standalone call raises
    and ``nuisance_models()`` keeps running with the same record as its omission."""
    from tests.unit import _riesz_kinds
    from tests.unit._capability_sweep_support import fit_iptw, fit_shift

    iptw = _quiet(fit_iptw)
    fits = {
        "adaptive_iptw": (iptw, RefusalReason.API_REDIRECTION, "Fit the same estimand with TMLE."),
        "shift": (_quiet(fit_shift), RefusalReason.API_REDIRECTION, "ratio_balance"),
        "riesz": (
            _quiet(_riesz_kinds.fit_direct_ate),
            RefusalReason.API_REDIRECTION,
            "representer_frame()",
        ),
    }
    for result, reason, alternative in fits.values():
        with pytest.raises(CapabilityError) as caught:
            inverse_weight_calibration(result)
        assert caught.value.refusal.reason is reason
        assert alternative in caught.value.refusal.alternative
        report = result.diagnostics.nuisance_models()
        assert report.weight_calibration is None
        expected = weight_tools_refusal(result)
        assert expected is not None
        assert report.weight_calibration_omission == expected.message()
        assert expected.condition.startswith("the inverse-weight calibration ")
        full = report.summary("full").section(vocabulary.SECTION_DETAILS).lines
        assert any(line.startswith("The inverse weights are not tested: ") for line in full)
        with pytest.raises(ValueError, match="no inverse-weight reading"):
            report.weight_calibration_frame()


def test_a_supported_point_fit_is_not_refused() -> None:
    assert weight_tools_refusal(_binary_fit()) is None
    assert weight_tools_refusal(_stand_in("point")) is None


# ------------------------------------------------------------------ 20-21. verdict and printing


def test_passed_is_never_true() -> None:
    readings = [
        inverse_weight_calibration(_binary_fit()),
        inverse_weight_calibration(_missing_fit()),
    ]
    treatment, weights, truth, _ = _three_arm_law()
    score = truth.copy()
    score[:, 2] *= 0.7
    readings.append(_members(_result(_nuisance(score, (0.0, 1.0, 2.0)), treatment, weights)))
    readings.append(_members(_result(_nuisance(truth, (0.0, 1.0, 2.0)), treatment, weights)))
    d, s, cluster = _not_psd_inputs()
    readings.append(
        _members(
            _result(
                _nuisance(np.column_stack([1 - s, s]), (0.0, 1.0)),
                d,
                np.ones_like(s),
                cluster=cluster,
            )
        )
    )
    seen = set()
    for reading in readings:
        assert reading.passed is not True
        assert reading.passed is (False if any(t.finding for t in reading.tests) else None)
        seen.add(reading.passed)
    assert seen == {False, None}


def test_the_reading_prints_what_it_cannot_show() -> None:
    reading = inverse_weight_calibration(_binary_fit())
    report = _binary_fit().diagnostics.nuisance_models()
    for summary in (reading.summary(), reading.summary("full"), report.summary()):
        text = " ".join(str(summary).split())
        for sentence in iw.iw_cannot_show(("redraw",)):
            assert " ".join(sentence.split()) in text
    assert repr(reading) == "InverseWeightCalibration(2 members, 2 tested, no pass or fail)"
    member = reading["propensity[1]"]
    assert repr(member).startswith("InverseWeightTest(propensity[1], Wald=")
    frame = report.weight_calibration_frame()
    assert list(frame["name"]) == ["propensity[0]", "propensity[1]"]
    groups = report.weight_groups_frame("propensity[1]")
    assert len(groups) == len(member.groups)
    assert groups["n"].sum() == _binary_fit().data.n


def test_a_finding_reaches_the_findings_and_the_learner_check() -> None:
    """A planted finding is listed by ``findings`` and flags the learners() calibration check,
    whose reading names the member."""
    from tests.unit.summary_fixtures.models import planted_weight_finding

    report = planted_weight_finding(_binary_fit().diagnostics.nuisance_models())
    texts = [text for text in report.findings if "inverse weights" in text]
    assert len(texts) == 1 and "calibration slope" not in texts[0]
    summary = report.summary()
    assert "inverse_weight_finding" in summary.note_codes
    # The model check lists the finding once: its findings list carries it, and the reading's
    # own notes leave it out there.
    assert str(summary).count("inverse weights are not calibrated") == 1

    check = _binary_fit().diagnostics.learners(checks=("calibration",))["calibration"]
    assert check.reading.startswith("4 tested model(s)")
    for name in ("propensity[0]", "propensity[1]"):
        assert f"{name}_iw_wald" in check.values
        assert check.values[f"{name}_iw_draws"] == 2000
        assert f"{name} inverse weights: Wald" in check.reading
        assert "by 2,000 redraws" in check.reading


# ------------------------------------------------------------------ 32. the redraw reference


def _unseeded_fit() -> Any:
    estimator = TMLE(
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        n_folds=3,
        simultaneous=False,
        estimands=("ate",),
        random_state=None,
    )
    return _fit(estimator=estimator)


def _six_rows() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.array([0.35, 0.45, 0.5, 0.55, 0.6, 0.7])
    w = np.array([1.0, 2.0, 1.0, 1.5, 1.0, 0.5])
    d = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    codes = iw.groups(s, w, 0.6)
    assert np.unique(codes).size >= 2, codes
    return d, s, w, codes


def test_32a_the_redraw_p_value_matches_the_enumerated_null_law() -> None:
    """(a) On six rows, the 64 indicator vectors give the exact null law of the statistic; the
    Monte Carlo ``p`` at ``B = 200,000`` lies within four binomial SEs of the enumerated one."""
    d, s, w, codes = _six_rows()
    lay = iw._draw_layout(s, w, codes)
    vectors = np.array(
        [[(index >> row) & 1 for row in range(6)] for index in range(64)], dtype=bool
    )
    probability = np.prod(np.where(vectors, s, 1.0 - s), axis=1)
    statistics = iw._drawn_statistics(lay, vectors[:, lay.order])[1]
    observed = iw._drawn_statistics(lay, d.astype(bool)[lay.order][None, :])[1][0]
    exact = float(np.sum(probability[statistics >= observed * (1 - 1e-9)]))
    assert probability.sum() == pytest.approx(1.0, abs=ATOL)
    draws = 200_000
    test = _member(d, s, w, floor=0.6, draws=draws, seed=3)
    assert test.statistic == pytest.approx(observed, rel=1e-12)
    se = math.sqrt(exact * (1 - exact) / draws)
    assert abs(test.p_value - exact) < 4 * se + 1 / (draws + 1)


def test_32b_the_p_value_counts_ties_and_the_finding_is_an_integer_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(b) ``p = (1 + k)/(B + 1)`` with ties counted; a finding exactly when
    ``20 m (1 + k) < B + 1``, including ``B = 799`` at ``m = 4``, where ``(B + 1)/(20 m)`` is
    an integer."""
    rng = np.random.default_rng(31)
    s = rng.uniform(0.2, 0.8, 300)
    d = (rng.random(300) < s).astype(float)
    statistic = _member(d, s, draws=0).statistic
    for k in (0, 3, 9, 10, 799):
        drawn = np.r_[np.full(k, statistic), np.full(799 - k, statistic / 2)]
        monkeypatch.setattr(iw, "_member_draws", lambda lay, draws, rng, drawn=drawn: drawn)
        test = _member(d, s, draws=799, family=4)
        assert test.exceedances == k and test.p_value == (1 + k) / 800
        assert test.finding is (80 * (1 + k) < 800)
    assert iw.redraw_finding(8, 799, 4) and not iw.redraw_finding(9, 799, 4)
    assert iw._INVERSE_ALPHA * nuisance_module.CALIBRATION_FAMILY_ALPHA == 1.0
    assert iw._exceedances(1.0, np.array([1.0 - 1e-12, 1.0, 0.5])) == 2


def test_32c_seeds_streams_and_one_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) An explicit seed wins, then the fit's; an unseeded fit records a seed that replays the
    p-values; the facade, the standalone call and learners() share one reading; each member's
    stream is keyed by its name."""
    from cleverly.utils.random import recording_marks

    seeded = _binary_fit()
    default = inverse_weight_calibration(seeded)
    assert default.reference == "redraw" and default.seed == 0 and default.draws == 2000
    assert default.resolution == 1 / 2001
    report = seeded.diagnostics.nuisance_models()
    assert report == seeded.diagnostics.nuisance_models()
    # Equal copies of one filed answer (X178-F7).
    assert sum("nuisance_models" in key for key in seeded.assessment_cache) == 1
    assert [t.p_value for t in report.weight_calibration.tests] == [
        t.p_value for t in default.tests
    ]
    explicit = inverse_weight_calibration(seeded, random_state=5)
    assert explicit.seed == 5
    assert [t.p_value for t in explicit.tests] != [t.p_value for t in default.tests]

    # Identity-keyed streams: a member read alone, with any B for the other member, is the
    # reading's member.
    data, nuisance = seeded.data, seeded.nuisance
    treatment = np.asarray(data.treatment, dtype=float)
    alone = {
        arm: iw.member(
            f"propensity[{arm:g}]",
            "propensity",
            f"{arm:g}",
            "estimated",
            treatment == arm,
            nuisance.propensity.arm(arm),
            np.asarray(data.weights, dtype=float),
            None,
            bound=(0.0, 1.0),
            clipped=np.zeros(data.n, dtype=bool),
            family=default.family_size,
            draws=2000,
            fold=np.asarray(nuisance.folds.assignment),
            seed=0,
        )
        for arm in (1.0, 0.0)
    }
    for arm in (0.0, 1.0):
        assert alone[arm].p_value == default[f"propensity[{arm:g}]"].p_value
    forced = inverse_weight_calibration(seeded, draws=400)
    other = iw.member(
        "propensity[0]",
        "propensity",
        "0",
        "estimated",
        treatment == 0.0,
        nuisance.propensity.arm(0.0),
        np.asarray(data.weights, dtype=float),
        None,
        bound=(0.0, 1.0),
        clipped=np.zeros(data.n, dtype=bool),
        family=default.family_size,
        draws=400,
        fold=np.asarray(nuisance.folds.assignment),
        seed=0,
    )
    assert forced["propensity[0]"].p_value == other.p_value

    # An unseeded fit: fresh entropy noted, the seed recorded, and passing it back replays.
    unseeded = _unseeded_fit()
    with recording_marks() as marks:
        first = inverse_weight_calibration(unseeded)
    assert "entropy" in marks and first.seed is not None
    replay = inverse_weight_calibration(unseeded, random_state=first.seed)
    assert [t.p_value for t in replay.tests] == [t.p_value for t in first.tests]

    calls: list[int] = []
    original = iw._member_draws

    def counted(lay: Any, draws: int, rng: Any) -> Any:
        calls.append(draws)
        return original(lay, draws, rng)

    monkeypatch.setattr(iw, "_member_draws", counted)
    fresh = _unseeded_fit()
    check = fresh.diagnostics.learners(checks=("calibration",))["calibration"]
    assert len(calls) == 2, "learners() makes one reading, one draw set per member"
    facade = fresh.diagnostics.nuisance_models().weight_calibration
    assert len(calls) == 2, "the facade's reading is the cached one"
    for test in facade.tests:
        assert check.values[f"{test.name}_iw_p"] == test.p_value
    inverse_weight_calibration(fresh, random_state=facade.seed)
    assert len(calls) == 4, "the standalone call makes one reading"

    # The cached reading of an unseeded fit is pinned; a seeded fit's may be dropped and is
    # recomputed bit for bit (W1 in test_assessment_cache_budget sweeps a drawing kind).
    from cleverly.assessment import validate_result
    from tests.unit import test_assessment_cache_budget as budget

    assert {"known_score", "drtmle"} & set(budget.SUBSET)
    assert "diagnostics.nuisance_models" in budget.ROW_SCALING
    flags = {entry.key: entry.evictable for entry in fresh.assessment_cache.info()}
    assert [v for k, v in flags.items() if "nuisance_models" in str(k)] == [False]
    seeded_flags = {entry.key: entry.evictable for entry in seeded.assessment_cache.info()}
    assert [v for k, v in seeded_flags.items() if "nuisance_models" in str(k)] == [True]
    pinned = _unseeded_fit()
    validate_result(pinned)
    flags = {entry.key: entry.evictable for entry in pinned.assessment_cache.info()}
    assert [v for k, v in flags.items() if "nuisance_models" in str(k)] == [False]


def test_32d_a_clustered_member_keeps_the_chi_square_reference() -> None:
    """(d) Clustered: ``chi_square_clustered`` with no draws, resolution or seed; ``draws > 0``
    raises; ``draws=0`` gives no p-value. The large-call reference resolves no seed either."""
    from cleverly.utils.random import recording_marks

    rng = np.random.default_rng(23)
    n = 400
    s = rng.uniform(0.2, 0.8, n)
    d = (rng.random(n) < s).astype(float)
    cluster = np.arange(n) % 50
    result = _result(
        _nuisance(np.column_stack([1 - s, s]), (0.0, 1.0)), d, np.ones(n), cluster=cluster
    )
    result.estimator = SimpleNamespace(random_state=None)
    with recording_marks() as marks:
        reading = iw.members(result, treatment_role="estimated_treatment_law", slopes=2)
    assert not marks
    assert reading.reference == "chi_square_clustered"
    assert (reading.draws, reading.resolution, reading.seed) == (None, None, None)
    assert all(t.reference == "chi_square_clustered" and t.draws is None for t in reading.tests)
    assert all(np.isfinite(t.p_value) for t in reading.tests)
    with pytest.raises(ValueError, match="clustered fit"):
        iw.members(result, treatment_role="estimated_treatment_law", slopes=2, draws=2000)
    bare = iw.members(result, treatment_role="estimated_treatment_law", slopes=2, draws=0)
    assert bare.reference is None and all(np.isnan(t.p_value) for t in bare.tests)
    assert all(np.isfinite(t.statistic) for t in bare.tests)


def test_32e_the_work_cap_reduces_b_then_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """(e) With the cap patched small: the reduced ``B`` is the formula's and its resolution is
    printed; below ``200 m`` the reading uses ``chi_square_large`` with its note, resolving no
    seed; ``draws=`` forces redraws past the cap; ``draws=0`` gives no p-value; ``draws`` below
    ``20 m`` raises."""
    from cleverly.utils.random import recording_marks

    rng = np.random.default_rng(29)
    n = 600
    s = rng.uniform(0.2, 0.8, n)
    d = (rng.random(n) < s).astype(float)
    result = _result(_nuisance(np.column_stack([1 - s, s]), (0.0, 1.0)), d, np.ones(n))
    reading = iw.members(result, treatment_role="estimated_treatment_law", slopes=2)
    assert reading.family_size == 4 and reading.draws == 2000
    work = 2 * n
    monkeypatch.setattr(iw, "_IW_DRAW_CAP", work * 1000 + 7)
    reduced = iw.members(result, treatment_role="estimated_treatment_law", slopes=2)
    assert reduced.reference == "redraw" and reduced.draws == 1000
    assert all(t.draws == 1000 for t in reduced.tests)
    assert "resolution 0.001" in " ".join(str(reduced.summary()).split())
    monkeypatch.setattr(iw, "_IW_DRAW_CAP", work * 799)
    result.estimator = SimpleNamespace(random_state=None)
    with recording_marks() as marks:
        large = iw.members(result, treatment_role="estimated_treatment_law", slopes=2)
    assert not marks
    assert large.reference == "chi_square_large" and large.seed is None and large.draws is None
    assert iw.iw_large_note(iw.forced_seconds(4, work)) in large.cannot_show
    assert iw.IW_REDRAW not in large.cannot_show
    assert iw._LARGE_CALL_FORM == "gated", "P0 admitted the gated form"
    assert all(t.finding == (t.p_value < 0.05 / 4) for t in large.tests)
    assert all(np.isfinite(t.p_value) for t in large.tests)
    monkeypatch.setattr(iw, "_LARGE_CALL_FORM", "descriptive")
    described = iw.members(result, treatment_role="estimated_treatment_law", slopes=2)
    assert all(not t.finding and np.isfinite(t.p_value) for t in described.tests)
    monkeypatch.setattr(iw, "_LARGE_CALL_FORM", "no_p_value")
    blank = iw.members(result, treatment_role="estimated_treatment_law", slopes=2)
    assert all(np.isnan(t.p_value) and not t.finding for t in blank.tests)
    assert "carry no p-value" in iw.iw_large_note(None)
    monkeypatch.setattr(iw, "_LARGE_CALL_FORM", "gated")
    gated = iw.members(result, treatment_role="estimated_treatment_law", slopes=2)
    assert all(t.finding == (t.p_value < 0.05 / 4) for t in gated.tests)
    # A nonzero witness: on a miscalibrated score the chi-square p-value is small, so the
    # descriptive form is seen to suppress a finding the gated form reports.
    t_score = np.sqrt(s)
    wrong = _result(_nuisance(np.column_stack([1 - t_score, t_score]), (0.0, 1.0)), d, np.ones(n))
    wrong.estimator = SimpleNamespace(random_state=None)
    for form, expected in (("descriptive", False), ("gated", True)):
        monkeypatch.setattr(iw, "_LARGE_CALL_FORM", form)
        witness = iw.members(wrong, treatment_role="estimated_treatment_law", slopes=2)
        assert witness.reference == "chi_square_large"
        small = [t for t in witness.tests if t.p_value < 0.05 / 4]
        assert small, "the witness must give a small chi-square p-value"
        assert all(t.finding is expected for t in small), form
    result.estimator = SimpleNamespace(random_state=0)
    forced = iw.members(result, treatment_role="estimated_treatment_law", slopes=2, draws=500)
    assert forced.reference == "redraw" and forced.draws == 500
    bare = iw.members(result, treatment_role="estimated_treatment_law", slopes=2, draws=0)
    assert all(np.isnan(t.p_value) for t in bare.tests)
    with pytest.raises(ValueError, match="at least 80"):
        iw.members(result, treatment_role="estimated_treatment_law", slopes=2, draws=79)
    with pytest.raises(ValueError, match="non-negative"):
        iw.members(result, treatment_role="estimated_treatment_law", slopes=2, draws=-1)


def test_32f_a_contradiction_gives_p_zero_under_every_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(37)
    n = 500
    s = rng.uniform(0.2, 0.8, n)
    d = (rng.random(n) < s).astype(float)
    row = int(np.flatnonzero(d == 1.0)[0])
    s[row] = 0.0
    redraw = _member(d, s)
    clustered = _member(d, s, None, np.arange(n) % 50)
    monkeypatch.setattr(iw, "_IW_DRAW_CAP", 1)
    large = _member(d, s, draws=None)
    for test, reference in (
        (redraw, "redraw"),
        (clustered, "chi_square_clustered"),
        (large, "chi_square_large"),
    ):
        assert test.reference == reference
        assert test.p_value == 0.0 and test.finding and test.contradictions == 1


def _arm_one_mutation(name: str, indicator: Any, score: Any, weights: Any, code: Any) -> np.ndarray:
    """M1's mutation of the observed moment: arm 1's inverse weight read as ``1/(1 - s)``."""
    count = int(code.max()) + 1
    denominator = 1.0 - score if name == "propensity[1]" else score
    return np.bincount(code, weights=weights * (indicator / denominator - 1.0), minlength=count)


def test_32g_the_m1_mutation_of_the_observed_moment_alone_is_a_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(g) On a correct exact law, the arm-1 denominator ``1/(1 - s)`` in ``_observed_moment``
    alone (the draws unchanged) gives a finding; the same mutation in the statistic and its
    draws is still a valid test and gives none."""
    mass = np.array([0.3, 0.3, 0.4])
    pi1 = np.array([0.2, 0.5, 0.7])
    law = _law(mass, np.column_stack([1 - pi1, pi1]), np.column_stack([1 - pi1, pi1]))
    treated = (law["treatment"] == 1.0).astype(float)
    s = pi1[law["cell"]]
    assert not _member(treated, s, law["weights"]).finding
    monkeypatch.setattr(iw, "_observed_moment", _arm_one_mutation)
    mismatch = _member(treated, s, law["weights"])
    assert mismatch.finding and mismatch.exceedances == 0
    original = iw._draw_layout

    def mutated_layout(score: Any, weights: Any, code: Any) -> Any:
        lay = original(score, weights, code)
        return replace(lay, scale=lay.scale * lay.score / (1.0 - lay.score))

    monkeypatch.setattr(iw, "_draw_layout", mutated_layout)
    both = _member(treated, s, law["weights"])
    assert not both.finding and both.p_value > 0.1


def test_32h_the_inverse_weight_stream_aliases_no_other_stream() -> None:
    """(h) ``IW_TAG`` is distinct from ``BALANCE_TAG``, ``0x5EED`` and every named tag, and a
    member's stream differs from the balance stream and from ``default_rng(root)``."""
    from cleverly.longitudinal.estimator import _SIMULATION_SEED_TAG
    from cleverly.sensitivity import _balance_bands as bb
    from cleverly.sensitivity._simulated_confounding_survival import COUPLING_SEED_TAG
    from cleverly.sensitivity.simulated_confounding import _LATENT_SEED_TAG
    from cleverly.validation._seeds import _COLLISION_TAG
    from cleverly.validation.refute import _CHILD_SEED_TAGS, _generated_child_seeds

    named = {*_CHILD_SEED_TAGS.values(), _LATENT_SEED_TAG, COUPLING_SEED_TAG, 0x5EED}
    named |= {_COLLISION_TAG, _SIMULATION_SEED_TAG, bb.BALANCE_TAG}
    assert iw.IW_TAG not in named and iw.IW_TAG != 0
    for root in (0, 7, 19, 41, 2**31 - 1):
        first = iw.iw_stream(root, "propensity[1]").random(4)
        for other in (
            np.random.default_rng(root),
            bb.balance_stream(root),
            iw.iw_stream(root, "propensity[0]"),
        ):
            assert not np.allclose(first, other.random(4))
        child = int(
            np.random.SeedSequence([root, iw.IW_TAG, zlib.crc32(b"propensity[1]")]).generate_state(
                1
            )[0]
        )
        for name in _CHILD_SEED_TAGS:
            assert child not in _generated_child_seeds(root, name, 4)


def test_32i_each_reference_prints_only_its_own_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(41)
    n = 400
    s = rng.uniform(0.2, 0.8, n)
    d = (rng.random(n) < s).astype(float)
    plain = _result(_nuisance(np.column_stack([1 - s, s]), (0.0, 1.0)), d, np.ones(n))
    clustered = _result(
        _nuisance(np.column_stack([1 - s, s]), (0.0, 1.0)), d, np.ones(n), cluster=np.arange(n) % 50
    )
    redraw = iw.members(plain, treatment_role="estimated_treatment_law", slopes=0).cannot_show
    chi = iw.members(clustered, treatment_role="estimated_treatment_law", slopes=0).cannot_show
    monkeypatch.setattr(iw, "_IW_DRAW_CAP", 1)
    large = iw.members(plain, treatment_role="estimated_treatment_law", slopes=0).cannot_show
    note = next(sentence for sentence in large if "work cap" in sentence)
    assert iw.IW_REDRAW in redraw and iw.IW_CLUSTERED not in redraw and note not in redraw
    assert iw.IW_CLUSTERED in chi and iw.IW_REDRAW not in chi and note not in chi
    assert iw.IW_REDRAW not in large and iw.IW_CLUSTERED not in large


def test_32j_the_draw_routine_reproduces_the_observed_statistic() -> None:
    """(j) With weights, unequal groups and a clipped row, the draw routine applied to the
    observed indicator vector gives ``_observed_moment``'s moments and ``W`` to ``1e-12``."""
    rng = np.random.default_rng(43)
    n = 700
    s = np.concatenate([rng.uniform(0.02, 0.2, 100), rng.uniform(0.2, 0.9, n - 100)])
    w = rng.uniform(0.5, 3.0, n)
    d = (rng.random(n) < s).astype(float)
    clipped = np.zeros(n, dtype=bool)
    clipped[np.argmin(s)] = True
    test = iw.member(
        "propensity[1]",
        "propensity",
        "1",
        "estimated",
        d,
        s,
        w,
        None,
        bound=(0.03, 0.97),
        clipped=clipped,
        draws=0,
    )
    sizes = [g.n for g in test.groups]
    assert len(set(sizes)) > 1 and test.clipped_share > 0
    codes = iw.groups(s, w, iw.IW_FLOOR)
    lay = iw._draw_layout(s, w, codes)
    moments, statistics = iw._drawn_statistics(lay, d.astype(bool)[lay.order][None, :])
    observed = iw._observed_moment("propensity[1]", d, s, w, codes)
    np.testing.assert_allclose(moments[0], observed, rtol=0, atol=1e-12 * np.abs(observed).max())
    np.testing.assert_allclose(moments[0], [g.moment for g in test.groups], rtol=1e-12)
    assert statistics[0] == pytest.approx(test.statistic, rel=1e-12, abs=1e-12)


def test_32k_the_skip_form_keeps_the_family_and_draws_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(k) ``weight_reading=False`` gives the full reading's family size on fits with 2 and with
    4 tested members, runs no draw, resolves no seed and records ``seed=None``. The slope
    study's own ``read`` is held to the skip form in
    ``tests/unit/test_inverse_weight_calibration_design.py``, the overfit gap in
    ``tests/unit/test_learner_assessment.py``."""
    from cleverly.utils.random import recording_marks

    calls: list[int] = []
    shipped = iw._member_draws
    monkeypatch.setattr(
        iw, "_member_draws", lambda lay, draws, rng: calls.append(draws) or shipped(lay, draws, rng)
    )
    critical = nuisance_module._critical_value
    for build, tested in ((_binary_fit, 2), (_three_arm_missing_fit, 4)):
        fit = build()
        calls.clear()
        full = nuisance_module.nuisance_diagnostics(fit)
        assert calls, "the full reading draws"
        calls.clear()
        with recording_marks() as marks:
            skip = nuisance_module._nuisance_diagnostics(fit, weight_reading=False)
        assert calls == [] and "entropy" not in marks
        whole, bare = full.weight_calibration, skip.weight_calibration
        assert len(whole.tested) == len(bare.tested) == tested
        assert skip._family_size == full._family_size == whole.family_size
        assert bare.reference is None and bare.seed is None
        assert all(np.isnan(t.statistic) and t.groups for t in bare.tests)
    assert round(critical(2), 4) == 2.2414 and round(critical(4), 4) == 2.4977

    # On an unseeded fit the skip form notes no fresh entropy.
    unseeded = _unseeded_fit()
    with recording_marks() as marks:
        quiet = nuisance_module._nuisance_diagnostics(unseeded, weight_reading=False)
    assert "entropy" not in marks and quiet.weight_calibration.seed is None


# ------------------------------------------------------------------ mediation (plan C 2.1)

#: Every division in the mediation targeting step, by function and divisor (R-C3). The
#: allowed divisors are g (and 1 - g, g(a*)), h, r and D_delta^2; the rest divide by scales.
#: A future density weight fails this pin.
MEDIATION_WEIGHT_DIVISIONS = {
    ("_b_column", "h"),
    ("_g_column", "_shifted(g1, delta)[1]"),
    ("_incremental_estimates", "d2"),
    ("_incremental_estimates", "h[rows, a_obs]"),
    ("_incremental_estimates", "r_level[rows, a_obs, level]"),
    ("_jd", "1.0 - g1"),
    ("_jd", "g1"),
    ("_shifted", "denominator"),
    ("b_column", "r_level"),
    ("target_static", "clever.g[:, control]"),
    ("target_static", "clever.g[:, treated]"),
    ("y", "r"),
    ("y", "self.h[rows, index] * self.g[:, control]"),
    ("z", "self.g[:, treated]"),
}
MEDIATION_OTHER_DIVISIONS = {
    ("rank_revealed_basis", "singular[0]"),
    ("solve_tilt", "float(np.sum(weights)) * np.sqrt(max(basis.shape[1], 1))"),
}


def _divisions(module: Any) -> set[tuple[str | None, str]]:
    import ast
    import inspect

    found: set[tuple[str | None, str]] = set()

    def visit(node: ast.AST, function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, ast.FunctionDef) else function
            if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Div):
                found.add((name, ast.unparse(child.right)))
            if isinstance(child, ast.AugAssign) and isinstance(child.op, ast.Div):
                found.add((name, ast.unparse(child.value)))
            visit(child, name)

    visit(ast.parse(inspect.getsource(module)), None)
    return found


def test_r_c3_the_mediation_clever_covariates_divide_only_by_the_pinned_weights() -> None:
    from cleverly.estimators import _mediation_targeting

    assert _divisions(_mediation_targeting) == (
        MEDIATION_WEIGHT_DIVISIONS | MEDIATION_OTHER_DIVISIONS
    )


def _expit(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


#: The rows' frequency: each enumerated cell is one row weighted by N times its probability,
#: so a member's summed group moments are N times its population moment.
_N = 1e6


class _MediationLaw:
    """An enumerated law of binary (W, A, Z, M) and its true mechanisms."""

    def __init__(self) -> None:
        cells = np.array(
            [(w, a, z, m) for w in (0, 1) for a in (0, 1) for z in (0, 1) for m in (0, 1)],
            dtype=float,
        )
        self.w, self.a, self.z, self.m = cells.T
        self.pw = lambda w: np.where(w == 1, 0.4, 0.6)
        self.g1 = lambda w: _expit(-0.3 + 0.9 * w)
        self.q1 = lambda a, w: _expit(-0.2 + 0.7 * a + 0.5 * w)
        self.pm = lambda a, z, w: _expit(-0.4 + 1.0 * a + 0.6 * z - 0.5 * w)
        w, a, z, m = self.w, self.a, self.z, self.m
        self.p = (
            self.pw(w) * _bern(self.g1(w), a) * _bern(self.q1(a, w), z) * _bern(self.pm(a, z, w), m)
        )

    def joint_am(self, a: Any, m: Any, w: Any) -> Any:
        """P(A = a, M = m | W = w)."""
        return sum(
            _bern(self.g1(w), a) * _bern(self.q1(a, w), z) * _bern(self.pm(a, z, w), m)
            for z in (0, 1)
        )

    def h1(self, m: Any, w: Any) -> Any:
        """The true P(A = 1 | M = m, W = w)."""
        one, zero = self.joint_am(1, m, w), self.joint_am(0, m, w)
        return one / (one + zero)

    def r1(self, a: Any, m: Any, w: Any) -> Any:
        """The true P(Z = 1 | A = a, M = m, W = w)."""
        one = self.q1(a, w) * _bern(self.pm(a, 1, w), m)
        zero = (1 - self.q1(a, w)) * _bern(self.pm(a, 0, w), m)
        return one / (one + zero)

    def p_mw(self, m: Any, w: Any) -> Any:
        return self.pw(w) * (self.joint_am(1, m, w) + self.joint_am(0, m, w))


def _bern(p: Any, x: Any) -> Any:
    return np.where(np.asarray(x) == 1, p, 1.0 - np.asarray(p))


def _mediation_stand_in(
    law: _MediationLaw,
    *,
    g1: Any = None,
    h1: Any = None,
    r1: Any = None,
    functional: str = "interventional",
    bound: float = 1e-3,
) -> Any:
    """A mediation fit whose out-of-fold view is ``law``'s mechanisms, or the ones passed."""
    from cleverly.estimators._mediation_nuisance import NuisanceView

    w, a, m = law.w, law.a, law.m
    g1 = law.g1(w) if g1 is None else g1
    h1 = law.h1(m, w) if h1 is None else h1
    r_one = np.column_stack([law.r1(0, m, w), law.r1(1, m, w)]) if r1 is None else r1
    n = w.size
    view = NuisanceView(
        g=np.column_stack([1 - g1, g1]),
        q=np.column_stack([law.q1(0, w), law.q1(1, w)]),
        h=np.column_stack([1 - h1, h1]),
        r=r_one,
        b=np.full((n, 2, 2), 0.5),
    )
    data = SimpleNamespace(
        n=n,
        treatment=a,
        treatment_levels=(0, 1),
        arm_label=lambda code: int(code),
        weights=_N * law.p,
        confounder=law.z,
        confounder_levels=(0, 1),
        treatment_name="A",
        backend=None,
    )
    return SimpleNamespace(
        data=data,
        nuisance=SimpleNamespace(oof=view, folds=SimpleNamespace(assignment=np.arange(n) % 2)),
        targeting=SimpleNamespace(bound=bound),
        functional=functional,
        treated=1,
        control=0,
        cross_fitted=True,
        interventions=(SimpleNamespace(factors=lambda levels, subject: (1.0, 2.0)),),
        estimator=SimpleNamespace(submodel_alpha=0.9995, random_state=0),
        assessment_family="mediation",
    )


def _moments(result: Any) -> dict[str, float]:
    """Each member's summed group moments over N: its population moment."""
    from cleverly.validation._weight_families import mediation_weight_reading

    # A tiny floor lets the enumerated cells, whose effective count is their number, group.
    reading = mediation_weight_reading(result, slopes=0, draws=0, floor=1e-9)
    assert all(test.tested for test in reading.tests)
    return {test.name: sum(group.moment for group in test.groups) / _N for test in reading.tests}


def test_mediation_members_have_mean_zero_at_the_truth() -> None:
    law = _MediationLaw()
    moments = _moments(_mediation_stand_in(law))
    assert sorted(moments) == sorted(
        [
            "treatment[0]",
            "treatment[1]",
            "mediated_treatment[1]",
            "mediated_intermediate[0, 0]",
            "mediated_intermediate[0, 1]",
            "mediated_intermediate[1, 0]",
            "mediated_intermediate[1, 1]",
            "compatibility[0]",
        ]
    )
    for name, value in moments.items():
        assert abs(value) < 1e-12, name


def test_the_weighted_h_member_sees_what_the_unweighted_one_misses() -> None:
    """Plan C 2.1, 4.1: a miscalibrated h whose error averages to zero given W; the member
    weighted by c = h(a*)/g(a*) has the stated nonzero mean, the unweighted form mean zero."""
    from cleverly.validation._weight_families import _arm_rows

    law = _MediationLaw()
    w, m = law.w, law.m
    true = law.h1(m, w)
    mean_m = law.p_mw(1, w) / (law.p_mw(1, w) + law.p_mw(0, w))
    error = 0.2 * (m - mean_m)  # E[error | W] = 0
    fitted = true / (1.0 + error)
    moments = _moments(_mediation_stand_in(law, h1=fitted))
    cells = [(mm, ww) for ww in (0, 1) for mm in (0, 1)]
    c = {(mm, ww): (1 - fitted[(m == mm) & (w == ww)][0]) / (1 - law.g1(ww)) for mm, ww in cells}
    e = {(mm, ww): error[(m == mm) & (w == ww)][0] for mm, ww in cells}
    weighted = sum(law.p_mw(mm, ww) * c[mm, ww] * e[mm, ww] for mm, ww in cells)
    unweighted = sum(law.p_mw(mm, ww) * e[mm, ww] for mm, ww in cells)
    assert abs(unweighted) < 1e-15
    assert abs(weighted) > 1e-3
    assert moments["mediated_treatment[1]"] == pytest.approx(weighted, rel=1e-10)
    # The weight-dropped mutation: the same rows with unit weights have mean zero.
    rows = _arm_rows(law.a == 1, fitted, _N * law.p, np.zeros(w.size), np.zeros(w.size, bool))
    rho = np.where(law.a == 1, rows.ratios[:, 1], 0.0)
    assert abs(float(np.sum(rows.weights * (rho - 1.0))) / _N) < 1e-12


def test_the_q_weighted_r_member_sees_what_the_unweighted_one_misses() -> None:
    """An r error that averages to zero within the arm but moves with W, where q moves too."""
    law = _MediationLaw()
    w, m = law.w, law.m
    p_a1 = float(np.sum(law.p[law.a == 1]))
    mean_w = float(np.sum((law.p * w)[law.a == 1])) / p_a1
    error = 0.15 * (w - mean_w)
    r_true = np.column_stack([law.r1(0, m, w), law.r1(1, m, w)])
    r_fit = r_true.copy()
    r_fit[:, 1] = r_true[:, 1] / (1.0 + error)
    moments = _moments(_mediation_stand_in(law, r1=r_fit))
    rows = law.a == 1
    # Each (W, Z, M) row of arm 1 carries P(W, A = 1, Z, M); the member's moment at z = 1 is
    # sum P(w, a, m) q(1 | a, w) (r(1)/r~(1) - 1), with r/r~ - 1 = error.
    weighted = float(np.sum((law.p * law.q1(1, w) * error)[rows]))
    unweighted = float(np.sum((law.p * error)[rows]))
    assert abs(unweighted) < 1e-15 and abs(weighted) > 1e-4
    assert moments["mediated_intermediate[1, 1]"] == pytest.approx(weighted, rel=1e-10)


def test_the_compatibility_member_reads_h_residuals_at_the_control_arm() -> None:
    """The member is sum w (1{A = a*} - h(a* | M, W)) / g(a* | W): zero at the truth and under a
    wrong g alone; an h off by 0.05 gives the stated value, and reading g or h at the treated arm
    would give another value (h's is nonzero at the truth). With treatment[0] it gives the h-g gap
    exactly, which is what makes the pair a compatibility test."""
    law = _MediationLaw()
    w, m = law.w, law.m
    g0 = 1 - law.g1(w)
    assert _moments(_mediation_stand_in(law))["compatibility[0]"] == pytest.approx(0.0, abs=1e-12)
    wrong_g = _moments(_mediation_stand_in(law, g1=law.g1(w) - 0.05))
    assert wrong_g["compatibility[0]"] == pytest.approx(0.0, abs=1e-12)
    assert abs(wrong_g["treatment[0]"]) > 0.01
    shifted = law.h1(m, w) - 0.05  # h~(0 | M, W) = h(0 | M, W) + 0.05
    moments = _moments(_mediation_stand_in(law, h1=shifted))
    stated = sum(-0.05 * law.pw(ww) / (1 - law.g1(ww)) for ww in (0, 1))
    assert moments["compatibility[0]"] == pytest.approx(stated, rel=1e-10)
    wrong_g_arm = sum(-0.05 * law.pw(ww) / law.g1(ww) for ww in (0, 1))
    assert abs(wrong_g_arm - stated) > 0.005
    wrong_h_arm = float(np.sum(law.p * ((law.a == 0) - law.h1(m, w)) / g0))
    assert abs(wrong_h_arm) > 0.01
    both = _moments(_mediation_stand_in(law, g1=law.g1(w) - 0.02, h1=shifted))
    gap = float(np.sum(law.p * ((1 - shifted) - (g0 + 0.02)) / (g0 + 0.02)))
    assert abs(gap) > 0.01
    assert both["treatment[0]"] - both["compatibility[0]"] == pytest.approx(gap, rel=1e-10)


def test_the_incremental_members_on_a_miscalibrated_law() -> None:
    """The tilt ratio and the g_delta-weighted h members, with exact values, and no h-g
    compatibility member (the incremental blocks divide by no g(a*))."""
    law = _MediationLaw()
    w, m = law.w, law.m
    delta = 2.0
    fitted_g = law.g1(w) + 0.05
    reading_moments = _moments(_mediation_stand_in(law, g1=fitted_g, functional="incremental"))
    assert "compatibility[0]" not in reading_moments
    assert "mediated_treatment[1]" not in reading_moments

    def tilt(d: float) -> float:
        total = 0.0
        for ww in (0, 1):
            g_hat = law.g1(ww) + 0.05
            s = d * g_hat + 1 - g_hat
            total += law.pw(ww) * (law.g1(ww) * delta / s + (1 - law.g1(ww)) / s - 1.0)
        return float(total)

    assert reading_moments["treatment tilt[delta=2]"] == pytest.approx(tilt(delta), rel=1e-10)
    # The delta-for-1/delta mutation in s~ only gives another value.
    assert abs(tilt(1.0 / delta) - tilt(delta)) > 1e-2
    fitted_h = law.h1(m, w) * 0.9
    moments = _moments(_mediation_stand_in(law, g1=fitted_g, h1=fitted_h, functional="incremental"))
    s = delta * fitted_g + 1 - fitted_g
    gd1 = delta * fitted_g / s
    stated = float(np.sum(law.p * np.where(law.a == 1, gd1 / fitted_h, 0.0)) - np.sum(law.p * gd1))
    assert moments["mediated_treatment[1, delta=2]"] == pytest.approx(stated, rel=1e-10)
    assert abs(stated) > 1e-3


def test_the_mediated_members_read_the_unclipped_scores() -> None:
    """With rows below the bound the members read h unclipped (the estimator's clipped h is
    a mutation), and print the share the bound moved."""
    from cleverly.validation._weight_families import mediation_weight_reading

    law = _MediationLaw()
    w, m = law.w, law.m
    true = law.h1(m, w)
    bound = float(np.sort(np.unique(true))[1]) + 1e-6
    result = _mediation_stand_in(law, bound=bound)
    reading = mediation_weight_reading(result, slopes=0, draws=0, floor=1e-9)
    test = next(t for t in reading.tests if t.name == "mediated_treatment[1]")
    assert test.clipped_share > 0.0
    assert sum(group.moment for group in test.groups) / _N == pytest.approx(0.0, abs=1e-12)
    clipped = np.maximum(true, bound)
    moved = float(
        np.sum(law.p * (1 - true) / (1 - law.g1(w)) * (np.where(law.a == 1, 1 / clipped, 0) - 1))
    )
    assert abs(moved) > 1e-4


def test_a_mediation_fit_reads_its_members_in_the_calibration_family() -> None:
    from tests.unit._capability_sweep_support import fit_mediation_interventional

    result = fit_mediation_interventional()
    reading = inverse_weight_calibration(result)
    assert reading.tests[-1].name == "compatibility[0]"
    assert reading.tests[-1].reference == "redraw"
    check = result.diagnostics.learners(checks=("calibration",)).checks[0]
    assert check.values["family_size"] == reading.family_size
    for test in reading.tests:
        assert check.values[f"{test.name}_iw_p"] == test.p_value
    nuisance = result.diagnostics.nuisance_models()
    with pytest.raises(ValueError, match="inverse_weight_calibration"):
        nuisance.weight_calibration_frame()
    assert "inverse_weight_calibration(result)" in " ".join(
        str(nuisance.summary(detail="full")).split()
    )


def _fold_spy(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether each group cut, point or ratio member, keyed on a fold."""
    from cleverly.validation import _weight_longitudinal as wl

    seen: list[bool] = []
    original = iw.fold_key

    def spy(value: Any, fold: Any) -> Any:
        seen.append(fold is not None)
        return original(value, fold)

    monkeypatch.setattr(iw, "fold_key", spy)
    monkeypatch.setattr(wl, "fold_key", spy)
    return seen


def test_cross_fitted_mediation_and_atmle_members_cut_within_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every member of a cross-fitted mediation fit (treatment, mediated, compatibility) and
    of an augmented trial keys its bins within the fit's folds; a reading that drops the folds
    anywhere fails here."""
    from cleverly.validation._weight_families import mediation_weight_reading

    seen = _fold_spy(monkeypatch)
    reading = mediation_weight_reading(
        _mediation_stand_in(_MediationLaw()), slopes=0, draws=0, floor=1e-9
    )
    assert {t.mechanism for t in reading.tests} >= {"propensity", "compatibility"}
    assert seen and all(seen)
    seen.clear()
    # A fresh fit: the shared cached one may already hold its reading from an earlier test in
    # this worker, and a cached reading keys no bins, so the spy would see nothing.
    inverse_weight_calibration(_trial_fit.__wrapped__("pooled", False, True))
    assert seen and all(seen)
