"""The calibrated variance propensity of a point-treatment TMLE (X151-F18, plan step 3, U1-U11).

The unit tests of :mod:`cleverly.estimators._propensity_calibration` and of how a fit reads it.
Each property has a witness the uncalibrated or mutated construction fails, so a check cannot
pass because the term it reads vanished.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._inference_status import PROPENSITY_CALIBRATION_MIN_TREATED
from cleverly.estimators import DRTMLE, TMLE
from cleverly.estimators._propensity_calibration import (
    _BELOW_ONE,
    EQUAL_TOLERANCE,
    calibrate,
    level_rescaled,
    pair_odds,
    variance_mechanism,
)
from cleverly.exceptions import MethodConfigurationError
from tests.diagnostics.x315_block_noise.mechanism import Inputs, guard


def _balance(values: np.ndarray, indicator: np.ndarray, w: np.ndarray, ids: np.ndarray) -> float:
    """The largest |sum_L w (1(A = a) / value - 1)| over the level sets, relative to sum_L w."""
    worst = 0.0
    for level in np.unique(ids):
        rows = ids == level
        weight = np.where(indicator[rows] == 1.0, 1.0 / values[rows], 0.0)
        total = float(np.sum(w[rows]))
        worst = max(worst, abs(float(np.sum(w[rows] * weight)) - total) / total)
    return worst


def _draw(n: int, seed: int, *, weighted: bool = False):
    rng = np.random.default_rng(seed)
    g = np.round(rng.uniform(0.02, 0.98, n), 2)
    y = (rng.uniform(size=n) < g).astype(float)
    w = rng.exponential(size=n) if weighted else np.ones(n)
    return g, y, w


# ---------------------------------------------------------------------------------------------
# U1, U2, U4, U5, U6: the constrained calibration


def test_u1_balance_on_every_level_set_with_a_witness() -> None:
    g, y, w = _draw(600, 1)
    values, ids = calibrate(g, y, w, 5)
    assert _balance(values, y, w, ids) < 1e-10
    # Witness: the raw fit, raised 1.3 times on its lowest third, does not balance there.
    raised = np.where(g < np.quantile(g, 1 / 3), np.minimum(g * 1.3, 0.99), g)
    assert _balance(raised, y, w, ids) > 0.05


def test_u2_an_already_balanced_fit_is_a_fixed_point() -> None:
    rng = np.random.default_rng(2)
    v = rng.uniform(size=2000) < 0.4
    a = (rng.uniform(size=2000) < np.where(v, 0.3, 0.7)).astype(float)
    mle = np.where(v, a[v].mean(), a[~v].mean())
    values, _ = calibrate(mle, a, np.ones(2000), PROPENSITY_CALIBRATION_MIN_TREATED)
    assert np.max(np.abs(values - mle)) < 1e-12


def test_u4_mutations_fail() -> None:
    # A two-block law: a sparse low block and a common high block.
    rng = np.random.default_rng(4)
    n = 4000
    low = np.arange(n) < n // 2
    g = np.where(low, rng.uniform(0.02, 0.04, n), rng.uniform(0.4, 0.6, n))
    a = (rng.uniform(size=n) < np.where(low, 0.01, 0.5)).astype(float)
    w = np.ones(n)
    values, ids = calibrate(g, a, w, 5)
    assert _balance(values, a, w, ids) < 1e-10
    # M1, identity calibration: the raw fit does not balance.
    assert _balance(g, a, w, ids) > 0.1
    # M2, shuffled ranks: the low block's weight moves by more than 20%.
    shuffled, _ = calibrate(rng.permutation(g), a, w, 5)
    treated_low = low & (a == 1.0)
    assert abs(np.sum(1 / shuffled[treated_low]) / np.sum(1 / values[treated_low]) - 1) > 0.2
    # M3, calibration against 1(A != a): its arm-a weights do not balance.
    other, _ = calibrate(g, 1.0 - a, w, 5)
    assert _balance(1.0 - other, a, w, ids) > 0.05


def test_u5_weights_value_and_count() -> None:
    g, y, w = _draw(800, 5, weighted=True)
    values, ids = calibrate(g, y, w, 3)
    assert _balance(values, y, w, ids) < 1e-10
    # A lone treated row of weight 0.3 satisfies k_min = 1; of weight 0 it does not.
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    treated = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    _, kept = calibrate(score, treated, np.array([1, 0.3, 1, 1, 1, 1.0]), 1)
    _, merged = calibrate(score, treated, np.array([1, 0.0, 1, 1, 1, 1.0]), 1)
    assert np.unique(kept).size > np.unique(merged).size


def test_u6a_every_treated_row_reads_the_region_frequency() -> None:
    n, treated = 2000, 20
    score = np.linspace(0.001, 0.009, n)
    a = np.zeros(n)
    a[-treated:] = 1.0  # the fit ranks every treated row above every control
    w = np.ones(n)
    free, _ = calibrate(score, a, w, 0)
    assert np.allclose(1.0 / free[a == 1.0], 1.0)
    held, _ = calibrate(score, a, w, 1)
    assert np.allclose(1.0 / held[a == 1.0], n / treated)


@pytest.mark.parametrize("seed", range(40))
def test_u6b_randomized_invariants(seed: int) -> None:
    rng = np.random.default_rng([6, seed])
    n = int(rng.integers(5, 300))
    g = np.round(rng.uniform(0, 1, n), int(rng.integers(1, 4)))
    y = (rng.uniform(size=n) < g).astype(float)
    w = rng.exponential(size=n) if seed % 2 else np.ones(n)
    k = int(rng.integers(0, 5))
    values, ids = calibrate(g, y, w, k)
    order = np.argsort(g, kind="mergesort")
    assert np.all(np.diff(values[order]) >= -1e-12)  # monotone
    counted = (y == 1.0) & (w > 0.0)
    blocks = np.unique(ids)
    if k and counted.sum() >= k:
        assert all(counted[ids == b].sum() >= k for b in blocks)
    means = {b: np.sum(w[ids == b] * y[ids == b]) / np.sum(w[ids == b]) for b in blocks}
    assert all(np.allclose(values[ids == b], means[b]) for b in blocks)
    for left, right in itertools.pairwise(blocks):
        lw, rw = np.sum(w[ids == left]), np.sum(w[ids == right])
        cross = means[left] * lw * rw - means[right] * rw * lw
        assert abs(cross) > EQUAL_TOLERANCE * lw * rw  # no two adjacent blocks are equal
    if k == 0:
        expected = IsotonicRegression().fit(g, y, sample_weight=w).predict(g)
        assert np.allclose(values, expected, atol=1e-9)
    # (c) The same output under reversed input order.
    reversed_values, _ = calibrate(g[::-1], y[::-1], w[::-1], k)
    assert np.allclose(reversed_values[::-1], values, atol=1e-12)


def test_u6d_an_arm_below_k_min_is_one_level_set() -> None:
    g = np.linspace(0.1, 0.9, 50)
    y = np.zeros(50)
    y[[10, 40]] = 1.0
    values, ids = calibrate(g, y, np.ones(50), 3)
    assert np.unique(ids).size == 1
    assert np.allclose(values, 2 / 50)


def test_clusters_are_counted_once() -> None:
    g = np.linspace(0.1, 0.9, 40)
    y = np.zeros(40)
    y[[5, 6, 7, 30, 31, 32]] = 1.0
    cluster = np.repeat(np.arange(10), 4)  # rows 5-7 share two clusters, rows 30-32 two more
    _, by_row = calibrate(g, y, np.ones(40), 3)
    _, by_cluster = calibrate(g, y, np.ones(40), 3, cluster=cluster)
    assert np.unique(by_cluster).size < np.unique(by_row).size


# ---------------------------------------------------------------------------------------------
# U7: the bound order (D7)


def _one_level_set():
    n = 8000
    auto = 5 / (np.sqrt(n) * np.log(n))
    rng = np.random.default_rng(7)
    low = np.arange(n) < 4000
    raw = np.where(low, 0.001, 0.5)
    a = np.zeros(n)
    a[np.flatnonzero(low)[:10]] = 1.0
    a[np.flatnonzero(~low)[rng.permutation(4000)[:2000]]] = 1.0
    return n, auto, low, raw, a


def test_u7_auto_does_not_clip_and_a_numeric_bound_truncates() -> None:
    n, auto, low, raw, a = _one_level_set()
    matrix = np.column_stack([1 - raw, raw])
    shape = np.clip(matrix, auto, 1 - auto)
    columns = a.astype(int)
    treated_low = low & (a == 1.0)
    auto_fit = variance_mechanism(matrix, shape, shape, columns, np.ones(n), 0, 5, auto_bound=auto)
    assert np.allclose(1 / auto_fit.mean[treated_low, 1], 400.0)
    assert auto_fit.max_weight_ratio == pytest.approx(400.0 * auto)
    bounded = variance_mechanism(
        matrix,
        np.clip(matrix, 0.01, 0.99),
        shape,
        columns,
        np.ones(n),
        0,
        5,
        auto_bound=auto,
        mean_bounds=(0.01, 0.99),
    )
    assert np.allclose(1 / bounded.mean[treated_low, 1], 100.0)
    # Mutation: the auto bound applied after calibration reads 1 / auto.
    assert 1 / auto == pytest.approx(160.8, abs=0.1)
    assert not np.allclose(1 / np.maximum(auto_fit.mean[treated_low, 1], auto), 400.0)


def test_u7_raw_values_below_the_bound_are_not_tied() -> None:
    rng = np.random.default_rng(71)
    n = 3000
    raw = rng.uniform(0.0005, 0.05, n)
    a = (rng.uniform(size=n) < raw * 4).astype(float)
    values, _ = calibrate(raw, a, np.ones(n), 2)
    # A strictly monotone transform of the raw values leaves the calibration unchanged.
    moved, _ = calibrate(np.sqrt(raw), a, np.ones(n), 2)
    assert np.allclose(values, moved)
    # Mutation (D7 option 3): clipping first ties the rows below the bound and moves it.
    clipped, _ = calibrate(np.maximum(raw, 0.006), a, np.ones(n), 2)
    assert not np.allclose(values, clipped)


# ---------------------------------------------------------------------------------------------
# U3, U10, U11: ATT/ATC, storage, and the shape


def test_u3_binary_att_is_the_reference_arms_calibration() -> None:
    rng = np.random.default_rng(3)
    n = 1500
    g1 = rng.uniform(0.05, 0.95, n)
    a = (rng.uniform(size=n) < g1).astype(float)
    matrix = np.column_stack([1 - g1, g1])
    shape = np.clip(matrix, 0.025, 0.975)
    columns = a.astype(int)
    odds = pair_odds(matrix, shape, 0, 1, columns, np.ones(n), 5)
    _, ids = calibrate(1 - g1, 1 - a, np.ones(n), 5)
    g0 = level_rescaled(shape[:, 0], 1 - a, np.ones(n), ids)
    control = a == 0.0
    assert np.allclose(odds[control], 1 / np.minimum(g0[control], _BELOW_ONE) - 1)
    # ATT balance: the control odds sum to the treated mass on every level set whose shared
    # rescaling stays below one (above it a row's weight is held at one).
    checked = 0
    for level in np.unique(ids):
        rows = ids == level
        if np.max(g0[rows]) >= 1.0:
            continue
        checked += 1
        assert np.sum(odds[rows & control]) == pytest.approx(np.sum(rows & ~control), rel=1e-9)
    assert checked >= 3


def test_u3_three_arm_att_balances_pairwise_where_the_binary_identity_does_not() -> None:
    rng = np.random.default_rng(31)
    n = 3000
    raw = rng.dirichlet([2.0, 1.0, 1.0], size=n)
    arm = np.array([rng.choice(3, p=p) for p in raw])
    shape = raw
    odds = pair_odds(raw, shape, 0, 1, arm, np.ones(n), 5)  # ATT of arm 1 against reference 0
    pair = (arm == 0) | (arm == 1)
    share = raw[pair, 0] / (raw[pair, 0] + raw[pair, 1])
    _, ids = calibrate(share, (arm[pair] == 0).astype(float), np.ones(pair.sum()), 5)
    pair_rows = np.flatnonzero(pair)
    rescaled = level_rescaled(share, (arm[pair] == 0).astype(float), np.ones(pair.sum()), ids)
    checked = 0
    for level in np.unique(ids):
        if np.max(rescaled[ids == level]) >= 1.0:
            continue
        checked += 1
        rows = pair_rows[ids == level]
        assert np.sum(odds[rows][arm[rows] == 0]) == pytest.approx(np.sum(arm[rows] == 1))
    assert checked >= 3
    # The binary identity, the reference arm's own calibration over all rows, does not balance.
    _, own_ids = calibrate(raw[:, 0], (arm == 0).astype(float), np.ones(n), 5)
    binary = 1 / level_rescaled(raw[:, 0], (arm == 0).astype(float), np.ones(n), own_ids) - 1
    worst = 0.0
    for level in np.unique(ids):
        rows = pair_rows[ids == level]
        treated = np.sum(arm[rows] == 1)
        if treated == 0:
            continue
        worst = max(worst, abs(np.sum(binary[rows][arm[rows] == 0]) - treated) / treated)
    assert worst > 0.1


def test_u3_a_numeric_bound_truncates_the_share() -> None:
    rng = np.random.default_rng(32)
    n = 2000
    g1 = rng.uniform(0.01, 0.99, n)
    a = (rng.uniform(size=n) < g1).astype(float)
    matrix = np.column_stack([1 - g1, g1])
    free = pair_odds(matrix, matrix, 0, 1, a.astype(int), np.ones(n), 1)
    held = pair_odds(matrix, matrix, 0, 1, a.astype(int), np.ones(n), 1, bounds=(0.1, 0.9))
    assert free.max() > 9.0
    assert held.max() <= 9.0 + 1e-9


def test_u10_each_arm_reads_its_own_calibration() -> None:
    g, y, w = _draw(1200, 10)
    matrix = np.column_stack([1 - g, g])
    mechanism = variance_mechanism(matrix, matrix, matrix, y.astype(int), w, 0, 5, auto_bound=0.01)
    for j, indicator in ((0, 1 - y), (1, y)):
        _, ids = calibrate(matrix[:, j], indicator, w, 5)
        expected = np.minimum(level_rescaled(matrix[:, j], indicator, w, ids), _BELOW_ONE)
        assert np.allclose(mechanism.mean[:, j], expected)
    # Off the simplex: the two arms' calibrations need not sum to one.
    assert np.max(np.abs(mechanism.mean.sum(axis=1) - 1.0)) > 1e-3


def test_u11_shape_kept_inside_a_level_set() -> None:
    rng = np.random.default_rng(11)
    n = 3000
    g = rng.uniform(0.05, 0.3, n)
    a = (rng.uniform(size=n) < 0.15).astype(float)  # the fit ranks nothing: one level set
    w = np.ones(n)
    values, ids = calibrate(g, a, w, 5)
    shaped = level_rescaled(g, a, w, ids)
    treated = np.flatnonzero(a == 1.0)
    for level in np.unique(ids[treated]):
        rows = treated[ids[treated] == level]
        if rows.size < 2:
            continue
        assert np.allclose(shaped[rows] / shaped[rows[0]], g[rows] / g[rows[0]], rtol=1e-12)
    assert _balance(shaped, a, w, ids) < 1e-10
    # Mutation: the flat isotonic weight drops the shape.
    rows = treated[ids[treated] == ids[treated][0]]
    assert not np.allclose(values[rows] / values[rows[0]], g[rows] / g[rows[0]])
    # Mutation: the raw 1 / g, unscaled, keeps the shape but does not balance.
    assert _balance(g, a, w, ids) > 0.05


# ---------------------------------------------------------------------------------------------
# U8, U9 and the report: a fit


def _frame(n: int = 1500, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    v = (rng.uniform(size=n) < 0.6).astype(float)
    g = np.where(v == 0, 0.03, 0.5)
    a = (rng.uniform(size=n) < g).astype(float)
    y = w[:, 0] + a + rng.normal(size=n)
    frame = pd.DataFrame({"w0": w[:, 0], "w1": w[:, 1], "v": v, "A": a, "Y": y})
    frame["g1"], frame["g0"] = g, 1 - g
    return frame


def _result(frame: pd.DataFrame, *, known: bool = False, strata=None, **options):
    est = TMLE(
        **{
            "outcome_learner": LinearRegression(),
            "treatment_learner": LogisticRegression(C=0.05),
            "cross_fit": False,
            "estimands": ("ate", "att", "ey1"),
            "q_bounds": (-10.0, 10.0),
            **options,
        }
    )
    extra: dict = {"treatment_probabilities": {1: "g1", 0: "g0"}} if known else {}
    if strata is not None:
        extra["strata"] = strata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est.fit(
            frame, outcome="Y", treatment="A", covariates=["w0", "w1", "v"], **extra
        ).single()


def test_u9_the_estimate_does_not_move_and_the_curve_does() -> None:
    frame = _frame()
    on = _result(frame)
    off = _result(frame, calibrate_propensity=False)
    for name in ("ate", "att", "ey1"):
        assert on.estimates[name].psi == pytest.approx(off.estimates[name].psi, abs=1e-12)
    assert on.estimates["ey1"].std_error > off.estimates["ey1"].std_error * 1.05
    columns = on.to_frame().columns
    assert "propensity_calibration_shift" in columns
    assert "propensity_calibration_shift" not in off.to_frame().columns
    shift = on.estimates["ey1"].propensity_calibration
    assert shift is not None and shift.shift > 1.0


def test_u8_a_declared_mechanism_is_read_unchanged() -> None:
    frame = _frame()
    on = _result(frame, known=True)
    off = _result(frame, known=True, calibrate_propensity=False)
    for name in ("ate", "att", "ey1"):
        assert on.estimates[name].propensity_calibration is None
        assert on.estimates[name].std_error == pytest.approx(off.estimates[name].std_error)


def test_the_arm_counts_read_the_calibrated_weights() -> None:
    frame = _frame()
    on = _result(frame).to_frame().set_index("estimand")
    off = _result(frame, calibrate_propensity=False).to_frame().set_index("estimand")
    # The sparse region's few treated rows carry most of the calibrated weight.
    assert on.loc["ey1", "arm_count"] < off.loc["ey1", "arm_count"]


def test_u9_a_bootstrap_interval_does_not_move() -> None:
    frame = _frame(n=600)
    on = _result(frame, n_bootstrap=20, random_state=3)
    off = _result(frame, n_bootstrap=20, random_state=3, calibrate_propensity=False)
    for name in ("ate", "ey1"):
        boot_on, boot_off = on.estimates[name].bootstrap, off.estimates[name].bootstrap
        assert boot_on is not None and boot_off is not None
        assert boot_on.ci == pytest.approx(boot_off.ci, abs=1e-12)
        assert boot_on.std_error == pytest.approx(boot_off.std_error, abs=1e-12)


def test_the_calibrated_curve_keeps_the_fitted_curves_mean() -> None:
    """Fold targeting leaves each fold's curve mean on the curve; calibration keeps it."""
    frame = _frame()
    options = {"cross_fit": True, "n_folds": 3, "targeting_scheme": "fold", "random_state": 1}
    on, off = _result(frame, **options), _result(frame, calibrate_propensity=False, **options)
    folds = [record.index for record in off.fluctuations["mean"].folds]
    assert len(folds) == 3
    for name in ("ate", "ey1"):
        curve_on = np.asarray(on.estimates[name].influence_curve)
        curve_off = np.asarray(off.estimates[name].influence_curve)
        means_off = [curve_off[index].mean() for index in folds]
        for index, mean in zip(folds, means_off, strict=True):
            assert curve_on[index].mean() == pytest.approx(mean, abs=1e-12)
        # Witness: the fixture's fold means are not zero, so centring would fail here.
        assert max(abs(mean) for mean in means_off) > 1e-6
        assert not np.allclose(curve_on, curve_off)


def test_the_raw_variance_is_outside_the_rows() -> None:
    frame = _frame()
    assert "raw_propensity_variance" not in _result(frame).config.support_key.qualifiers
    off = _result(frame, calibrate_propensity=False)
    assert "raw_propensity_variance" in off.config.support_key.qualifiers


def test_the_shift_follows_the_weights_and_spares_zero_weight_rows() -> None:
    """A weighted fit with zero-weight rows: the shift is ``w`` times a constant.

    A constant shift would keep the curve's mean too, but would put a value on the rows a
    design gives no weight; the witness is that the calibrated curve moved at all.
    """
    frame = _frame(n=1200, seed=4)
    rng = np.random.default_rng(5)
    frame["wt"] = rng.choice([0.0, 0.5, 2.0], size=len(frame), p=[0.2, 0.4, 0.4])

    def fit(**options):
        est = TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(C=0.05),
            cross_fit=False,
            estimands=("ate", "ey1"),
            q_bounds=(-10.0, 10.0),
            **options,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return est.fit(
                frame, outcome="Y", treatment="A", covariates=["w0", "w1", "v"], weights="wt"
            ).single()

    on, off = fit(), fit(calibrate_propensity=False)
    zero = frame["wt"].to_numpy() == 0.0
    for name in ("ate", "ey1"):
        curve_on = np.asarray(on.estimates[name].influence_curve)
        curve_off = np.asarray(off.estimates[name].influence_curve)
        assert curve_on.shape == curve_off.shape == (len(frame),)
        assert curve_off[zero] == pytest.approx(0.0, abs=1e-12)
        assert curve_on[zero] == pytest.approx(0.0, abs=1e-12)
        assert curve_on.mean() == pytest.approx(curve_off.mean(), abs=1e-12)
        assert np.max(np.abs(curve_on - curve_off)) > 1e-3


def test_a_stratified_fit_balances_inside_every_stratum() -> None:
    """Each stratum is calibrated on its own rows, so its level sets balance inside it.

    The witness is the pooled calibration of the same draw, whose level sets cross strata: one
    stratum's arm rows then miss balance by far more than rounding.
    """
    rng = np.random.default_rng(11)
    n = 4000
    stratum = (rng.uniform(size=n) < 0.5).astype(int)
    true = np.where(stratum == 1, 0.30, 0.05) * rng.uniform(0.6, 1.4, size=n)
    a = (rng.uniform(size=n) < true).astype(int)
    # A fit that ignores the stratum: one shrunk level for both, so the strata interleave.
    fitted = np.clip(0.17 + 0.02 * rng.normal(size=n), 0.01, 0.99)
    raw = np.column_stack([1 - fitted, fitted])
    w = np.ones(n)

    def mechanism(strata):
        return variance_mechanism(raw, raw, raw, a, w, 0, 5, auto_bound=0.01, strata=strata).mean[
            :, 1
        ]

    def gap(g, code):
        rows = stratum == code
        return abs(np.sum(a[rows] / g[rows]) - rows.sum()) / rows.sum()

    within = mechanism(stratum)
    pooled = mechanism(None)
    for code in (0, 1):
        assert gap(within, code) < 1e-9
    assert max(gap(pooled, code) for code in (0, 1)) > 0.2


def test_a_three_arm_att_reads_the_pair_odds_of_the_fit() -> None:
    """End to end: the stored ATT mechanism's ratios are :func:`pair_odds` of the fit.

    Rebuilt by hand from the draw's fitted mechanism at the fit's bounds, for both arms against
    the reference, on the reference rows (ATT) and on each arm's rows (ATC).
    """
    rng = np.random.default_rng(21)
    n = 2400
    x = rng.normal(size=(n, 2))
    logits = np.column_stack([np.zeros(n), 0.8 * x[:, 0] - 1.5, -0.8 * x[:, 1] - 2.0])
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    a = np.array([rng.choice(3, p=row) for row in p])
    y = x[:, 0] + 0.5 * a + rng.normal(size=n)
    frame = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "A": a.astype(float), "Y": y})
    est = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(C=0.05, max_iter=500),
        cross_fit=False,
        estimands=("att", "atc"),
        q_bounds=(-10.0, 10.0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = est.fit(frame, outcome="Y", treatment="A", covariates=["x0", "x1"]).single()
    stored = result.fluctuations["att"].variance_mechanism
    assert stored is not None
    prop = result.repeats[0].nuisance.propensity
    shape = prop.bounded(result.config.g_bounds_conditional)
    columns = prop.columns_for(result.data.treatment)
    reference = prop.column_for(0.0)
    weights = np.asarray(result.data.weights, dtype=float)
    raw = np.asarray(prop.values, dtype=float)
    # Reconstruct the minimum from the fitted inputs before reading stored odds.
    # The diagnostic independently screens the partitions and audits both fixed
    # mechanisms at every reference. Neither truth field enters the guard.
    inputs = Inputs(
        raw,
        prop.bounded(result.config.g_bounds),
        shape,
        columns,
        weights,
        reference,
        {"auto_bound": result.config.g_bounds[0], "mean_bounds": None, "conditional_bounds": None},
    )
    undefined = any(
        np.any(raw[(columns == a) | (columns == b)][:, [a, b]].sum(axis=1) == 0)
        for a, b in itertools.combinations(range(3), 2)
    )
    k_min = PROPENSITY_CALIBRATION_MIN_TREATED
    if not undefined:
        truth = p[:, np.asarray(prop.arms, dtype=int)]
        blocks = {key: values for key, *values in inputs.components(k_min, truth, truth)}
        if guard(blocks, inputs.compare()) is None:
            k_min = 160
    on_reference = columns == reference
    for arm in (1.0, 2.0):
        j = prop.column_for(arm)
        att = pair_odds(raw, shape, reference, j, columns, weights, k_min)
        ratio = stored.conditional[on_reference, j] / stored.conditional[on_reference, reference]
        assert ratio == pytest.approx(att[on_reference], rel=1e-10)
        atc = pair_odds(raw, shape, j, reference, columns, weights, k_min)
        on_arm = columns == j
        ratio = stored.conditional[on_arm, reference] / stored.conditional[on_arm, j]
        assert ratio == pytest.approx(atc[on_arm], rel=1e-10)
        # Witness: calibration moved the odds off the fit's own.
        fitted = shape[on_reference, j] / shape[on_reference, reference]
        assert np.max(np.abs(att[on_reference] / fitted - 1.0)) > 1e-2


def test_a_stratified_fit_stores_a_mechanism_balanced_in_each_stratum() -> None:
    """End to end: a fit with ``strata=`` calibrates each stratum on its own rows.

    The propensity learner reads ``w0`` and ``w1`` only, so its ranks ignore ``v`` and the strata
    interleave; the pooled calibration of the same draw is the witness that misses balance
    inside a stratum.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    frame = _frame(n=2000, seed=13)
    without_v = Pipeline(
        [
            ("w", ColumnTransformer([("w", "passthrough", [0, 1])], remainder="drop")),
            ("m", LogisticRegression()),
        ]
    )
    est = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=without_v,
        cross_fit=False,
        estimands=("ate", "ey1"),
        q_bounds=(-10.0, 10.0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = est.fit(
            frame, outcome="Y", treatment="A", covariates=["w0", "w1", "v"], strata=["v"]
        ).single()
    stored = result.fluctuations["mean"].variance_mechanism
    assert stored is not None
    prop = result.repeats[0].nuisance.propensity
    columns = prop.columns_for(result.data.treatment)
    raw = np.asarray(prop.values, dtype=float)
    shape = prop.bounded(result.config.g_bounds)
    strata = np.asarray(result.data.strata)
    a = (columns == prop.column_for(1.0)).astype(float)
    pooled = variance_mechanism(
        raw,
        shape,
        prop.bounded(result.config.g_bounds_conditional),
        columns,
        np.ones(len(frame)),
        prop.column_for(0.0),
        PROPENSITY_CALIBRATION_MIN_TREATED,
        auto_bound=0.01,
    )
    j = prop.column_for(1.0)

    def gap(g: np.ndarray, code: int) -> float:
        rows = strata == code
        return abs(float(np.sum(a[rows] / g[rows, j])) - rows.sum()) / rows.sum()

    for code in np.unique(strata):
        assert gap(stored.mean, code) < 1e-9
    assert max(gap(pooled.mean, code) for code in np.unique(strata)) > 0.05


def test_an_auto_fit_does_not_clip_the_calibrated_propensity() -> None:
    """The fit passes ``"auto"`` through as "do not clip", and a numeric bound as a clip.

    About 22 of the 5,600 rows of the sparse group are treated (0.004), and ``"auto"`` bounds
    the fitted propensity at 0.0062 at this size, so the calibrated one lies under the bound.
    """
    rng = np.random.default_rng(4)
    n = 8000
    v = (np.arange(n) >= 0.7 * n).astype(float)
    a = (rng.uniform(size=n) < np.where(v == 0, 0.004, 0.5)).astype(float)
    w = rng.normal(size=(n, 2))
    y = w[:, 0] + a + rng.normal(size=n)
    frame = pd.DataFrame({"w0": w[:, 0], "w1": w[:, 1], "v": v, "A": a, "Y": y})
    auto = _result(frame)
    bounds = auto.config.g_bounds
    numeric = _result(frame, g_bounds=bounds)
    free = auto.fluctuations["mean"].variance_mechanism
    clipped = numeric.fluctuations["mean"].variance_mechanism
    assert free is not None and clipped is not None
    assert free.mean.min() < 0.8 * bounds[0]
    assert clipped.mean.min() >= bounds[0]
    # Both target at the same bounds, so only the curve differs.
    assert auto["ey1"].psi == numeric["ey1"].psi
    assert auto["ey1"].std_error > 1.05 * numeric["ey1"].std_error


def _record(estimate):
    assert estimate.propensity_calibration is not None, estimate.name
    return estimate.propensity_calibration


def test_a_stratum_estimate_records_its_own_calibration_shift() -> None:
    frame = _frame()
    options = {"cross_fit": True, "n_folds": 3, "random_state": 1}
    on, off = (
        _result(frame, strata=["v"], calibrate_propensity=calibrated, **options)
        for calibrated in (True, False)
    )
    shifts = {}
    for name in ("ey1", "ey1[v=0.0]", "ey1[v=1.0]"):
        # The shift is the plug-in variance over the one at the fitted propensity, so it is the
        # variance ratio of the two fits with each one's leverage factor divided out.
        ratio = on[name].variance / on[name].leverage.multiplier
        ratio /= off[name].variance / off[name].leverage.multiplier
        shifts[name] = _record(on[name]).shift
        assert shifts[name] == pytest.approx(ratio, rel=1e-9), name
        assert off[name].propensity_calibration is None, name
    assert abs(shifts["ey1[v=0.0]"] - shifts["ey1[v=1.0]"]) > 0.01
    assert "propensity_calibration_shift" in on["ey1[v=0.0]"].to_dict()


def test_a_repeated_fit_records_the_median_shift_and_the_largest_weight() -> None:
    result = _result(_frame(), cross_fit=True, n_folds=3, repeats=3, random_state=1)
    for name in ("ate", "att", "ey1"):
        parts = [_record(draw[name]) for draw in [r.estimates for r in result.repeats]]
        assert len({part.shift for part in parts}) == 3
        assert _record(result[name]).shift == np.median([part.shift for part in parts])
        largest = max(part.max_weight_ratio for part in parts)
        assert _record(result[name]).max_weight_ratio == largest


#: Every route of a DR-TMLE fit that a point TMLE of the same shape calibrates.
_DR_ROUTES: dict[str, dict] = {
    "in_sample": {},
    "foldwise": {"cross_fit": True, "n_folds": 3},
    "pooled": {"cross_fit": True, "n_folds": 3, "reduced_crossfit": "pooled"},
    "repeated": {"cross_fit": True, "n_folds": 3, "repeats": 3},
    "clustered": {"id": "cluster"},
    "stratified": {"strata": ["v"]},
}


@pytest.mark.parametrize("route", _DR_ROUTES)
def test_a_dr_tmle_never_calibrates(route: str) -> None:
    """The correction ``D*_Q`` already repairs the mechanism's level, so calibrating the main term
    would repair it twice. A point TMLE of the same route is the witness that the calibration
    would otherwise act. ``tests/unit/test_influence_gateaux_drtmle.py`` holds the curve itself."""
    frame = _frame(n=900)
    frame["cluster"] = np.arange(len(frame)) // 3
    options = dict(_DR_ROUTES[route])
    extra = {key: options.pop(key) for key in ("id", "strata") if key in options}

    def fit(engine, **more):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (
                engine(
                    outcome_learner=LinearRegression(),
                    treatment_learner=LogisticRegression(C=0.05),
                    estimands=("ate", "ey1", "ey0"),
                    q_bounds=(-10.0, 10.0),
                    random_state=0,
                    **{"cross_fit": False, **options, **more},
                )
                .fit(frame, outcome="Y", treatment="A", covariates=["w0", "w1", "v"], **extra)
                .single()
            )

    default, off = fit(DRTMLE), fit(DRTMLE, calibrate_propensity=False)
    assert default.config.support_key.qualifiers == off.config.support_key.qualifiers
    for name, estimate in default.estimates.items():
        assert estimate.propensity_calibration is None, name
        assert estimate.std_error == off.estimates[name].std_error, name
        assert estimate.leverage == off.estimates[name].leverage, name
        assert estimate.leverage is not None, name
    for draw in default.repeats:
        for fluctuation in draw.fluctuations.values():
            assert fluctuation.variance_mechanism is None
    options.pop("reduced_crossfit", None)
    assert fit(TMLE).estimates["ey1"].propensity_calibration is not None


@pytest.mark.parametrize("value", ["no", None, 0, 1])
def test_the_switch_takes_a_bool_only(value) -> None:
    with pytest.raises(MethodConfigurationError, match="calibrate_propensity must be True or"):
        TMLE(calibrate_propensity=value)


def test_guarded_pooling_caps_only_after_rescaling_and_aligns_to_the_raw_score():
    from cleverly.targets.base import aligned

    arm = np.repeat([1, 0, 1, 0], [20, 180, 180, 20])
    score = np.repeat([0.06, 0.94], 200)
    raw = np.column_stack([1 - score, score])
    w = np.ones(400)

    def selected(bounds):
        return variance_mechanism(
            raw,
            raw,
            raw,
            arm,
            w,
            0,
            20,
            guard=True,
            auto_bound=0.01,
            mean_bounds=bounds,
            conditional_bounds=bounds,
        )

    # Both choices remain sparse. The high group exceeds one before either cap.
    scaled = score * ((20 / 0.06 + 180 / 0.94) / 400)
    assert scaled[0] < 0.1 and scaled[-1] > 1
    for bounds, cap in [(None, np.nextafter(1.0, 0.0)), ((0.06, 0.94), 0.94)]:
        result = selected(bounds)
        assert result.mean[-1, 1] == cap
        np.testing.assert_allclose(
            result.mean[:, 1], np.minimum(scaled, cap), atol=1e-10, rtol=1e-9
        )
        own = arm == 1
        odds = result.conditional[own, 0] / result.conditional[own, 1]
        np.testing.assert_allclose(
            odds, 1 / np.minimum(scaled[own], cap) - 1, atol=1e-10, rtol=1e-9
        )
        residual = np.where(score < 0.5, 1.0, -1.0)
        original = arm * residual / score
        calibrated = arm * residual / result.mean[:, 1]
        assert abs(original.mean()) > 0.1
        assert abs(calibrated.mean() - original.mean()) > 0.1
        assert aligned(calibrated, original, w).mean() == pytest.approx(original.mean(), rel=1e-9)
