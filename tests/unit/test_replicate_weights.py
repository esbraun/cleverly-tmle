"""Replicate-weight designs (roadmap X2): the operator, the data layer, both routes, refusals.

Each identity is checked against a hand computation on its own construction, and each
mutation control replaces the named piece with a plausible wrong one and asserts that the
identity then breaks by more than :data:`MUTATION_FLOOR` relative.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import hadamard
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

import cleverly
from cleverly import ReplicateDesign
from cleverly._inference_status import (
    NO_REPLICATE_T_BANDS,
    REPLICATE_DF_FLOOR,
    REPLICATE_REFIT_FLOOR_STATUS,
    REPLICATE_REFIT_STATUS,
)
from cleverly._support import (
    ADAPTIVE_NUISANCE,
    IN_SAMPLE_ADAPTIVE,
    REPLICATE_BELOW_FLOOR_REASON,
    _adaptive_qualifiers,
    unbalanced_psu_folds,
)
from cleverly.data import CausalData
from cleverly.data import replicates as replicates_module
from cleverly.data.replicates import (
    REPEATED_ROWS_REFUSAL,
    replicate_df,
    resolve_replicates,
)
from cleverly.estimators import TMLE
from cleverly.estimators.drtmle import DRTMLE
from cleverly.exceptions import CapabilityError, MethodConfigurationError, Refusal, RefusalReason
from cleverly.inference import replicate as replicate_module
from cleverly.inference.cluster import influence_variance
from cleverly.inference.influence import make_estimate
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.inference.replicate import (
    BOOTSTRAP_REFUSAL,
    CROSS_FIT_REFIT_REFUSAL,
    FOLD_EVALUATION_REFUSAL,
    REFIT_SPLIT_ALTERNATIVE,
    REFIT_WITHOUT_REPLICATES_REFUSAL,
    centring_bound,
    estimate_df,
    jackknife_beside_replicates,
    refit_estimates,
    replicate_band_units,
    replicate_centring_warning,
    replicate_covariance,
    replicate_variance,
    uncentred_estimates,
)
from cleverly.inference.results import (
    estimate_covariance,
    inference_status,
    leverage_scaled,
    linear_functional,
    median_covariance,
    reported_status,
)
from cleverly.learners.crossfit import Folds, psu_balanced_folds

MUTATION_FLOOR = 1e-6

pytestmark = pytest.mark.filterwarnings("ignore")


# ---- constructions ---------------------------------------------------------------------------


def _design(R: int, type: str, **kwargs: Any) -> ReplicateDesign:
    return ReplicateDesign(columns=tuple(f"r{j}" for j in range(R)), type=type, **kwargs)


def _resolve(
    multipliers: np.ndarray,
    type: str,
    *,
    cluster: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    **kwargs: Any,
) -> Any:
    """Resolve multiplier columns (``combined=False``) against unit or given weights."""
    m = np.asarray(multipliers, dtype=float)
    if strata is not None:
        kwargs["strata"] = "st"
    design = _design(m.shape[1], type, combined=False, **kwargs)
    return resolve_replicates(
        m,
        np.ones(m.shape[0]) if weights is None else weights,
        design,
        None if cluster is None else np.asarray(cluster, dtype=np.int64),
        strata,
    )


def _paired(L: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``L`` strata of 2 PSUs with unequal sizes, and a mean-zero curve with stratum means."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, 6, size=2 * L)
    psu = np.repeat(np.arange(2 * L), sizes)
    stratum = psu // 2
    curve = rng.normal(size=psu.size) + np.linspace(-1.0, 1.0, L)[stratum]
    return psu, stratum, curve - curve.mean()


def _paired_truth(psu: np.ndarray, curve: np.ndarray) -> float:
    """Kolenikov's (1) and Karim's (3): the sum over strata of squared PSU-total differences."""
    totals = np.bincount(psu, weights=curve)
    return float(np.sum((totals[0::2] - totals[1::2]) ** 2) / curve.size**2)


def _brr(psu: np.ndarray, stratum: np.ndarray, L: int, low: float = 0.0) -> np.ndarray:
    """BRR (``low=0``) or Fay (``low=rho``) multipliers on columns 2..L+1 of a Hadamard matrix."""
    size = 1
    while size < L + 1:
        size *= 2
    H = hadamard(max(size, 4))[:, 1 : L + 1]
    first = (psu % 2 == 0)[:, None]
    up = first == (H[:, stratum].T > 0)
    return np.where(up, 2.0 - low, low)


def _jkn(psu: np.ndarray, stratum: np.ndarray) -> np.ndarray:
    """One deletion per PSU; the other PSUs of its stratum are scaled by n_h / (n_h - 1)."""
    groups = np.unique(psu)
    columns = []
    for g in groups:
        h = stratum[psu == g][0]
        n_h = np.unique(psu[stratum == h]).size
        column = np.ones(psu.size)
        column[stratum == h] = n_h / (n_h - 1)
        column[psu == g] = 0.0
        columns.append(column)
    return np.column_stack(columns)


def _jk1(psu: np.ndarray) -> np.ndarray:
    J = np.unique(psu).size
    return np.column_stack([np.where(psu == g, 0.0, J / (J - 1)) for g in range(J)])


def _point_frame(J: int = 7, per: int = 30, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    psu = np.repeat(np.arange(J), per)
    w1 = rng.normal(size=psu.size) + rng.normal(size=J)[psu]
    a = rng.binomial(1, expit(0.4 * w1))
    y = rng.binomial(1, expit(-0.2 + 0.6 * a + 0.5 * w1))
    wt = rng.uniform(1.0, 3.0, psu.size)
    frame = pd.DataFrame({"y": y, "a": a, "w1": w1, "wt": wt, "psu": psu, "st": 0})
    for g, column in enumerate(_jk1(psu).T):
        frame[f"jk{g}"] = wt * column
    return frame


def _jk1_design(J: int, **kwargs: Any) -> ReplicateDesign:
    return ReplicateDesign(columns=tuple(f"jk{g}" for g in range(J)), type="JK1", **kwargs)


def _brr_frame(L: int = 16, per: int = 10, seed: int = 0) -> tuple[pd.DataFrame, ReplicateDesign]:
    rng = np.random.default_rng(seed)
    psu = np.repeat(np.arange(2 * L), per)
    stratum = psu // 2
    w1 = rng.normal(size=psu.size)
    a = rng.binomial(1, expit(0.5 * w1))
    y = rng.binomial(1, expit(-0.2 + 0.7 * a + 0.6 * w1))
    wt = rng.uniform(1.0, 3.0, psu.size)
    frame = pd.DataFrame({"y": y, "a": a, "w1": w1, "wt": wt, "psu": psu, "st": stratum})
    multipliers = _brr(psu, stratum, L)
    names = []
    for r, column in enumerate(multipliers.T):
        frame[f"brr{r}"] = wt * column
        names.append(f"brr{r}")
    return frame, ReplicateDesign(columns=tuple(names), type="BRR")


def _tmle(**kwargs: Any) -> TMLE:
    kwargs.setdefault("cross_fit", False)
    return TMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        random_state=0,
        **kwargs,
    )


def _data(frame: pd.DataFrame, **kwargs: Any) -> CausalData:
    return CausalData.from_frame(
        frame, outcome="y", treatment="a", covariates=["w1"], weights="wt", **kwargs
    )


def _fit(estimator: TMLE, data: CausalData) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data).single()


def _multiplier(estimate: Any) -> float:
    """The arm leverage factor (X151-F5) the estimate's stored variance carries, or 1."""
    record = estimate.leverage
    return 1.0 if record is None or not record.scales_variance else record.multiplier


def _relative(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), np.finfo(float).tiny)


# ---- T1: the constants -----------------------------------------------------------------------


def _hand(m: np.ndarray, curve: np.ndarray, scale: float, rscales: np.ndarray, mse: bool) -> float:
    t = (m * curve[:, None]).mean(axis=0)
    centre = curve.mean() if mse else t[rscales > 0].mean()
    return float(scale * np.sum(rscales * (t - centre) ** 2))


_CURVE6 = np.array([0.7, -1.1, 0.4, 2.0, -0.3, -0.9])


def _t1_cluster(kind: str) -> np.ndarray:
    """One group per row, except JK1's sixth row, which shares the second row's PSU."""
    return np.array([0, 1, 2, 3, 4, 1]) if kind == "JK1" else np.arange(6)


_T1_CASES = {
    "BRR": (
        np.array(
            [
                [2, 0, 2, 0, 2],
                [0, 2, 0, 2, 0],
                [2, 2, 0, 0, 2],
                [0, 0, 2, 2, 0],
                [2, 0, 0, 2, 2],
                [0, 2, 2, 0, 0],
            ],
            dtype=float,
        ),
        {"degf": 3},
        lambda R: (1.0 / R, np.ones(R)),
    ),
    "Fay": (
        np.array(
            [
                [1.5, 0.5, 1.5, 0.5, 1.5],
                [0.5, 1.5, 0.5, 1.5, 0.5],
                [1.5, 1.5, 0.5, 0.5, 1.5],
                [0.5, 0.5, 1.5, 1.5, 0.5],
                [1.5, 0.5, 0.5, 1.5, 1.5],
                [0.5, 1.5, 1.5, 0.5, 0.5],
            ]
        ),
        {"rho": 0.5, "degf": 3},
        lambda R: (1.0 / (R * 0.25), np.ones(R)),
    ),
    "JK1": (
        np.array(
            [
                [0, 1.2, 1.2, 1.2, 1.2],
                [1.2, 0, 1.2, 1.2, 1.2],
                [1.2, 1.2, 0, 1.2, 1.2],
                [1.2, 1.2, 1.2, 0, 1.2],
                [1.2, 1.2, 1.2, 1.2, 0],
                [1.2, 0, 1.2, 1.2, 1.2],
            ]
        ),
        {},
        lambda R: ((R - 1) / R, np.ones(R)),
    ),
    "JKn": (
        np.array(
            [
                [0, 2, 1, 1, 1],
                [2, 0, 1, 1, 1],
                [1, 1, 0, 2, 1],
                [1, 1, 2, 0, 1],
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 2],
            ],
            dtype=float,
        ),
        {"rscales": (0.5, 0.5, 0.5, 0.5, 0.0), "degf": 3},
        lambda R: (1.0, np.array([0.5, 0.5, 0.5, 0.5, 0.0])),
    ),
    "bootstrap": (
        np.array(
            [
                [2, 0, 1, 3, 0],
                [0, 2, 1, 0, 2],
                [1, 1, 0, 2, 1],
                [3, 1, 2, 1, 0],
                [0, 3, 1, 1, 2],
                [1, 1, 2, 1, 1],
            ],
            dtype=float,
        ),
        {"degf": 3, "bootstrap_average": 2},
        lambda R: (2.0 / (R - 1), np.ones(R)),
    ),
    "other": (
        np.array(
            [
                [0.4, 1.3, 0.9, 1.6, 1.1],
                [1.7, 0.6, 1.2, 0.8, 0.9],
                [1.1, 0.9, 1.5, 0.7, 1.3],
                [0.8, 1.4, 0.6, 1.2, 0.7],
                [1.3, 0.8, 1.1, 0.9, 1.6],
                [0.9, 1.2, 0.8, 1.5, 0.6],
            ]
        ),
        {"scale": 0.3, "rscales": (1.0, 2.0, 0.5, 1.0, 0.0), "degf": 4},
        lambda R: (0.3, np.array([1.0, 2.0, 0.5, 1.0, 0.0])),
    ),
}


@pytest.mark.parametrize("mse", [True, False])
@pytest.mark.parametrize("kind", list(_T1_CASES))
def test_t1_each_type_reads_its_constants(kind: str, mse: bool) -> None:
    m, extra, constants = _T1_CASES[kind]
    rw = _resolve(m, kind, cluster=_t1_cluster(kind), mse=mse, **extra)
    scale, rscales = constants(m.shape[1])
    expected = _hand(m, _CURVE6, scale, rscales, mse)
    assert replicate_variance(_CURVE6, rw) == pytest.approx(expected, rel=1e-12)
    assert expected > 0.0


def test_t1_the_bootstrap_centres_at_the_replicate_mean_by_default() -> None:
    m, extra, _ = _T1_CASES["bootstrap"]
    rw = _resolve(m, "bootstrap", cluster=np.arange(6), **extra)
    assert rw.mse is False
    assert _design(5, "BRR").resolved_mse is True


_T1_MUTATIONS = {
    "Fay without (1 - rho)^-2": ("Fay", lambda s, rw: s * 0.25),
    "JK1 scale 1": ("JK1", lambda s, rw: s * rw.n_replicates / (rw.n_replicates - 1)),
    "bootstrap 1/R": ("bootstrap", lambda s, rw: s * (rw.n_replicates - 1) / rw.n_replicates),
}


@pytest.mark.parametrize("name", list(_T1_MUTATIONS))
def test_t1_mutation_of_a_constant_breaks_the_hand_value(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    kind, wrong = _T1_MUTATIONS[name]
    m, extra, constants = _T1_CASES[kind]
    original = replicates_module._constants

    def mutated(design: ReplicateDesign, R: int) -> Any:
        scale, rscales = original(design, R)
        return wrong(scale, type("RW", (), {"n_replicates": R})), rscales

    monkeypatch.setattr(replicates_module, "_constants", mutated)
    rw = _resolve(m, kind, cluster=_t1_cluster(kind), **extra)
    scale, rscales = constants(m.shape[1])
    expected = _hand(m, _CURVE6, scale, rscales, rw.mse)
    assert _relative(replicate_variance(_CURVE6, rw), expected) > MUTATION_FLOOR


def test_t1_mutation_non_mse_centre_over_every_replicate(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one rscale of 0 the centre must skip that replicate."""
    m, extra, constants = _T1_CASES["JKn"]
    monkeypatch.setattr(
        replicate_module, "_centre", lambda values, full, rw: values - values.mean(axis=0)
    )
    rw = _resolve(m, "JKn", cluster=np.arange(6), mse=False, **extra)
    scale, rscales = constants(m.shape[1])
    expected = _hand(m, _CURVE6, scale, rscales, False)
    assert _relative(replicate_variance(_CURVE6, rw), expected) > MUTATION_FLOOR


# ---- T2: the linear identity -----------------------------------------------------------------


def _t2_variances(psu: np.ndarray, stratum: np.ndarray, curve: np.ndarray) -> dict[str, float]:
    L = int(stratum.max()) + 1
    return {
        "BRR": replicate_variance(curve, _resolve(_brr(psu, stratum, L), "BRR")),
        "Fay": replicate_variance(curve, _resolve(_brr(psu, stratum, L, 0.5), "Fay", rho=0.5)),
        "JKn": replicate_variance(
            curve, _resolve(_jkn(psu, stratum), "JKn", cluster=psu, strata=stratum)
        ),
        "JKn non-MSE": replicate_variance(
            curve, _resolve(_jkn(psu, stratum), "JKn", cluster=psu, strata=stratum, mse=False)
        ),
    }


def test_t2_every_type_equals_the_paired_difference_identity() -> None:
    psu, stratum, curve = _paired()
    assert np.ptp(np.bincount(stratum, weights=curve)) > 0.1
    truth = _paired_truth(psu, curve)
    for name, value in _t2_variances(psu, stratum, curve).items():
        assert value == pytest.approx(truth, rel=1e-12), name


def test_t2_mutation_fay_with_brr_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    psu, stratum, curve = _paired()
    original = replicates_module._constants

    def brr_scale(design: ReplicateDesign, R: int) -> Any:
        scale, rscales = original(design, R)
        return (1.0 / R if design.type == "Fay" else scale), rscales

    monkeypatch.setattr(replicates_module, "_constants", brr_scale)
    L = int(stratum.max()) + 1
    value = replicate_variance(curve, _resolve(_brr(psu, stratum, L, 0.5), "Fay", rho=0.5))
    assert value == pytest.approx(_paired_truth(psu, curve) / 4.0, rel=1e-12)


def test_t2_mutation_jkn_without_rscales(monkeypatch: pytest.MonkeyPatch) -> None:
    psu, stratum, curve = _paired()
    monkeypatch.setattr(
        replicates_module, "jkn_rscales", lambda m, groups, strata, weights: np.ones(m.shape[1])
    )
    rw = _resolve(_jkn(psu, stratum), "JKn", cluster=psu, strata=stratum)
    assert replicate_variance(curve, rw) == pytest.approx(2 * _paired_truth(psu, curve), rel=1e-12)


def test_t2_mutation_multiplier_on_normalized_weights() -> None:
    """Replicate weights against full weights normalized to mean one: the multiplier is off."""
    psu, stratum, curve = _paired()
    rng = np.random.default_rng(1)
    w = rng.uniform(1.0, 4.0, psu.size)
    L = int(stratum.max()) + 1
    columns = w[:, None] * _brr(psu, stratum, L)
    design = _design(columns.shape[1], "BRR")
    right = resolve_replicates(columns, w, design, None)
    wrong = resolve_replicates(columns, w / w.mean(), design, None)
    truth = _paired_truth(psu, curve)
    assert replicate_variance(curve, right) == pytest.approx(truth, rel=1e-12)
    assert _relative(replicate_variance(curve, wrong), truth) > MUTATION_FLOOR


# ---- T2b: the centring dependence -------------------------------------------------------------


def test_t2b_a_shifted_curve_moves_brr_as_the_identity_check_prints() -> None:
    """``checks/identity.py``: a shift of 0.7 in D moves BRR from 0.0227416 to 0.0221074."""
    rng = np.random.default_rng(3)
    L = 4
    psu = np.repeat(np.arange(2 * L), 5)
    stratum = psu // 2
    n = psu.size
    w = rng.uniform(0.5, 3, n)
    d = rng.normal(size=n) + stratum
    psi = np.sum(w * d) / w.sum()
    wt = n * w / w.sum()
    curve = wt * (d - psi)
    rw = _resolve(_brr(psu, stratum, L), "BRR")
    assert replicate_variance(curve, rw) == pytest.approx(0.0227416, rel=5e-6)
    assert replicate_variance(curve + 0.7 * wt, rw) == pytest.approx(0.0221074, rel=5e-6)


def test_t2b_the_stamping_check_flags_a_shifted_curve() -> None:
    """The mutation control is removing the check: the shifted curve must still warn."""
    frame, design = _brr_frame(L=16, per=10)
    result = _fit(_tmle(), _data(frame, replicates=design))
    assert replicate_centring_warning(result) is None
    ate = result["ate"]
    shifted = replace(
        result,
        estimates={
            **result.estimates,
            "ate": replace(ate, influence_curve=ate.influence_curve + 0.05),
        },
    )
    message = replicate_centring_warning(shifted)
    assert message is not None and "'ate'" in message and "'ey1'" not in message


# ---- T3: JK1 is the cluster influence-curve variance -----------------------------------------


def _equal_share_variance(curve: np.ndarray, psu: np.ndarray) -> float:
    """The cluster variance with every PSU holding the same centring share.

    JK1 rescales the kept PSUs by ``J / (J - 1)`` whatever their mass, so its linearized
    variance is the delete-one-cluster jackknife at equal shares, not the cluster variance on
    the rows' own shares, which differs when PSU sizes do.
    """
    return influence_variance(curve, psu, centring=1.0 / np.bincount(psu)[psu])


@pytest.mark.parametrize("shift", [0.0, 0.37])
def test_t3_jk1_equals_the_cluster_variance(shift: float) -> None:
    rng = np.random.default_rng(4)
    psu = np.repeat(np.arange(7), rng.integers(3, 9, size=7))
    curve = rng.normal(size=psu.size)
    curve = curve - curve.mean() + shift
    rw = _resolve(_jk1(psu), "JK1")
    assert replicate_variance(curve, rw) == pytest.approx(
        _equal_share_variance(curve, psu), rel=1e-12
    )


def test_t3_mutation_centre_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(4)
    psu = np.repeat(np.arange(7), rng.integers(3, 9, size=7))
    curve = rng.normal(size=psu.size) + 0.37
    monkeypatch.setattr(replicate_module, "_centre", lambda values, full, rw: values)
    rw = _resolve(_jk1(psu), "JK1")
    assert (
        _relative(replicate_variance(curve, rw), _equal_share_variance(curve, psu)) > MUTATION_FLOOR
    )


# ---- T4: the bootstrap -----------------------------------------------------------------------


def test_t4_enumerated_half_samples_give_r_over_r_minus_1() -> None:
    psu, stratum, curve = _paired(L=4)
    patterns = np.array(np.meshgrid(*[[0, 1]] * 4)).reshape(4, -1).T
    first = (psu % 2 == 0)[:, None]
    m = np.where(first == (patterns[:, stratum].T == 1), 2.0, 0.0)
    R = m.shape[1]
    truth = _paired_truth(psu, curve)
    for mse in (True, False):
        rw = _resolve(m, "bootstrap", strata=stratum, mse=mse)
        assert replicate_variance(curve, rw) == pytest.approx(R / (R - 1) * truth, rel=1e-12)


def _rao_wu(psu: np.ndarray, stratum: np.ndarray, R: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    columns = []
    for _ in range(R):
        column = np.zeros(psu.size)
        for h in np.unique(stratum):
            members = np.unique(psu[stratum == h])
            counts = np.bincount(
                rng.integers(0, members.size, members.size - 1), minlength=members.size
            )
            for g, count in zip(members, counts, strict=True):
                column[psu == g] = count * members.size / (members.size - 1)
        columns.append(column)
    return np.column_stack(columns)


def test_t4_rao_wu_default_is_the_non_mse_value() -> None:
    psu, stratum, curve = _paired(L=4)
    m = _rao_wu(psu, stratum, 10, seed=7)
    rw = _resolve(m, "bootstrap", strata=stratum)
    t = (m * curve[:, None]).mean(axis=0)
    non_mse = float(np.sum((t - t.mean()) ** 2) / (m.shape[1] - 1))
    mse = float(np.sum((t - curve.mean()) ** 2) / (m.shape[1] - 1))
    assert rw.mse is False
    assert replicate_variance(curve, rw) == pytest.approx(non_mse, rel=1e-12)
    assert _relative(non_mse, mse) > MUTATION_FLOOR


def test_t4_bootstrap_average_scales_the_variance() -> None:
    psu, stratum, curve = _paired(L=4)
    m = _rao_wu(psu, stratum, 10, seed=7)
    one = replicate_variance(curve, _resolve(m, "bootstrap", strata=stratum))
    two = replicate_variance(curve, _resolve(m, "bootstrap", strata=stratum, bootstrap_average=2))
    assert two == pytest.approx(2 * one, rel=1e-12)


# ---- T5, T6: the zero-mass guard; multipliers and scale ------------------------------------


def test_t5_a_replicate_weight_on_a_zero_weight_row_refuses() -> None:
    psu, stratum, _ = _paired()
    w = np.ones(psu.size)
    w[0] = 0.0
    columns = _brr(psu, stratum, 4)
    columns[0, :] = 2.0
    with pytest.raises(CapabilityError) as raised:
        resolve_replicates(columns, w, _design(columns.shape[1], "BRR"), None)
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "whose full-sample weight is zero" in raised.value.refusal.condition


def test_t6_multipliers_and_analysis_weights_agree_and_scale_is_free() -> None:
    psu, stratum, curve = _paired()
    w = np.random.default_rng(2).uniform(0.5, 3.0, psu.size)
    m = _brr(psu, stratum, 4)
    design = _design(m.shape[1], "BRR")
    combined = resolve_replicates(w[:, None] * m, w, design, None)
    multiplied = resolve_replicates(m, w, _design(m.shape[1], "BRR", combined=False), None)
    scaled = resolve_replicates(7.3 * w[:, None] * m, 7.3 * w, design, None)
    value = replicate_variance(curve, combined)
    assert replicate_variance(curve, multiplied) == pytest.approx(value, rel=1e-12)
    assert replicate_variance(curve, scaled) == pytest.approx(value, rel=1e-12)
    # The mutation: analysis weights read as multipliers.
    as_multipliers = resolve_replicates(
        w[:, None] * m, w, _design(m.shape[1], "BRR", combined=False), None
    )
    assert _relative(replicate_variance(curve, as_multipliers), value) > MUTATION_FLOOR


# ---- T7: the structural df -------------------------------------------------------------------


def test_t7_structural_df_on_uncalibrated_designs() -> None:
    psu, stratum, _ = _paired(L=4)
    assert replicate_df(_resolve(_brr(psu, stratum, 4), "BRR")) == 4
    assert replicate_df(_resolve(_brr(psu, stratum, 4, 0.5), "Fay", rho=0.5)) == 4
    assert replicate_df(_resolve(_jkn(psu, stratum), "JKn", strata=stratum)) == 4
    assert replicate_df(_resolve(_jk1(psu), "JK1")) == 7
    boot = _resolve(_rao_wu(psu, stratum, 50, seed=3), "bootstrap", strata=stratum)
    assert replicate_df(boot) == 4
    assert estimate_df(boot) == pytest.approx(1.0 / (1.0 / 4 + 1.0 / 49), rel=1e-15)
    domain = np.isin(stratum, (1, 2)).astype(float)
    assert estimate_df(_resolve(_brr(psu, stratum, 4), "BRR"), domain) == 2
    # Rounding noise off the domain adds no stratum.
    assert estimate_df(_resolve(_brr(psu, stratum, 4), "BRR"), domain + 1e-17) == 2
    assert replicate_df(_resolve(_brr(psu, stratum, 4), "BRR", degf=3)) == 3


def test_t7_psu_level_calibration_keeps_the_df() -> None:
    """Post-stratify each replicate on a PSU-level binary: the df stays 4, the rank does not."""
    psu, stratum, _ = _paired(L=4)
    m = _brr(psu, stratum, 4)
    klass = (psu % 3 == 0).astype(int)
    calibrated = m.copy()
    for r in range(m.shape[1]):
        for c in (0, 1):
            rows = klass == c
            total = m[rows, r].sum()
            if total > 0:
                calibrated[rows, r] *= rows.sum() / total
    rw = _resolve(calibrated, "BRR")
    assert replicate_df(rw) == 4
    assert np.linalg.matrix_rank(calibrated - 1.0) > 4


def test_t7_jkn_without_strata_refuses_rather_than_guess_its_rscales() -> None:
    """B1: one stratum would read (G-1)/G = 0.9375 for (n_h-1)/n_h = 0.5 here, about 1.9 times."""
    psu, stratum, curve = _paired(L=8)
    with pytest.raises(CapabilityError, match="derives each replicate's rscale") as raised:
        _design(16, "JKn", degf=8)
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    # With strata= the derivation is Karim (3); with declared rscales no strata are needed.
    derived = _resolve(_jkn(psu, stratum), "JKn", cluster=psu, strata=stratum)
    declared = _resolve(_jkn(psu, stratum), "JKn", cluster=psu, degf=8, rscales=(0.5,) * 16)
    truth = _paired_truth(psu, curve)
    assert replicate_variance(curve, derived) == pytest.approx(truth, rel=1e-12)
    assert replicate_variance(curve, declared) == pytest.approx(truth, rel=1e-12)


def test_t7_jkn_without_strata_or_degf_refuses() -> None:
    with pytest.raises(CapabilityError, match="the PSUs minus the strata"):
        _design(4, "JKn")


# ---- T8: groups ------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["BRR", "JKn", "bootstrap", "Fay"])
def test_t8_groups_recover_every_psu(kind: str) -> None:
    psu, stratum, _ = _paired(L=4)
    m = {
        "BRR": _brr(psu, stratum, 4),
        "JKn": _jkn(psu, stratum),
        "bootstrap": _rao_wu(psu, stratum, 30, seed=5),
        "Fay": _brr(psu, stratum, 4, 0.5),
    }[kind]
    extra = {"rho": 0.5} if kind == "Fay" else {}
    rw = _resolve(m, kind, strata=stratum if kind in ("JKn", "bootstrap") else None, **extra)
    # Same partition as the PSUs, up to labels.
    pairs = set(zip(rw.groups.tolist(), psu.tolist(), strict=True))
    assert len(pairs) == np.unique(psu).size == np.unique(rw.groups).size


@pytest.mark.parametrize(
    ("median", "decimals"),
    [(500.0, 0), (5000.0, 2), (5.0, 0), (2.0, 0)],
    ids=["median500-int", "median5000-2dp", "median5-int", "median2-int"],
)
def test_t8_rounded_fay_files_read_as_unadjusted(median: float, decimals: int) -> None:
    """Agency files round the replicate weights. At median 5 an integer file moves a
    multiplier of 1.5 by up to 10%, and each PSU must still be recovered with its pattern.

    The plan's mutation control, classifying a row by m > 1 alone, is
    ``test_t8_mutation_fay_classified_by_m_above_one``.
    """
    psu, stratum, _ = _paired(L=4)
    rng = np.random.default_rng(8)
    m = _brr(psu, stratum, 4, 0.5)
    w = np.round(np.exp(rng.normal(np.log(median), 0.3, psu.size)), decimals)
    w = np.maximum(w, 10.0**-decimals)
    columns = np.round(w[:, None] * m, decimals)
    rw = resolve_replicates(columns, w, _design(m.shape[1], "Fay", rho=0.5), None)
    assert not rw.fay_adjusted
    assert np.unique(rw.groups).size == np.unique(psu).size
    # The groups are the PSUs themselves, not merely as many of them.
    for g in np.unique(psu):
        assert np.unique(rw.groups[psu == g]).size == 1


def _adjusted_fay_file() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A median-5,000 file rounded to cents, with one replicate weight adjusted by 3%."""
    psu, stratum, _ = _paired(L=4)
    rng = np.random.default_rng(8)
    m = _brr(psu, stratum, 4, 0.5)
    w = np.round(np.exp(rng.normal(np.log(5000.0), 0.3, psu.size)), 2)
    columns = np.round(w[:, None] * m, 2)
    columns[0, 1] = np.round(columns[0, 1] * 0.97, 2)
    return psu, w, columns


def test_t8_a_rounded_file_still_shows_an_adjustment() -> None:
    _, w, columns = _adjusted_fay_file()
    with pytest.raises(CapabilityError, match="does not match exactly one of the two"):
        resolve_replicates(columns, w, _design(columns.shape[1], "Fay", rho=0.5), None)


def test_t8_mutation_fay_classified_by_m_above_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Classifying by m > 1 cannot see an adjustment, so the adjusted file would pass."""
    _, w, columns = _adjusted_fay_file()

    def above_one(weights: Any, cols: Any, rho: float, combined: bool) -> Any:
        ratio = np.asarray(cols) / np.asarray(weights)[:, None]
        return False, ratio > 1.0

    monkeypatch.setattr(replicates_module, "fay_adjusted", above_one)
    rw = resolve_replicates(columns, w, _design(columns.shape[1], "Fay", rho=0.5), None)
    assert not rw.fay_adjusted


def test_t8_an_adjusted_fay_file_needs_id_and_degf() -> None:
    psu, stratum, _ = _paired(L=4)
    m = _brr(psu, stratum, 4, 0.5)
    m[psu == 0, 2] *= 0.6
    with pytest.raises(CapabilityError, match="does not match exactly one of the two"):
        _resolve(m, "Fay", rho=0.5)
    rw = _resolve(m, "Fay", rho=0.5, cluster=psu, degf=4)
    assert rw.fay_adjusted
    assert replicate_df(rw) == 4


@pytest.mark.parametrize("n_psus", [16, 32])
def test_jk1_columns_declared_fay_are_told_to_check_the_type(n_psus: int) -> None:
    """The pattern shows a mismatch, not that the agency adjusted anything (EFA-117)."""
    rng = np.random.default_rng(4)
    psu = np.arange(50 * n_psus) % n_psus
    w = rng.uniform(1.0, 3.0, psu.size)
    x, a = rng.normal(size=psu.size), rng.integers(2, size=psu.size)
    frame = pd.DataFrame({"x": x, "a": a, "y": x + a, "w": w, "psu": psu, "st": psu // 2})
    names = [f"j{g}" for g in range(n_psus)]
    columns = w[:, None] * np.where(psu[:, None] == np.arange(n_psus), 0.0, n_psus / (n_psus - 1))
    frame = pd.concat([frame, pd.DataFrame(columns, columns=names)], axis=1)

    def study(cluster: str | None = "psu", **declaration: Any) -> Any:
        return cleverly.CausalStudy(
            frame,
            design=cleverly.PointTreatment(
                outcome="y",
                treatment="a",
                adjustment=("x",),
                weights="w",
                cluster=cluster,
                replicates=ReplicateDesign(columns=tuple(names), **declaration),
            ),
        )

    assert study(type="JK1") is not None
    for cluster in ("psu", None):
        with pytest.raises(CapabilityError) as caught:
            study(cluster, type="Fay", rho=0.5, strata="st")
        message = str(caught.value)
        assert "multiplies each full-sample weight by 0.5 or 1.5, and in column 'j0'" in message
        assert "Check columns=, type= and rho= against the agency's documentation first" in message
        # An adjustment is a condition for the second step, never a finding.
        assert "Only if it documents Fay weights that were adjusted" in message
        assert ("cluster= on a study design" in message) == (cluster is None)


@pytest.mark.parametrize("has_id", [True, False])
@pytest.mark.parametrize("has_degf", [True, False])
def test_adjusted_fay_asks_only_for_what_is_missing(has_id: bool, has_degf: bool) -> None:
    psu, stratum, _ = _paired(L=4)
    m = _brr(psu, stratum, 4, 0.5)
    m[psu == 0, 2] *= 0.6
    given: dict[str, Any] = {"cluster": psu if has_id else None}
    if has_degf:
        given["degf"] = 4
    if has_id and has_degf:
        assert _resolve(m, "Fay", rho=0.5, **given).fay_adjusted
        return
    with pytest.raises(CapabilityError) as caught:
        _resolve(m, "Fay", rho=0.5, **given)
    asked = str(caught.value).split("also pass ")[1]
    assert ("id=" in asked) == (not has_id)
    assert ("degf=" in asked) == (not has_degf)
    assert (" and degf=" in asked) == (not has_id and not has_degf)


def test_t8_zero_weight_rows_are_singleton_groups() -> None:
    psu, stratum, _ = _paired(L=4)
    w = np.ones(psu.size)
    w[[0, 5]] = 0.0
    m = _brr(psu, stratum, 4)
    m[[0, 5], :] = 0.0
    rw = _resolve(m, "BRR", weights=w)
    for row in (0, 5):
        assert np.sum(rw.groups == rw.groups[row]) == 1


# ---- T8b, T8c, T8d ---------------------------------------------------------------------------


def test_t8b_jk2_shaped_columns_refuse_rscale_derivation() -> None:
    psu, stratum, curve = _paired(L=4)
    columns = []
    for h in range(4):
        column = np.ones(psu.size)
        column[psu == 2 * h] = 0.0
        column[psu == 2 * h + 1] = 2.0
        columns.append(column)
    m = np.column_stack(columns)
    with pytest.raises(CapabilityError) as raised:
        _resolve(m, "JKn", strata=stratum, cluster=psu)
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "derives each replicate's rscale" in raised.value.refusal.condition
    rw = _resolve(m, "JKn", strata=stratum, cluster=psu, rscales=(1.0,) * 4)
    assert replicate_variance(curve, rw) == pytest.approx(_paired_truth(psu, curve), rel=1e-12)


def test_t8c_a_certainty_stratum_needs_id() -> None:
    psu, stratum, _ = _paired(L=4)
    m = _brr(psu, stratum, 4)
    m[stratum == 3, :] = 1.0
    with pytest.raises(CapabilityError, match="set to zero by no replicate"):
        _resolve(m, "BRR")
    rw = _resolve(m, "BRR", cluster=psu)
    assert np.unique(rw.groups).size == np.unique(psu).size


@pytest.mark.parametrize("strata", [True, False])
def test_t8e_delete_one_columns_declared_brr_refuse(strata: bool) -> None:
    """X151-F2: JK1 columns read as BRR gave a variance 1/(R - 1) of the right one."""
    psu, stratum, _ = _paired(L=4)
    with pytest.raises(CapabilityError, match="type='BRR' builds each replicate from half-samples"):
        _resolve(_jk1(psu), "BRR", cluster=psu, strata=stratum if strata else None)
    with pytest.raises(CapabilityError, match="type='BRR' builds each replicate from half-samples"):
        _resolve(_jk1(psu), "BRR", strata=stratum if strata else None)


def test_t8e_half_sample_columns_declared_jk1_refuse() -> None:
    psu, stratum, _ = _paired(L=4)
    with pytest.raises(CapabilityError, match="column r0 deletes 4 groups"):
        _resolve(_brr(psu, stratum, 4), "JK1", cluster=psu)


def test_t8e_brr_refuses_a_group_deleted_in_too_few_columns() -> None:
    """Half-samples mixed with delete-one columns: groups deleted in one column of eight."""
    psu, stratum, _ = _paired(L=4)
    m = np.column_stack([_brr(psu, stratum, 4)[:, :4], _jk1(psu)[:, 4:8]])
    m[np.isin(psu, [4, 5, 6, 7]), :4] = 1.0
    with pytest.raises(CapabilityError, match=r"PSU group \d is deleted in [12] of the 8 columns"):
        _resolve(m, "BRR", cluster=psu)


@pytest.mark.parametrize("kind", ["BRR", "JK1"])
def test_t8e_a_domain_subset_that_drops_a_psu_still_resolves(kind: str) -> None:
    """The checks count deletions per column and per group, so a subset of the rows that drops a
    PSU (and with it every deletion of that PSU) keeps a valid design."""
    psu, stratum, curve = _paired(L=4)
    m = _brr(psu, stratum, 4) if kind == "BRR" else _jk1(psu)
    keep = psu != 7
    full = _resolve(m, kind, cluster=psu, strata=stratum if kind == "BRR" else None)
    sub = _resolve(
        m[keep], kind, cluster=psu[keep], strata=stratum[keep] if kind == "BRR" else None
    )
    assert np.unique(sub.groups).size == np.unique(full.groups).size - 1
    assert np.isfinite(replicate_variance(curve[keep] - curve[keep].mean(), sub))


def test_t8e_a_domain_subset_fits_end_to_end() -> None:
    frame, design = _brr_frame(L=16, per=4)
    frame = frame[frame["psu"] != 31]
    result = _fit(_tmle(), _data(frame, replicates=design, id="psu"))
    assert np.isfinite(result["ate"].std_error)


def test_t8e_a_delete_two_jackknife_declared_brr_refuses() -> None:
    """A cyclic delete-2-of-8 jackknife deletes each group in a quarter of the columns."""
    psu, _, _ = _paired(L=4)
    m = np.column_stack([np.where((psu == r) | (psu == (r + 1) % 8), 0.0, 8 / 6) for r in range(8)])
    with pytest.raises(CapabilityError, match="is deleted in 2 of the 8 columns"):
        _resolve(m, "BRR", cluster=psu)


def test_t8e_a_jk1_group_deleted_twice_refuses() -> None:
    psu, _, _ = _paired(L=4)
    m = _jk1(psu)
    m = np.column_stack([m, m[:, 0]])
    with pytest.raises(CapabilityError, match="is deleted in 2 columns"):
        _resolve(m, "JK1", cluster=psu)


def test_t8e_brr_columns_that_delete_nothing_refuse() -> None:
    """Fay columns (no zeros) declared BRR with id= would take the BRR constants."""
    psu, stratum, _ = _paired(L=4)
    with pytest.raises(CapabilityError, match="no replicate column sets a positive-weight row"):
        _resolve(_brr(psu, stratum, 4, low=0.5), "BRR", cluster=psu)


def test_t8e_a_group_split_by_strata_names_the_split() -> None:
    psu, stratum, _ = _paired(L=4)
    split = stratum.copy()
    split[np.flatnonzero(psu == 0)[0]] = 3
    with pytest.raises(CapabilityError, match="more than one design stratum"):
        _resolve(_brr(psu, stratum, 4), "BRR", cluster=psu, strata=split)


def test_t8e_mutation_without_the_check_the_variance_collapses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The witness: with the check removed, JK1 columns read as BRR give the JK1 variance over
    R - 1, the anti-conservative interval X151-F2 found."""
    psu, _stratum, curve = _paired(L=4)
    jk1 = replicate_variance(curve, _resolve(_jk1(psu), "JK1", cluster=psu))
    monkeypatch.setattr(replicates_module, "check_type_pattern", lambda *args: None)
    as_brr = replicate_variance(curve, _resolve(_jk1(psu), "BRR", cluster=psu))
    R = np.unique(psu).size
    assert as_brr == pytest.approx(jk1 / (R - 1), rel=1e-9)
    assert as_brr < 0.2 * jk1


def test_t8d_a_finer_id_refuses_and_a_coarser_one_passes() -> None:
    psu, stratum, _ = _paired(L=4)
    finer = psu * 2 + (np.arange(psu.size) % 2)
    with pytest.raises(CapabilityError, match="treat identically"):
        _resolve(_brr(psu, stratum, 4), "BRR", cluster=finer)
    coarser = stratum
    rw = _resolve(_brr(psu, stratum, 4, 0.5), "Fay", rho=0.5, cluster=coarser, degf=4)
    assert np.unique(rw.groups).size == 4


# ---- T9: PSU-balanced folds ------------------------------------------------------------------


@pytest.mark.parametrize(("per", "V"), [(2, 2), (3, 3)])
def test_t9_folds_hold_whole_psus_balanced_within_strata(per: int, V: int) -> None:
    groups = np.repeat(np.arange(4 * per), 5)
    strata = groups // per
    folds = psu_balanced_folds(groups, strata, 5, seed=1)
    assert folds.n_folds == V
    assignment = np.asarray(folds.assignment)
    for g in np.unique(groups):
        assert np.unique(assignment[groups == g]).size == 1
    for h in range(4):
        counts = np.bincount(assignment[strata == h], minlength=V) / 5
        assert np.all(counts == per // V)


def test_t9_a_certainty_stratum_under_cross_fitting_refuses_naming_it() -> None:
    """Minor 5: one PSU group in a stratum refuses as a declaration, not a ValueError."""
    groups = np.repeat(np.arange(5), 4)
    strata = np.array([0, 0, 1, 1, 2]).repeat(4)
    with pytest.raises(CapabilityError, match="design stratum 2") as caught:
        psu_balanced_folds(groups, strata, 5, seed=1)
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    # A zero-weight second group does not rescue the stratum: it carries no mass.
    groups = np.repeat(np.arange(6), 4)
    strata = np.array([0, 0, 1, 1, 2, 2]).repeat(4)
    positive = groups != 5
    with pytest.raises(CapabilityError, match="holds 1"):
        psu_balanced_folds(groups, strata, 5, seed=1, positive=positive)
    assert psu_balanced_folds(groups, strata, 5, seed=1).n_folds == 2


def test_t9_the_qualifier_attaches_only_where_balance_fails() -> None:
    frame, design = _brr_frame(L=16, per=4)
    unbalanced = _data(frame, replicates=design)
    balanced = _data(frame, replicates=ReplicateDesign(design.columns, "BRR", strata="st"))
    fitted = TMLE(cross_fit=True, n_folds=5)
    assert unbalanced_psu_folds(fitted, unbalanced)
    assert not unbalanced_psu_folds(fitted, balanced)
    assert not unbalanced_psu_folds(TMLE(cross_fit=False), unbalanced)


def test_the_summary_names_strata_as_what_reduced_the_folds() -> None:
    """X151-F9: two PSUs per stratum split a requested 5 folds into 2, and the note says why.

    The same declaration without ``strata=`` keeps 5 folds and prints no such note, so the
    note cannot be printed for a fold count the strata did not reduce.
    """
    frame, design = _brr_frame(L=16, per=10)
    stratified = ReplicateDesign(design.columns, "BRR", strata="st")
    reduced = _fit(_tmle(cross_fit=True, n_folds=5), _data(frame, replicates=stratified))
    assert (reduced.config.crossfit.n_folds, reduced.config.n_folds) == (5, 2)
    text = str(reduced.summary(detail="full"))
    assert "smallest stratum holds 2 PSUs with positive weight" in " ".join(text.split())
    kept = _fit(_tmle(cross_fit=True, n_folds=5), _data(frame, replicates=design))
    assert kept.config.n_folds == 5
    assert "folds_reduced" not in kept.summary(detail="full").note_codes


def test_t9_a_declared_split_plan_is_read_for_balance_within_strata() -> None:
    """M3: the split-plan case of unbalanced_psu_folds, on BRR with its design strata."""
    from cleverly.learners.crossfit import SplitPlan

    frame, design = _brr_frame(L=16, per=10)
    data = _data(frame, replicates=ReplicateDesign(design.columns, "BRR", strata="st"))
    psu = frame["psu"].to_numpy()
    balanced = (psu % 2).tolist()
    piled = np.where(psu < 2, 0, psu % 2).tolist()  # stratum 0 holds both PSUs in fold 0
    three = (psu % 3).tolist()  # three folds over strata of two PSUs

    def plan(*assignments: list[int]) -> Any:
        # The qualifier reads the estimator's cross_fit and split_plan only; a hand-built plan
        # carries no generator record, which TMLE itself would refuse later.
        from types import SimpleNamespace

        return SimpleNamespace(cross_fit=True, split_plan=SplitPlan(list(assignments)))

    assert not unbalanced_psu_folds(plan(balanced), data)
    assert unbalanced_psu_folds(plan(piled), data)
    assert unbalanced_psu_folds(plan(three), data)
    # Review 2 minor 2: every repeat is read, not the first alone.
    assert not unbalanced_psu_folds(plan(balanced, balanced), data)
    assert unbalanced_psu_folds(plan(balanced, piled), data)
    assert unbalanced_psu_folds(plan(piled, balanced), data)
    assert not unbalanced_psu_folds(_tmle(cross_fit=True), data)


# ---- T10, T11: end to end under (L) ----------------------------------------------------------


@pytest.fixture(scope="module")
def jk1_fits() -> tuple[Any, Any]:
    frame = _point_frame()
    replicate = _fit(_tmle(), _data(frame, replicates=_jk1_design(7)))
    clustered = _fit(_tmle(), _data(frame, id="psu"))
    return replicate, clustered


def test_t10_jk1_replicates_reproduce_the_cluster_fit(jk1_fits: tuple[Any, Any]) -> None:
    replicate, clustered = jk1_fits
    psu = clustered.data.cluster
    for name in ("ate", "ey1", "ey0", "rr"):
        mine, theirs = replicate[name], clustered[name]
        assert mine.psi == theirs.psi
        # The cluster fit's variance reads the PSUs' weight shares; JK1 reads equal shares.
        expected = _equal_share_variance(theirs.influence_curve, psu) * _multiplier(mine)
        assert mine.variance == pytest.approx(expected, rel=1e-10)
        assert mine.variance_source == "replicate"
        assert mine.reference_df == 6
    # The witness that the two shares differ here: the cluster fit's own variance is not JK1's.
    ate = clustered["ate"]
    assert _relative(ate.variance, _equal_share_variance(ate.influence_curve, psu)) > 1e-3
    assert replicate["ate"].interval_scale == "identity"


@pytest.mark.parametrize("fixture", ["jk1_fits", "jk1_refit"])
def test_replicate_derivation_needs_the_groups(
    request: pytest.FixtureRequest, fixture: str
) -> None:
    result, _ = request.getfixturevalue(fixture)
    ate = result["ate"]
    codes = result.data.cluster
    doubled = linear_functional(
        result.estimates, {"ate": 2.0}, n=ate.n, cluster=codes, name="double", scale="difference"
    )
    assert doubled.n_clusters == ate.n_clusters < ate.n
    assert doubled.variance == pytest.approx(4 * ate.variance)
    assert doubled.replicate.route == ate.replicate.route
    assert doubled.replicate.design is ate.replicate.design
    assert doubled.replicate.influence_variance == pytest.approx(
        4 * ate.replicate.influence_variance
    )
    with pytest.raises(ValueError, match="ate records"):
        estimate_covariance(result.estimates, ["ate"])
    with pytest.raises(ValueError, match="ate records"):
        linear_functional(
            result.estimates, {"ate": 2.0}, n=ate.n, name="double", scale="difference"
        )


def test_singleton_replicate_groups_need_no_codes() -> None:
    groups = np.arange(12)
    rw = _resolve(_jk1(groups), "JK1")
    curve = groups - 5.5
    est = make_estimate("x", 0.5, curve, n=12, rule_widened=False, replicates=rw)
    assert est.n_clusters == est.n
    assert estimate_covariance({"x": est}, ["x"])[0, 0] == pytest.approx(
        replicate_variance(curve, rw)
    )


def test_t10_mutation_stamp_another_curve(jk1_fits: tuple[Any, Any]) -> None:
    replicate, clustered = jk1_fits
    rw = replicate.data.replicates
    wrong = replicate_variance(replicate["ey1"].influence_curve, rw)
    assert _relative(np.sqrt(wrong), clustered["ate"].std_error) > MUTATION_FLOOR


def test_t11_linearity_delta_method_and_band(jk1_fits: tuple[Any, Any]) -> None:
    replicate, _ = jk1_fits
    rw = replicate.data.replicates
    contrast = replicate.contrast(lambda v: v[0] - v[1], ["ey1", "ey0"])
    assert contrast.variance == pytest.approx(replicate["ate"].variance, rel=1e-10)
    names = ["ey1", "ey0", "ate"]
    curves = np.column_stack([replicate[name].influence_curve for name in names])
    sigma = replicate_covariance(curves, rw)
    np.testing.assert_allclose(
        replicate.covariance(names), leverage_scaled(sigma, replicate.estimates, names), rtol=1e-12
    )
    units = replicate_band_units(curves, rw)
    np.testing.assert_allclose(units.T @ units, sigma, rtol=1e-12, atol=1e-18)
    rr = replicate["rr"]
    assert rr.variance == pytest.approx(
        replicate_variance(rr.influence_curve, rw) * _multiplier(rr), rel=1e-12
    )
    assert (
        _relative(replicate_variance(rr.influence_curve * rr.psi, rw), rr.variance) > MUTATION_FLOOR
    )
    estimates = {name: replicate[name] for name in ("ey1", "ey0")}
    band = simultaneous_bands(estimates, n_replicates=40_000, random_state=0)
    sub = sigma[:2, :2]
    se = np.sqrt(np.diag(sub))
    draws = np.random.default_rng(1).multivariate_normal(np.zeros(2), sub, size=40_000)
    direct = float(np.quantile(np.max(np.abs(draws) / se, axis=1), 0.95))
    assert band.critical_value == pytest.approx(direct, rel=0.02)
    assert band.kind == "normal"


def test_t11_rademacher_signs_over_few_rows_are_not_gaussian() -> None:
    """The mutation control: two-point multipliers over R = 4 rows move the quantile."""
    psu, stratum, _ = _paired(L=4)
    rw = _resolve(_brr(psu, stratum, 4), "BRR")
    rng = np.random.default_rng(3)
    curves = rng.normal(size=(psu.size, 3))
    units = replicate_band_units(curves, rw)
    se = np.sqrt(np.diag(units.T @ units))
    xi = rng.choice([-1.0, 1.0], size=(40_000, units.shape[0]))
    gaussian = rng.standard_normal((40_000, units.shape[0]))
    signed = np.quantile(np.max(np.abs(xi @ units) / se, axis=1), 0.95)
    normal = np.quantile(np.max(np.abs(gaussian @ units) / se, axis=1), 0.95)
    assert abs(signed - normal) / normal > 0.02


# ---- T11b: every reader of a fitted curve reads the replicate variance (M1) -------------------


class _Spy:
    """``variance_operator`` that records each curve it is asked for, then answers as given."""

    def __init__(self, cluster_only: bool = False) -> None:
        self.curves: list[np.ndarray] = []
        self.cluster_only = cluster_only

    def __call__(self, data: Any) -> Any:
        operator = replicate_module.variance_operator(data)
        if self.cluster_only:
            # The mutation: the reader falls back to the cluster variance of the PSU groups.
            operator = replace(operator, replicates=None)
        spy = self

        class _Recording:
            def variance(self, curve: Any, centring: Any = None) -> float:
                spy.curves.append(np.asarray(curve, dtype=float))
                return float(operator.variance(curve, centring=centring))

            def __getattr__(self, name: str) -> Any:
                return getattr(operator, name)

        return _Recording()


@pytest.fixture(scope="module")
def brr_point() -> Any:
    frame, design = _brr_frame(L=16, per=10)
    return _fit(_tmle(), _data(frame, replicates=design))


def _apart(curve: np.ndarray, result: Any, floor: float = 0.02) -> None:
    """The witness is not vacuous: the replicate and cluster variances of the curve differ by
    far more than the equality's tolerance."""
    rep = replicate_variance(curve, result.data.replicates)
    assert _relative(influence_variance(curve, result.data.cluster), rep) > floor


@pytest.fixture(scope="module")
def brr_point_raw() -> Any:
    """``brr_point`` at the fitted mechanism: its 320 rows leave the calibrated arm count (X151-F18)
    under the floor, where the marginal bound refuses an interval."""
    frame, design = _brr_frame(L=16, per=10)
    return _fit(_tmle(calibrate_propensity=False), _data(frame, replicates=design))


def test_t11b_the_marginal_bound_se_is_the_replicate_variance_of_its_curve(
    brr_point_raw: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.sensitivity import marginal

    brr_point = brr_point_raw

    spy = _Spy()
    monkeypatch.setattr(marginal, "variance_operator", spy)
    row = marginal.marginal_sensitivity_bounds(brr_point, [1.5], estimand="ate").rows[0]
    lower, upper = spy.curves[0], spy.curves[1]
    _apart(lower, brr_point)
    rw = brr_point.data.replicates
    # The bound carries the reported estimate's arm leverage factor, so gamma = 1 reproduces
    # its interval.
    factor = _multiplier(brr_point["ate"])
    lower_se = np.sqrt(replicate_variance(lower, rw) * factor)
    upper_se = np.sqrt(replicate_variance(upper, rw) * factor)
    assert row.lower_std_error == pytest.approx(lower_se, rel=1e-12)
    assert row.upper_std_error == pytest.approx(upper_se, rel=1e-12)
    monkeypatch.setattr(marginal, "variance_operator", _Spy(cluster_only=True))
    mutated = marginal.marginal_sensitivity_bounds(brr_point, [1.5], estimand="ate").rows[0]
    assert _relative(mutated.lower_std_error, row.lower_std_error) > 0.02


def test_t11b_the_omitted_variable_bound_se_is_the_replicate_variance(
    brr_point: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.sensitivity import omitted_variable

    spy = _Spy()
    monkeypatch.setattr(omitted_variable, "variance_operator", spy)
    bounds = omitted_variable.omitted_variable_bounds(brr_point, "ate")
    assert spy.curves
    for curve in spy.curves:
        _apart(curve, brr_point)
    monkeypatch.setattr(omitted_variable, "variance_operator", _Spy(cluster_only=True))
    mutated = omitted_variable.omitted_variable_bounds(brr_point, "ate")
    assert _relative(mutated.ci_lower, bounds.ci_lower) > 1e-3
    assert bounds.lower == pytest.approx(mutated.lower, rel=1e-12)


def test_t11b_the_plugin_nu2_correction_reads_the_replicate_variance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review 2 minor 1: the stability check of the nu^2 correction, on a mechanism term."""
    from cleverly.sensitivity import omitted_variable

    frame, design = _brr_frame(L=16, per=10)
    result = _fit(_tmle(g_bounds=(1e-6, 1 - 1e-6)), _data(frame, replicates=design))
    seen: list[float] = []
    original = omitted_variable.correction_refusal

    def recording(nu2: float, correction: float, variance: float) -> Any:
        seen.append(variance)
        return original(nu2, correction, variance)

    spy = _Spy()
    monkeypatch.setattr(omitted_variable, "correction_refusal", recording)
    monkeypatch.setattr(omitted_variable, "variance_operator", spy)
    bounds = omitted_variable.omitted_variable_bounds(result, "ate", nu2_estimator="plugin")
    assert bounds.limit_refusal is None and bounds.nu2_correction is not None
    assert len(seen) == 1
    rw = result.data.replicates
    # The variance checked is the replicate variance of a curve the operator read, and that
    # curve's cluster variance differs: a cluster fallback would match none of them.
    matched = [c for c in spy.curves if replicate_variance(c, rw) == pytest.approx(seen[0])]
    assert matched
    _apart(matched[0], result)


@pytest.mark.parametrize("L", [6, 32])
def test_t11b_a_score_assessment_on_a_replicate_fit_reads_experimental(L: int) -> None:
    """Review 3 B1: unit weights and 64 PSUs once passed as a measured cluster composition.

    At 12 PSUs (review 4 m1) a kept cluster code would say t(J-2), and the df-6 estimates name
    the replicate floor (m2).
    """
    from cleverly.effect_curves import SCORE_REASONS, _sentence, score_assessment

    frame, design = _brr_frame(L=L, per=10)
    frame["wt"] = 1.0
    multipliers = _brr(frame["psu"].to_numpy(), frame["st"].to_numpy(), L)
    for r, column in enumerate(multipliers.T):
        frame[f"brr{r}"] = column
    result = _fit(_tmle(cross_fit=True), _data(frame, replicates=design))
    score = np.asarray(result.data.covariates, dtype=float)[:, 0]
    assessed = score_assessment(result, result.data, {"s": score})
    assert assessed.status == "experimental"
    assert SCORE_REASONS["replicate"] in assessed.status_reason
    assert "t(J-2)" not in assessed.status_reason
    for estimate in assessed.estimates.values():
        assert estimate.support.label == "experimental"
        assert _sentence(SCORE_REASONS["replicate"]) in estimate.support.reason
        assert "t(J-2)" not in estimate.support.reason
        below = estimate.reference_df is not None and estimate.reference_df < REPLICATE_DF_FLOOR
        assert below == (L == 6)
        assert (REPLICATE_BELOW_FLOOR_REASON in estimate.support.reason) == below


def test_t11b_the_score_assessment_and_the_tilt_read_the_replicate_variance(
    brr_point: Any,
) -> None:
    from cleverly.effect_curves import score_assessment

    score = np.asarray(brr_point.data.covariates, dtype=float)[:, 0]
    assessed = score_assessment(brr_point, brr_point.data, {"s": score})
    for name, estimate in assessed.estimates.items():
        assert estimate.variance_source == "replicate", name
        curve = np.asarray(estimate.influence_curve)
        assert estimate.variance == pytest.approx(
            replicate_variance(curve, brr_point.data.replicates), rel=1e-12
        )
        # The units that decide a row can hold fewer degrees of freedom than the design (X336).
        assert estimate.design_df == 16 and 10 < estimate.reference_df <= 16
    from cleverly.sensitivity import _tilt_targeting
    from tests.unit._capability_sweep_support import fit_replicate_jkn_missing

    missing = fit_replicate_jkn_missing()
    built: list[Any] = []
    original = _tilt_targeting.make_estimate

    def recording(*args: Any, **kwargs: Any) -> Any:
        built.append(original(*args, **kwargs))
        return built[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_tilt_targeting, "make_estimate", recording)
        frame = missing.sensitivity.missingness(gamma=[1.5]).to_frame()
    assert built and len(frame) > 0
    for estimate in built:
        assert estimate.variance_source == "replicate"
        assert estimate.variance == pytest.approx(
            replicate_variance(np.asarray(estimate.influence_curve), missing.data.replicates),
            rel=1e-12,
        )
    # The mutation control: built without the design, the tilt reads the cluster variance.
    curve = np.asarray(built[0].influence_curve)
    _apart(curve, missing)


def test_t11b_a_retargeted_point_reads_the_replicate_variance(brr_point: Any) -> None:
    """The truncation curve retargets the fit at another bound (``TMLE.retarget``)."""
    frame = brr_point.diagnostics.truncation_curve(bounds=(0.05,)).to_frame()
    assert len(frame) > 0
    estimator = brr_point.estimator
    data = brr_point.data
    estimates, _ = estimator.retarget(
        data, brr_point.nuisance, estimands=("ate",), g_bounds=(0.05, 0.95)
    )
    ate = estimates["ate"]
    assert ate.variance_source == "replicate" and ate.reference_df == 16
    assert ate.variance == pytest.approx(
        replicate_variance(np.asarray(ate.influence_curve), data.replicates), rel=1e-12
    )


# ---- T12: domains and repeated rows ----------------------------------------------------------


def test_t12_subset_keeps_replicates_and_refuses_repeated_rows() -> None:
    frame = _point_frame()
    data = _data(frame, replicates=_jk1_design(7))
    keep = np.flatnonzero(np.asarray(data.covariates)[:, 0] > 0)
    part = data.subset(keep)
    assert part.replicates is not None
    np.testing.assert_array_equal(part.replicates.multipliers, data.replicates.multipliers[keep])
    rng = np.random.default_rng(0)
    curve = rng.normal(size=keep.size)
    padded = np.zeros(data.n)
    padded[keep] = curve
    # The domain's totals over the full design: the zero-padded curve, scaled by n / n_d.
    full = replicate_variance(padded, data.replicates) * (data.n / keep.size) ** 2
    assert replicate_variance(curve, part.replicates) == pytest.approx(full, rel=1e-12)
    with pytest.raises(CapabilityError) as raised:
        data.subset(np.r_[0, np.arange(20)])
    assert raised.value.refusal == REPEATED_ROWS_REFUSAL


# ---- T13: statuses ---------------------------------------------------------------------------


def test_t13_no_few_cluster_status_on_a_replicate_fit() -> None:
    frame, design = _brr_frame(L=4, per=12)
    result = _fit(_tmle(), _data(frame, replicates=design))
    assert all(estimate.inference != "few_cluster_plugin" for estimate in result.estimates.values())
    assert result["ate"].reference_df == 4


def _guarded() -> DRTMLE:
    from sklearn.linear_model import LinearRegression

    return DRTMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        reduced_outcome_learner=LinearRegression(),
        reduced_treatment_learner=LinearRegression(),
        reduced_mechanism_residual_learner=LinearRegression(),
        cross_fit=False,
        random_state=0,
        estimands=["ate", "ey1", "ey0"],
    )


def test_t13_a_guarded_drtmle_fit_withholds_under_an_estimated_mechanism() -> None:
    """B2: fit end to end, so a status map that drops the parameter status fails here."""
    frame, design = _brr_frame(L=16, per=10)
    estimated = _fit(_guarded(), _data(frame, replicates=design))
    for name in ("ate", "ey1", "ey0"):
        assert estimated[name].inference == "reduced_regression_plugin", name
        assert not estimated[name].supplies_inference, name
    known = _fit(
        _guarded(),
        _data(
            frame.assign(p1=0.5, p0=0.5),
            replicates=design,
            treatment_probabilities={1: "p1", 0: "p0"},
            mechanism_law="target",
        ),
    )
    assert known["ate"].supplies_inference
    assert known["ate"].reference_df == 16
    assert known["ate"].replicate is not None


def test_t13_a_constant_arm_cell_keeps_its_status() -> None:
    frame, design = _brr_frame(L=16, per=10)
    frame.loc[frame["a"] == 1, "y"] = 0
    estimator = _tmle(outcome_by_arm=True)
    result = _fit(estimator, _data(frame, replicates=design))
    assert result["ate"].inference == "constant_arm_cell_plugin"
    assert not result["ate"].supplies_inference
    assert result["ate"].replicate is not None


#: T13 (b): the seed of the BRR frame at which a ``scaled_var`` fit with ``step_bound=0.01``
#: stops with both arm residuals within 10% of their thresholds and of opposite signs
#: (column ratios -0.980 and 0.989). Searched once over seeds 0..599 of
#: ``_brr_frame(L=31, per=10, seed)`` with ``LogisticRegression(C=0.05)``; 10 seeds qualified.
_T13_SEED = 1


def _t13_fit() -> Any:
    frame, design = _brr_frame(L=31, per=10, seed=_T13_SEED)
    estimator = TMLE(
        outcome_learner=LogisticRegression(C=0.05),
        treatment_learner=LogisticRegression(),
        cross_fit=False,
        random_state=0,
        stopping="scaled_var",
        step_bound=0.01,
        estimands=["ate"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(_data(frame, replicates=design)).single()


@pytest.mark.parametrize(("factor", "warns"), [(0.95, False), (1.05, True)])
def test_t13_the_bound_is_contrast_weighted_over_the_arm_thresholds(
    factor: float, warns: bool
) -> None:
    """Solver-free: residuals at +f tau_1 and -f tau_0 give an ATE t0 of f (tau_1 + tau_0)."""
    thresholds = np.array([0.02, 0.03])
    rng = np.random.default_rng(5)
    arm0 = rng.normal(size=200)
    arm1 = rng.normal(size=200)
    arm0 += -factor * thresholds[0] - arm0.mean()
    arm1 += factor * thresholds[1] - arm1.mean()
    gradients = {"ey0": {0: 1.0}, "ey1": {1: 1.0}, "ate": {1: 1.0, 0: -1.0}}
    curves = {"ey0": arm0, "ey1": arm1, "ate": arm1 - arm0}
    assert centring_bound(gradients["ate"], thresholds) == pytest.approx(0.05)
    expected = ("ey0", "ey1", "ate") if warns else ()
    assert uncentred_estimates(curves, gradients, thresholds) == expected
    # A ratio is checked through the linear map of its log curve, (1/psi_1, -1/psi_0).
    log_rr = {"rr": arm1 / 0.6 - arm0 / 0.4}
    flagged = uncentred_estimates({**curves, **log_rr}, gradients, thresholds)
    assert ("rr" in flagged) == warns


def test_t13_an_opposite_sign_scaled_var_fit_raises_no_centring_warning() -> None:
    result = _t13_fit()
    fluctuation = result.repeats[0].fluctuations["mean"]
    ratio = np.asarray(fluctuation.score) / np.asarray(fluctuation.thresholds)
    assert fluctuation.converged
    assert np.all(np.abs(ratio) >= 0.9) and np.sign(ratio[0]) != np.sign(ratio[1])
    assert replicate_centring_warning(result) is None
    assert not any("does not average" in item.message for item in result.fit_warnings)
    ate = result["ate"]
    from scipy.stats import t as student

    low, high = ate.ci
    t0 = abs(float(np.mean(ate.influence_curve)))
    half = student.ppf(0.975, ate.reference_df) * ate.std_error + t0
    assert ate.rule_widened and ate.reference_df == 31
    assert (high - low) / 2 == pytest.approx(half, rel=1e-10)


def test_t13_mutation_the_check_on_the_ate_curve_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scaled to sd(IC_ate) alone, the check flags the opposite-sign fit it should pass."""
    from cleverly.fluctuation._score import unit_influence

    result = _t13_fit()
    curve = result["ate"].influence_curve
    influence, units = unit_influence(curve[:, None], result.data.cluster)
    own = float(np.std(influence, ddof=1) / (np.sqrt(units) * min(np.log(units), 10.0)))
    monkeypatch.setattr(replicate_module, "centring_bound", lambda gradient, thresholds: own)
    message = replicate_centring_warning(result)
    assert message is not None and "'ate'" in message


def test_t13_the_default_solver_and_the_sweep_kinds_raise_no_centring_warning() -> None:
    from tests.unit._capability_sweep_support import KINDS

    frame, design = _brr_frame(L=31, per=10, seed=_T13_SEED)
    assert replicate_centring_warning(_fit(_tmle(), _data(frame, replicates=design))) is None
    kinds = [name for name in KINDS if name.startswith("replicate")]
    assert kinds
    for name in kinds:
        result = KINDS[name].build()
        assert replicate_centring_warning(result) is None, name
        assert not any("does not average" in item.message for item in result.fit_warnings), name


def test_t13_the_summary_note_names_the_design_df_not_the_cluster_rule() -> None:
    frame, design = _brr_frame(L=16, per=10)
    text = str(_fit(_tmle(), _data(frame, replicates=design)).summary())
    flat = " ".join(text.split())
    assert "replicate weights of BRR" in flat and "design degrees of freedom" in flat
    assert "df column (16)" in flat
    assert "fewer than 40 effective clusters" not in flat
    full = _fit(_tmle(), _data(frame, replicates=design)).summary(detail="full")
    assert NO_REPLICATE_T_BANDS in " ".join(str(full).split())
    # The control: the same frame clustered on its PSUs keeps the few-cluster note.
    plain = str(_fit(_tmle(), _data(frame, id="psu")).summary())
    assert "fewer than 40 effective clusters" in " ".join(plain.split())


# ---- T14: the refusal surface ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "reason", "text"),
    [
        ({"type": "successive-difference"}, RefusalReason.INFERENCE_GAP, "systematic samples"),
        ({"type": "ACS"}, RefusalReason.INFERENCE_GAP, "systematic samples"),
        ({"type": "JK2"}, RefusalReason.INVALID_DECLARATION, "paired-PSU jackknife"),
        ({"type": "BRR", "fpc": "f"}, RefusalReason.DIFFERENT_ESTIMAND, "finite-population"),
        (
            {"type": "other", "scale": 1.0, "rscales": (1.0,) * 4},
            RefusalReason.INVALID_DECLARATION,
            "no structural degrees of freedom",
        ),
        ({"type": "bootstrap"}, RefusalReason.INVALID_DECLARATION, "the PSUs minus the strata"),
    ],
)
def test_t14_declaration_refusals(kwargs: dict[str, Any], reason: RefusalReason, text: str) -> None:
    with pytest.raises(CapabilityError) as raised:
        _design(4, **kwargs)
    assert raised.value.refusal.reason is reason
    assert text in raised.value.refusal.condition


def test_t14_combined_without_weights_refuses() -> None:
    psu, stratum, _ = _paired()
    m = _brr(psu, stratum, 4)
    with pytest.raises(CapabilityError, match="full-sample weights= column is needed"):
        resolve_replicates(m, None, _design(m.shape[1], "BRR"), None)


def test_t14_other_without_zeros_or_id_refuses() -> None:
    m, extra, _ = _T1_CASES["other"]
    with pytest.raises(CapabilityError, match="delete no PSU and have no Fay pattern"):
        _resolve(m, "other", **extra)


def test_t14_a_split_group_refuses() -> None:
    psu, stratum, _ = _paired(L=4)
    m = _brr(psu, stratum, 4)
    rows = np.flatnonzero(psu == 0)
    m[rows[0], :] = np.where(m[rows[0], :] == 0, 2.0, 0.0)
    with pytest.raises(CapabilityError, match="set to zero in different replicates"):
        _resolve(m, "BRR", cluster=psu)


@pytest.mark.parametrize(
    ("estimator", "refusal", "refusal_text"),
    [
        (
            lambda: _tmle(cluster_variance="jackknife"),
            jackknife_beside_replicates(),
            "both replace the influence-curve variance",
        ),
        (
            lambda: _tmle(n_bootstrap=20),
            BOOTSTRAP_REFUSAL,
            "n_bootstrap resamples rows or clusters",
        ),
        (
            lambda: _tmle(cross_fit=True, cv_evaluation=True),
            FOLD_EVALUATION_REFUSAL,
            "fold-evaluated estimate",
        ),
    ],
)
def test_t14_fit_refusals_beside_replicates(
    estimator: Any, refusal: Refusal, refusal_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The measured family refusals refuse the jackknife on every point TMLE at construction;
    # lifted, as test_cluster_jackknife does, so the data-time order is what is checked.
    from cleverly.inference import cluster_jackknife

    monkeypatch.setattr(cluster_jackknife, "JACKKNIFE_FAMILY_REFUSALS", {})
    frame = _point_frame()
    with pytest.raises(CapabilityError, match=refusal_text) as caught:
        _fit(estimator(), _data(frame, replicates=_jk1_design(7)))
    assert caught.value.refusal == refusal


def test_t14_inherited_x6_and_f40_rows() -> None:
    with pytest.raises(CapabilityError) as raised:
        cleverly.TimeToEvent(
            time="t",
            event="e",
            treatment="a",
            baseline=["w1"],
            grid="continuous",
            replicates=_design(4, "BRR"),
        )
    assert raised.value.refusal.roadmap == "X6"
    assert "replicates" in raised.value.refusal.condition
    with pytest.raises(CapabilityError) as raised:
        cleverly.TrialWithExternalData(
            outcome="y",
            treatment="a",
            adjustment=["w1"],
            source="s",
            replicates=_design(4, "BRR"),
        )
    assert raised.value.refusal.roadmap == "F40"


def test_t14_baselines_and_adaptive_iptw_redirect() -> None:
    from cleverly.estimators.iptw import AdaptiveIPTW

    frame = _point_frame()
    with pytest.raises(CapabilityError) as raised:
        _fit(
            AdaptiveIPTW(treatment_learner=LogisticRegression(), cross_fit=False),
            _data(frame, replicates=_jk1_design(7)),
        )
    assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
    with pytest.raises(MethodConfigurationError) as raised_method:
        cleverly.GComputationMethod(inference=cleverly.Inference(replicate_variance="refit"))
    assert raised_method.value.refusal.reason is RefusalReason.API_REDIRECTION


# ---- T16: save and load ----------------------------------------------------------------------


def test_t16_a_replicate_fit_round_trips(jk1_fits: tuple[Any, Any], tmp_path: Any) -> None:
    replicate, _ = jk1_fits
    path = tmp_path / "fit.cleverly"
    replicate.save(path)
    loaded = cleverly.load(path)
    for name in ("ate", "rr"):
        assert loaded[name].variance == replicate[name].variance
        assert loaded[name].replicate is not None
        assert loaded[name].reference_df == replicate[name].reference_df


# ---- T17: repeats ----------------------------------------------------------------------------


def test_t17_the_median_rule_keeps_the_replicate_record() -> None:
    frame, design = _brr_frame(L=4, per=12)
    data = _data(frame, replicates=ReplicateDesign(design.columns, "BRR", strata="st"))
    result = _fit(_tmle(cross_fit=True, n_folds=2, repeats=2, simultaneous=False), data)
    for estimate in result.estimates.values():
        assert estimate.replicate is not None
        assert estimate.variance_source == "replicate"
    # The joint readers apply the matrix rule over the draws, each draw's matrix read from
    # its own replicate records, never the cluster variance of the PSU groups (X148-F7).
    draws = [repeat.estimates for repeat in result._repeats]
    np.testing.assert_allclose(
        result.covariance(["ey1", "ey0"]),
        leverage_scaled(
            median_covariance(draws, ["ey1", "ey0"], cluster=result.data.cluster),
            result.estimates,
            ["ey1", "ey0"],
        ),
        rtol=1e-12,
    )
    assert result.covariance(["ey1"])[0, 0] == result["ey1"].variance


def test_t11_the_effect_curve_band_reads_the_replicate_covariance_and_t() -> None:
    """M2: the grid's critical value is max-t of N(0, phi C phi') on the design df.

    The expected value is built from the replicate rows B of the grid curves, a different
    square root of the same covariance. The mutation control is the cluster multiplier on a
    normal reference (``replicate=False``), which reads the PSU groups without the strata.
    """
    from scipy import stats

    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification
    from cleverly.inference.multiplier import _t_quantile

    frame, design = _brr_frame(L=16, per=20)
    projection = EffectModification(Linear(["w1"]), Modifiers(["w1"]), "difference")  # type: ignore[arg-type]
    result = _fit(_tmle(effect_modification=projection), _data(frame, replicates=design))
    grid = {"w1": np.linspace(-1.5, 1.5, 7)}
    curve = result.effect_curve(grid=grid, n_replicates=20_000, random_state=0)
    model = curve.model
    assert model.replicate and model.reference_df == 16
    assert curve.band.kind == "normal"
    phi = model.design(grid)
    units = replicate_band_units(model.influence @ phi.T, result.data.replicates)
    se = model.std_error(grid)
    assert np.allclose(np.sqrt(np.sum(units**2, axis=0)), se, rtol=1e-10)
    draws = np.random.default_rng(1).standard_normal((20_000, units.shape[0])) @ units
    gaussian = float(np.quantile((np.abs(draws) / se).max(axis=1), 0.95))
    # The slope rests more on some PSUs than the design's 16 degrees of freedom say (X336).
    smallest = float(np.min(model.references(grid).df))
    assert 10.0 < smallest < 16.0
    expected = _t_quantile(gaussian, smallest)
    assert curve.band.critical_value == pytest.approx(expected, abs=0.04)
    assert curve.band.critical_value > gaussian > stats.norm.ppf(0.975)
    mutated = replace(model, replicate=False, deciding=()).band(
        grid, n_replicates=20_000, random_state=0
    )
    assert abs(mutated.critical_value - expected) > 0.08


def test_t11b_the_heterogeneity_test_reads_the_replicate_covariance_and_df() -> None:
    """M1: the Wald statistic of the slope is beta^2 / its replicate variance, on t(16)."""
    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification

    frame, design = _brr_frame(L=16, per=20)
    projection = EffectModification(Linear(["w1"]), Modifiers(["w1"]), "difference")  # type: ignore[arg-type]
    result = _fit(_tmle(effect_modification=projection), _data(frame, replicates=design))
    test = result.heterogeneity_test()
    slope = [name for name in result.estimates if "w1" in name]
    assert len(slope) == 1
    estimate = result.estimates[slope[0]]
    variance = replicate_variance(np.asarray(estimate.influence_curve), result.data.replicates)
    _apart(np.asarray(estimate.influence_curve), result, floor=0.005)
    assert test.reference_df == 16
    assert float(np.ravel(test.statistic)[0]) == pytest.approx(estimate.psi**2 / variance, rel=1e-8)


def test_t14_the_targeting_curve_refuses_a_replicate_design() -> None:
    """Its half-sample draws resample the PSU groups, so they would not read the design."""
    from cleverly._curve_assessment import targeting_curve_refusal
    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification
    from cleverly.inference.replicate import TARGETING_CURVE_REFUSAL
    from cleverly.targeting_curves import targeting_fit

    frame, design = _brr_frame(L=16, per=10)
    projection = EffectModification(Linear(["w1"]), Modifiers(["w1"]), "difference")  # type: ignore[arg-type]
    result = _fit(_tmle(effect_modification=projection), _data(frame, replicates=design))
    curve = result.effect_curve()
    assert targeting_curve_refusal(curve) == TARGETING_CURVE_REFUSAL
    with pytest.raises(CapabilityError) as raised:
        curve.diagnostics.targeting_curve()
    assert raised.value.refusal == TARGETING_CURVE_REFUSAL
    with pytest.raises(CapabilityError) as raised:
        targeting_fit(result, result.data, {"s": frame["w1"].to_numpy()}, pair=(1.0, 0.0))
    assert raised.value.refusal == TARGETING_CURVE_REFUSAL


def test_t17_median_bands_draw_each_split_from_its_replicate_covariance() -> None:
    """M2: a repeated replicate projection's median band and curve band read no cluster
    multiplier; each split's critical value comes from its own replicate covariance."""
    from cleverly._support import UNCLASSIFIED
    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification
    from cleverly.inference.multiplier import (
        _replicate_units,
        median_bands,
        replicate_critical_value,
    )

    frame, design = _brr_frame(L=16, per=8)
    data = _data(frame, replicates=ReplicateDesign(design.columns, "BRR", strata="st"))
    projection = EffectModification(Linear(["w1"]), Modifiers(["w1"]), "difference")  # type: ignore[arg-type]
    estimator = _tmle(
        cross_fit=True, n_folds=2, repeats=2, simultaneous=False, effect_modification=projection
    )
    result = _fit(estimator, data)
    per_draw = [repeat.estimates for repeat in result._repeats]
    names = list(per_draw[0])
    combined = {name: result.estimates[name] for name in names}
    bands = median_bands(per_draw, combined, random_state=0, band_reference="t")
    assert bands.kind == "normal" and bands.reference == "t"
    assert bands.support == UNCLASSIFIED
    assert bands.reference_df == {name: result.estimates[name].reference_df for name in names}
    assert max(bands.reference_df.values()) < 16.0
    expected = [
        replicate_critical_value(
            _replicate_units([(name, draw[name]) for name in names]),
            np.array([draw[name].std_error for name in names]),
            alpha=0.05,
            n_replicates=bands.n_replicates,
            random_state=0,
        )
        for draw in per_draw
    ]
    assert bands.draw_critical_values == pytest.approx(tuple(expected), rel=1e-12)
    curve = result.effect_curve(grid={"w1": np.linspace(-1.0, 1.0, 5)}, random_state=0)
    assert curve.model.replicate and curve.band.kind == "normal"


# ---- T18, T19: the refit route ---------------------------------------------------------------


@pytest.fixture(scope="module")
def jk1_refit() -> tuple[Any, CausalData]:
    J = REPLICATE_DF_FLOOR + 1
    frame = _point_frame(J=J, per=12, seed=5)
    data = _data(frame, replicates=_jk1_design(J))
    from cleverly.learners import GLM

    estimator = TMLE(
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        cross_fit=False,
        random_state=0,
        replicate_variance="refit",
        estimands=["ate"],
    )
    return _fit(estimator, data), data


def test_t11_both_replicate_routes_take_the_leverage_cap_only(
    jk1_refit: tuple[Any, CausalData],
) -> None:
    """X151-F5: a replicate variance, linearized or refit, keeps its value and takes only the
    arm leverage df cap. The linearized route reads a t at the design df, and the replicate-weight
    study measured it calibrated without the multiplier, which widened it 12% to 29%. Mutation
    control: the variance with the arms' largest factor applied is another number."""
    frame, design = _brr_frame()
    result = _fit(_tmle(), _data(frame, replicates=design))
    rw = result.data.replicates
    for name in ("ey1", "ey0", "ate"):
        estimate = result[name]
        record = estimate.leverage
        assert record is not None and not record.scales_variance, name
        assert estimate.variance_source == "replicate", name
        linearized = float(replicate_covariance(estimate.influence_curve[:, None], rw)[0, 0])
        assert estimate.std_error**2 == pytest.approx(linearized, rel=1e-10)
        assert record.multiplier == 1.0, name
        # The mutation: the variance with an arm's factor applied is another number.
        factor = max(arm.factor(record.allowance) for arm in record.arms)
        assert _relative(linearized * factor, estimate.std_error**2) > MUTATION_FLOOR
        assert estimate.effective_df == pytest.approx(min(16.0, record.df), rel=1e-12), name
    refit, _ = jk1_refit
    record = refit["ate"].leverage
    assert record is not None and not record.scales_variance
    assert refit["ate"].effective_df <= record.df


def test_t18_jk1_refits_are_the_deletion_refits(jk1_refit: tuple[Any, CausalData]) -> None:
    result, data = jk1_refit
    from cleverly.learners import GLM

    record = result["ate"].replicate
    assert record.route == "refit"
    column = record.covariance.names.index("ate")
    groups = data.replicates.groups
    for r in (0, 3):
        keep = np.flatnonzero(
            groups != np.unique(groups[data.replicates.multipliers[:, r] == 0])[0]
        )
        direct = _fit(
            TMLE(
                outcome_learner=GLM(family="binomial"),
                treatment_learner=GLM(family="binomial"),
                cross_fit=False,
                random_state=0,
                estimands=["ate"],
            ),
            data.subset(keep),
        )
        assert record.covariance.values[r, column] == pytest.approx(direct["ate"].psi, rel=1e-8)


def test_t18_a_failed_refit_withholds_the_interval() -> None:
    frame, design = _brr_frame(L=16, per=8, seed=2)
    frame["a"] = np.where(frame["psu"] == 0, frame["a"], 0)
    frame.loc[frame["psu"] == 0, "a"] = 1
    estimator = _tmle(replicate_variance="refit", estimands=["ate"])
    result = _fit(estimator, _data(frame, replicates=design))
    assert result["ate"].inference == REPLICATE_REFIT_STATUS
    assert not result["ate"].supplies_inference


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"cross_fit": True}, CROSS_FIT_REFIT_REFUSAL.condition),
        ({"n_bootstrap": 10}, "n_bootstrap resamples rows or clusters"),
    ],
)
def test_t19_construction_refusals_of_refit(kwargs: dict[str, Any], text: str) -> None:
    frame, design = _brr_frame(L=16, per=4)
    with pytest.raises(CapabilityError) as raised:
        _fit(_tmle(replicate_variance="refit", **kwargs), _data(frame, replicates=design))
    assert text in raised.value.refusal.condition


def test_t19_refit_without_replicates_refuses() -> None:
    frame, _ = _brr_frame(L=16, per=4)
    with pytest.raises(CapabilityError) as raised:
        _fit(_tmle(replicate_variance="refit"), _data(frame))
    assert raised.value.refusal == REFIT_WITHOUT_REPLICATES_REFUSAL


def test_t19_the_floor_refuses_before_any_learner() -> None:
    J = 6
    frame = _point_frame(J=J, per=10)
    with pytest.raises(CapabilityError) as raised:
        _fit(_tmle(replicate_variance="refit"), _data(frame, replicates=_jk1_design(J)))
    assert raised.value.refusal.reason is RefusalReason.INFERENCE_GAP
    assert raised.value.refusal.roadmap == "F28"
    assert "a design" in raised.value.refusal.condition
    assert f"at {REPLICATE_DF_FLOOR} or more degrees of freedom" in raised.value.refusal.condition
    assert "{floor}" not in raised.value.refusal.condition


def test_t19_the_floor_refusal_renders_the_floor_it_is_given() -> None:
    """A floor other than the default must reach the text (the message once printed ``{floor}``)."""
    condition = replicate_module.refit_floor_refusal("a design", 6.0, floor=31).condition
    assert "at 31 or more degrees of freedom" in condition
    assert "{" not in condition


def test_t19_a_learner_the_refit_does_not_admit_names_the_route() -> None:
    from sklearn.ensemble import RandomForestClassifier

    frame, design = _brr_frame(L=16, per=4)
    estimator = TMLE(
        outcome_learner=RandomForestClassifier(n_estimators=5),
        treatment_learner=LogisticRegression(),
        cross_fit=False,
        replicate_variance="refit",
    )
    with pytest.raises(CapabilityError) as raised:
        _fit(estimator, _data(frame, replicates=design))
    assert "replicate_variance='refit'" in raised.value.refusal.condition
    assert "cluster_variance" not in raised.value.refusal.condition


class _DeclaredParametric(LogisticRegression):
    """A subclass that declares the parametric family, so only its marker admits it."""

    cleverly_learner_family = "parametric"


class _DeclaredDonsker(LogisticRegression):
    """A subclass that declares the Donsker family: no regular score for the refit to stack."""

    cleverly_learner_family = "donsker"


@pytest.mark.parametrize(
    ("learner", "admitted"),
    [
        (_DeclaredParametric(), True),
        (_DeclaredDonsker(), False),
        # Penalty selection keeps the fit Donsker but loses the regular score (X129).
        ("LogisticRegressionCV", False),
    ],
)
def test_t19_the_refit_reads_the_parametric_learner_marker(learner: Any, admitted: bool) -> None:
    """The refit admits a nuisance only when ``learner_family`` reads it parametric.

    The refit agrees with the linearized replicate variance to first order only for nuisances
    fitted by finite-dimensional smooth estimating equations, which is the ``"parametric"``
    reading of :func:`cleverly._support.nuisance_class`. A Donsker reading, declared or a
    penalty-selecting class, is refused.
    """
    if learner == "LogisticRegressionCV":
        from sklearn.linear_model import LogisticRegressionCV

        learner = LogisticRegressionCV(cv=2)
    frame, design = _brr_frame(L=16, per=4)
    estimator = TMLE(
        outcome_learner=learner,
        treatment_learner=LogisticRegression(),
        cross_fit=False,
        replicate_variance="refit",
        random_state=0,
        estimands=["ate"],
    )
    data = _data(frame, replicates=design)
    refusal = estimator._jackknife_data_refusal(data, "refit")
    if admitted:
        assert refusal is None
        return
    assert refusal is not None
    assert refusal.reason is RefusalReason.INFERENCE_GAP
    assert f"the outcome learner {type(learner).__name__}" in refusal.condition
    assert "replicate_variance='refit'" in refusal.condition


def test_t19_the_backstop_withholds_a_narrow_estimate() -> None:
    J = 32
    psu = np.repeat(np.arange(J), 3)
    rw = _resolve(_jk1(psu), "JK1")
    rng = np.random.default_rng(0)
    full = rng.normal(size=psu.size)
    narrow = np.where(psu < 6, full, 0.0)
    estimates = {
        name: make_estimate(name, 0.1, curve, n=psu.size, rule_widened=False, cluster=psu)
        for name, curve in (("wide", full), ("narrow", narrow))
    }
    refits = [
        (
            r,
            {
                "wide": replace(estimates["wide"], psi=0.1 + 0.01 * rng.normal()),
                "narrow": replace(estimates["narrow"], psi=0.1 + 0.01 * rng.normal()),
            },
            "",
        )
        for r in range(J)
    ]
    out = refit_estimates(estimates, refits, rw, support_of=None)
    assert out["narrow"].inference == REPLICATE_REFIT_FLOOR_STATUS
    assert not out["narrow"].supplies_inference
    assert out["wide"].supplies_inference
    # A result reads one status over estimates that differ, and a contrast takes the withheld one.
    assert reported_status(out) == "influence_curve"
    assert inference_status(out, ("wide", "narrow")) == REPLICATE_REFIT_FLOOR_STATUS
    failed = [(r, estimates, "") for r, estimates, _ in refits[1:]]
    failed.insert(0, (0, {"wide": refits[0][1]["wide"]}, "the refit failed"))
    out = refit_estimates(estimates, failed, rw, support_of=None)
    assert out["narrow"].inference == REPLICATE_REFIT_STATUS
    assert reported_status(out) == "influence_curve"
    assert inference_status(out, ("wide", "narrow")) == REPLICATE_REFIT_STATUS


@pytest.mark.parametrize(
    "operation",
    [
        lambda result: result.diagnostics.truncation_curve(),
        lambda result: result.sensitivity.marginal_bounds(),
    ],
    ids=["truncation_curve", "marginal_bounds"],
)
def test_t19_refit_limits_refuse_with_the_route(operation: Any) -> None:
    """A limit that would need one refit per column at every point names the linearized route."""
    frame, design = _brr_frame()
    result = _fit(_tmle(replicate_variance="refit"), _data(frame, replicates=design))
    with pytest.raises(CapabilityError) as caught:
        operation(result)
    refusal = caught.value.refusal
    assert refusal.reason is RefusalReason.INFERENCE_GAP
    assert refusal.roadmap == "F28"
    assert "replicate_variance='linearized'" in refusal.alternative


def _baseline_strata_frame(small: int, J: int = 32) -> pd.DataFrame:
    frame = _point_frame(J=J, per=8, seed=5)
    return frame.assign(bs=(frame["psu"] < small).astype(int))


def _glm_refit() -> TMLE:
    from cleverly.learners import GLM

    return TMLE(
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        cross_fit=False,
        random_state=0,
        replicate_variance="refit",
        estimands=["ate"],
    )


def _strata_data(frame: pd.DataFrame, design: ReplicateDesign) -> CausalData:
    return CausalData.from_frame(
        frame,
        outcome="y",
        treatment="a",
        covariates=["w1", "bs"],
        weights="wt",
        strata=["bs"],
        replicates=design,
    )


@pytest.mark.parametrize(
    "design",
    [
        _jk1_design(32),
        ReplicateDesign(
            columns=tuple(f"jk{g}" for g in range(32)),
            type="other",
            scale=31 / 32,
            rscales=(1.0,) * 32,
            degf=40,
        ),
    ],
    ids=["JK1", "other-degf40"],
)
def test_t19_a_baseline_stratum_below_the_floor_refuses_naming_it(
    design: ReplicateDesign,
) -> None:
    """M3: 6 of 32 PSUs in one baseline stratum read df 5, whatever degf= declares."""
    data = _strata_data(_baseline_strata_frame(6), design)
    with pytest.raises(CapabilityError) as raised:
        _fit(_glm_refit(), data)
    assert raised.value.refusal.roadmap == "F28"
    assert "baseline stratum" in raised.value.refusal.condition
    assert "baseline stratum bs=1 with 5 degrees of freedom" in raised.value.refusal.condition


def test_t19_a_subset_below_the_floor_refuses_and_the_floor_plus_one_runs() -> None:
    frame = _point_frame(J=32, per=8, seed=5)
    data = _data(frame, replicates=_jk1_design(32))
    with pytest.raises(CapabilityError) as raised:
        _fit(_glm_refit(), data.subset(np.flatnonzero(frame["psu"].to_numpy() < 6)))
    assert "a design" in raised.value.refusal.condition
    # A baseline stratum of 16 PSUs reads df 15, the floor itself, and fits.
    result = _fit(_glm_refit(), _strata_data(_baseline_strata_frame(16), _jk1_design(32)))
    assert result["ate"].replicate is not None and result["ate"].replicate.route == "refit"
    assert result["ate"].supplies_inference


def test_t19_drtmle_ep_and_a_continuous_treatment_refuse_the_refit_each_in_its_words() -> None:
    from sklearn.linear_model import LinearRegression

    from cleverly.estimators.ep import EP_INTERVAL_REFUSAL
    from cleverly.methods import EPMethod, Inference

    frame, design = _brr_frame(L=16, per=10)
    data = _data(frame, replicates=design)
    guarded = _guarded()
    guarded.replicate_variance = "refit"
    with pytest.raises(CapabilityError) as raised:
        _fit(guarded, data)
    assert "DR-TMLE reduced regressions" in raised.value.refusal.condition
    continuous = CausalData.from_frame(
        frame.assign(a=frame["w1"] * 0.5 + np.random.default_rng(0).normal(size=len(frame))),
        outcome="y",
        treatment="a",
        covariates=["w1"],
        weights="wt",
        replicates=design,
        treatment_kind="continuous",
    )
    estimator = TMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LinearRegression(),
        cross_fit=False,
        random_state=0,
        replicate_variance="refit",
    )
    with pytest.raises(CapabilityError) as raised:
        _fit(estimator, continuous)
    assert "continuous-treatment fit" in raised.value.refusal.condition
    with pytest.raises(MethodConfigurationError) as raised_ep:
        EPMethod(inference=Inference(replicate_variance="refit"))
    assert raised_ep.value.refusal == EP_INTERVAL_REFUSAL


def test_t20_the_support_tier_reads_each_baseline_stratum_df() -> None:
    """M3: a baseline stratum of 6 PSUs puts a df-31 design below the floor."""
    from cleverly._support import classify_point_fit, replicate_design_df

    small = _strata_data(_baseline_strata_frame(6), _jk1_design(32))
    whole = _data(_point_frame(J=32, per=8, seed=5), replicates=_jk1_design(32))
    assert replicate_design_df(small) == 5
    assert replicate_design_df(whole) == 31
    for data, tier in ((small, "replicate_below_floor"), (whole, "replicate")):
        key = classify_point_fit(_tmle(), data, ("ate",), source="test").key
        assert key.dependence == tier


def test_t20_an_estimate_on_few_psus_reads_below_the_floor_on_a_wide_design() -> None:
    """Review 2 M1: an indicator projection over 6 of 64 PSUs has df 3 on a df-32 design."""
    from cleverly._support import classify_point_fit, replicate_design_df
    from cleverly.bases import Indicators, Modifiers
    from cleverly.effect_modification import EffectModification

    frame, design = _brr_frame(L=32, per=10)
    frame["reg"] = (frame["st"] < 3).astype(int)
    data = CausalData.from_frame(
        frame,
        outcome="y",
        treatment="a",
        covariates=["w1", "reg"],
        weights="wt",
        replicates=design,
    )
    projection = EffectModification(
        Indicators("reg", levels=(0, 1), intercept=False),
        Modifiers(["reg"], levels={"reg": (0, 1)}),
        "difference",
    )
    estimator = _tmle(effect_modification=projection)
    result = _fit(estimator, data)
    assert replicate_design_df(data) == 32
    key = classify_point_fit(estimator, data, tuple(result.estimates), source="test").key
    assert key.dependence == "replicate"
    narrow = result.estimates["cate_projection[reg[1]]"]
    wide = result.estimates["cate_projection[reg[0]]"]
    assert narrow.reference_df is not None and narrow.reference_df < REPLICATE_DF_FLOOR
    assert wide.reference_df is not None and wide.reference_df >= REPLICATE_DF_FLOOR
    # The old rule read the fit's key alone, so neither estimate named the floor.
    assert REPLICATE_BELOW_FLOOR_REASON in narrow.support.reason
    assert REPLICATE_BELOW_FLOOR_REASON not in wide.support.reason


# ---- T20 and the registry --------------------------------------------------------------------


@pytest.mark.parametrize(("J", "dependence"), [(7, "replicate_below_floor"), (16, "replicate")])
def test_t20_the_dependence_readers(J: int, dependence: str) -> None:
    from sklearn.ensemble import RandomForestClassifier

    from cleverly._support import adaptive_nuisance_shortfall, classify_point_fit, support_for

    frame = _point_frame(J=J, per=10)
    data = _data(frame, replicates=_jk1_design(J))
    classification = classify_point_fit(_tmle(), data, ("ate",), source="test")
    key = classification.key
    assert key.dependence == dependence
    assert dict(key.options)["replicate_type"] == "JK1"
    assert dict(key.options)["replicate_variance"] == "linearized"
    # The X54 (h) qualifier reads the t tier only, so a replicate key never carries it. The
    # X129 Donsker gate reads the splitting, not the dependence tier: an in-sample replicate
    # fit with a forest still needs a Donsker nuisance, as the linearized variance does.
    assert _adaptive_qualifiers(key, [RandomForestClassifier()]) == frozenset({IN_SAMPLE_ADAPTIVE})
    assert ADAPTIVE_NUISANCE not in _adaptive_qualifiers(key, [RandomForestClassifier()])
    assert _adaptive_qualifiers(key, [LogisticRegression()]) == frozenset()
    assert adaptive_nuisance_shortfall(classification, "point") is None
    reason = support_for(classification, "influence_curve", J - 1).reason
    assert (REPLICATE_BELOW_FLOOR_REASON in reason) == (dependence == "replicate_below_floor")


def test_a_sampling_design_beside_replicates_refuses_naming_the_replicates() -> None:
    """A two-phase design replaces the full-sample weight the replicate columns replicate.

    The replicate PSU groups are the data's clusters, so without its own refusal the fit met
    the two-phase cluster refusal, which names a declaration the user did not make.
    """
    from cleverly import ATE, CausalStudy, PointTreatment, TMLEMethod
    from cleverly.estimators.two_phase import CLUSTER_REFUSAL, REPLICATES_REFUSAL

    frame, design = _brr_frame(L=16, per=4)
    frame["c"] = (np.arange(len(frame)) % 2).astype(int)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="y",
            treatment="a",
            adjustment=("w1",),
            weights="wt",
            replicates=design,
            phase_two="c",
            phase_one=("w1", "a"),
        ),
    )
    with pytest.raises(CapabilityError) as raised:
        study.estimate(
            ATE(),
            TMLEMethod(),
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
        )
    assert raised.value.refusal == REPLICATES_REFUSAL
    assert raised.value.refusal != CLUSTER_REFUSAL


def test_t11_ratio_of_two_means_reads_the_replicate_covariance() -> None:
    """``ratio()`` of a replicate fit: the log-ratio delta method on the replicate covariance
    (X2 PR 2 review, B2: it read the PSU cluster rule before)."""
    frame, design = _brr_frame()
    result = _fit(_tmle(), _data(frame, replicates=design))
    rw = result.data.replicates
    ratio = result.ratio("ey1", "ey0")
    curves = np.column_stack([result["ey1"].influence_curve, result["ey0"].influence_curve])
    sigma = replicate_covariance(curves, rw)
    gradient = np.array([1.0 / result["ey1"].psi, -1.0 / result["ey0"].psi])
    assert ratio.variance_source == "replicate"
    assert ratio.reference_df == 16
    # The ratio takes the arm leverage factor at the smaller of its two arms' counts.
    expected = float(np.sqrt(gradient @ sigma @ gradient * _multiplier(ratio)))
    assert ratio.std_error == pytest.approx(expected, rel=1e-10)
    # The mutation: the PSU cluster variance of the same curve is another number.
    clustered = np.sqrt(influence_variance(ratio.influence_curve, frame["psu"].to_numpy()))
    assert _relative(float(clustered), ratio.std_error) > MUTATION_FLOOR


def test_live_psu_counts_and_fold_draws() -> None:
    from cleverly.learners.crossfit import _psu_layout

    paired = np.arange(16000)
    assert _psu_layout(paired, paired // 2, 10, None)[-2:] == ([2] * 8000, 2)
    rng = np.random.default_rng(117)
    for seed in range(64):
        layers = np.repeat(np.arange(-7, 8, 3), rng.integers(3, 13, 5))
        groups = rng.permutation(np.repeat(np.arange(len(layers)), rng.integers(1, 5, len(layers))))
        strata = layers[groups]
        positive = rng.random(len(groups)) > 0.3
        if seed % 4 == 0:
            positive[strata == 2] = False
        requested = int(rng.integers(2, 11))
        ordered, sizes, resolved = _psu_layout(groups, strata, requested, positive)[-3:]
        np.testing.assert_array_equal(ordered, np.unique(strata))
        live = np.isin(np.arange(len(layers)), groups[positive])
        assert sizes == [int(np.count_nonzero(live & (layers == h))) for h in ordered]
        assert resolved == min(requested, min(sizes))
        if resolved < 2:
            with pytest.raises(CapabilityError) as exc:
                psu_balanced_folds(groups, strata, requested, seed, positive=positive)
            assert f"design stratum {ordered[np.argmin(sizes)]} " in str(exc.value)
            continue
        draw = np.random.RandomState(seed)
        expected = np.empty_like(groups)
        for h in ordered:
            for status in (True, False):
                members = np.flatnonzero((layers == h) & (live == status))
                if members.size:
                    order = draw.permutation(members)
                    start = draw.randint(resolved)
                    for i, group in enumerate(order):
                        expected[groups == group] = (start + i) % resolved
        folds = psu_balanced_folds(groups, strata, requested, seed, positive=positive)
        np.testing.assert_array_equal(folds.assignment, expected)


def test_a_cross_fitting_split_given_to_refit_refuses_the_replicate_refit() -> None:
    """``cross_fit=False`` passes the configuration check, so the realized split is read too."""
    frame = _point_frame(J=20, per=12, seed=5)
    data = _data(frame, replicates=_jk1_design(20))
    split = Folds(frame["psu"].to_numpy() % 5, 5)
    with pytest.raises(CapabilityError) as raised:
        _glm_refit().refit(data, frozen_folds=(split,))
    assert raised.value.refusal == replace(
        CROSS_FIT_REFIT_REFUSAL, alternative=REFIT_SPLIT_ALTERNATIVE
    )
