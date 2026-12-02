"""The R ``txshift`` comparator inputs of ``two-phase-tmle`` (X7 study S3), checked before any R run.

:func:`_txshift` is ``txshift`` 0.4.0's augmented TMLE (``tmle_txshift``, ``ipcw_eif_update``,
``fit_fluctuation``, ``eif`` and ``est_Hn``, with the standard fluctuation and
``eif_reg_type = "glm"``) in NumPy, reading only the columns R reads.  The tests hold it to the
committed subject rows within the declared agreement, show why the runner stops after one loop
pass, and check that each declared mutation reaches what its smoke reads.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from tests.studies import _two_phase_tmle_law as law
from tests.studies import two_phase_tmle as study
from tests.studies import two_phase_txshift_reference as reference
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import replicate_seed

pytestmark = pytest.mark.xdist_group("two_phase_txshift_reference")

ARTIFACTS = ROOT / "tests" / "canonical" / "two_phase_tmle"
LABELS = tuple(study.label(arm, reference.FAMILY) for arm in reference.ARMS)
#: Replicates the agreement tests read; 6 is a declared-route draw that takes a second loop pass.
REPLICATES = (0, 2, 6, 9)
SECOND_PASS = 6
NEG_EPS = np.finfo(float).eps / 2  # R's .Machine$double.neg.eps


def _logistic(
    design: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted logistic MLE by Newton's method, as ``glm(family = binomial)`` converges."""
    weights = np.ones(len(y)) if weights is None else weights
    offset = np.zeros(len(y)) if offset is None else offset
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        mean = expit(offset + design @ beta)
        hessian = (design * (weights * mean * (1.0 - mean))[:, None]).T @ design
        step = np.linalg.solve(hessian, design.T @ (weights * (y - mean)))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    return beta


def _bounded(values: np.ndarray) -> np.ndarray:
    """``bound_precision``: exact 0 and 1 moved in by ``.Machine$double.neg.eps``."""
    return np.where(values == 0.0, NEG_EPS, np.where(values == 1.0, 1.0 - NEG_EPS, values))


def _fluctuate(y, q_no, q_up, h_no, h_shift, weights):
    offset = logit(_bounded(q_no))
    epsilon = _logistic(h_no[:, None], y, weights, offset)[0]
    return expit(offset + epsilon * h_no), expit(logit(_bounded(q_up)) + epsilon * h_shift)


def _curve(y, q_no, q_shift, h_no, weights, selected, n):
    psi = float(np.sum(weights / weights.sum() * q_shift))
    core = h_no * (y - q_no) + (q_shift - psi)
    weighted, unweighted = np.zeros(n), np.zeros(n)
    weighted[selected] = weights * core
    unweighted[selected] = core
    return psi, weighted, unweighted


def _txshift(
    frame: pd.DataFrame,
    route: str,
    *,
    max_iter: int = 0,
    complete_case: bool = False,
    augment: bool = True,
) -> tuple[float, float, int]:
    """``txshift``'s estimate, standard error and loop passes on one replicate's R columns."""
    if complete_case:
        frame = frame.loc[frame["C"] == 1.0].assign(C=1.0, **{f"pi__{route}": 1.0})
    n = len(frame)
    selected = frame["C"].to_numpy() == 1.0
    indicator = frame["C"].to_numpy(dtype=float)
    pi = frame[f"pi__{route}"].to_numpy(dtype=float)
    rows = frame.loc[selected]
    y = rows["Y"].to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(rows)), rows["A"].to_numpy(dtype=float), rows[["W1", "W2", "W3"]].to_numpy()]
    )
    weights = (indicator / pi)[selected]
    beta = _logistic(design, y, weights)
    shifted = design.copy()
    shifted[:, 1] += law.DELTA
    q = (expit(design @ beta), expit(shifted @ beta))
    g_no = np.maximum(rows["g__no"].to_numpy(), max(1.0 / len(rows), 0.01))
    h_no = rows["g__down"].to_numpy() / g_no + (rows["g__up"].to_numpy() == 0.0)
    h_shift = g_no / rows["g__up"].to_numpy()
    if complete_case or not augment:
        q_no, q_shift = _fluctuate(y, *q, h_no, h_shift, weights)
        psi, weighted, _ = _curve(y, q_no, q_shift, h_no, weights, selected, n)
        # eif(): var(eif) / length(Y), with Y the phase-two rows only.
        return psi, math.sqrt(np.var(weighted, ddof=1) / len(y)), 0
    basis = np.column_stack([np.ones(n), frame.filter(regex="^V__").to_numpy(dtype=float)])
    current, sampling = pi.copy(), indicator / pi
    mean, tolerance, passes = math.inf, 1.0 / n, 0
    while abs(mean) > tolerance and passes <= max_iter:
        passes += 1
        q_no, q_shift = _fluctuate(y, *q, h_no, h_shift, sampling[selected])
        _, _, unweighted = _curve(y, q_no, q_shift, h_no, sampling[selected], selected, n)
        coefficients, *_ = np.linalg.lstsq(basis[selected], unweighted[selected], rcond=None)
        predicted = basis @ coefficients
        offset = logit(_bounded(current))
        covariate = predicted / _bounded(current)
        updated = expit(
            offset + _logistic(covariate[:, None], indicator, None, offset)[0] * covariate
        )
        component = (indicator - updated) / updated * predicted
        sampling = indicator / updated
        q_no, q_shift = _fluctuate(y, *q, h_no, h_shift, sampling[selected])
        psi, weighted, _ = _curve(y, q_no, q_shift, h_no, sampling[selected], selected, n)
        # The loop's defect: Q* rescaled by its own range, not the outcome's.
        q = tuple((v - v.min()) / (v.max() - v.min()) for v in (q_no, q_shift))
        current = updated
        influence = weighted - component
        mean = float(influence.mean())
        variance = float(np.var(influence, ddof=1)) / n
        tolerance = math.sqrt(variance) / max(10.0, math.log(n))
    return psi, math.sqrt(variance), passes


@pytest.fixture(scope="module")
def committed() -> pd.DataFrame:
    rows = pd.read_parquet(ARTIFACTS / "replicates.parquet")
    return rows.loc[rows["scenario"] == reference.FAMILY].set_index(["replicate", "estimand"])


def _frame(replicate: int) -> pd.DataFrame:
    return study.reference_sample(reference.FAMILY, study.PRIMARY_N, replicate).frame


@pytest.mark.parametrize("replicate", REPLICATES)
def test_one_txshift_pass_agrees_with_the_committed_rows(committed, replicate):
    frame = _frame(replicate)
    for arm, label in zip(reference.ARMS, LABELS, strict=True):
        psi, std_error, passes = _txshift(frame, arm.removeprefix("augmented_"))
        row = committed.loc[(replicate, label)]
        assert passes == 1
        assert abs(psi - row["estimate"]) / row["std_error"] <= reference.AGREEMENT_BOUND
        low, high = reference.SE_RATIO_BAND
        assert low <= std_error / row["std_error"] <= high


def test_a_second_loop_pass_moves_the_estimate_by_the_rescale_defect(committed):
    """Why the runner passes ``max_iter = 0``: txshift's second pass rescales Q* by its range."""
    frame = _frame(SECOND_PASS)
    label = study.label("augmented_declared", reference.FAMILY)
    row = committed.loc[(SECOND_PASS, label)]
    psi, _, passes = _txshift(frame, "declared", max_iter=10)
    assert passes == 2
    assert abs(psi - row["estimate"]) / row["std_error"] > 0.3


def test_the_parametric_sampling_fit_is_the_subjects_pi_n():
    """The harness's nuisance error of ``pi_n`` (RMS and ratio range against the law's ``pi``)."""
    harness = pd.read_csv(ARTIFACTS / study.HARNESS_ARTIFACT)
    harness = harness.loc[harness["scenario"] == reference.FAMILY].set_index(
        ["replicate", "estimand"]
    )
    label = study.label("augmented_parametric", reference.FAMILY)
    for replicate in REPLICATES:
        frame = _frame(replicate)
        truth = law.draw(
            reference.FAMILY,
            study.PRIMARY_N,
            replicate_seed(study.STUDY, reference.FAMILY, replicate),
        )["pi"].to_numpy()
        fitted = frame["pi__parametric"].to_numpy()
        row = harness.loc[(replicate, label)]
        assert np.sqrt(np.mean((fitted - truth) ** 2)) == pytest.approx(row["pi_rmse"], rel=1e-9)
        assert (fitted / truth).min() == pytest.approx(row["pi_ratio_min"], rel=1e-9)
        assert (fitted / truth).max() == pytest.approx(row["pi_ratio_max"], rel=1e-9)
        np.testing.assert_allclose(
            frame["pi__declared"],
            np.clip(truth, reference.lower_bound(study.PRIMARY_N), reference.UPPER_BOUND),
        )


def test_the_density_columns_clear_the_floor_and_keep_every_ratio():
    frame = _frame(0)
    selected = frame["C"].to_numpy() == 1.0
    rows = frame.loc[selected]
    assert rows["g__no"].min() == pytest.approx(1.0)
    assert frame.loc[~selected, ["g__down", "g__no", "g__up", "g__upup"]].isna().all().all()
    mean = law.shift_dose_mean(rows["W2"], rows["W3"])
    exact = np.exp(-0.5 * (rows["A"] - law.DELTA - mean) ** 2 + 0.5 * (rows["A"] - mean) ** 2)
    np.testing.assert_allclose(rows["g__down"] / rows["g__no"], exact, rtol=1e-10)


def test_the_basis_spans_the_subjects_phase_one_learner():
    frame = _frame(0)
    rows = frame.loc[frame["C"] == 1.0]
    target = np.random.default_rng(0).normal(size=len(rows))
    subject = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(
        rows[list(reference.PHASE_ONE)].to_numpy(), target
    )
    basis = np.column_stack([np.ones(len(rows)), rows.filter(regex="^V__").to_numpy()])
    coefficients, *_ = np.linalg.lstsq(basis, target, rcond=None)
    np.testing.assert_allclose(
        basis @ coefficients, subject.predict(rows[list(reference.PHASE_ONE)].to_numpy()), atol=1e-9
    )
    assert np.linalg.matrix_rank(basis) == basis.shape[1]


def test_each_mutation_reaches_its_smoke_reading(committed):
    for replicate in REPLICATES[:2]:
        frame = _frame(replicate)
        for arm, label in zip(reference.ARMS, LABELS, strict=True):
            route = arm.removeprefix("augmented_")
            row = committed.loc[(replicate, label)]
            psi, _, _ = _txshift(frame, route, complete_case=True)
            assert abs(psi - row["estimate"]) / row["std_error"] >= 5.0
            _, std_error, _ = _txshift(frame, route, augment=False)
            assert std_error / row["std_error"] >= 1.3


def test_the_mutation_code_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(reference.MUTATION_ENV, raising=False)
    assert reference.mutation() == 0
    monkeypatch.setenv(reference.MUTATION_ENV, "no_augmentation")
    assert _frame(0)["design__mutation"].eq(2).all()
    monkeypatch.setenv(reference.MUTATION_ENV, "nonsense")
    with pytest.raises(ValueError, match="expected one of"):
        reference.mutation()


def test_only_the_shift_family_is_paired():
    with pytest.raises(KeyError, match="pairs 'shift' only"):
        study.reference_sample("case_cohort", study.PRIMARY_N, 0)
    assert study.COMPARATOR_DECLARATION["reference_scenarios"] == {"shift": LABELS}
