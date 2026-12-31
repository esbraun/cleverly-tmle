"""How far a fold-targeted 95% interval falls short when validation folds are thin.

``average_effect`` fits ``TMLE`` with random folds, as a user call does, and counts how often the
interval of the average effect holds the truth. ``saturated_model`` writes out the variance and
the reference of an intercept-and-arm working model by hand, for folds with as many rows of each
arm as given, and counts the same.

``three_terms`` fits a working model with an intercept, the arm and a covariate on folds that hold
two rows of each arm, on one fixed split.

Run from the repository root; it writes ``reading.csv`` beside this file::

    python -m tests.diagnostics.x402_thin_folds.run
"""

from __future__ import annotations

import csv
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import stdtrit
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression

from cleverly.estimators import TMLE, TMLEResult
from cleverly.msm import MSM

SEED = 700_000
FITS = 1_000
DRAWS = 20_000

#: Rows of each arm in a fold, and folds, of each setting of the working model.
MODEL_SETTINGS = ((1, 20), (2, 20), (5, 10), (30, 4))

#: Rows, folds, targeting scheme and fold evaluation of each setting of the average effect.
SETTINGS = (
    (100, 10, "pooled", False),
    (100, 10, "fold", False),
    (100, 10, "fold", True),
    (60, 15, "pooled", False),
    (60, 15, "fold", False),
    (60, 15, "fold", True),
    (40, 20, "pooled", False),
    (40, 20, "fold", False),
    (40, 20, "fold", True),
)


def one_fit(task: tuple[int, int, str, bool, int]) -> tuple[float, float, bool]:
    """The estimate, its variance, and whether its interval holds the true effect of 1."""
    n, n_folds, scheme, evaluated, seed = task
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    a = rng.permutation(np.arange(n) % 2)
    y = 0.5 * x + a + rng.normal(size=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = (
            TMLE(
                n_folds=n_folds,
                targeting_scheme=scheme,
                cv_evaluation=evaluated,
                estimands=("ate",),
                outcome_learner=LinearRegression(),
                treatment_learner=DummyClassifier(),
                q_bounds=(-12.0, 12.0),
                random_state=seed,
                simultaneous=False,
            )
            .fit(
                pd.DataFrame({"x": x, "a": a, "y": y}), outcome="y", treatment="a", covariates=["x"]
            )
            .single()
        )
    (estimate,) = result.estimates.values()
    low, high = estimate.ci
    return estimate.psi, estimate.variance, bool(low <= 1.0 <= high)


def average_effect(pool: ProcessPoolExecutor) -> list[dict[str, object]]:
    """One row for each of :data:`SETTINGS`, on the same samples for each number of rows."""
    rows = []
    for n, n_folds, scheme, evaluated in SETTINGS:
        tasks = [(n, n_folds, scheme, evaluated, SEED + index) for index in range(FITS)]
        psi, variance, held = map(
            np.asarray, zip(*pool.map(one_fit, tasks, chunksize=25), strict=True)
        )
        rows.append(
            {
                "estimate": "average effect",
                "rows": n,
                "folds": n_folds,
                "rows_per_arm_in_fold": n / 2 / n_folds,
                "targeting": scheme,
                "fold_evaluation": evaluated,
                "fits": FITS,
                "variance_ratio": round(float(variance.mean() / psi.var(ddof=1)), 3),
                "coverage": round(float(held.mean()), 4),
            }
        )
        print(rows[-1], flush=True)
    return rows


def saturated_model(per_arm: int, n_folds: int) -> dict[str, object]:
    """The arm coefficient of a working model that every fold's update fits with two terms.

    Constant nuisances, uniform errors, no effect. The curve, the skew-widened interval and its
    degrees of freedom are the formulas of the fitted estimate, without the library.
    """
    rng = np.random.default_rng(SEED)
    k = 2 * per_arm * n_folds
    held = 0
    ratio = 0.0
    for _ in range(DRAWS // 200):
        noise = rng.uniform(-(3**0.5), 3**0.5, (200, n_folds, per_arm, 2))
        means = noise.mean(axis=2)
        difference = means[:, :, 1] - means[:, :, 0]
        estimate = difference.mean(axis=1)
        curve = np.broadcast_to(
            ((difference - estimate[:, None]) / np.sqrt(1 - 1 / k))[:, :, None, None], noise.shape
        )
        if per_arm > 1:
            residual = (noise - means[:, :, None, :]) * [-1, 1] / np.sqrt(1 - 1 / per_arm)
            curve = curve + 2 * residual
        curve = curve.reshape(200, k)
        total = (curve**2).sum(axis=1)
        df = 2 * total**2 / ((curve**2 - total[:, None] / k) ** 2).sum(axis=1)
        df = np.maximum(5, df)
        if k < 40:
            df = np.minimum(k - 1, df)
        skew = (curve**3).sum(axis=1) / (6 * total**1.5)
        widening = np.maximum(0, -np.sign(estimate) * skew * (2 * 1.959964**2 + 1))
        variance = total / ((k - 1) * k)
        held += int(np.sum(abs(estimate) <= (stdtrit(df, 0.975) + widening) * np.sqrt(variance)))
        ratio += float(np.sum(variance * k / 4))
    return {
        "estimate": "working-model coefficient",
        "rows": k,
        "folds": n_folds,
        "rows_per_arm_in_fold": per_arm,
        "targeting": "fold",
        "fold_evaluation": False,
        "fits": DRAWS,
        "variance_ratio": round(ratio / DRAWS, 3),
        "coverage": round(held / DRAWS, 4),
    }


def _three_term_design(arm: float, data: dict[str, np.ndarray]) -> np.ndarray:
    """An intercept, the arm and the covariate."""
    x = np.asarray(data["x"], dtype=float)
    return np.column_stack([np.ones(len(x)), np.broadcast_to(arm, len(x)), x])


def _working_model(x: np.ndarray, a: np.ndarray, y: np.ndarray) -> TMLEResult:
    """The three-term fit on 20 folds. The seed is fixed, so every call draws the same folds."""
    model = MSM(
        design=_three_term_design,
        terms=("intercept", "arm", "x"),
        link="identity",
        design_kind="known",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                n_folds=20,
                targeting_scheme="fold",
                msm=model,
                outcome_learner=DummyRegressor(),
                treatment_learner=DummyClassifier(),
                q_bounds=(-4.0, 4.0),
                random_state=SEED,
                simultaneous=False,
            )
            .fit(
                pd.DataFrame({"x": x, "a": a, "y": y}), outcome="y", treatment="a", covariates=["x"]
            )
            .single()
        )


def _drawn_folds() -> tuple[tuple[int, ...], ...]:
    """The rows of the 20 folds that :func:`_working_model` draws, read from a pooled fit."""
    frame = pd.DataFrame({"x": np.arange(80.0), "a": np.arange(80) % 2, "y": np.arange(80) / 80})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drawn = (
            TMLE(
                n_folds=20,
                outcome_learner=DummyRegressor(),
                treatment_learner=DummyClassifier(),
                q_bounds=(-4.0, 4.0),
                random_state=SEED,
                simultaneous=False,
            )
            .fit(frame, outcome="y", treatment="a", covariates=["x"])
            .single()
        )
    return tuple(tuple(int(i) for i in test) for _, test in drawn.repeats[0].nuisance.folds)


def one_model(task: tuple[int, tuple[tuple[int, ...], ...]]) -> tuple[float, float, bool] | None:
    """The arm coefficient, its variance and whether its interval holds 0; ``None`` if withheld."""
    seed, folds = task
    rng = np.random.default_rng(seed)
    a = np.zeros(80, dtype=int)
    for rows in folds:
        a[rng.permutation(rows)[:2]] = 1
    result = _working_model(rng.normal(size=80), a, rng.uniform(-(3**0.5), 3**0.5, 80))
    used = tuple(tuple(int(i) for i in test) for _, test in result.repeats[0].nuisance.folds)
    assert used == folds
    estimate = list(result.estimates.values())[1]
    if not estimate.supplies_inference:
        return None
    low, high = estimate.ci
    return estimate.psi, estimate.variance, bool(low <= 0.0 <= high)


def three_terms(pool: ProcessPoolExecutor) -> dict[str, object]:
    """The arm coefficient of the three-term model on 20 folds of two rows of each arm."""
    folds = _drawn_folds()
    assert [len(rows) for rows in folds] == [4] * 20
    fits = list(pool.map(one_model, [(SEED + i, folds) for i in range(FITS)], chunksize=25))
    shown = [fit for fit in fits if fit is not None]
    psi, variance, held = map(np.asarray, zip(*shown, strict=True))
    return {
        "estimate": "working-model coefficient (three terms)",
        "rows": 80,
        "folds": 20,
        "rows_per_arm_in_fold": 2,
        "targeting": "fold",
        "fold_evaluation": False,
        "fits": len(shown),
        "variance_ratio": round(float(variance.mean() / psi.var(ddof=1)), 3),
        "coverage": round(float(held.mean()), 4),
    }


def main() -> None:
    """Write ``reading.csv``."""
    rows = [saturated_model(*setting) for setting in MODEL_SETTINGS]
    with ProcessPoolExecutor(4) as pool:
        rows = [*average_effect(pool), *rows, three_terms(pool)]
    with Path(__file__).with_name("reading.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
