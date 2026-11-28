"""The classifier ratio route's dose second-order candidates (Fix-18).

The package default classifier of the ratio route gains :class:`DoseSecondOrder` at two ridge
levels when the route passes the dose's columns (:func:`ratio_library`).  These tests pin the
candidate's basis by exact log-odds recovery, with a mutation control for each block a
homoscedastic law cannot see, and pin where the candidates do and do not reach.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from cleverly.data.validate import component_dose_layout
from cleverly.learners import SuperLearner
from cleverly.learners import library as library_module
from cleverly.learners.crossfit import make_folds
from cleverly.learners.density_ratio import classifier_ratio, plan_classifier_ratio
from cleverly.learners.library import (
    DOSE_SECOND_ORDER_C,
    DoseSecondOrder,
    UnitGroupedLogisticCV,
    ratio_library,
)
from cleverly.learners.screeners import ScreenedLearner

#: Root-mean-square log-odds error the candidate must reach on 20,000 exact units.  Measured at
#: 0.006 to 0.015 over seeds 0 to 3 at both ridge levels and on the joint scale; each mutation
#: reads 0.187 to 0.230.  Both bounds keep at least twice that headroom.
RECOVERY_TOLERANCE = 0.04
MUTATION_FLOOR = 0.09
SCALE = 1.25


def _stack(dose: np.ndarray, assigned: np.ndarray, history: np.ndarray):
    x = np.vstack([np.column_stack([dose, history]), np.column_stack([assigned, history])])
    y = np.concatenate([np.zeros(len(dose)), np.ones(len(dose))])
    return x, y


def _heteroscedastic(seed: int, n: int = 20_000):
    """A ~ N(mu, 1 / (1 + 0.9 h)) given h; the scale policy d(a) = 1.25 a.

    With precision linear in h the true log odds of the stacked label are exactly
    ``-log c + a^2 (1 - 1/c^2) p(h) / 2 + a mu (1/c - 1) p(h)`` with ``p(h) = s0 + s1 h``:
    an a^2 h term the candidate must carry.
    """
    rng = np.random.default_rng(seed)
    h = rng.uniform(-1.0, 1.0, n)
    precision = 1.0 + 0.9 * h
    mu = 0.5
    a = mu + rng.normal(size=n) / np.sqrt(precision)
    x, y = _stack(a, SCALE * a, h)

    def truth(dose: np.ndarray, hist: np.ndarray) -> np.ndarray:
        p = 1.0 + 0.9 * hist
        return (
            -np.log(SCALE) + dose**2 * (1 - 1 / SCALE**2) * p / 2 + dose * mu * (1 / SCALE - 1) * p
        )

    return x, y, truth


def _log_odds(model, x: np.ndarray) -> np.ndarray:
    u = model.predict_proba(x)[:, 1]
    return np.log(u / (1 - u))


class _WithoutSquaredHistory(DoseSecondOrder):
    """Mutation: the a^2 h block deleted."""

    def _features(self, X):  # type: ignore[no-untyped-def]
        full = super()._features(X)
        width = np.asarray(X).shape[1] - len(self.dose_columns)
        return full[:, : full.shape[1] - width]


@pytest.mark.parametrize("C", DOSE_SECOND_ORDER_C)
def test_the_candidate_recovers_heteroscedastic_scale_log_odds(C: float) -> None:
    x, y, truth = _heteroscedastic(0)
    model = DoseSecondOrder((0,), C=C).fit(x, y)
    grid = x[: len(x) // 2]
    error = np.sqrt(np.mean((_log_odds(model, grid) - truth(grid[:, 0], grid[:, 1])) ** 2))
    assert error < RECOVERY_TOLERANCE


def test_deleting_the_squared_history_block_fails_the_recovery() -> None:
    x, y, truth = _heteroscedastic(0)
    model = _WithoutSquaredHistory((0,), C=100.0).fit(x, y)
    grid = x[: len(x) // 2]
    error = np.sqrt(np.mean((_log_odds(model, grid) - truth(grid[:, 0], grid[:, 1])) ** 2))
    assert error > MUTATION_FLOOR


class _WithoutCrossTerm(DoseSecondOrder):
    """Mutation: the a_1 a_2 column deleted (it follows a and a^2 in the basis)."""

    def _features(self, X):  # type: ignore[no-untyped-def]
        full = super()._features(X)
        d = len(self.dose_columns)
        return np.delete(full, 2 * d, axis=1)


def _correlated(seed: int, n: int = 20_000):
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, 0.8], [0.8, 1.0]])
    a = rng.multivariate_normal([0.0, 0.0], cov, size=n)
    h = rng.uniform(-1.0, 1.0, n)
    x, y = _stack(a, SCALE * a, h)
    inverse = np.linalg.inv(cov)

    def truth(dose: np.ndarray) -> np.ndarray:
        quad = np.einsum("ij,jk,ik->i", dose, inverse, dose)
        return -2 * np.log(SCALE) + quad * (1 - 1 / SCALE**2) / 2

    return x, y, truth


def test_a_joint_scale_needs_the_cross_term() -> None:
    x, y, truth = _correlated(1)
    grid = x[: len(x) // 2]
    full = DoseSecondOrder((0, 1), C=100.0).fit(x, y)
    cut = _WithoutCrossTerm((0, 1), C=100.0).fit(x, y)
    good = np.sqrt(np.mean((_log_odds(full, grid) - truth(grid[:, :2])) ** 2))
    bad = np.sqrt(np.mean((_log_odds(cut, grid) - truth(grid[:, :2])) ** 2))
    assert good < RECOVERY_TOLERANCE
    assert bad > MUTATION_FLOOR


def test_a_near_separable_step_column_stays_finite() -> None:
    rng = np.random.default_rng(2)
    n = 2_000
    a = rng.normal(size=n)
    step_observed = np.zeros(n)
    step_assigned = (rng.uniform(size=n) < 0.1).astype(float)
    h = rng.normal(size=n)
    x = np.vstack(
        [np.column_stack([a, step_observed, h]), np.column_stack([SCALE * a, step_assigned, h])]
    )
    y = np.concatenate([np.zeros(n), np.ones(n)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = DoseSecondOrder((0,), C=100.0).fit(x, y)
    u = model.predict_proba(x)[:, 1]
    assert np.all(np.isfinite(u)) and np.all((u > 0) & (u < 1))


def test_atom_indicators_are_not_multiplied_by_their_own_dose() -> None:
    x = np.array([[0.0, 1.0, 2.0], [1.5, 0.0, 3.0], [2.5, 0.0, 4.0]])
    owned = DoseSecondOrder((0,), ((1,),)).fit(np.vstack([x, x]), np.array([0, 0, 0, 1, 1, 1]))
    free = DoseSecondOrder((0,)).fit(np.vstack([x, x]), np.array([0, 0, 0, 1, 1, 1]))
    # a, a^2, h (2 columns), then a h and a^2 h over the history only, or over both columns.
    assert owned._features(x).shape[1] == 2 + 2 + 2
    assert free._features(x).shape[1] == 2 + 2 + 4


def test_the_layout_names_only_continuous_columns() -> None:
    # A dose with two atoms, a three-level label, then a dose without atoms.
    doses, atoms = component_dose_layout(
        [(), ("a", "b", "c"), ()], ["dose", "label", "other"], {"dose": (0.0, 1.0)}
    )
    assert doses == (0, 5)
    assert atoms == ((1, 2), ())


def test_the_package_default_gains_the_candidates() -> None:
    default = SuperLearner(task="classification", n_folds=3, clip=(0.0, 1.0), random_state=7)
    out = ratio_library(default, (0,))
    names = [name for name, _ in out.library]
    assert names[:3] == ["hist_gradient_boosting", "random_forest", "lasso"]
    assert names[3:] == [f"dose_second_order_c{c:g}" for c in DOSE_SECOND_ORDER_C]
    assert isinstance(dict(out.library)["lasso"], UnitGroupedLogisticCV)
    assert (out.n_folds, out.clip, out.random_state) == (3, (0.0, 1.0), 7)
    assert default.library is None


def test_any_other_learner_is_used_as_given() -> None:
    explicit = SuperLearner(library=[LogisticRegression()], task="classification")
    bare = LogisticRegression()
    default = SuperLearner(task="classification")
    assert ratio_library(explicit, (0,)) is explicit
    assert ratio_library(bare, (0,)) is bare
    # A categorical treatment passes no dose columns.
    assert ratio_library(default, ()) is default


def test_a_screened_default_is_augmented_behind_its_screen() -> None:
    screened = ScreenedLearner(SuperLearner(task="classification"), screen=object())
    out = ratio_library(screened, (0,))
    assert isinstance(out, ScreenedLearner) and out.screen is screened.screen
    assert out.learner.library is not None


def test_the_planner_counts_the_candidates_only_with_dose_columns() -> None:
    folds = make_folds(200, 2, random_state=0)
    default = SuperLearner(task="classification", n_folds=2, random_state=0)
    with_dose = plan_classifier_ratio(default, 200, folds, dose_columns=(0,))
    without = plan_classifier_ratio(default, 200, folds)
    assert with_dose.candidate_fits > without.candidate_fits


def test_the_route_gives_the_candidates_weight_on_a_scale_policy(monkeypatch) -> None:
    """On the heteroscedastic law, the route's default with the candidates beats the cheap base.

    The base-only error over the candidates' error read 8.5 to 79 over seeds 0 to 3; the test
    asks for 2.
    """
    monkeypatch.setattr(
        library_module,
        "default_library",
        lambda task, random_state=None: [("logistic", LogisticRegression(max_iter=1000))],
    )
    rng = np.random.default_rng(3)
    n = 2_000
    h = rng.uniform(-1.0, 1.0, n)
    a = 0.5 + rng.normal(size=n) / np.sqrt(1.0 + 0.9 * h)
    true_log = (
        -np.log(SCALE)
        + a**2 * (1 - 1 / SCALE**2) * (1 + 0.9 * h) / 2
        + a * 0.5 * (1 / SCALE - 1) * (1 + 0.9 * h)
    )
    folds = make_folds(n, 2, random_state=0)
    default = SuperLearner(task="classification", n_folds=2, clip=(0.0, 1.0), random_state=0)

    def fitted(dose_columns):  # type: ignore[no-untyped-def]
        (ratio,) = classifier_ratio(
            default,
            h.reshape(-1, 1),
            a,
            ((1.0, SCALE * a),),
            np.ones(n),
            folds,
            evaluate_at=[a],
            dose_columns=dose_columns,
        )
        return ratio

    truth = np.exp(true_log)
    with_candidates = np.mean((fitted((0,)) - truth) ** 2)
    base_only = np.mean((fitted(()) - truth) ** 2)
    assert with_candidates < base_only / 2
