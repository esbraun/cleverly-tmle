"""Two classes other than 0 and 1 (audit findings X146-F2 and X146-F8).

``predict_probabilities`` read two wanted classes through ``predict_mean``, which returns the
probability of the class equal to 1, so classes ``(1, 2)`` came back swapped. That reached the
atom classifier of a dose density whose fit rows all sit on two declared atoms, and the
categorical covariate models of the parametric g-formula. A ``SuperLearner`` fitted on two labels
other than 0 and 1 scored its candidates with the raw labels in a 0/1 log-likelihood and reported
``classes_`` as ``[0, 1]``. Each test below fails on the code before the fix.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly import SuperLearner
from cleverly.estimators._nuisance import fit_mixed_density
from cleverly.exceptions import DataError
from cleverly.learners._fitting import predict_probabilities
from cleverly.learners.crossfit import Folds


def _law(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    share = 1 / (1 + np.exp(-(1.2 + x[:, 0])))  # P(the larger label | x), mean about 0.73
    return x, share


def _labels(share: np.ndarray, low: float, high: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.where(rng.uniform(size=share.size) < share, high, low)


@pytest.mark.parametrize(("low", "high"), [(0.0, 1.0), (1.0, 2.0), (0.0, 2.0), (1.0, 3.0)])
def test_two_wanted_classes_follow_their_labels(low: float, high: float) -> None:
    x, share = _law()
    y = _labels(share, low, high)
    model = LogisticRegression().fit(x, y)
    proba = predict_probabilities(model, x, [low, high])
    # Each column is the probability of its own label: the larger label's column tracks the
    # true share, and the columns sum to one.
    assert np.corrcoef(proba[:, 1], share)[0, 1] > 0.95
    assert abs(proba[:, 1].mean() - (y == high).mean()) < 0.01
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_zero_one_classes_keep_the_complement_path() -> None:
    x, share = _law()
    y = _labels(share, 0.0, 1.0)
    model = LogisticRegression().fit(x, y)
    proba = predict_probabilities(model, x, [0.0, 1.0])
    positive = model.predict_proba(x)[:, 1]
    np.testing.assert_array_equal(proba[:, 1], positive)
    np.testing.assert_array_equal(proba[:, 0], 1.0 - positive)


@pytest.mark.parametrize("learner", ["logistic", "super_learner"])
def test_two_atom_density_reads_each_atom(learner: str) -> None:
    x, share = _law()
    dose = _labels(share, 0.0, 5.0)  # every row on one of the two declared atoms
    model = (
        LogisticRegression()
        if learner == "logistic"
        else SuperLearner(
            library=[("lr", LogisticRegression())], task="classification", n_folds=3, random_state=0
        )
    )
    folds = Folds(np.arange(dose.size) % 3, 3)
    density, _ = fit_mixed_density(model, x, dose, np.ones(dose.size), folds, atoms=(0.0, 5.0))
    probabilities = np.asarray(density.atom_probabilities)
    assert np.corrcoef(probabilities[:, 1], share)[0, 1] > 0.95
    assert abs(probabilities[:, 1].mean() - (dose == 5.0).mean()) < 0.02


def _library() -> list[tuple[str, object]]:
    return [
        ("logit", LogisticRegression()),
        ("tree", DecisionTreeClassifier(max_depth=3, random_state=0)),
    ]


class TestSuperLearnerLabels:
    def test_labels_other_than_zero_one_keep_their_classes(self) -> None:
        x, share = _law()
        y = _labels(share, 1.0, 2.0)
        fitted = SuperLearner(
            library=_library(), task="classification", n_folds=3, random_state=1
        ).fit(x, y)
        np.testing.assert_array_equal(fitted.classes_, [1.0, 2.0])
        assert abs(fitted.predict_proba(x)[:, 1].mean() - (y == 2.0).mean()) < 0.01

    def test_relabelling_moves_no_weight_or_risk(self) -> None:
        x, share = _law()
        y = _labels(share, 0.0, 1.0)
        zero_one = SuperLearner(
            library=_library(), task="classification", n_folds=3, random_state=1
        ).fit(x, y)
        one_two = SuperLearner(
            library=_library(), task="classification", n_folds=3, random_state=1
        ).fit(x, y + 1.0)
        np.testing.assert_allclose(one_two.coef_, zero_one.coef_, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(one_two.cv_risk_, zero_one.cv_risk_, rtol=1e-12)
        np.testing.assert_allclose(one_two.predict_proba(x), zero_one.predict_proba(x), rtol=1e-12)

    def test_string_labels_are_refused_by_name(self) -> None:
        x, share = _law(200)
        y = np.where(_labels(share, 0.0, 1.0) == 1.0, "yes", "no")
        with pytest.raises(DataError, match="numeric target"):
            SuperLearner(library=_library(), task="classification", n_folds=3, random_state=1).fit(
                x, y
            )


def test_a_refit_on_zero_one_clears_the_original_labels() -> None:
    x, share = _law()
    model = SuperLearner(library=_library(), task="classification", n_folds=3, random_state=1)
    model.fit(x, _labels(share, 1.0, 2.0))
    model.fit(x, _labels(share, 0.0, 1.0))
    np.testing.assert_array_equal(model.classes_, [0.0, 1.0])
    assert not hasattr(model, "binary_classes_")


def test_a_wanted_class_the_learner_never_saw_reads_zero() -> None:
    x, share = _law()
    model = LogisticRegression().fit(x, _labels(share, 1.0, 2.0))
    probabilities = predict_probabilities(model, x, np.array([2.0, 5.0]))
    np.testing.assert_allclose(probabilities[:, 0], model.predict_proba(x)[:, 1])
    np.testing.assert_array_equal(probabilities[:, 1], 0.0)
