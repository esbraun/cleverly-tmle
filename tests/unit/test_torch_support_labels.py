"""Support labels of fits with a PyTorch learner, and the rows' learner exclusion (roadmap X94).

These tests need no PyTorch: a learner of :mod:`cleverly.learners.torch` constructs without it, and
the classifier reads the class before any learner runs.

An in-sample fit with a network in a nuisance slot, or among a Super Learner's candidates, carries
the ``in_sample_network`` qualifier, which no row declares, so it reads experimental. Each check has
a witness that the same fit with a parametric learner, or cross-fitted, keeps its row.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV

from cleverly._support import (
    IN_SAMPLE_NETWORK,
    IN_SAMPLE_NETWORK_REASON,
    SupportKey,
    SupportRow,
    classify,
    classify_key,
    is_network_learner,
    registered_rows,
    support_for,
)
from cleverly.estimators import TMLE
from cleverly.learners import SuperLearner
from cleverly.learners.torch import TorchMLPClassifier, TorchMLPRegressor
from cleverly.longitudinal import LTMLE
from tests.studies import support_cases


def _point(estimator: TMLE) -> Any:
    frame = support_cases.frame(400)
    return classify(*support_cases._build(estimator, frame, ("ate",)))


def _panel(n: int = 200, nodes: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, size=(n, 2))
    frame: dict[str, Any] = {"W1": w[:, 0], "W2": w[:, 1]}
    alive = np.ones(n, dtype=bool)
    for t in range(1, nodes + 1):
        a = rng.binomial(1, 0.5, size=n).astype(float)
        kept = rng.random(n) > 0.05
        y = rng.random(n) < 0.1
        frame[f"L{t}"] = np.where(alive, rng.normal(size=n), np.nan)
        frame[f"A{t}"] = np.where(alive, a, np.nan)
        frame[f"C{t}"] = np.where(alive, kept.astype(float), np.nan)
        observed = alive & kept
        frame[f"Y{t}"] = np.where(observed, y.astype(float), np.nan)
        alive = observed & ~y
    return pd.DataFrame(frame)


def _longitudinal(estimator: LTMLE, nodes: int = 3) -> Any:
    panel = _panel(nodes=nodes)
    times = range(1, nodes + 1)
    columns = {
        "treatment": [f"A{t}" for t in times],
        "baseline": ["W1", "W2"],
        "censoring": [f"C{t}" for t in times],
        "time_varying": [[f"L{t}"] for t in times],
        "outcome": [f"Y{t}" for t in times],
    }
    observed = support_cases.capture(lambda: estimator.fit(panel, **columns))
    return classify_key(observed.key, observed.learners)


def _ltmle(n_folds: int, **learners: Any) -> LTMLE:
    plain = {
        "outcome_learner": LogisticRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
    }
    return LTMLE({"always": 1, "never": 0}, n_folds=n_folds, **{**plain, **learners})


class TestDetection:
    def test_a_network_in_a_slot_a_library_or_a_pipeline(self) -> None:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        assert is_network_learner(TorchMLPRegressor())
        assert is_network_learner(SuperLearner(library=[("mlp", TorchMLPClassifier())]))
        assert is_network_learner(
            SuperLearner(library=[LogisticRegression(), TorchMLPClassifier()])
        )
        assert is_network_learner(make_pipeline(StandardScaler(), TorchMLPRegressor()))
        assert is_network_learner(GridSearchCV(TorchMLPClassifier(), {"lr": [1e-3, 1e-2]}))
        assert is_network_learner(CalibratedClassifierCV(TorchMLPClassifier()))
        assert is_network_learner(
            StackingClassifier([("mlp", TorchMLPClassifier()), ("logit", LogisticRegression())])
        )
        assert is_network_learner(VotingClassifier([("mlp", TorchMLPClassifier())]))
        # Witnesses: no network anywhere.
        assert not is_network_learner(None)
        assert not is_network_learner(LogisticRegression())
        assert not is_network_learner(SuperLearner(library=[("logit", LogisticRegression())]))
        assert not is_network_learner(SuperLearner())
        # A helper class of the torch module is not a learner.
        from cleverly.learners.torch._core import TrainingRecord

        assert not is_network_learner(TrainingRecord(1, 1, (0.0,), ()))
        assert not is_network_learner(GridSearchCV(LogisticRegression(), {"C": [1.0, 2.0]}))
        assert not is_network_learner(StackingClassifier([("logit", LogisticRegression())]))


class TestPointLabels:
    def test_an_in_sample_network_fit_matches_no_row(self) -> None:
        fit = _point(TMLE(cross_fit=False, outcome_learner=TorchMLPClassifier()))
        assert IN_SAMPLE_NETWORK in fit.key.qualifiers
        assert fit.row is None
        support = support_for(fit, "influence_curve")
        assert support.label == "experimental"
        assert IN_SAMPLE_NETWORK_REASON in support.reason

    def test_a_network_candidate_in_sample_matches_no_row(self) -> None:
        library = SuperLearner(
            library=[("mlp", TorchMLPClassifier()), ("logit", LogisticRegression())]
        )
        fit = _point(TMLE(cross_fit=False, treatment_learner=library))
        assert IN_SAMPLE_NETWORK in fit.key.qualifiers and fit.row is None

    def test_the_parametric_witness_keeps_its_row(self) -> None:
        fit = _point(TMLE(cross_fit=False, outcome_learner=LogisticRegression()))
        assert IN_SAMPLE_NETWORK not in fit.key.qualifiers
        assert fit.row is not None

    def test_a_cross_fitted_network_fit_keeps_its_row(self) -> None:
        plain = _point(TMLE(cross_fit=True, outcome_learner=LogisticRegression()))
        network = _point(TMLE(cross_fit=True, outcome_learner=TorchMLPClassifier()))
        assert IN_SAMPLE_NETWORK not in network.key.qualifiers
        assert network.row is not None and plain.row is not None
        assert network.row.id == plain.row.id

    def test_a_network_reduced_regression_of_dr_tmle_matches_no_row(self) -> None:
        from cleverly.estimators import DRTMLE

        plain = _point(DRTMLE(cross_fit=False, reduced_outcome_learner=LinearRegression()))
        fit = _point(DRTMLE(cross_fit=False, reduced_outcome_learner=TorchMLPRegressor()))
        assert IN_SAMPLE_NETWORK not in plain.key.qualifiers
        assert IN_SAMPLE_NETWORK in fit.key.qualifiers
        assert fit.row is None

    def test_a_subclass_of_a_network_counts(self) -> None:
        class Mine(TorchMLPClassifier):
            pass

        Mine.__module__ = "user.models"
        assert is_network_learner(Mine())


class TestLongitudinalLabels:
    def test_an_in_sample_network_censoring_learner_leaves_the_plain_fit_s_row(self) -> None:
        # Two nodes, where the plain in-sample fit lands on a row, so the network fit's missing
        # row is the qualifier's doing.
        plain = _longitudinal(_ltmle(1), nodes=2)
        fit = _longitudinal(_ltmle(1, censoring_learner=TorchMLPClassifier()), nodes=2)
        assert plain.row is not None
        assert IN_SAMPLE_NETWORK in fit.key.qualifiers
        assert fit.row is None
        assert fit.nearest is not None and fit.nearest[0] == plain.row.id

    def test_the_witnesses_keep_their_keys(self) -> None:
        plain = _longitudinal(_ltmle(1))
        crossfit = _longitudinal(_ltmle(2, censoring_learner=TorchMLPClassifier()))
        assert IN_SAMPLE_NETWORK not in plain.key.qualifiers
        assert IN_SAMPLE_NETWORK not in crossfit.key.qualifiers


class _Named(LogisticRegression):
    """A learner class a shortfall row names."""


def _rows(key: SupportKey) -> tuple[SupportRow, SupportRow]:
    named = f"{_Named.__module__}.{_Named.__qualname__}"
    generic = SupportRow("X.generic", key, frozenset({"wald"}), ("s",), excluded_learners=(named,))
    shortfall = SupportRow(
        "X.named", key, frozenset({"wald"}), ("s",), learners={"outcome": _Named}
    )
    return generic, shortfall


class TestExclusion:
    def test_an_excluded_class_falls_to_the_named_row_only(self) -> None:
        key = registered_rows()[0].key
        generic, shortfall = _rows(key)
        assert classify_key(key, {"outcome": _Named}, rows=[generic, shortfall]).row is shortfall
        other = classify_key(key, {"outcome": LogisticRegression}, rows=[generic, shortfall])
        assert other.row is generic

    def test_without_the_exclusion_the_pair_double_matches(self) -> None:
        # The control: the exclusion is what keeps the pair from matching one fit twice.
        key = registered_rows()[0].key
        generic, shortfall = _rows(key)
        bare = SupportRow(generic.id, key, generic.kinds, generic.evidence)
        with pytest.raises(RuntimeError, match="all match one fit"):
            classify_key(key, {"outcome": _Named}, rows=[bare, shortfall])

    def test_no_registered_learner_named_row_shares_a_key_with_a_row_that_admits_it(self) -> None:
        rows = registered_rows()
        for named in (row for row in rows if row.learners):
            classes = {cls for cls in named.learners.values() if cls is not None}  # type: ignore[union-attr]
            for other in rows:
                if other is named or not (
                    named.key.is_covered_by(other.key) or other.key.is_covered_by(named.key)
                ):
                    continue
                conflicting = other.learners is not None and any(
                    named.learners.get(role) is not cls  # type: ignore[union-attr]
                    for role, cls in other.learners.items()
                )
                excluded = all(
                    f"{cls.__module__}.{cls.__qualname__}" in other.excluded_learners
                    for cls in classes
                )
                assert conflicting or excluded, (named.id, other.id)
