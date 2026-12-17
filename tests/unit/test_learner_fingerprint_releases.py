"""A learner's fingerprint names the same model alike on every scikit-learn release.

scikit-learn 1.10 spells the logistic penalty ``alpha = 1 / C`` and changed ``Pipeline``'s
``transform_input`` default. The support rows match recorded fingerprints written under the old
spelling and default, so without a canonical reading the same model built on 1.10 would miss the
rows its study calibrated. These checks run on the newest releases (the 3.13 ``every`` row).
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.learners._sklearn_logistic import ALPHA_PENALTY, logistic_regression
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import learner_fingerprint


@pytest.mark.parametrize(
    ("C", "printed"),
    [(np.inf, "C=inf"), (1e6, "C=1000000.0"), (0.5, "C=0.5")],
)
def test_the_library_spelling_prints_the_recorded_c(C: float, printed: str) -> None:
    learner = logistic_regression(C=C, max_iter=2000)
    assert learner_fingerprint(learner, 100) == f"LogisticRegression({printed},max_iter=2000)"


def test_a_default_logistic_names_no_penalty() -> None:
    assert learner_fingerprint(logistic_regression(), 100) == "LogisticRegression()"
    assert learner_fingerprint(LogisticRegression(), 100) == "LogisticRegression()"


@pytest.mark.skipif(not ALPHA_PENALTY, reason="this scikit-learn has no alpha penalty")
@pytest.mark.parametrize(("alpha", "C"), [(0.0, np.inf), (1e-6, 1e6), (2.0, 0.5)])
def test_an_alpha_learner_names_its_c_twin(alpha: float, C: float) -> None:
    by_alpha = learner_fingerprint(LogisticRegression(alpha=alpha, max_iter=2000), 100)
    assert by_alpha == learner_fingerprint(LogisticRegression(C=C, max_iter=2000), 100)
    assert "alpha" not in by_alpha


def test_a_default_pipeline_prints_the_recorded_fingerprint() -> None:
    # The X82 SG learner, built as a user builds it on any release (the recorded string is
    # pinned in the module, so a change in either spelling or default fails here).
    pipeline = make_pipeline(
        PolynomialFeatures(include_bias=False, interaction_only=True),
        logistic_regression(C=1e8, max_iter=10000),
    )
    assert learner_fingerprint(pipeline, 100) == interpretation._SG_SATURATED


def test_a_changed_default_is_named_when_it_is_set_away_from_the_installed_one() -> None:
    pipeline = make_pipeline(LogisticRegression(), transform_input=["sample_weight"])
    assert "transform_input=['sample_weight']" in learner_fingerprint(pipeline, 100)
