"""The user guide's model-check findings are what the library prints on their stated fit.

``docs/user-guide/assessment.md`` quotes a calibration-slope finding and two inverse-weight
findings "from a cross-fitted learner whose predictions on the log-odds scale are doubled". This
module refits that example and compares each quoted line with the printed finding: the words
must match, and each number must agree within a tolerance that absorbs rounding changes between
library versions.
"""

from __future__ import annotations

import functools
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.datasets import make_linear_ate

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "user-guide" / "assessment.md"
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


class DoubledLogistic(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A logistic regression whose predictions are doubled on the log-odds scale."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> DoubledLogistic:
        self.model_ = LogisticRegression(max_iter=1000).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.model_.predict_proba(X)[:, 1]
        q = 1 / (1 + np.exp(-2 * np.log(p / (1 - p))))
        return np.column_stack([1 - q, q])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


@functools.cache
def _printed() -> dict[str, str]:
    """The example fit's findings, keyed by model name: n = 2,000, seed 7, a binary outcome."""
    frame, _ = make_linear_ate(n=2_000, seed=7)
    frame["Y"] = (frame["Y"] > frame["Y"].median()).astype(int)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.identify(ATE()).estimate(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=DoubledLogistic(),
            random_state=7,
        )
        findings = result.diagnostics.nuisance_models().findings
    return {line.split(":", 1)[0]: line for line in map(str, findings)}


def _quoted() -> dict[str, str]:
    """Each finding the guide quotes in a ``text`` block, keyed by model name."""
    text = GUIDE.read_text(encoding="utf-8")
    blocks = re.findall(r"```text\n(.*?)```", text, flags=re.S)
    quoted: dict[str, str] = {}
    for block in blocks:
        for entry in re.split(r"\n(?=propensity[\[:])", block.strip()):
            if entry.startswith("propensity"):
                quoted[entry.split(":", 1)[0]] = " ".join(entry.split())
    return quoted


def _numbers(line: str) -> list[float]:
    return [float(token) for token in _NUMBER.findall(line)]


def test_the_guide_quotes_the_three_findings() -> None:
    assert set(_quoted()) == {"propensity", "propensity[0]", "propensity[1]"}


@pytest.mark.parametrize("model", ["propensity", "propensity[0]", "propensity[1]"])
def test_each_quoted_finding_is_the_printed_one(model: str) -> None:
    quoted, printed = _quoted()[model], " ".join(_printed()[model].split())
    assert _NUMBER.sub("#", quoted) == _NUMBER.sub("#", printed)
    for shown, fresh in zip(_numbers(quoted), _numbers(printed), strict=True):
        # p-values move most with a rounding change; every other number is a 3-digit reading.
        tolerance = 0.2 if 0 < abs(fresh) < 1e-6 else 0.02
        assert fresh == pytest.approx(shown, rel=tolerance, abs=1e-12), (model, shown, fresh)
