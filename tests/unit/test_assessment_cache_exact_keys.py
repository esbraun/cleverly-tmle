"""The assessment cache files an answer only under an exact key, and hands out copies.

X178-F1: an argument keyed by its ``repr`` (a pandas ``Series`` shows only its head and tail)
let two different requests share a key, so the second returned the first one's answer. Every
argument now keys by its content (:func:`cleverly._assessment_cache.exact_key`), or the answer
is computed and not filed. X178-F7: a caller who edits a returned report no longer changes the
filed answer.
"""

from __future__ import annotations

import importlib
import inspect
import json
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly._assessment_cache import AssessmentCache, NoExactKey, _cached, exact_key
from cleverly.datasets import make_linear_ate


def _quiet(build: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_linear_ate(n=1000, seed=1)[0]


def _fit(frame: pd.DataFrame) -> Any:
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4"))
    return _quiet(
        lambda: (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                cross_fit=False,
                random_state=0,
            )
        )
    )


def _controls(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Two controls that agree in their first and last 100 rows: an effect of 5 in between."""
    rng = np.random.default_rng(0)
    first = frame["W1"].to_numpy() + rng.normal(size=len(frame))
    second = first.copy()
    second[100:900] = frame["A"].to_numpy()[100:900] * 5.0 + rng.normal(size=800)
    return first, second


def test_two_series_that_differ_in_their_middle_rows_get_their_own_answers(
    frame: pd.DataFrame,
) -> None:
    """The audit's collision (p04): the second refute returned the first one's estimate."""
    result = _fit(frame)
    answers = []
    for control in _controls(frame):
        report = _quiet(
            lambda control=control: result.diagnostics.refute(
                tests=("negative_control_outcome",),
                negative_control_outcome=pd.Series(control, index=frame.index),
                random_state=21,
            )
        )
        answers.append(report.to_frame().iloc[0].to_dict())
    assert answers[0] != answers[1]
    assert (
        len({key for key in result.assessment_cache if key.startswith("diagnostics.refute")}) == 2
    )


def test_a_series_keys_by_every_value(frame: pd.DataFrame) -> None:
    first, second = _controls(frame)
    one, two = pd.Series(first), pd.Series(second)
    assert repr(one) == repr(two) or repr(one)[:200] == repr(two)[:200]
    assert exact_key(one) != exact_key(two)
    assert exact_key(one) == exact_key(pd.Series(first.copy()))


@pytest.mark.parametrize(
    "pair",
    [
        # A frame that differs in one middle cell.
        lambda: (
            pd.DataFrame({"a": np.arange(2000.0)}),
            pd.DataFrame({"a": np.r_[np.arange(1000.0), -1.0, np.arange(1001.0, 2000.0)]}),
        ),
        # The same values under another index.
        lambda: (pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0], index=[5, 6])),
        # Categoricals with the same codes and other categories.
        lambda: (
            pd.Series(pd.Categorical(["a", "b"])),
            pd.Series(pd.Categorical(["a", "c"])),
        ),
        # An object array, whose bytes are pointers.
        lambda: (np.array(["x", 1], dtype=object), np.array(["y", 1], dtype=object)),
        # A long array inside a dataclass field, which its repr elides.
        lambda: (_Box(np.arange(2000.0)), _Box(np.r_[np.arange(1999.0), -1.0])),
        # Mapping keys of two types that print alike.
        lambda: ({1: 2.0}, {"1": 2.0}),
        # A MultiIndex with and without level names.
        lambda: (
            pd.Series([1.0], index=pd.MultiIndex.from_tuples([(1, 2)], names=["x", "y"])),
            pd.Series([1.0], index=pd.MultiIndex.from_tuples([(1, 2)])),
        ),
        # A datetime and the integer of its nanoseconds.
        lambda: (
            np.datetime64("2020-01-01", "ns"),
            int(np.datetime64("2020-01-01", "ns").view("i8")),
        ),
        # Two time zones of one wall clock.
        lambda: (
            pd.Series(pd.to_datetime(["2020-01-01"]).tz_localize("UTC")),
            pd.Series(pd.to_datetime(["2020-01-01"]).tz_localize("US/Eastern")),
        ),
        # An estimator parameter that its repr elides.
        lambda: (
            LogisticRegression(class_weight=dict.fromkeys(range(50), 1.0)),
            LogisticRegression(class_weight={**dict.fromkeys(range(49), 1.0), 49: 2.0}),
        ),
    ],
)
def test_values_that_differ_where_repr_elides_key_apart(pair: Any) -> None:
    first, second = pair()
    assert exact_key(first) != exact_key(second)


@dataclass(frozen=True)
class _Box:
    values: np.ndarray


@pytest.mark.parametrize(
    "value",
    [
        np.datetime64("2020-01-01"),
        np.timedelta64(3, "D"),
        np.complex128(1 + 2j),
        b"packed",
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Series([True, pd.NA], dtype="boolean"),
        pd.Series(pd.to_datetime(["2020-01-01"]).tz_localize("UTC")),
        np.mean,
        np.log,
    ],
)
def test_common_arguments_key_exactly(value: Any) -> None:
    """Each keys, and its key serializes: none stops caching or escapes as a bare error."""
    json.dumps(exact_key(value))
    assert exact_key(value) == exact_key(value)


def test_bytes_key_by_their_content() -> None:
    assert exact_key(b"ab") != exact_key(b"ac")
    assert exact_key(b"ab") != exact_key("ab")


def test_a_polars_null_and_nan_key_apart() -> None:
    polars = pytest.importorskip("polars")
    first = polars.Series("x", [1.0, None])
    second = polars.Series("x", [1.0, float("nan")])
    assert exact_key(first) != exact_key(second)


def test_unkeyable_arguments_raise() -> None:
    def local() -> None:
        pass

    for value in (lambda: None, local, np.ma.masked_array([1.0], mask=[True]), object()):
        with pytest.raises(NoExactKey):
            exact_key(value)
    cycle: list[Any] = []
    cycle.append(cycle)
    with pytest.raises(NoExactKey):
        exact_key(cycle)


def test_a_main_definition_has_no_exact_key() -> None:
    """A notebook can redefine ``f`` with another body under the same name."""
    namespace: dict[str, Any] = {"__name__": "__main__"}
    exec("def f(x):\n    return x\n", namespace)
    with pytest.raises(NoExactKey):
        exact_key(namespace["f"])


def test_an_unkeyable_argument_is_answered_and_not_filed() -> None:
    calls: list[int] = []

    class Result:
        assessment_cache = AssessmentCache()

    def compute() -> dict[str, int]:
        calls.append(1)
        return {"answer": len(calls)}

    result = Result()
    for _ in range(2):
        _cached(result, "diagnostics.support", (lambda: None,), {}, compute)
    assert len(calls) == 2
    assert not result.assessment_cache
    # A keyable request is filed once and answered from the cache.
    for _ in range(2):
        _cached(result, "diagnostics.support", (1.0,), {}, compute)
    assert len(calls) == 3


def test_a_refute_checkpoint_refuses_a_token_with_no_exact_key() -> None:
    from cleverly.exceptions import CapabilityError
    from cleverly.validation._refute_checkpoint import config_key

    class Token:
        def _cache_token(self) -> Any:
            return {"transform": lambda x: x}

    with pytest.raises(CapabilityError, match="cannot key"):
        config_key(Token())


def test_default_arguments_and_default_learners_key_exactly() -> None:
    """A new argument type with no exact key would silently stop caching its operation."""
    from cleverly.assessment import SENSITIVITY_ROUTES
    from cleverly.learners.library import default_library

    for route in SENSITIVITY_ROUTES.values():
        module = importlib.import_module(f"cleverly.sensitivity.{route.module}")
        for parameter in inspect.signature(getattr(module, route.function)).parameters.values():
            if parameter.default is not inspect.Parameter.empty:
                exact_key(parameter.default)
    from cleverly.learners import SuperLearner
    from cleverly.validation.refute import refute

    for function in (refute,):
        for parameter in inspect.signature(function).parameters.values():
            if parameter.default is not inspect.Parameter.empty:
                exact_key(parameter.default)
    for task in ("classification", "regression"):
        library = default_library(task, random_state=0)
        for _, learner in library:
            exact_key(learner)
        exact_key(SuperLearner(library, task=task))


def test_generated_scorer_keys_follow_the_metric_and_weight_request() -> None:
    from sklearn import config_context
    from sklearn.base import clone
    from sklearn.metrics import get_scorer

    from cleverly.learners.library import default_library

    def lasso() -> Any:
        return dict(default_library("classification", random_state=0))["lasso"]

    learner = lasso()
    key = exact_key(learner)
    assert key == exact_key(lasso()) == exact_key(clone(learner))
    with config_context(enable_metadata_routing=True):
        changed = clone(learner)
        changed[-1].scoring.set_score_request(sample_weight=False)
        assert exact_key(changed) != key
    changed = clone(learner)
    changed[-1].scoring._kwargs["normalize"] = False
    assert exact_key(changed) != key
    changed[-1].scoring._kwargs["unknown"] = lambda: None
    with pytest.raises(NoExactKey):
        exact_key(changed)
    with pytest.raises(NoExactKey):
        exact_key(learner.set_params(model__scoring=get_scorer("neg_log_loss")))


def test_an_edited_report_leaves_the_filed_answer_alone(frame: pd.DataFrame) -> None:
    """X178-F7 (p14): an edit to a returned report reached the next call and ``validate()``."""
    expected = _quiet(_fit(frame).validate)["support"].detail
    result = _fit(frame)
    first = result.diagnostics.support()
    group = next(iter(first.effective_sample_size))
    original = dict(first.effective_sample_size[group])
    first.effective_sample_size[group]["ratio"] = "edited"
    again = result.diagnostics.support()
    assert again is not first
    assert again.effective_sample_size[group] == original
    assert _quiet(result.validate)["support"].detail == expected


def test_a_learner_in_an_object_array_is_shared_and_the_array_copied() -> None:
    """X178-F7: a fitted learner stays the fit's own object wherever the answer holds it."""
    from cleverly._assessment_cache import _detached

    learner = LinearRegression()
    held = np.empty(2, dtype=object)
    held[0], held[1] = learner, [1.0]
    answer = {"learners": held}
    copy = _detached(answer)
    assert copy["learners"] is not held
    assert copy["learners"][0] is learner
    assert copy["learners"][1] is not held[1]
