"""Every refusal of :class:`~cleverly.longitudinal.BlipProjection`, with its code and text (X99 B16).

Every refusal but two fires before any learner, which a learner that counts its fits shows.
The pinned cell is found inside a node's backward pass, and a singular pre-node estimate of
``M_t`` after the node's pre-node stage; each names the node.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from cleverly.datasets import make_longitudinal, make_longitudinal_survival
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.learners import GLM
from cleverly.longitudinal import BlipProjection
from cleverly.msm import MSM

COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
}


class Counting(GLM):
    """A GLM that counts its fits, so a refusal can be shown to precede every learner."""

    fits: ClassVar[int] = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Counting:
        Counting.fits += 1
        super().fit(X, y, sample_weight=sample_weight)
        return self


@pytest.fixture(autouse=True)
def _reset() -> None:
    Counting.fits = 0


def _frame(censoring: bool = False) -> pd.DataFrame:
    frame, _ = make_longitudinal(n=600, seed=2, censoring=censoring)
    return frame


def _estimator(**settings: Any) -> BlipProjection:
    return BlipProjection(
        outcome_learner=Counting(family="binomial"),
        treatment_learner=Counting(family="binomial"),
        censoring_learner=Counting(family="binomial"),
        n_folds=2,
        random_state=0,
        simultaneous=False,
        **settings,
    )


def _refused(build: Any, reason: RefusalReason) -> CapabilityError:
    with pytest.raises(CapabilityError) as caught, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build()
    assert caught.value.refusal.reason is reason, caught.value.refusal
    assert Counting.fits == 0, "a learner ran before the refusal"
    return caught.value


def test_a_nonlinear_link_is_a_different_estimand() -> None:
    error = _refused(lambda: _estimator(link="logit"), RefusalReason.DIFFERENT_ESTIMAND)
    assert str(error.refusal.condition).startswith(
        "a logit or log working model over the two arm means is not a projection of the blip"
    )
    assert "msm=MSM(..., link='logit')" in str(error.refusal.alternative)


def test_the_identity_link_is_the_estimator_itself() -> None:
    assert _estimator(link="identity").weights is None


@pytest.mark.parametrize(
    "keyword",
    [
        {"msm": MSM(design=lambda *a: None, terms=("x",), design_kind="known")},
        {"regimens": {"a": 1}},
    ],
    ids=["msm", "regimens"],
)
def test_a_working_model_or_regimens_redirect(keyword: dict[str, Any]) -> None:
    error = _refused(lambda: _estimator(**keyword), RefusalReason.API_REDIRECTION)
    assert str(error.refusal.condition).startswith(
        "BlipProjection builds its own two-cell working model at each node"
    )


def test_a_dose_at_or_after_the_first_node_is_a_different_estimand() -> None:
    frame = _frame().assign(A2=lambda f: f["A2"] + 0.3 * f["W2"])
    error = _refused(
        lambda: _estimator().fit(frame, continuous_treatment=["A2"], **COLUMNS),
        RefusalReason.DIFFERENT_ESTIMAND,
    )
    assert str(error.refusal.condition).startswith(
        "the blip at node 1 holds node 2 at a fixed dose, and a static dose on a continuous "
        "treatment is not pathwise differentiable"
    )


def test_a_dose_before_the_first_declared_node_is_history() -> None:
    frame = _frame().assign(A1=lambda f: f["A1"] + 0.3 * f["W2"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _estimator(nodes=[2]).fit(frame, continuous_treatment=["A1"], **COLUMNS)
    assert list(result) == ["blip_projection[A2:1.0:intercept]"]


def test_a_held_design_redirects() -> None:
    frame = _frame()
    error = _refused(
        lambda: _estimator().fit(
            frame, outcome="Y", treatment="A1", baseline=["W1", "W2"], time_varying=[[], ["L2"]]
        ),
        RefusalReason.API_REDIRECTION,
    )
    assert str(error.refusal.condition).startswith("a held design has one decision at node 1")


SURVIVAL: dict[str, Any] = {
    "outcome": ["Y1", "Y2"],
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}


def _survival_frame() -> pd.DataFrame:
    frame, _ = make_longitudinal_survival(n=400, seed=1)
    return frame


def test_a_horizon_before_a_declared_node_is_refused() -> None:
    error = _refused(
        lambda: _estimator(horizons=[1, 2]).fit(_survival_frame(), **SURVIVAL),
        RefusalReason.INVALID_DECLARATION,
    )
    assert str(error.refusal.condition) == (
        "the blip at node 2 is an effect on an outcome after node 2; horizon 1 is measured "
        "before the treatment it would measure."
    )


def test_a_horizon_before_the_only_declared_node_is_refused_and_a_later_one_fits() -> None:
    _refused(
        lambda: _estimator(nodes=[2], horizons=[1]).fit(_survival_frame(), **SURVIVAL),
        RefusalReason.INVALID_DECLARATION,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _estimator(nodes=[1], horizons=[1]).fit(_survival_frame(), **SURVIVAL)
    assert list(result) == [
        "blip_projection[A1:1.0:intercept @ t=1]",
    ]


@pytest.mark.parametrize(
    ("horizons", "words"),
    [
        ([0], "a horizon is a node from 1 to 2"),
        ([3], "a horizon is a node from 1 to 2"),
        ([2, 2], "repeats a time point"),
        ([], "is empty"),
        ([True], "is a time point"),
    ],
)
def test_a_malformed_horizon_is_refused(horizons: list[Any], words: str) -> None:
    error = _refused(
        lambda: _estimator(horizons=horizons).fit(_survival_frame(), **SURVIVAL),
        RefusalReason.INVALID_DECLARATION,
    )
    assert words in str(error.refusal.condition)


def test_horizons_on_an_end_of_study_outcome_are_refused() -> None:
    error = _refused(
        lambda: _estimator(horizons=[2]).fit(_frame(), **COLUMNS),
        RefusalReason.INVALID_DECLARATION,
    )
    assert str(error.refusal.condition).startswith(
        "horizons= applies to a survival, competing-risk or repeated outcome"
    )


def test_eliminate_without_competing_causes_is_refused_before_any_learner() -> None:
    with pytest.raises(DataError, match="competing"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _estimator().fit(_survival_frame(), eliminate=["D"], **SURVIVAL)
    assert Counting.fits == 0


def test_a_survival_outcome_reports_each_horizon_from_the_node() -> None:
    """With no declaration, node 1 reports horizons 1 and 2 and node 2 horizon 2."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _estimator().fit(_survival_frame(), **SURVIVAL)
    assert list(result) == [
        "blip_projection[A1:1.0:intercept @ t=1]",
        "blip_projection[A1:1.0:intercept @ t=2]",
        "blip_projection[A2:1.0:intercept @ t=2]",
    ]
    assert [node.horizons for node in result.config.nodes] == [(1, 2), (2,)]
    frame = result.blip(1)
    assert list(frame["horizon"]) == [1, 2]


def test_censoring_before_a_declared_node_runs_the_pre_node_stage() -> None:
    """No longer refused (X99 PR 2): node 2 runs the pre-node stage, node 1 does not."""
    frame = _frame(censoring=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _estimator().fit(frame, censoring=["C1", "C2"], **COLUMNS)
    assert result.prefix_fits[0] is None
    assert result.prefix_fits[1] is not None
    assert result.retention is not None and result.retention.factors.shape[1] == 1


@pytest.mark.parametrize(
    ("features", "words"),
    [
        ({1: ["A1"]}, "A1"),
        ({1: ["L2"]}, "L2"),
        ({2: ["A2"]}, "A2"),
    ],
    ids=["own treatment", "later covariate", "own treatment at node 2"],
)
def test_a_feature_after_the_node_is_refused(features: dict[int, list[str]], words: str) -> None:
    error = _refused(
        lambda: _estimator(features=features).fit(_frame(), **COLUMNS),
        RefusalReason.INVALID_DECLARATION,
    )
    assert words in str(error)


def test_features_of_an_unreported_node_are_refused() -> None:
    error = _refused(
        lambda: _estimator(nodes=[2], features={1: ["W1"]}).fit(_frame(), **COLUMNS),
        RefusalReason.INVALID_DECLARATION,
    )
    assert "which nodes= does not report" in str(error)


def test_a_weight_without_its_declaration_is_refused() -> None:
    error = _refused(
        lambda: _estimator(weights=lambda t, frame: np.ones(len(frame))),
        RefusalReason.INVALID_DECLARATION,
    )
    assert "weights_kind" in str(error)
    _refused(lambda: _estimator(weights=np.ones(3)), RefusalReason.INVALID_DECLARATION)


def test_a_weight_that_is_negative_on_the_rows_is_refused() -> None:
    error = _refused(
        lambda: _estimator(weights=lambda t, frame: -np.ones(len(frame)), weights_kind="known").fit(
            _frame(), **COLUMNS
        ),
        RefusalReason.INVALID_DECLARATION,
    )
    assert "negative or non-finite" in str(error)


def test_a_singular_projection_names_the_node() -> None:
    """``Z`` is zero wherever the weight is positive, so ``M_2`` is singular on the rows."""
    frame = _frame().assign(Z=lambda f: f["L2"] * (f["W2"] <= 0.0))

    def weight(time: int, history: Any) -> np.ndarray:
        return (history["W2"].to_numpy(dtype=float) > 0.0).astype(float)

    error = _refused(
        lambda: _estimator(features={2: ["Z"]}, weights=weight, weights_kind="known").fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2", "Z"]],
        ),
        RefusalReason.INVALID_DECLARATION,
    )
    assert str(error.refusal.condition).startswith("at node 2 (A2), ")


def test_a_singular_pre_node_gram_is_refused_and_names_the_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The matrix inverted under censoring before the node is the pre-node estimate of
    ``M_2``; made rank one, it takes the shipped rank rule, after the stage ran."""
    from cleverly.longitudinal import blip as module

    shipped = module.target_prefix

    def collapsed(*args: Any, **kwargs: Any) -> Any:
        stage = shipped(*args, **kwargs)
        means = np.array(stage.means)
        m11, m12 = means[-3], means[-2]
        means[-1] = m12 * m12 / m11
        return dataclasses.replace(stage, means=means)

    monkeypatch.setattr(module, "target_prefix", collapsed)
    with pytest.raises(CapabilityError) as caught, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _estimator(features={2: ["L2"]}, nodes=[2]).fit(
            _frame(censoring=True), censoring=["C1", "C2"], **COLUMNS
        )
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    condition = str(caught.value.refusal.condition)
    assert condition.startswith("at node 2 (A2), the pre-node estimate"), condition


def test_a_pinned_cell_is_refused_inside_the_pass_and_names_the_node() -> None:
    """Every follower of level 1 at node 2 holds ``Y = 1``: the one refusal after a learner."""
    frame = _frame()
    frame.loc[frame["A2"] == 1.0, "Y"] = 1.0
    with pytest.raises(CapabilityError) as caught, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _estimator(nodes=[2]).fit(frame, **COLUMNS)
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert str(caught.value.refusal.condition).startswith("at node 2 (A2), ")
    assert Counting.fits > 0


def _mixed_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Node 1 is the vector ``(A1, D1)`` with a continuous ``D1``: a mixed node."""
    frame = _frame()
    frame["D1"] = frame["W2"] + 0.1 * np.random.default_rng(0).normal(size=len(frame))
    columns = {
        **COLUMNS,
        "treatment": [["A1", "D1"], "A2"],
        "continuous_treatment": ["D1"],
    }
    return frame, columns


def test_a_mixed_node_at_or_after_the_first_node_is_a_different_estimand() -> None:
    frame, columns = _mixed_frame()
    error = _refused(lambda: _estimator().fit(frame, **columns), RefusalReason.DIFFERENT_ESTIMAND)
    assert str(error.refusal.condition).startswith("the blip at node 1 holds node 1 at a fixed")


def test_a_mixed_node_before_the_first_declared_node_is_history() -> None:
    frame, columns = _mixed_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _estimator(nodes=[2], features={2: ["W1"]}).fit(frame, **columns)
        # The same estimand with node 1 declared as baseline columns: both components of the
        # mixed node, the continuous D1 included, enter the history.
        declared = _estimator(nodes=[1], features={1: ["W1"]}).fit(
            frame,
            outcome="Y",
            treatment=["A2"],
            baseline=["W1", "W2", "A1", "D1"],
            time_varying=[["L2"]],
        )
    assert list(result) == ["blip_projection[A2:1.0:intercept]", "blip_projection[A2:1.0:W1]"]
    for mine, theirs in zip(result.estimates.values(), declared.estimates.values(), strict=True):
        np.testing.assert_allclose(mine.psi, theirs.psi, rtol=0, atol=1e-10)
        np.testing.assert_allclose(mine.std_error, theirs.std_error, rtol=0, atol=1e-10)


def test_a_feature_that_reads_a_mixed_node_is_refused() -> None:
    frame, columns = _mixed_frame()
    error = _refused(
        lambda: _estimator(nodes=[2], features={2: ["A1+D1"]}).fit(frame, **columns),
        RefusalReason.INVALID_DECLARATION,
    )
    assert str(error.refusal.condition) == (
        "a feature of node 2 reads the mixed node 'A1+D1', which has no single coding"
    )


def test_levels_that_print_alike_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two levels with one printed name would share a cell label, so the fit refuses them.

    The data layer sorts the levels of a column, which no column of two types survives, so
    the prepared panel is edited to hold such a pair.
    """
    from cleverly.longitudinal import estimator as estimator_module

    original = estimator_module._SequentialEstimator._prepare

    def prepare(*args: Any, **kwargs: Any) -> Any:
        data = original(*args, **kwargs)
        levels = (*data.treatment_levels[:1], (0.0, "0.0"))
        return dataclasses.replace(data, treatment_levels=levels)

    monkeypatch.setattr(estimator_module._SequentialEstimator, "_prepare", staticmethod(prepare))
    error = _refused(
        lambda: _estimator(nodes=[2]).fit(_frame(), **COLUMNS), RefusalReason.INVALID_DECLARATION
    )
    assert str(error.refusal.condition).startswith("two levels of node 2 print alike")


@pytest.mark.parametrize(
    ("nodes", "words"),
    [
        (["A3"], "nodes= names 'A3', which is not a treatment column"),
        ([3], "nodes= names node 3; the nodes are 1 to 2"),
        ([True], "a nodes= entry is a node counted from one or a treatment column; got True"),
        ([1, "A1"], "nodes= names a node more than once"),
        ([], "nodes= declares no node"),
    ],
    ids=["unknown column", "out of range", "a bool", "twice", "empty"],
)
def test_a_malformed_nodes_entry_is_refused(nodes: list[Any], words: str) -> None:
    error = _refused(
        lambda: _estimator(nodes=nodes).fit(_frame(), **COLUMNS),
        RefusalReason.INVALID_DECLARATION,
    )
    assert str(error.refusal.condition).startswith(words), error.refusal.condition


@pytest.mark.parametrize(
    ("reference", "words"),
    [
        ({3: 0.0}, "reference= names node 3; the nodes are 1 to 2"),
        ({1.5: 0.0}, "a reference= key is a node counted from one or a treatment column"),
        ({"A2": 7.0}, "reference= names level 7.0 at node 2, which is not one of its levels"),
        ({"A1": 1.0}, "reference= names node 'A1', which comes before the first declared node 2"),
        ({1: 1.0}, "reference= names node 1, which comes before the first declared node 2"),
    ],
    ids=["out of range", "a float key", "unknown level", "history by column", "history by node"],
)
def test_a_malformed_reference_is_refused(reference: dict[Any, Any], words: str) -> None:
    error = _refused(
        lambda: _estimator(nodes=[2], reference=reference).fit(_frame(), **COLUMNS),
        RefusalReason.INVALID_DECLARATION,
    )
    assert str(error.refusal.condition).startswith(words), error.refusal.condition


def test_a_weight_declaration_without_a_weight_is_refused() -> None:
    error = _refused(lambda: _estimator(weights_kind="known"), RefusalReason.INVALID_DECLARATION)
    assert str(error.refusal.condition) == (
        "weights_kind='known' declares a weights= callable; none given"
    )
