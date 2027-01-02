"""The record of a blip projection fit: key, label, status, persistence, summary (X99 B17).

The rows ``G66`` cover the study's laws only; this fit's declaration differs from each of them,
so every coefficient reads ``experimental`` under a key whose engine and family name the
estimator, and the nearest row it names is a blip projection row. A saved fit loads back with its
numbers; the truncation curve at the fit's own bound reproduces the fit; and each per-node
plot draws on the node's own fit.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import plotting
from cleverly.datasets import make_longitudinal
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.inference.influence import has_t_reference
from cleverly.learners import GLM
from cleverly.longitudinal import BlipProjection, BlipProjectionResult
from cleverly.longitudinal import blip as blip_module

matplotlib.use("Agg")

COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
}


def _fit(*, censoring: bool = False, **settings: Any) -> BlipProjectionResult:
    frame, _ = make_longitudinal(n=300, seed=0, censoring=censoring)
    options: dict[str, Any] = {
        "features": {2: ["L2"]},
        "outcome_learner": GLM(family="binomial"),
        "treatment_learner": GLM(family="binomial"),
        "censoring_learner": GLM(family="binomial"),
        "n_folds": 2,
        "random_state": 0,
        **settings,
    }
    extra = {"censoring": ["C1", "C2"]} if censoring else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BlipProjection(**options).fit(frame, **COLUMNS, **extra)


@pytest.fixture(scope="module")
def result() -> BlipProjectionResult:
    return _fit()


def test_the_key_names_the_estimator_and_its_declaration(result: BlipProjectionResult) -> None:
    key = result.config.support_key
    assert key is not None
    assert key.engine == ("blip_tmle",)
    assert key.family == frozenset({"end_of_study", "blip_projection"})
    assert key.missing == ("complete",)
    assert key.splitting == ("cross_fitted",)
    options = dict(key.options)
    assert options["nodes"] == (1, 2)
    assert options["covariate_features"] is True
    assert options["pre_node_censoring"] is False


def test_the_key_follows_the_declaration() -> None:
    in_sample = _fit(n_folds=1, features=None, nodes=[1], censoring=True)
    key = in_sample.config.support_key
    assert key is not None
    assert key.splitting == ("in_sample",)
    assert key.missing == ("censoring",)
    options = dict(key.options)
    assert options["nodes"] == (1,)
    assert options["covariate_features"] is False


def test_every_coefficient_is_experimental_with_its_label(result: BlipProjectionResult) -> None:
    for estimate in result.values():
        assert estimate.support.label == "experimental"
        # Few of the 300 rows carry the weight of a coefficient: under 24 it has the label too.
        thin = estimate.deciding[0].row_count < 24.0
        assert estimate.inference == ("sparse_arm_plugin" if thin else "influence_curve")
        # Only a row of the blip estimator is named as near, never a row of another engine.
        assert "Nearest row: G66." in estimate.support.reason
    assert result.label.startswith("the weighted least-squares projection of each node's blip")
    assert result.inference_status == "influence_curve"
    # A coefficient that few rows decide reads a t, so the fit has no band.
    assert has_t_reference(result.estimates)
    assert result.simultaneous is None


def test_a_saved_fit_loads_with_its_numbers(result: BlipProjectionResult, tmp_path: Path) -> None:
    path = result.save(tmp_path / "blip.joblib")
    loaded = cleverly.load(path)
    assert isinstance(loaded, BlipProjectionResult)
    assert list(loaded) == list(result)
    for name, estimate in result.items():
        assert loaded[name].psi == estimate.psi
        np.testing.assert_array_equal(loaded[name].influence_curve, estimate.influence_curve)


def test_the_repr_and_summary(result: BlipProjectionResult) -> None:
    assert repr(result) == (
        "BlipProjectionResult(blip_projection[A1:1.0:intercept]=0.40, 95% CI [0.18, 0.62], "
        "+2 more, n=300...)"
    )
    text = str(result.summary())
    assert text.splitlines()[0].strip() == "Blip projection estimates"
    for name in result:
        assert name in text
    assert "Each coefficient summarizes the blip at its node by weighted least squares" in text
    assert "result.node_fit(t)" in text
    full = str(result.summary(detail="full"))
    assert "one working-model TMLE over all the cells" in full
    frame = result.to_frame()
    assert list(frame["node"]) == [1, 2, 2]
    assert list(frame["feature"]) == ["intercept", "intercept", "L2"]
    blip = result.blip(2)
    assert list(blip["name"]) == ["blip_projection[A2:1.0:intercept]", "blip_projection[A2:1.0:L2]"]


def test_the_truncation_curve_at_the_fit_bound_reproduces_the_fit(
    result: BlipProjectionResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    refits: list[BlipProjectionResult] = []
    original = BlipProjection.refit

    def spy(self: BlipProjection, *args: Any, **kwargs: Any) -> BlipProjectionResult:
        refits.append(original(self, *args, **kwargs))
        return refits[-1]

    monkeypatch.setattr(BlipProjection, "refit", spy)
    bound = result.config.g_bounds[0]
    curve = result.diagnostics.truncation_curve([bound, 0.05]).to_frame()
    own = curve[curve["is_fitted_bound"]]
    assert len(own) == len(result)
    np.testing.assert_allclose(own["delta_from_fitted"].to_numpy(), 0.0, atol=1e-12)
    # The other bound reaches every node's refit, and on this panel it binds at node 1.
    tighter = [refit for refit in refits if refit.config.g_bounds[0] == 0.05]
    assert len(tighter) == 1
    assert all(fit.config.g_bounds == (0.05, 1.0) for fit in tighter[0]._node_fits)
    moved = curve.loc[~curve["is_fitted_bound"], "delta_from_fitted"].abs()
    assert float(moved.max()) > 1e-4
    with pytest.raises(CapabilityError):
        result.diagnostics.truncation_curve()
    # An empty grid is refused before any refit, not returned as an empty curve (X177-F2).
    count = len(refits)
    with pytest.raises(CapabilityError, match="the requested grid is empty"):
        result.diagnostics.truncation_curve([])
    assert len(refits) == count


def test_the_diagnostics_read_each_node_fit(result: BlipProjectionResult) -> None:
    support = result.diagnostics.support()
    assert list(support) == ["node 1 (A1)", "node 2 (A2)"]
    scores = result.diagnostics.score_equations()
    assert bool(scores["passed"].all())
    report = result.validate()
    assert {item.name for item in report.items} == {
        "score_equations",
        "support",
        "nuisance_models",
    }
    capability = result.diagnostics.capability("corrections")
    assert not capability.available
    refute = result.diagnostics.capability("refute")
    assert refute.refusal is not None and refute.refusal.roadmap == "X82"
    for row in result.sensitivity.capabilities:
        assert not row.available
        assert row.refusal is not None
    evalue = next(row for row in result.sensitivity.capabilities if row.operation == "evalue")
    assert evalue.refusal.reason is RefusalReason.DIFFERENT_ESTIMAND


@pytest.mark.parametrize("plot", ["overlap", "weights", "learners", "calibration"])
def test_each_node_plot_redirects_and_draws_on_the_node_fit(
    result: BlipProjectionResult, plot: str
) -> None:
    with pytest.raises(CapabilityError) as caught:
        getattr(plotting, plot)(result)
    assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION
    assert "result.node_fit(t)" in str(caught.value.refusal.alternative)
    if plot == "learners":
        # The node fit's learners are GLMs, which learners() refuses with its own reason.
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        figure = getattr(plotting, plot)(result.node_fit(2))
    assert figure is not None
    matplotlib.pyplot.close(figure)


@pytest.mark.parametrize(("clusters", "banded"), [(30, False), (150, True)])
def test_a_few_cluster_fit_reports_no_band_at_the_default(clusters: int, banded: bool) -> None:
    """Fewer than 40 clusters read a Student t reference, which the band does not cover.

    The fit used to raise from ``simultaneous_bands`` after every node was fitted (X165-F2); it
    now reports its intervals and no band, as the structural nested mean does.  At 150
    clusters at least 40 decide each intercept, and the fit has its band.
    """
    frame, _ = make_longitudinal(n=1_200, seed=3, censoring=False)
    frame["c"] = np.arange(len(frame)) % clusters
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = BlipProjection(
            features={},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=2,
            random_state=0,
        ).fit(frame, id="c", **COLUMNS)
    assert (fit.simultaneous is not None) is banded
    assert all(np.isfinite(fit[name].std_error) for name in fit)


@pytest.mark.parametrize("own_status", [True, False])
def test_an_empty_cell_of_one_node_leaves_the_other_node_its_intervals(
    own_status: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Few rows decide every coefficient of node 1's stage-A fit, and only its slope here."""
    if not own_status:
        # The mutation: the stage-A coefficients' own status holds for the whole fit.
        monkeypatch.setattr(blip_module, "_node_status", lambda fit: fit.inference_status)
    rng = np.random.default_rng(0)
    n = 4_000
    top = np.arange(n) % 2
    a1 = np.where(top == 1, 1, rng.binomial(1, 0.5, n))
    a2 = rng.binomial(1, 0.5, n)
    later = rng.normal(size=n) + a1
    frame = pd.DataFrame({"V": np.array([36.6, 36.7])[top], "A1": a1, "L2": later, "A2": a2})
    frame["Y"] = a1 * (0.5 + 0.6 * top) + a2 + later + rng.normal(size=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = BlipProjection(
            nodes=[1, 2],
            features={1: ["V"], 2: ["V"]},
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            q_bounds=(-10.0, 12.0),
            n_folds=2,
            random_state=0,
        ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["V"], time_varying=[[], ["L2"]])
    names = list(fit)
    assert len(names) == 4
    shown = [fit[name].supplies_inference for name in names]
    assert shown == ([False, False, True, True] if own_status else [False] * 4)
    if not own_status:
        return
    for level, held in ((36.6, True), (36.7, False)):
        slopes = np.array([1.0, level])
        at = fit.contrast(
            lambda t, s=slopes: float(s @ t), names[:2], gradient=lambda t, s=slopes: s
        )
        assert at.supplies_inference is held
