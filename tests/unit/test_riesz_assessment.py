"""The assessment, report and plot surface of ``riesz_tmle`` fits (plan 6.2, 6.3, 6.5).

Each check reads one of the shared fits of :mod:`tests.unit._riesz_kinds`. The numbers a
Riesz report draws are recomputed longhand from the stored stage records, and each has a
mutation control that a wrong row set, arm or stage fails.
"""

from __future__ import annotations

import dataclasses
import warnings
from functools import cache
from typing import Any

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from cleverly import plotting
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.longitudinal import node_weights
from cleverly.plotting._riesz import stage_weights
from cleverly.riesz import AnalyticRepresenter
from cleverly.riesz import _refusals as records
from cleverly.riesz import assessment as riesz_assessment
from cleverly.riesz.diagnostics import tails
from cleverly.riesz.report import REPRESENTER_OMISSION, RepresenterRow
from cleverly.sensitivity.balance import covariate_balance
from cleverly.sensitivity.omitted_variable import (
    benchmark_refusal,
    sensitivity_elements,
)
from cleverly.validation import BernoulliAdjustmentOutcome, refute
from tests.unit import _riesz_kinds as kinds

#: The xdist group of the tests that share this module's fits.
pytestmark = pytest.mark.xdist_group("riesz_assessment")


@cache
def _fit(name: str) -> Any:
    builders = {**kinds.POINT, **kinds.REGIMEN}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return builders[name]()


def _fresh(name: str) -> Any:
    """A copy with an empty assessment cache, so no answer is read from another test."""
    return dataclasses.replace(_fit(name))


def _quiet(call: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


# ------------------------------------------------------------------ the refusal records


@pytest.mark.parametrize(
    ("name", "truncation", "tilt", "marginal", "nu2"),
    [
        (
            "analytic-ate",
            records.ANALYTIC_TRUNCATION,
            records.ANALYTIC_TILT,
            records.ANALYTIC_MARGINAL,
            None,
        ),
        (
            "direct-ate",
            records.DIRECT_NO_BOUND,
            records.DIRECT_TILT,
            records.DIRECT_MARGINAL,
            records.DIRECT_PLUGIN_NU2,
        ),
        (
            "analytic-regimen",
            records.ANALYTIC_TRUNCATION,
            records.ANALYTIC_TILT,
            records.ANALYTIC_MARGINAL,
            None,
        ),
        (
            "direct-contrast",
            records.DIRECT_NO_BOUND,
            records.DIRECT_TILT,
            records.DIRECT_MARGINAL,
            records.DIRECT_PLUGIN_NU2,
        ),
    ],
)
def test_each_strategy_reads_its_own_record(
    name: str, truncation: Any, tilt: Any, marginal: Any, nu2: Any
) -> None:
    result = _fit(name)
    assert riesz_assessment.truncation_refusal(result) == truncation
    assert riesz_assessment.tilt_refusal(result) == tilt
    assert riesz_assessment.marginal_refusal(result) == marginal
    assert riesz_assessment.simulated_refusal(result) == records.SIMULATED
    assert riesz_assessment.plugin_nu2_refusal(result) == nu2
    direct = name.startswith("direct")
    assert (riesz_assessment.propensity_refusal(result) is not None) is direct
    # Every record that names a roadmap item is a gap; the direct records are not gaps.
    for record in (truncation, tilt, marginal, records.SIMULATED):
        assert (record.roadmap is not None) is (record.reason is RefusalReason.IMPLEMENTATION_GAP)


def test_a_shipped_fit_reads_no_riesz_record() -> None:
    from tests.unit import test_riesz_parity as parity

    shipped = _quiet(parity._pair, parity._study().identify(parity.ATE()), **parity._learners())[1]
    for check in (
        riesz_assessment.truncation_refusal,
        riesz_assessment.tilt_refusal,
        riesz_assessment.marginal_refusal,
        riesz_assessment.simulated_refusal,
        riesz_assessment.plugin_nu2_refusal,
        riesz_assessment.propensity_refusal,
        riesz_assessment.regimen_balance_refusal,
    ):
        assert check(shipped) is None
    assert riesz_assessment.strategy(shipped) is None
    assert riesz_assessment.dictionary_columns(shipped) == ()


def test_the_capability_rows_carry_the_records() -> None:
    from cleverly.assessment import assessment_capabilities

    for name, support in (("analytic-ate", None), ("direct-ate", records.DIRECT_NO_PROPENSITY)):
        rows = {row.operation: row for row in assessment_capabilities(_fit(name))}
        assert rows["truncation_curve"].refusal == riesz_assessment.truncation_refusal(_fit(name))
        assert not rows["truncation_curve"].available
        assert rows["support"].refusal == support
        assert rows["support"].available is (support is None)


# ------------------------------------------------------------------ the bound reads the representer


@pytest.mark.parametrize("name", ["analytic-ate", "direct-ate"])
def test_the_doubly_robust_nu2_is_the_longhand_of_the_stored_stages(name: str) -> None:
    result = _fresh(name)
    elements = _quiet(sensitivity_elements, result, "ate", nu2_estimator="doubly_robust")
    by_level = {float(stage.level): stage for stage in result.stacks[0]}
    treated, control = by_level[1.0], by_level[0.0]
    # m(O, alpha): the representer's contrast at the two intervention states.
    moment = (treated.omega_plugin[:, 1] - treated.omega_plugin[:, 0]) - (
        control.omega_plugin[:, 1] - control.omega_plugin[:, 0]
    )
    representer = treated.alpha - control.alpha
    np.testing.assert_allclose(elements.riesz_representer, representer, rtol=0, atol=1e-12)
    weights = np.asarray(result.data.weights, dtype=float)
    longhand = float(np.mean(weights * (2.0 * moment - representer**2)))
    assert elements.nu2 == pytest.approx(longhand, rel=1e-10)
    # Mutation: the representer of one arm only is not the contrast's.
    wrong = float(np.mean(weights * (2.0 * moment - treated.alpha**2)))
    assert abs(wrong - longhand) > 1e-3


def test_the_plugin_nu2_of_a_direct_fit_is_refused() -> None:
    with pytest.raises(CapabilityError) as raised:
        _quiet(sensitivity_elements, _fresh("direct-ate"), "ate", nu2_estimator="plugin")
    assert raised.value.refusal == records.DIRECT_PLUGIN_NU2


def test_a_benchmark_that_drops_a_column_the_declared_dictionary_reads_is_refused() -> None:
    declared = _fit("direct-fixed-dictionary")
    assert riesz_assessment.dictionary_columns(declared) == ("W1", "W2")
    refusal = benchmark_refusal(declared, ["W1"])
    assert refusal is not None and refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "dictionary reads them" in refusal.condition
    # The default dictionary is rebuilt from the covariates the refit keeps.
    assert riesz_assessment.dictionary_columns(_fit("direct-ate")) == ()
    assert benchmark_refusal(_fit("direct-ate"), ["W1"]) is None


# ------------------------------------------------------------------ the representer report


@pytest.mark.parametrize(
    "name", ["analytic-ate", "direct-ate", "direct-mar", "analytic-regimen", "direct-contrast"]
)
def test_the_representer_rows_are_the_stored_stage_checks(name: str) -> None:
    result = _fresh(name)
    report = _quiet(result.diagnostics.nuisance_models)
    rows = report.representers
    assert rows and all(isinstance(row, RepresenterRow) for row in rows)
    stages = (
        result.stacks[0]
        if getattr(result, "stacks", None)
        else [stage for fit in result.repeats[0].fits.values() for stage in fit.stages]
    )
    assert len(rows) == len(stages)
    direct = name.startswith("direct")
    for row, stage in zip(rows, stages, strict=True):
        assert (row.member, row.stage, row.paper_index) == (
            stage.member,
            stage.stage,
            stage.paper_index,
        )
        expected = tails(stage.omega_observed, stage.residual_rows, result.data.weights)
        assert row.max_abs == expected.max_abs
        assert row.ess_share == expected.ess_share
        assert (row.loss_fitted is not None) is direct
        assert (row.dictionary is not None) is direct
    frame = report.representer_frame()
    assert len(frame) == len(rows)
    assert list(frame.columns) == [item.name for item in dataclasses.fields(RepresenterRow)]
    if direct and getattr(result, "stacks", None):
        assert report.treatment_omission == REPRESENTER_OMISSION
    elif direct:
        reasons = {(item.role, item.reason) for item in report.omissions}
        assert ("treatment", REPRESENTER_OMISSION) in reasons
    if direct:
        assert "representer_frame()" in str(report.summary())


def test_a_report_of_a_shipped_fit_has_no_representer_rows() -> None:
    from tests.unit import test_riesz_parity as parity

    shipped = _quiet(parity._pair, parity._study().identify(parity.ATE()), **parity._learners())[1]
    report = _quiet(shipped.diagnostics.nuisance_models)
    assert report.representers == ()


def test_the_label_text_names_tools_that_answer_on_a_riesz_fit() -> None:
    # review-1 m6: each tool the label text names answers on the fits it labels.
    assert "nuisance_models()" in records.RIESZ_LABEL_TEXT
    assert "simulated-outcome and plasmode" in records.RIESZ_LABEL_TEXT
    for name in ("analytic-ate", "direct-ate"):
        result = _fresh(name)
        assert _quiet(result.diagnostics.nuisance_models).representers
        refuted = _quiet(
            refute,
            result,
            tests=("simulated_outcome", "plasmode"),
            simulated_outcome=BernoulliAdjustmentOutcome(
                intercept=-0.3, effect=1.0, adjustment_scale=1.5
            ),
            n_replicates=10,
            random_state=0,
        )
        for test in ("simulated_outcome", "plasmode"):
            assert refuted[test].readings


# ------------------------------------------------------------------ the propensity readers


@pytest.mark.parametrize("name", ["direct-ate", "direct-contrast"])
def test_a_direct_fit_refuses_every_propensity_reader(name: str) -> None:
    result = _fit(name)
    with pytest.raises(CapabilityError) as raised:
        _quiet(plotting.overlap, result)
    assert raised.value.refusal == records.DIRECT_NO_PROPENSITY
    if name == "direct-contrast":
        with pytest.raises(CapabilityError) as raised:
            node_weights(result, regimen="always")
        assert raised.value.refusal == records.DIRECT_NO_PROPENSITY
        with pytest.raises(CapabilityError) as raised:
            covariate_balance(result)
        assert raised.value.refusal == records.DIRECT_REGIMEN_BALANCE


def test_an_analytic_regimen_reads_its_mechanism() -> None:
    result = _fit("analytic-regimen")
    (label,) = {fit.regimen.label for fit in result.repeats[0].fits.values()}
    weights = node_weights(result, regimen=label)
    assert np.all(np.isfinite(weights.cumulative[weights.followed]))
    assert covariate_balance(result).rows


def test_the_bootstrap_plot_names_the_engine_refusal() -> None:
    with pytest.raises(CapabilityError) as raised:
        plotting.bootstrap(_fit("analytic-ate"))
    assert raised.value.refusal == records.R_O1


def test_a_direct_summary_names_no_mechanism() -> None:
    text = str(_fresh("direct-mar").summary(detail="full"))
    assert "Missingness model" not in text
    assert "probabilities that the outcome is recorded" not in text
    analytic = str(_fresh("analytic-mar").summary(detail="full"))
    assert "Missingness model" in analytic


# ------------------------------------------------------------------ the weights plot


@pytest.mark.parametrize(
    "name", ["analytic-ate", "direct-ate", "direct-mar", "analytic-regimen", "direct-contrast"]
)
def test_the_weights_plot_draws_each_stage_representer(name: str) -> None:
    result = _fit(name)
    fig = _quiet(plotting.weights, result)
    top, bottom = fig.axes[:2]
    stages = (
        list(result.stacks[0])
        if getattr(result, "stacks", None)
        else [stage for fit in result.repeats[0].fits.values() for stage in fit.stages]
    )
    peaks = sorted(
        float(value)
        for item in top.collections
        if item.get_gid() == "cleverly-weight-max"
        for value in item.get_offsets()[:, 1]
    )
    weights = np.asarray(result.data.weights, dtype=float)
    expected = sorted(float(np.max(stage_weights(stage, weights).used)) for stage in stages)
    np.testing.assert_allclose(peaks, expected, rtol=1e-12)
    effective = sorted(
        float(y)
        for line in bottom.lines
        if line.get_gid() == "cleverly-effective-n"
        for y in line.get_ydata()
    )
    longhand = []
    for stage in stages:
        record = tails(stage.omega_observed, stage.residual_rows, weights)
        drawn = stage_weights(stage, weights)
        # The effective size is the tail check's share times the rows it reads.
        assert drawn.effective_n == pytest.approx(record.ess_share * drawn.rows, rel=1e-12)
        longhand.append(drawn.effective_n)
    np.testing.assert_allclose(effective, sorted(longhand), rtol=1e-12)
    notes = plotting.notes(fig)
    assert any("|omega|" in line for line in notes)
    assert any(
        ("learned directly" if name.startswith("direct") else "treatment model") in line
        for line in notes
    )
    plt.close(fig)


@cache
def _weighted_fit() -> Any:
    """The analytic ATE of the arm law under non-uniform data weights."""
    from tests.unit import test_riesz_direct as direct

    frame = direct._arm_law(400, 3)[0].copy()
    frame["wt"] = np.random.default_rng(5).uniform(0.2, 3.0, len(frame))
    return direct._fit(
        frame,
        design={"weights": "wt"},
        representer=AnalyticRepresenter(),
        treatment_learner=LogisticRegression(max_iter=1000),
    )


def test_the_effective_size_carries_the_data_weight() -> None:
    """review-5 m3: the Kish size weighs each |omega| by the unit's data weight."""
    result = _weighted_fit()
    weights = np.asarray(result.data.weights, dtype=float)
    assert np.ptp(weights) > 0.5
    fig = _quiet(plotting.weights, result)
    drawn = sorted(
        float(y)
        for line in fig.axes[1].lines
        if line.get_gid() == "cleverly-effective-n"
        for y in line.get_ydata()
    )
    longhand, unweighted = [], []
    for stage in result.stacks[0]:
        rows = stage.residual_rows & (stage.omega_observed != 0.0)
        omega = np.abs(stage.omega_observed[rows])
        mass = weights[rows] * omega
        longhand.append(float(mass.sum() ** 2 / np.sum(mass**2)))
        unweighted.append(float(omega.sum() ** 2 / np.sum(omega**2)))
    np.testing.assert_allclose(drawn, sorted(longhand), rtol=1e-12)
    # The witness: without the data weight the size moves by more than rounding.
    assert all(abs(a - b) > 1.0 for a, b in zip(longhand, unweighted, strict=True))
    plt.close(fig)


def test_the_riesz_texts_advise_no_tool_that_refuses_the_fit() -> None:
    """review-5 m2: a refusal on a Riesz fit points to a call that answers on it."""
    with pytest.raises(DataError) as raised:
        covariate_balance(_fit("direct-mtp"))
    alternative = str(raised.value.refusal.alternative)
    assert "plotting.weights" in alternative and "support()" not in alternative
    with pytest.raises(CapabilityError) as raised:
        _quiet(plotting.curve, _fit("direct-contrast"))
    assert "outcome=[...]" not in str(raised.value)


def test_the_weights_read_the_observed_state_on_the_residual_rows() -> None:
    result = _fit("direct-mar")
    weights = np.asarray(result.data.weights, dtype=float)
    stage = result.stacks[0][0]
    drawn = stage_weights(stage, weights)
    mask = stage.residual_rows & (stage.omega_observed != 0.0)
    np.testing.assert_array_equal(drawn.used, np.abs(stage.omega_observed[mask]))
    # Mutation: the intervention-state representer is not zero off the arm, so reading it
    # reads every residual row; the other arm's representer is another weight.
    star = np.asarray(stage.alpha_star, dtype=float)
    assert int(np.sum(stage.residual_rows & (star != 0.0))) > drawn.rows
    other = next(item for item in result.stacks[0] if item.member != stage.member)
    assert not np.array_equal(stage_weights(other, weights).used, drawn.used)


def test_the_weights_plot_checks_its_arguments() -> None:
    from cleverly.exceptions import DataError

    point = _fit("direct-ate")
    with pytest.raises(ValueError, match="horizon"):
        plotting.weights(point, horizon=1)
    with pytest.raises(ValueError, match="counterfactual"):
        plotting.weights(point, counterfactual=True)
    with pytest.raises(DataError, match="repeat"):
        plotting.weights(point, repeat=2)
    with pytest.raises(DataError):
        plotting.weights(point, regimens=["nope"])
    regimen = _fit("direct-contrast")
    with pytest.raises(DataError, match="horizon"):
        plotting.weights(regimen, horizon=9)
    both = _quiet(plotting.weights, regimen)
    one = _quiet(plotting.weights, regimen, regimens=["always"])
    # One series is drawn without a name on each box; two carry their names.
    named = [text for text in both.axes[0].texts if text.get_gid() == "cleverly-series-label"]
    assert {text.get_text() for text in named} == {"always", "never"}
    assert not [text for text in one.axes[0].texts if text.get_gid() == "cleverly-series-label"]
    plt.close(both)
    plt.close(one)
