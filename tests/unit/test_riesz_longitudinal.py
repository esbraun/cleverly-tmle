"""The longitudinal adapter, repeats and folds of the Riesz engine (plan 3.4, 3.5, 4.1, 4.2, 4.5).

A regimen mean or contrast on ``T`` nodes is a nested functional of ``T`` stages, stored
innermost first. The regression phase is ``LTMLE``'s untargeted cross-fit recursion; each node is
then targeted with its Riesz representer (:mod:`cleverly.riesz.longitudinal`).

- T-PAR-L: the analytic representer under the weighted submodel is ``LTMLE``'s intercept update
  with the cumulative weight in the loss, so every estimate, curve, interval and p-value equals
  ``LTMLE``'s, for a static and a dynamic regimen, a contrast, censoring, cluster ids and Hajek
  weights. The node records normalise to the shipped steps: stored stage ``j`` is node
  ``T - j``, ``omega_observed[j]`` is the node's clever covariate, ``R_j`` its followers and
  ``A_j`` its rows at risk.
- T-PAR-LC: the covariate submodel (the default) solves the same score along another path. Its
  targeted predictions differ from ``LTMLE``'s, both solve their scores, and the two estimates
  lie within a tenth of a standard error (plan D15).
- T-CENS and T-CAT on the exact law ``NESTED3``: the treatment and censoring factors multiply;
  dropping the censoring factor, or reading the three-level node's arm 1 for its arm 2, breaks
  the Gateaux derivative and the bias with every regression wrong. The storage-order remainder
  identity holds for any representer, so it is no witness here.
- The direct representer learns each node's factor on its rows at risk and fits no treatment or
  censoring model; its products are formed innermost first. Its population solve through the
  adapter's own node history returns every node's true factor on ``NESTED3``.
- A regimen fit's summary names the Riesz method, and a direct fit's names no treatment model,
  censoring model or probability limit.
- T-REPEATS on point and longitudinal fits; T-FOLDS and T-UNEQUAL on point fits, as a regimen
  fit refuses a supplied split plan.
"""

from __future__ import annotations

import warnings
from copy import copy as shallow_copy
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

import tests.discrete_law_riesz_nested as law
from cleverly import (
    ATE,
    CausalStudy,
    CounterfactualMean,
    LongitudinalTreatment,
    PointTreatment,
    RegimeContrast,
    RegimeMean,
)
from cleverly.bases import Cosine, Indicators, Sieve, Tensor
from cleverly.datasets import make_longitudinal
from cleverly.exceptions import (
    CapabilityError,
    ConvergenceWarning,
    DataError,
    LongitudinalError,
    MethodConfigurationError,
)
from cleverly.inference.influence import _median_adjusted_variance
from cleverly.learners.crossfit import Folds, SplitPlan, random_partition
from cleverly.longitudinal import DynamicRegimen
from cleverly.longitudinal import estimator as estimator_module
from cleverly.riesz import AnalyticRepresenter, DirectRiesz
from cleverly.riesz import longitudinal as riesz_longitudinal
from cleverly.riesz.dictionary import fit_dictionary
from cleverly.riesz.longitudinal import RieszLTMLE, RieszRegimenFit
from cleverly.riesz.min_distance import DirectFit
from cleverly.riesz.representers import Component, ComposedRepresenter
from cleverly.riesz.result import stack_curve
from tests.unit import test_riesz_nested as nested
from tests.unit._riesz_dense import moments

#: The named absolute floor of plan section 4.
RIESZ_FLOOR = 1e-10

#: The dynamic regimen of ``NESTED3``: ``A1 = 1``, ``A2 = L2``, ``A3 = 2``.
DYNAMIC = DynamicRegimen("d", (1, lambda h: h["L2"].to_numpy(), 2), rule_kind="known")

#: The learners every longitudinal fit here declares, so no default library runs.
LEARNERS = {
    "outcome_learner": LogisticRegression(max_iter=1000),
    "pseudo_learner": LinearRegression(),
}
MECHANISMS = {
    "treatment_learner": LogisticRegression(max_iter=1000),
    "censoring_learner": LogisticRegression(max_iter=1000),
}


def _quiet(call: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


# ------------------------------------------------------------------ the panels


def _nested_study(n: int, seed: int, **design: Any) -> CausalStudy:
    """A ``NESTED3`` sample: three nodes, censoring after nodes 2 and 3, a three-level node 3."""
    frame = law.nested_sample(n, seed)
    if "cluster" in design:
        frame["id"] = np.arange(n) // 3
        design["cluster"] = "id"
    if "weights" in design:
        frame["w"] = 0.5 + np.random.default_rng(seed + 1).uniform(size=n)
        design["weights"] = "w"
    return CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2", "A3"],
            baseline=["W"],
            time_varying=[[], ["L2"], ["L3"]],
            censoring=["O1", "O2", "O3"],
            **design,
        ),
    )


def _estimand(case: str) -> Any:
    if case == "static":
        return RegimeMean({"s": (1, 1, 2)})
    if case == "contrast":
        return RegimeContrast({"d": DYNAMIC, "s": (1, 0, 1)}, reference="s")
    return RegimeMean({"d": DYNAMIC})


def _fit(study: CausalStudy, estimand: Any, method: str, **options: Any) -> Any:
    settings = {"n_folds": 2, "random_state": 3, "simultaneous": False} | LEARNERS | options
    return _quiet(study.identify(estimand).estimate, method=method, **settings)


@cache
def _pair(case: str) -> tuple[Any, Any]:
    """``LTMLE`` and the analytic weighted Riesz fit of one T-PAR-L case, on one sample."""
    design = {"cluster": True} if case == "clustered" else {}
    if case == "weighted":
        design = {"weights": True}
    study = _nested_study(2000, 11, **design)
    estimand = _estimand("contrast" if case in ("clustered", "weighted") else case)
    with pytest.MonkeyPatch.context() as patch:
        if case == "clustered":
            # A bound that leaves so much out that both fits withhold an interval.  A Riesz
            # study takes no g_bounds=, so the default resolves to it.
            patch.setattr(estimator_module, "resolve_cumulative_g_bounds", lambda *_: (0.2, 1.0))
        shipped = _fit(study, estimand, "tmle", **MECHANISMS)
        riesz = _fit(
            study,
            estimand,
            "riesz_tmle",
            representer=AnalyticRepresenter(),
            submodel="weighted",
            **MECHANISMS,
        )
    return shipped, riesz


# ------------------------------------------------------------------ T-PAR-L


@pytest.mark.parametrize("case", ["static", "dynamic", "contrast", "clustered", "weighted"])
def test_the_weighted_analytic_fit_is_ltmle(case: str) -> None:
    shipped, riesz = _pair(case)
    assert riesz.fitted_method == "riesz_tmle"
    assert list(riesz.estimates) == list(shipped.estimates)
    for name, estimate in riesz.estimates.items():
        other = shipped.estimates[name]
        assert estimate.psi == other.psi, name
        assert np.array_equal(estimate.influence_curve, other.influence_curve), name
        assert estimate.inference == other.inference, name
        assert estimate.bound_ratio == other.bound_ratio, name
        if estimate.inference == "truncated_cumulative_plugin":
            # Both fits withhold the interval and keep the plug-in one as a diagnostic.
            assert estimate.plugin_std_error == other.plugin_std_error, name
            assert estimate.plugin_interval == other.plugin_interval, name
            # The status withholds what it says: no standard error, not a relabelled one.
            for withheld in (estimate, other):
                with pytest.raises(CapabilityError, match="std_error is not defined"):
                    _ = withheld.std_error
        else:
            assert estimate.std_error == other.std_error, name
            assert estimate.ci == other.ci, name
            assert estimate.pvalue == other.pvalue, name
        assert estimate.support.label == other.support.label, name
        assert estimate.support.row == other.support.row, name
    withheld_any = "truncated_cumulative_plugin" in {e.inference for e in riesz.estimates.values()}
    assert withheld_any == (case == "clustered")
    for key, fit in riesz.repeats[0].fits.items():
        assert isinstance(fit, RieszRegimenFit)
        other = shipped.repeats[0].fits[key]
        steps = other.steps
        n_nodes = len(steps)
        for record in fit.stages:
            # Stored stage j is node T - j; its rows and multiplier are the shipped node's.
            step = steps[n_nodes - record.stage - 1]
            assert record.paper_index == step.time == n_nodes - record.stage
            assert np.array_equal(record.omega_observed, step.clever)
            assert np.array_equal(record.residual_rows, step.trained_on)
            assert np.array_equal(record.moment_rows, step.at_risk)
            assert np.array_equal(record.residual_source, step.pseudo_outcome)
            at_risk = step.at_risk
            assert np.array_equal(record.targeted_plugin[at_risk], step.targeted[at_risk])
            assert record.fluctuation.converged
            assert np.min(np.abs(record.epsilon)) > 1e-4, (key, record.stage)
            assert np.array_equal(record.epsilon, step.fluctuation.epsilon)


def test_the_clustered_and_weighted_cases_read_their_units_and_weights() -> None:
    clustered, _ = _pair("clustered")
    weighted, _ = _pair("weighted")
    assert clustered.data.cluster is not None
    assert not np.all(weighted.data.weights == 1.0)


# ------------------------------------------------------------------ T-PAR-LC


@cache
def _covariate_pair() -> tuple[Any, Any]:
    study = _nested_study(2000, 17)
    estimand = RegimeMean({"d": DYNAMIC})
    shipped = _fit(study, estimand, "tmle", **MECHANISMS)
    riesz = _fit(study, estimand, "riesz_tmle", representer=AnalyticRepresenter(), **MECHANISMS)
    return shipped, riesz


def test_the_covariate_fit_differs_from_ltmle_by_less_than_a_tenth_of_a_standard_error() -> None:
    shipped, riesz = _covariate_pair()
    (key,) = riesz.repeats[0].fits
    fit = riesz.repeats[0].fits[key]
    other = shipped.repeats[0].fits[key]
    weights = riesz.data.weights
    moved = 0
    for record in fit.stages:
        step = other.steps[len(other.steps) - record.stage - 1]
        rows = record.residual_rows
        # Both scores solve to the shipped tolerance.
        assert record.fluctuation.converged and step.fluctuation.converged
        assert abs(record.score(weights)) < 1e-8
        shipped_score = np.mean(weights * step.clever * (step.pseudo_outcome - step.targeted))
        assert abs(shipped_score) < 1e-8
        if np.max(np.abs(record.epsilon)) > 1e-4:
            gap = np.max(np.abs(record.targeted_observed[rows] - step.targeted[rows]))
            assert gap > 1e3 * RIESZ_FLOOR, record.stage
            moved += 1
    assert moved >= 1
    (name,) = riesz.estimates
    estimate, reference = riesz.estimates[name], shipped.estimates[name]
    assert estimate.psi != reference.psi
    assert abs(estimate.psi - reference.psi) <= 0.1 * reference.std_error


def test_the_stored_curve_is_the_reported_curve() -> None:
    _, riesz = _covariate_pair()
    (fit,) = riesz.repeats[0].fits.values()
    np.testing.assert_allclose(
        stack_curve(fit.stages, riesz.data.weights, fit.psi_scaled),
        fit.influence_curve_scaled,
        rtol=1e-12,
        atol=1e-12,
    )


# ------------------------------------------------------------------ T-CENS and T-CAT


def test_the_recorded_factors_multiply_to_the_stage_representer_where_no_bound_binds() -> None:
    _, riesz = _covariate_pair()
    (fit,) = riesz.repeats[0].fits.values()
    unbounded = fit.cumulative == fit.cumulative_unbounded
    for record in fit.stages:
        names = [component.name for component in record.components]
        assert names == ["treatment", "censoring"]
        time = record.paper_index
        rows = record.moment_rows & np.all(unbounded[:, :time], axis=1)
        product = np.prod([component.observed for component in record.components], axis=0)
        np.testing.assert_allclose(product[rows], record.alpha[rows], rtol=1e-12)
        star = np.prod([component.intervention[:, 0] for component in record.components], axis=0)
        np.testing.assert_allclose(star[rows], record.alpha_star[rows], rtol=1e-12)


def _without(composed: ComposedRepresenter, name: str) -> ComposedRepresenter:
    return ComposedRepresenter(
        tuple(
            tuple(component for component in stage if component.name != name) or stage
            for stage in composed.components
        )
    )


def _arm_one(frame: pd.DataFrame, composed: ComposedRepresenter) -> ComposedRepresenter:
    """Node 3's arm-2 factor divided by arm 1's probability, ``1(A3 = 2) / g3(1)``."""
    rows = frame[["W", "L2", "A2", "L3"]].fillna(0).to_numpy(dtype=int)
    g31 = np.array([law._g3(w, l2, a2, l3)[1] for w, l2, a2, l3 in rows])
    at3 = ((frame.A1 == 1) & (frame.A2 == frame.L2) & (frame.C2 == 0)).to_numpy()
    tilt = composed.components[0][0]
    true = nested.nested3_representer(frame).components[0][0]
    ratio = np.divide(tilt.intervention[:, 0], true.intervention[:, 0])
    wrong = Component(
        "treatment",
        np.where(at3 & (frame.A3.to_numpy() == 2), ratio / g31, 0.0),
        ratio / g31,
    )
    node3 = tuple(wrong if c.name == "treatment" else c for c in composed.components[0])
    return ComposedRepresenter((node3, *composed.components[1:]))


def _gateaux_gap(representer: ComposedRepresenter) -> float:
    fit, _, functional = nested._fit("nested3", representer=representer)
    stored = fit.curves[functional.parameter_key] / fit.weights
    return float(np.max(np.abs(stored - law.nested_eif())))


def _bias(representer: ComposedRepresenter) -> float:
    """``psi* - psi_0`` with every regression wrong: zero exactly when the representer is right.

    The empirical law is the law, so ``P_n D(P*) = 0`` makes the storage-order remainder the
    whole bias, and it vanishes at the true representer (the representer half of the union).
    """
    fit, _, functional = nested._fit("nested3", wrong=True, representer=representer)
    return float(fit.estimates[functional.parameter_key] - law.NESTED_TRUTH)


def test_the_treatment_and_censoring_factors_multiply() -> None:
    frame = law.nested_frame()
    truth = nested.nested3_representer(frame)
    for stage in range(2):
        names = [component.name for component in truth.components[stage]]
        assert names == ["treatment", "censoring"]
    assert _gateaux_gap(truth) < 1e3 * RIESZ_FLOOR
    assert abs(_bias(truth)) < 1e-12
    # T-CENS: the product with the censoring factor dropped.
    dropped = _without(truth, "censoring")
    assert _gateaux_gap(dropped) > 1e3 * RIESZ_FLOOR
    assert abs(_bias(dropped)) > 1e3 * RIESZ_FLOOR


def test_a_categorical_node_read_at_the_wrong_arm_fails() -> None:
    frame = law.nested_frame()
    truth = nested.nested3_representer(frame)
    # T-CAT: the third node's arm 2 divided by arm 1's probability.
    wrong = _arm_one(frame, truth)
    assert np.any(wrong.alpha(0) != truth.alpha(0))
    assert _gateaux_gap(wrong) > 1e3 * RIESZ_FLOOR
    assert abs(_bias(wrong)) > 1e3 * RIESZ_FLOOR


# ------------------------------------------------------------------ cumulative declaration


def test_a_cumulative_declaration_returns_its_products_and_derives_its_factors() -> None:
    rng = np.random.default_rng(0)
    n = 50
    outer = np.where(rng.uniform(size=n) < 0.7, 1.0 + rng.uniform(size=n), 0.0)
    inner = np.where(outer > 0, outer * (1.0 + rng.uniform(size=n)), 0.0)
    plugin_inner = outer * (2.0 + rng.uniform(size=n))
    plugin_outer = 1.0 + rng.uniform(size=n)
    ones = np.ones(n)
    composed = ComposedRepresenter(
        ((Component("treatment", ones, ones),), (Component("treatment", ones, ones),)),
        cumulative=((inner, plugin_inner), (outer, plugin_outer)),
    )
    assert np.array_equal(composed.omega_observed(0), inner)
    assert np.array_equal(composed.omega_plugin(1)[:, 0], plugin_outer)
    # The derived factors telescope back to the declared products.
    np.testing.assert_allclose(composed.alpha(0) * composed.alpha(1), inner, rtol=1e-14)
    np.testing.assert_allclose(
        composed.alpha_star(0)[:, 0] * composed.alpha(1), plugin_inner, rtol=1e-14
    )
    assert np.all(composed.alpha(0)[outer == 0] == 0.0)
    with pytest.raises(DataError, match="declares 1 products for 2 stages"):
        ComposedRepresenter(composed.components, cumulative=((inner, plugin_inner),))
    with pytest.raises(DataError, match="non-finite"):
        ComposedRepresenter(
            composed.components,
            cumulative=((inner, plugin_inner), (np.full(n, np.inf), plugin_outer)),
        )


# ------------------------------------------------------------------ the direct representer


def _panel_study(n: int, seed: int) -> CausalStudy:
    frame, _ = make_longitudinal(n=n, seed=seed)
    return CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )


CONTRAST = RegimeContrast({"always": 1, "never": 0}, reference="never")
PANEL_LEARNERS = {"outcome_learner": LinearRegression(), "pseudo_learner": LinearRegression()}


@cache
def _direct(**options: Any) -> Any:
    settings = {"n_folds": 2, "random_state": 5, "simultaneous": False} | PANEL_LEARNERS | options
    return _quiet(_panel_study(1500, 12).identify(CONTRAST).estimate, "riesz_tmle", **settings)


def test_a_direct_fit_learns_each_node_and_fits_no_mechanism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a direct fit fitted a mechanism")

    monkeypatch.setattr(estimator_module, "fit_mechanism", refuse)
    settings = {"n_folds": 2, "random_state": 5, "simultaneous": False} | PANEL_LEARNERS
    result = _quiet(_panel_study(600, 4).identify(CONTRAST).estimate, "riesz_tmle", **settings)
    assert result.fitted_method == "riesz_tmle"
    for fit in result.repeats[0].fits.values():
        assert fit.strategy == "direct"
        assert np.all(np.isnan(fit.cumulative))


def test_the_direct_products_are_formed_innermost_first() -> None:
    result = _direct()
    for fit in result.repeats[0].fits.values():
        stages = fit.stages
        for j, record in enumerate(stages):
            assert record.representer == "direct"
            assert [component.name for component in record.components] == ["direct"]
            # The factor is zero off the node's followers and off its rows at risk.
            assert np.all(record.alpha[~record.residual_rows] == 0.0)
            assert np.all(record.alpha_star[~record.moment_rows] == 0.0)
            assert np.any(record.alpha[record.residual_rows] != 0.0)
            outer = np.prod([stages[k].alpha for k in range(j + 1, len(stages))], axis=0)
            np.testing.assert_allclose(record.omega_observed, record.alpha * outer, rtol=1e-14)
            np.testing.assert_allclose(
                record.omega_plugin[:, 0], record.alpha_star * outer, rtol=1e-14
            )
            # The stored fits reproduce the factor bit for bit.
            assert record.direct is not None
            (member,) = record.direct.members
            recomputed = record.direct.evaluate(member.level)
            assert np.array_equal(np.where(record.moment_rows, recomputed, 0.0), record.alpha)
        np.testing.assert_allclose(
            stack_curve(stages, result.data.weights, fit.psi_scaled),
            fit.influence_curve_scaled,
            rtol=1e-12,
            atol=1e-12,
        )


def test_a_direct_regimen_fit_warns_on_extreme_tails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A regimen node whose learned weights meet the tails flag warns (X155-F6).

    The panel's weights are moderate, so the fit is quiet; with the Kish-share threshold
    raised to 1 every node is flagged, and the fit warns once, naming both regimens.
    """
    from cleverly.exceptions import PositivityWarning
    from cleverly.riesz import diagnostics

    def fit() -> list[str]:
        settings = {"n_folds": 2, "random_state": 5, "simultaneous": False} | PANEL_LEARNERS
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _panel_study(600, 4).identify(CONTRAST).estimate("riesz_tmle", **settings)
        return [str(w.message) for w in caught if issubclass(w.category, PositivityWarning)]

    assert fit() == []
    monkeypatch.setattr(diagnostics, "TAIL_ESS_SHARE", 1.01)
    messages = fit()
    assert len(messages) == 1
    assert "member 'always'" in messages[0] and "member 'never'" in messages[0]


def test_a_direct_longitudinal_fit_reads_its_row() -> None:
    """The censored two-node panel on the default dictionary and tuning is row ``RZ05``.

    The same fit with the appendix tuning, which ``riesz-regimen`` did not measure, reads
    experimental: the longitudinal key names the tuning (R1 plan 6.4).
    """
    result = _direct(n_folds=10)
    for estimate in result.estimates.values():
        assert (estimate.support.label, estimate.support.row) == ("supported", "RZ05")
        assert estimate.inference == "influence_curve"
    for estimate in _direct(
        n_folds=10, representer=DirectRiesz(tuning="appendix")
    ).estimates.values():
        assert estimate.support.label == "experimental"


def test_a_changed_regimen_tuning_reads_experimental() -> None:
    """A regimen fit at a fixed penalty keys its tuning as ``user``, outside ``RZ05`` (X155-F4).

    ``riesz-regimen`` ran the cross-validated penalty only; the same panel on the studied
    defaults reads ``RZ05`` (:func:`test_a_direct_longitudinal_fit_reads_its_row`).
    """
    for estimate in _direct(representer=DirectRiesz(penalty=0.5)).estimates.values():
        assert estimate.support.label == "experimental"
        assert "tuning='user'" in estimate.support.reason


def test_a_declared_regimen_sieve_keys_apart_from_the_default() -> None:
    """A user cosine-tensor ``Sieve`` keys as ``declared_sieve`` on a regimen fit (X155-F4).

    The sieve over ``W1, W2`` used to read as ``sieve`` at the first node and ``fixed`` at the
    second, which adds ``L2``. Before the fix the key took the first kind in option order,
    ``sieve``, so the fit matched ``RZ05``, which ran only the default dictionary.
    """
    result = _direct()
    cosines = [Cosine([name], 3, domains={name: (-4.0, 4.0)}) for name in ("W1", "W2")]
    estimator = shallow_copy(result.estimator)
    estimator.representer = DirectRiesz(
        dictionary=Sieve(Tensor(*cosines), lambda n: max(3, int(n**0.2)))
    )
    assert estimator.support_options(result.data)["dictionary"] == "declared_sieve"
    estimator.representer = DirectRiesz()
    assert estimator.support_options(result.data)["dictionary"] == "sieve"


#: The levels of ``NESTED3``'s covariates, from which each node's saturated dictionary is built.
NESTED_LEVELS = {"W": (0, 1, 2), "L2": (0, 1), "L3": (0, 1)}


class _Prepared(Exception):
    """Raised with the prepared panel and resolved regimens, before any recursion runs."""


def _nested_population(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, int]:
    """``NESTED3`` as two copies of its support weighted by mass, prepared by the engine.

    Fold ``k`` holds copy ``k``, so each outer fold trains on the whole law exactly.
    """
    points = law._POINTS.astype(float)
    frame = pd.DataFrame(np.where(points == law.ABSENT, np.nan, points), columns=list(law.NAMES))
    frame = frame.assign(O1=1.0, O2=1.0 - frame.C2, O3=1.0 - frame.C3, mass=law.NESTED_PROBS)
    frame = pd.concat([frame, frame], ignore_index=True)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2", "A3"],
            baseline=["W"],
            time_varying=[[], ["L2"], ["L3"]],
            censoring=["O1", "O2", "O3"],
            weights="mass",
        ),
    )

    def prepared(self: Any, data: Any, plans: Any, mechanism: Any, **settings: Any) -> Any:
        raise _Prepared(data, plans)

    with monkeypatch.context() as patch:
        patch.setattr(RieszLTMLE, "_recursion", prepared)
        with pytest.raises(_Prepared) as raised:
            _fit(study, RegimeMean({"d": DYNAMIC}), "riesz_tmle")
    data, (plan,) = raised.value.args
    return data, plan, len(law.NESTED_SUPPORT)


def _saturated(
    history: Any,
    moment_rows: Any,
    folds: Any,
    strategy: Any,
    stage: Any,
    label: str,
    *,
    metadata_only: bool = False,
) -> Any:
    """Each fold's saturated indicator dictionary over the node's covariate history."""
    parts = [Indicators(name, NESTED_LEVELS[name]) for name in history.names]
    basis = parts[0]
    for part in parts[1:]:
        basis = Tensor(basis, part)
    trains = [np.isin(np.arange(len(moment_rows)), train) & moment_rows for train, _ in folds]
    n_max = max(int(rows.sum()) for rows in trains)
    return tuple(
        fit_dictionary(
            basis,
            history.observed,
            rows,
            names=history.names,
            declared_continuous=(False,) * len(history.names),
            n_max=n_max,
            metadata_only=metadata_only,
        )
        for rows in trains
    )


def _unpenalized(observed: Any, intervened: Any, weights: Any, units: Any, **_: Any) -> DirectFit:
    """The population minimum-distance solve: ``G rho = M`` with no penalty."""
    gram, moment = moments(observed, intervened, weights)
    rho = np.linalg.lstsq(gram, moment, rcond=None)[0]
    p = observed.shape[1]
    return DirectFit(
        np.ones(p),
        rho,
        0.0,
        0.0,
        1.0,
        len(weights),
        "theorem",
        0,
        True,
        True,
        1,
        (0.0,),
        (),
        None,
        (),
    )


def _follows(time: int, point: Any) -> float:
    """``P(follow the regimen at node t | H_t, at risk at t)`` of ``NESTED3``, longhand."""
    w, _, l2, _, _, l3, *_ = (int(v) for v in point)
    if time == 1:
        return law._g1(w)
    if time == 2:
        return law._bern(law._g2(w, law.D1, l2), l2) * (1.0 - law._c2(w, law.D1, l2, l2))
    return law._g3(w, l2, l2, l3)[law.D3] * (1.0 - law._c3(w, l2, l2, l3, law.D3))


def test_the_population_direct_solve_returns_each_true_node_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, plan, size = _nested_population(monkeypatch)
    monkeypatch.setattr(riesz_longitudinal, "_stage_dictionaries", _saturated)
    folds = Folds(np.repeat([0, 1], size), 2)
    masks = plan.masks(data)

    def solve(fit: Any) -> ComposedRepresenter:
        def dense(source: Any, weights: Any, units: Any, **kwargs: Any) -> Any:
            # The solver reads its rows a block at a time; this one reads them all at once.
            ((observed, intervened),) = source.columns(np.arange(source.n))
            return fit(observed, intervened, weights, units, **kwargs)

        monkeypatch.setattr(riesz_longitudinal, "fit_streamed", dense)
        composed, _ = riesz_longitudinal.direct_regimen_representer(
            data, plan, folds, DirectRiesz(), horizon=3, seed=0
        )
        return composed

    composed = solve(_unpenalized)
    observed_state = solve(
        lambda observed, intervened, weights, units, **_: _unpenalized(
            observed, observed, weights, units
        )
    )
    for j, time in enumerate((3, 2, 1)):
        at_risk, following = masks.at_risk(time), masks.following(time)
        p = np.array(
            [_follows(time, law._POINTS[i % size]) if at_risk[i] else 1.0 for i in range(data.n)]
        )
        alpha = np.where(at_risk, following / p, 0.0)
        alpha_star = np.where(at_risk, 1.0 / p, 0.0)
        ((component,),) = (composed.components[j],)
        assert component.name == "direct"
        np.testing.assert_allclose(component.observed, alpha, rtol=0, atol=1e-12)
        np.testing.assert_allclose(component.intervention[:, 0], alpha_star, rtol=0, atol=1e-12)
        # Control: the moment read at the observed state returns another factor.
        ((wrong,),) = (observed_state.components[j],)
        assert np.max(np.abs(wrong.observed - alpha)) > 1e-3


def _analytic_contrast() -> Any:
    settings = {"n_folds": 2, "random_state": 5, "simultaneous": False} | PANEL_LEARNERS
    return _quiet(
        _panel_study(1500, 12).identify(CONTRAST).estimate,
        "riesz_tmle",
        representer=AnalyticRepresenter(),
        **settings,
        **MECHANISMS,
    )


def test_the_direct_contrast_lies_near_the_analytic_one() -> None:
    (name,) = _direct().estimates
    direct, analytic = _direct().estimates[name], _analytic_contrast().estimates[name]
    assert abs(direct.psi - analytic.psi) <= 2.0 * analytic.std_error


# ------------------------------------------------------------------ the summary


def _summary_text(result: Any) -> str:
    return " ".join(str(result.summary(detail="full")).split())


def test_a_direct_regimen_summary_names_no_mechanism_or_limit() -> None:
    text = _summary_text(_direct())
    assert "Longitudinal estimate (Riesz LTMLE)" in text
    assert (
        "longitudinal Riesz-representer TMLE, weights learned directly, with no treatment or "
        "censoring model" in text
    )
    for absent in (
        "(LTMLE)",
        "Treatment model",
        "Censoring model",
        "Probability limits",
        "limited the estimated probability",
        "truncation_curve",
    ):
        assert absent not in text


def test_an_analytic_regimen_summary_names_its_models_and_limits() -> None:
    text = _summary_text(_analytic_contrast())
    assert "Longitudinal estimate (Riesz LTMLE)" in text
    assert "weights from the treatment and censoring models" in text
    assert "(LTMLE)" not in text
    for present in ("Treatment model", "Censoring model", "Probability limits"):
        assert present in text


def test_a_direct_fit_refuses_a_mechanism_learner_and_an_in_sample_fit() -> None:
    effect = _panel_study(200, 1).identify(CONTRAST)
    with pytest.raises(MethodConfigurationError):
        effect.estimate("riesz_tmle", treatment_learner=LogisticRegression(), **PANEL_LEARNERS)
    with pytest.raises(MethodConfigurationError, match="cross"):
        effect.estimate(
            "riesz_tmle",
            representer=AnalyticRepresenter(),
            cross_fit=False,
            **PANEL_LEARNERS,
        )
    with pytest.raises(MethodConfigurationError, match="split_plan"):
        effect.estimate(
            "riesz_tmle",
            representer=AnalyticRepresenter(),
            split_plan=SplitPlan.from_folds([random_partition(200, 2, seed=0)]),
            **PANEL_LEARNERS,
        )
    with pytest.raises(MethodConfigurationError):
        DirectRiesz(target="cumulative")  # type: ignore[arg-type]


class _RefusingRegression(LinearRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise AssertionError("a learner ran before the dictionary refusal")


def test_an_oversized_regimen_dictionary_is_refused_before_any_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ten continuous baseline columns give each node's default dictionary over 4**10 columns.
    # Naming them exhausted memory before the size guard ran, and planned_fits did not refuse
    # (X155-F1): both refuse R-D4 now, before any learner and without naming a term.
    def unnamed(self: Any) -> Any:
        raise AssertionError("the size guard named the tensor's terms")

    monkeypatch.setattr(Tensor, "terms", property(unnamed))
    frame, _ = make_longitudinal(n=300, seed=3)
    rng = np.random.default_rng(97)
    extra = [f"Z{c}" for c in range(8)]
    frame = frame.assign(**{name: rng.normal(size=len(frame)) for name in extra})
    effect = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2", *extra],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    ).identify(CONTRAST)
    learners = {
        "outcome_learner": _RefusingRegression(),
        "pseudo_learner": _RefusingRegression(),
    }
    with pytest.raises(CapabilityError) as planned:
        effect.planned_fits("riesz_tmle", n_folds=2, **learners)
    with pytest.raises(CapabilityError) as fitted:
        _quiet(effect.estimate, "riesz_tmle", n_folds=2, **learners)
    assert planned.value.refusal == fitted.value.refusal
    assert fitted.value.refusal.roadmap == "R2"
    assert "4,096" in str(fitted.value)


def test_an_oversized_declared_regimen_dictionary_is_refused_before_any_learner() -> None:
    """A declared dictionary above the limit is refused at the first node it reaches (X155-F2)."""
    wide = Tensor(*(Cosine([name], 70, domains={name: (-4.0, 4.0)}) for name in ("W1", "W2")))
    effect = _panel_study(300, 3).identify(CONTRAST)
    learners = {
        "outcome_learner": _RefusingRegression(),
        "pseudo_learner": _RefusingRegression(),
    }
    options = {"n_folds": 2, "representer": DirectRiesz(dictionary=wide), **learners}
    with pytest.raises(CapabilityError) as planned:
        effect.planned_fits("riesz_tmle", **options)
    with pytest.raises(CapabilityError) as fitted:
        _quiet(effect.estimate, "riesz_tmle", **options)
    assert planned.value.refusal == fitted.value.refusal
    assert "declared dictionary" in str(fitted.value)


def test_a_later_regimen_too_wide_alone_is_refused_before_any_learner() -> None:
    # S has two values among A1 = 1 units and three among A1 = 0 units, so at node 2 the
    # "always" regimen's dictionary has 2,049 columns and the "never" one 4,097: only the
    # second regimen is too wide, and both plan and fit refuse it before the first one's learners.
    frame, _ = make_longitudinal(n=600, seed=3)
    rng = np.random.default_rng(1)
    extra = [f"Z{c}" for c in range(4)]
    frame = frame.assign(**{name: rng.normal(size=len(frame)) for name in extra})
    a1 = frame["A1"].to_numpy()
    frame["S"] = np.where(
        a1 == 1, rng.integers(0, 2, len(frame)), rng.integers(0, 3, len(frame))
    ).astype(float)
    effect = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=[*extra, "S"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    ).identify(CONTRAST)
    learners = {
        "outcome_learner": _RefusingRegression(),
        "pseudo_learner": _RefusingRegression(),
    }
    with pytest.raises(CapabilityError) as planned:
        effect.planned_fits("riesz_tmle", n_folds=2, **learners)
    with pytest.raises(CapabilityError) as fitted:
        _quiet(effect.estimate, "riesz_tmle", n_folds=2, **learners)
    assert planned.value.refusal == fitted.value.refusal
    assert "'never'" in str(fitted.value) and "4097 columns" in str(fitted.value)


# ------------------------------------------------------------------ T-REPEATS


def _point_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1, w2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    a = (rng.uniform(size=n) < expit(0.8 * w1 - 0.4 * w2)).astype(float)
    y = (rng.uniform(size=n) < expit(-0.3 + 0.6 * a + 0.5 * w1 - 0.4 * w2)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y})


def _point_fit(frame: pd.DataFrame, estimand: Any, design: dict[str, Any], **options: Any) -> Any:
    declaration = {"outcome": "Y", "treatment": "A", "adjustment": ("W1", "W2")} | design
    study = CausalStudy(frame, design=PointTreatment(**declaration))
    settings = {"random_state": 0, "outcome_learner": LogisticRegression(max_iter=1000)} | options
    return _quiet(study.identify(estimand).estimate, method="riesz_tmle", **settings)


def _assert_median(estimate: Any, points: list[float], variances: list[float]) -> None:
    assert estimate.psi == pytest.approx(float(np.median(points)), rel=0, abs=1e-15)
    expected = _median_adjusted_variance(np.asarray(points), variances)
    if estimate.leverage is not None:
        # The arm leverage correction (X151-F5) scales the median-rule variance.
        expected *= estimate.leverage.multiplier
    assert estimate.std_error**2 == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("strategy", ["analytic", "direct"])
def test_a_repeated_point_ate_reports_the_median_rule(strategy: str) -> None:
    representer = AnalyticRepresenter() if strategy == "analytic" else DirectRiesz()
    extra = (
        {"treatment_learner": LogisticRegression(max_iter=1000)} if strategy == "analytic" else {}
    )
    result = _point_fit(
        _point_frame(600, 3), ATE(), {}, representer=representer, repeats=3, n_folds=3, **extra
    )
    assert len(result.repeats) == 3 == len(result.stacks)
    seeds = [repeat.seed for repeat in result.repeats]
    assert len(set(seeds)) == 3
    estimate = result.estimates["ate"]
    points = [repeat.psi["ate"] for repeat in result.repeats]
    variances = [repeat.inference["ate"].se ** 2 for repeat in result._repeats]
    # The contrast is the median of the draws' contrasts (``points``), each formed in its draw.
    _assert_median(estimate, points, variances)
    # The joint matrix is the rule of equation 3.14 over the draws, whose one-name selection is
    # the reported variance (X148-F7).
    # The leverage scaling (X151-F5) of the joint matrix rounds in the last place.
    assert result.covariance(["ate"])[0, 0] == pytest.approx(estimate.variance, rel=1e-14)


@pytest.mark.parametrize("strategy", ["analytic", "direct"])
def test_a_repeated_regimen_contrast_reports_the_median_rule(strategy: str) -> None:
    representer = AnalyticRepresenter() if strategy == "analytic" else DirectRiesz()
    extra = MECHANISMS if strategy == "analytic" else {}
    settings = {"n_folds": 2, "random_state": 5, "simultaneous": False} | PANEL_LEARNERS
    result = _quiet(
        _panel_study(1500, 12).identify(CONTRAST).estimate,
        "riesz_tmle",
        representer=representer,
        repeats=3,
        **settings,
        **extra,
    )
    assert len(result.repeats) == 3
    assert len({repeat.seed for repeat in result.repeats}) == 3
    for repeat in result.repeats:
        assert all(isinstance(fit, RieszRegimenFit) for fit in repeat.fits.values())
    for name, estimate in result.estimates.items():
        points = [repeat.estimates[name].psi for repeat in result.repeats]
        variances = [repeat.estimates[name].std_error ** 2 for repeat in result._repeats]
        _assert_median(estimate, points, variances)
    # The shipped longitudinal result reports the matrix median rule over draws rather than
    # refusing; a Riesz regimen fit keeps that rule, one name at a time equal to the variance.
    (name,) = result.estimates
    assert result.covariance([name])[0, 0] == pytest.approx(
        result.estimates[name].std_error ** 2, rel=1e-12
    )


# ------------------------------------------------------------------ T-FOLDS


class _NoFit(LogisticRegression):
    """A learner that fails the test if any fit runs."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise AssertionError("a learner ran before the fold plan was checked")


def _supplied(frame: pd.DataFrame, plan: SplitPlan, design: dict[str, Any] | None = None) -> None:
    _point_fit(
        frame,
        CounterfactualMean(),
        design or {},
        outcome_learner=_NoFit(),
        split_plan=plan,
    )


def test_a_supplied_plan_is_checked_before_any_learner() -> None:
    frame = _point_frame(120, 5)
    good = SplitPlan.from_folds([random_partition(120, 3, seed=0)])
    # A missing row.
    with pytest.raises(DataError, match="split plan has 119 rows but the data have 120 rows"):
        _supplied(frame, SplitPlan.from_folds([random_partition(119, 3, seed=0)]))
    # A wrong data fingerprint.
    with pytest.raises(DataError, match="fingerprinting 0000000000000000"):
        _supplied(frame, replace(good, source_fingerprint="0" * 16))
    # A plan of labels with no generator record.
    with pytest.raises(MethodConfigurationError, match="carries no generator record"):
        _supplied(frame, SplitPlan([[int(i % 3) for i in range(120)]]))
    # A split cluster: rows dealt one by one, clusters of four rows declared.
    clustered = frame.assign(C=np.arange(120) // 4)
    with pytest.raises(DataError, match="records a 'vfold' draw, and these data declare clusters"):
        _supplied(clustered, good, {"cluster": "C"})
    # Overlap cannot be written: a fold record holds one label per row, and refuses a row
    # given two.
    with pytest.raises(DataError, match="one index per row"):
        Folds(np.stack([np.arange(120) % 3, (np.arange(120) + 1) % 3]), 3)


def test_a_fold_with_no_training_support_on_the_moment_rows_is_refused() -> None:
    frame = _point_frame(120, 6)
    treated = np.zeros(120)
    seed = next(
        s
        for s in range(200)
        if len(set(random_partition(120, 2, seed=s).assignment[:2].tolist())) == 1
    )
    treated[:2] = 1.0
    frame = frame.assign(A=treated)
    plan = SplitPlan.from_folds([random_partition(120, 2, seed=seed)])
    with pytest.raises(DataError, match=r"has no treatment arm\(s\) \[1.0\] in its training"):
        _supplied(frame, plan)


class _NoRegression(LinearRegression):
    """A regression that fails the test if any fit runs."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise AssertionError("a learner ran before the folds were checked")


def test_a_regimen_fold_with_no_follower_in_training_is_refused_before_any_learner() -> None:
    # One unit follows plan always through time 2, so one outer fold trains on none.
    frame, _ = make_longitudinal(n=400, seed=3)
    at_risk = ((frame.A1 == 1) & (frame.C1 == 1)).to_numpy()
    keep = int(np.flatnonzero(at_risk & (frame.C2 == 1).to_numpy())[0])
    a2 = np.where(at_risk, 0.0, frame.A2.to_numpy())
    a2[keep] = 1.0
    study = CausalStudy(
        frame.assign(A2=a2),
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    with pytest.raises(
        LongitudinalError,
        match="no unit followed regimen 'always' through time 2 in outer training fold",
    ):
        study.identify(CONTRAST).estimate(
            "riesz_tmle",
            n_folds=2,
            random_state=5,
            simultaneous=False,
            outcome_learner=_NoRegression(),
            pseudo_learner=_NoRegression(),
        )


# ------------------------------------------------------------------ T-UNEQUAL


def test_the_estimate_on_unequal_folds_is_the_row_mean_of_the_plug_in() -> None:
    dealt = random_partition(30, 3, cluster=np.arange(30), seed=0).assignment
    groups = np.concatenate([np.full((5, 15, 30)[dealt[c]], c) for c in range(30)])
    plan = SplitPlan.from_folds([random_partition(groups.size, 3, cluster=groups, seed=0)])
    frame = _point_frame(500, 22).assign(C=groups)
    result = _point_fit(
        frame,
        CounterfactualMean(),
        {"cluster": "C"},
        representer=AnalyticRepresenter(),
        treatment_learner=LogisticRegression(max_iter=1000),
        split_plan=plan,
    )
    (stage,) = [s for s in result.stacks[0] if s.level == 1.0]
    assert np.array_equal(np.bincount(stage.folds), [50, 150, 300])
    scaler = result.nuisance.scaler
    plugin = scaler.unscale_levels(stage.targeted_plugin)
    name = next(name for name in result.estimates if name.startswith(f"ey[{stage.member}"))
    psi = result.estimates[name].psi
    assert psi == pytest.approx(float(np.mean(plugin)), rel=0, abs=1e-12)
    # Mutation: the equal-fold average of the fold means differs.
    fold_means = [np.mean(plugin[stage.folds == fold]) for fold in range(3)]
    assert abs(float(np.mean(fold_means)) - psi) > 1e3 * RIESZ_FLOOR


@pytest.mark.parametrize("scheduled", [False, True])
def test_a_penalty_search_warning_alone_does_not_withhold_inference(
    monkeypatch: pytest.MonkeyPatch,
    scheduled: bool,
) -> None:
    """Review-4 m1: an inner-fold cap with a solved chosen penalty warns, as the point path does."""
    original = riesz_longitudinal.fit_streamed

    def searching(*args: Any, **kwargs: Any) -> DirectFit:
        return replace(original(*args, **kwargs), selection_converged=False)

    monkeypatch.setattr(riesz_longitudinal, "fit_streamed", searching)
    settings = {"n_folds": 2, "random_state": 5, "simultaneous": False} | PANEL_LEARNERS
    study = _panel_study(1500, 12)
    if scheduled:
        basis = Cosine(["W1"], 3, domains={"W1": (-4.0, 4.0)})
        settings["representer"] = DirectRiesz(dictionary=Sieve(basis, {1: 3}))
    with pytest.warns(
        ConvergenceWarning,
        match="penalty search of the direct representer.*warning alone does not withhold inference",
    ):
        result = study.identify(CONTRAST).estimate("riesz_tmle", **settings)
    for estimate in result.values():
        if scheduled:
            assert estimate.inference == "riesz_fixed_dictionary_plugin"
        else:
            assert estimate.inference == "influence_curve"
            assert np.isfinite(estimate.std_error)


def test_the_planned_fits_count_each_node_s_direct_solves(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.riesz.min_distance import GRID

    effect = _panel_study(300, 7).identify(CONTRAST)
    settings = {"n_folds": 2, "random_state": 5, "simultaneous": False} | PANEL_LEARNERS
    planned = _quiet(effect.planned_fits, method="riesz_tmle", **settings).to_frame()
    row = planned[planned["role"] == "representer"]
    assert len(row) == 1
    calls = []
    original = riesz_longitudinal.fit_streamed

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(riesz_longitudinal, "fit_streamed", counted)
    _quiet(effect.estimate, "riesz_tmle", **settings)
    # One minimum-distance fit per regimen, node and outer fold, each running the penalty
    # path on its five inner folds and once on its training rows.
    per_fit = DirectRiesz().inner_folds * len(GRID) + len(GRID)
    assert int(row["fits"].iloc[0]) == len(calls) * per_fit == 2 * 2 * 2 * per_fit
    analytic = _quiet(
        effect.planned_fits,
        method="riesz_tmle",
        representer=AnalyticRepresenter(),
        **settings,
        **MECHANISMS,
    ).to_frame()
    assert "representer" not in set(analytic["role"])


@pytest.mark.parametrize(("tuning", "low", "high"), [("theorem", 6, 36), ("appendix", 12, 240)])
def test_repeated_regimen_plan_bounds_direct_attempts(tuning: str, low: int, high: int) -> None:
    effect = _panel_study(300, 7).identify(CONTRAST)
    plan = _quiet(
        effect.planned_fits,
        method="riesz_tmle",
        representer=DirectRiesz(tuning=tuning),
        n_folds=2,
        repeats=2,
        random_state=5,
        simultaneous=False,
        **PANEL_LEARNERS,
    )
    (row,) = (r for r in plan.rows if r.role == "representer")
    # Two regimens, two nodes, two outer folds and two draws.
    assert row.bound == "upper" and row.why
    assert (row.min_fits, row.fits) == (16 * low, 16 * high)
    assert not plan.exact


def test_a_regimen_no_unit_follows_names_no_in_sample_fit() -> None:
    # The shipped refusal offers n_folds=1, which riesz_tmle refuses (R-L1).
    frame, _ = make_longitudinal(n=300, seed=1)
    recorded = (frame["A1"] == 1) & frame["A2"].notna()
    frame.loc[recorded, "A2"] = 0
    effect = CausalStudy(frame, design=_panel_study(10, 1).design).identify(
        RegimeMean({"always": (1, 1)})
    )
    texts = {}
    for method, learners in (
        ("riesz_tmle", PANEL_LEARNERS),
        ("tmle", PANEL_LEARNERS | MECHANISMS),
    ):
        with pytest.raises(LongitudinalError) as raised:
            _quiet(effect.estimate, method, n_folds=2, random_state=0, **learners)
        texts[method] = str(raised.value)
    assert "no unit followed regimen 'always'" in texts["riesz_tmle"]
    assert "n_folds=1" not in texts["riesz_tmle"]
    assert "cross-fitted (R-L1), so choose a supported regimen" in texts["riesz_tmle"]
    assert "n_folds=1" in texts["tmle"]


def test_zero_mass_at_risk_training() -> None:
    frame, _ = make_longitudinal(n=600, seed=4)
    frame["wt"] = (np.arange(len(frame)) % 5 != 0).astype(float)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
            weights="wt",
        ),
    )
    result = _quiet(
        study.identify(CONTRAST).estimate,
        "riesz_tmle",
        n_folds=2,
        random_state=5,
        simultaneous=False,
        **PANEL_LEARNERS,
    )
    for fit in result.repeats[0].fits.values():
        for record in fit.stages:
            rep = record.direct
            assert np.any(record.moment_rows & (frame.wt.to_numpy() == 0))
            for i, train in enumerate(rep.train_rows):
                eligible = record.moment_rows & (frame.wt.to_numpy() > 0) & (rep.folds != i)
                np.testing.assert_array_equal(train, np.flatnonzero(eligible))
