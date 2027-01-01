"""The bound ratio: an interval is withheld by what the cumulative bound leaves out of it.

The bound divides a clipped row by more than its probability.  The omitted curve is what that
removes from the influence curve, and ``bound_ratio`` compares the reported standard error with
the error at the unclipped weights.  Below 0.95 an ``LTMLE`` or ``SDR`` estimate takes
``truncated_cumulative_plugin``.

Each witness rebuilds its number by hand from the retained steps, and runs beside the mutants
that it must catch.  The hazard routes are in ``test_cumulative_bound_omission_hazard.py``.
"""

from __future__ import annotations

import ast
import sys
import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ReplicateDesign, load
from cleverly.inference import results as results_module
from cleverly.inference.delta import Transform
from cleverly.inference.influence import (
    BOUND_RATIO_CUT,
    combined_omission,
    influence_variance,
    make_estimate,
    omitted_ratio,
)
from cleverly.inference.results import transform_estimate
from cleverly.interventions import Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen, LongitudinalData
from cleverly.longitudinal import estimator as estimator_module
from cleverly.longitudinal import sequential as sequential_module
from cleverly.msm import MSM
from tests.discrete_law_hazard_time_varying import CellMeans, CellProbabilities
from tests.unit import _tuned_sweep_kinds as tuned_sweep
from tests.unit import test_longitudinal_learned_regimen as learned
from tests.unit._unseen_history_support import GROUP_COLUMNS, group_law
from tests.unit.test_longitudinal_bounds import _fit as one_node
from tests.unit.test_longitudinal_bounds import _law

TRUNCATED, SHOWN = "truncated_cumulative_plugin", "influence_curve"
#: ``cleverly.longitudinal.sdr`` the function hides the module of that name.
SDR_MODULE = sys.modules["cleverly.longitudinal.sdr"]
ALWAYS, NEVER = "ey_regimen[always]", "ey_regimen[never]"
CONTRAST = "ate_regimen[never vs always]"
ENGINES = [(LTMLE, 1), (LTMLE, 3), (SDR, 1), (SDR, 3)]


def _quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


# ----------------------------------------------------------------- rows are not the measure


def _few() -> pd.DataFrame:
    """The bound 0.05 clips about 0.1% of the followers, each with a probability near 0.014."""
    return _law(40_000, share=0.037, treated=(0.0136, 0.5), seed=1)


def _many() -> pd.DataFrame:
    """The bound 0.25 clips about half of the followers, each with a probability near 0.24."""
    return _law(4_000, share=0.77, treated=(0.24, 0.5), seed=1)


def _share(result: Any) -> float:
    frame = result.diagnostics.support().to_frame().set_index("regimen")
    return float(frame["share_truncated"]["always"])


@pytest.mark.parametrize(("method", "folds"), ENGINES)
def test_the_ratio_decides_and_the_share_of_clipped_rows_does_not(method: type, folds: int) -> None:
    few = one_node(_few(), (0.05, 1.0), method=method, n_folds=folds)
    many = one_node(_many(), (0.25, 1.0), method=method, n_folds=folds)
    # A count of clipped rows orders the two the other way round.
    assert 0.0 < _share(few) < 0.002
    assert _share(many) > 0.35
    assert few[ALWAYS].bound_ratio < 0.7
    assert 0.97 < many[ALWAYS].bound_ratio < 1.0
    assert {name: e.inference for name, e in few.estimates.items()} == {
        ALWAYS: TRUNCATED,
        NEVER: SHOWN,
        CONTRAST: TRUNCATED,
    }
    assert {e.inference for e in many.estimates.values()} == {SHOWN}
    assert few[NEVER].bound_ratio == 1.0 and few[NEVER].omitted_curve is None


# ------------------------------------------------------- the curve is a difference of curves


def _two_nodes(n: int = 2_000) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    w = rng.normal(size=n)
    a1 = rng.binomial(1, expit(-1.5 + 1.2 * w))
    x = 0.5 * w + rng.normal(size=n)
    a2 = rng.binomial(1, expit(-1.5 + 1.2 * x))
    y = rng.binomial(1, expit(-0.5 + 0.5 * w + 0.4 * x + 0.5 * a1 + 0.3 * a2))
    weight = rng.uniform(0.5, 1.5, n)
    return pd.DataFrame({"W": w, "A1": a1, "X": x, "A2": a2, "Y": y, "weight": weight})


PLANS: dict[str, Any] = {"never": (0, 0), "always": (1, 1)}


def _two(
    method: type = LTMLE,
    *,
    plans: dict[str, Any] = PLANS,
    weights: str | None = None,
    **settings: Any,
) -> Any:
    estimator = method(
        plans,
        g_bounds=(0.05, 1.0),
        outcome_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        simultaneous=False,
        random_state=1,
        **settings,
    )
    columns: dict[str, Any] = {"outcome": "Y", "treatment": ["A1", "A2"], "baseline": ["W"]}
    if weights is not None:
        columns["weights"] = weights
    return _quiet(lambda: estimator.fit(_two_nodes(), time_varying=[[], ["X"]], **columns))


def _coin(node: int) -> Stochastic:
    """A known policy that treats with probability 0.3."""

    def density(history: pd.DataFrame) -> np.ndarray:
        return np.tile([0.7, 0.3], (len(history), 1))

    return Stochastic(density, f"coin {node}", density_kind="known")


def _tuned(target: str, *, method: type = LTMLE, n: int = 1_200, weighted: bool = False) -> Any:
    """A shift of a continuous dose with a tuned cap; the bound clips the retention only."""
    frame = tuned_sweep.lawq.sample(n, 3)
    rng = np.random.default_rng(1)
    dose = frame["A1"] - frame["A1"].mean()
    frame["C1"] = rng.binomial(1, expit(2.0 * dose)).astype(float)
    frame["C2"] = 1.0
    frame.loc[frame["C1"] == 0.0, ["L2", "A2", "C2", "Y"]] = np.nan
    columns = {**tuned_sweep.PANEL_COLUMNS, "censoring": ["C1", "C2"]}
    if weighted:
        frame["weight"] = rng.uniform(0.5, 1.5, n)
        columns["weights"] = "weight"
    settings = tuned_sweep._panel(
        g_bounds=(0.4, 1.0), censoring_learner=LogisticRegression(), n_folds=5
    )
    regimens = [tuned_sweep._quantile_regimen(target), tuned_sweep._natural()]
    return _quiet(lambda: method(regimens, **settings).fit(frame, **columns))


def _model(label: Any, horizon: Any, baseline: Any) -> np.ndarray:
    ones = np.ones(len(baseline))
    return np.column_stack([ones, ones * (label == "always")])


MODEL = MSM(_model, terms=("(intercept)", "always"), design_kind="known")

ROUTES: dict[str, Callable[[], Any]] = {
    "ltmle": lambda: _two(n_folds=1),
    "ltmle_weighted": lambda: _two(n_folds=1, weights="weight"),
    "ltmle_cross_fitted": lambda: _two(n_folds=3),
    "ltmle_policy_weighted": lambda: _two(n_folds=1, variance="policy_weighted"),
    "sdr": lambda: _two(SDR, n_folds=1),
    "sdr_cross_fitted_weighted": lambda: _two(SDR, n_folds=3, weights="weight"),
    "policy": lambda: _two(
        plans={"never": (0, 0), "coin": DynamicRegimen("coin", (_coin(1), _coin(2)))}, n_folds=1
    ),
    "learned_rule": lambda: _quiet(lambda: learned.fit(g_bounds=(0.35, 1.0))),
    "tuned_cap": lambda: _tuned("population"),
    "tuned_cap_fold_average": lambda: _tuned("fold_average"),
    # 1,201 rows leave the folds unequal, so the fold factor is neither 1 nor the weights.
    "fold_average_weighted": lambda: _tuned("fold_average", n=1_201, weighted=True),
    "sdr_fold_average_weighted": lambda: _tuned("fold_average", method=SDR, n=1_201, weighted=True),
    "msm_cells": lambda: _two(n_folds=1, msm=MODEL),
}


def _gap(route: str) -> float:
    """The largest difference between curve plus omitted curve and the curve at raw weights."""
    result = ROUTES[route]()
    worst, material = 0.0, 0
    for fit in result.repeats[0].fits.values():
        if fit.omitted_curve_scaled is None:
            continue
        material += int(np.max(np.abs(fit.omitted_curve_scaled)) > 0.1)
        raw = np.array(fit.steps[0].value, dtype=float)
        for step in fit.steps:
            followers = np.asarray(step.trained_on, dtype=bool)
            residual = step.pseudo_outcome - step.targeted
            numerator = fit.cumulative_numerator
            ratio = 1.0 if numerator is None else numerator[:, step.time - 1]
            inverse = ratio / fit.cumulative_unbounded[:, step.time - 1]
            raw = raw + np.where(followers, residual * inverse, 0.0)
        if fit.tuning_term is not None:
            # The derivative through a tuned cap stays at the bounded mechanism.
            raw = raw + fit.tuning_term
        weights = np.asarray(result.data.weights, dtype=float)
        factor, centre = weights, np.full(weights.size, fit.psi_scaled)
        if fit.fold_estimates:
            owner = np.asarray(result.folds.assignment)
            mass = np.bincount(owner, weights=weights)
            factor = weights.size * weights / (mass.size * mass[owner])
            centre = np.asarray(fit.fold_estimates)[owner]
        whole = fit.influence_curve_scaled + fit.omitted_curve_scaled
        worst = max(worst, float(np.max(np.abs(whole - factor * (raw - centre)))))
    assert material, "no curve of the fit has a material omission"
    return worst


@pytest.mark.parametrize("route", list(ROUTES))
def test_curve_plus_omitted_curve_is_the_curve_at_the_raw_weights(route: str) -> None:
    assert _gap(route) < 1e-9


def _one_visit(steps: Any, *args: Any) -> Any:
    return OMITTED(steps[1:], *args)


def _no_weights(steps: Any, raw: Any, bounded: Any, factor: Any) -> Any:
    return OMITTED(steps, raw, bounded, np.ones_like(factor))


OMITTED = sequential_module.omitted_curve


@pytest.mark.parametrize(
    ("route", "mutant"), [("ltmle_weighted", _one_visit), ("ltmle_weighted", _no_weights)]
)
def test_the_curve_witness_catches_a_dropped_part(
    monkeypatch: pytest.MonkeyPatch, route: str, mutant: Any
) -> None:
    monkeypatch.setattr(sequential_module, "omitted_curve", mutant)
    assert _gap(route) > 1e-3


@pytest.mark.parametrize(
    ("route", "module"),
    [
        ("fold_average_weighted", sequential_module),
        ("sdr_fold_average_weighted", SDR_MODULE),
    ],
)
def test_the_curve_witness_catches_a_wrong_fold_factor(
    monkeypatch: pytest.MonkeyPatch, route: str, module: Any
) -> None:
    monkeypatch.setattr(module, "omitted_curve", _no_weights)
    assert _gap(route) > 1e-3


def test_a_clipped_fit_that_files_no_curve_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sequential_module, "omitted_curve", lambda *_: None)
    with pytest.raises(AssertionError, match="omitted curve"):
        _two()


#: Modules that build a ``RegimenFit`` with no omitted curve, and why none takes the status.
UNFILED = {
    "baselines": "a plug-in or weighting baseline",
    "collaborative": "SurvivalCTMLE, whose own engine has no truncation status",
    "drift": "a SurvivalDRTMLE that runs its correction, which has none either",
    "gformula": "the parametric g-formula divides by no mechanism",
    "ipsi": "the IPSI estimator takes no truncation status",
}


def test_every_regimen_fit_that_can_take_the_status_files_its_curve() -> None:
    """A new builder either files the curve or states here why its fit takes no status."""
    unfiled = set()
    for path in Path(sequential_module.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or getattr(node.func, "id", "") != "RegimenFit":
                continue
            if "omitted_curve_scaled" not in {keyword.arg for keyword in node.keywords}:
                unfiled.add(path.stem)
    assert unfiled == set(UNFILED)


# ----------------------------------------------------------------------- the ratio's parts


def _by_hand(estimate: Any, cluster: Any = None, *, bias: bool = True, spread: bool = True) -> Any:
    omitted = estimate.omitted_curve
    curve = estimate.influence_curve
    whole = influence_variance(curve + omitted if spread else curve, cluster)
    error = whole + (float(np.mean(omitted)) ** 2 if bias else 0.0)
    return float(np.sqrt(influence_variance(curve, cluster) / error))


def test_a_wrong_outcome_model_is_caught_by_the_mean_of_the_omitted_curve() -> None:
    """The variances alone would show an interval that is centred .9 standard errors away."""
    frame = _law(4_000, share=0.3, treated=(0.246, 0.5), mean=(0.9, 0.3), seed=3)
    estimate = one_node(frame, (0.25, 1.0), outcome_learner=DummyClassifier())[ALWAYS]
    assert abs(np.mean(estimate.omitted_curve)) > 0.9 * estimate.plugin_std_error
    assert _by_hand(estimate, bias=False) > BOUND_RATIO_CUT
    assert estimate.bound_ratio == pytest.approx(_by_hand(estimate), rel=1e-12)
    assert estimate.inference == TRUNCATED


def test_a_right_outcome_model_is_caught_by_the_variance() -> None:
    frame = _law(4_000, share=0.3, treated=(0.2, 0.5), mean=(0.8, 0.4), seed=3)
    estimate = one_node(frame, (0.25, 1.0))[ALWAYS]
    assert abs(np.mean(estimate.omitted_curve)) < 0.05 * estimate.plugin_std_error
    assert _by_hand(estimate, spread=False) > BOUND_RATIO_CUT
    assert estimate.bound_ratio == pytest.approx(_by_hand(estimate), rel=1e-12)
    assert estimate.inference == TRUNCATED


def test_the_ratio_reads_cluster_sums() -> None:
    """Each cluster holds copies of one row, so its sums carry the row's sampling error."""
    frame = _law(1_000, share=0.3, treated=(0.2, 0.5), seed=3)
    frame["id"] = np.where(frame["W"] == 1.0, np.arange(1_000) // 5, np.arange(1_000) + 1_000)
    result = one_node(frame, (0.25, 1.0), fit_kwargs={"id": "id"})
    estimate, codes = result[ALWAYS], result.data.cluster
    assert estimate.bound_ratio == pytest.approx(_by_hand(estimate, codes), rel=1e-12)
    assert abs(estimate.bound_ratio - _by_hand(estimate)) > 1e-3


def test_weighted_cluster_ratio_centres_both_curves_on_sampling_mass() -> None:
    frame = _law(1_000, share=0.3, treated=(0.2, 0.5), seed=3)
    frame["id"] = np.arange(len(frame)) // 5
    frame["weight"] = np.where(frame["id"] % 7 == 0, 5.0, 1.0)
    result = one_node(frame, (0.4, 1.0), fit_kwargs={"id": "id", "weights": "weight"})
    codes, mass = result.data.cluster, result.data.weights
    estimate = result[ALWAYS]
    curve, omitted = estimate.influence_curve, estimate.omitted_curve
    whole = influence_variance(curve + omitted, codes, mass)
    expected = np.sqrt(influence_variance(curve, codes, mass) / (whole + np.mean(omitted) ** 2))
    assert estimate.bound_ratio == pytest.approx(expected, rel=1e-12)
    assert abs(expected - _by_hand(estimate, codes)) > 1e-6


def test_a_derived_contrast_of_two_shown_levels_reads_the_same_centring() -> None:
    frame = _law(1_000, share=0.3, treated=(0.2, 0.5), seed=3)
    frame["id"] = np.arange(len(frame)) // 5
    frame["weight"] = np.where(frame["id"] % 7 == 0, 5.0, 1.0)
    result = one_node(frame, (0.27, 1.0), fit_kwargs={"id": "id", "weights": "weight"})
    assert result[ALWAYS].inference == result[NEVER].inference == SHOWN
    fitted = result[CONTRAST]
    derived = result.contrast(lambda x: x[0] - x[1], [NEVER, ALWAYS], name="d")
    assert fitted.bound_ratio < 1.0
    assert derived.bound_ratio == pytest.approx(fitted.bound_ratio, rel=1e-9)
    codes = result.data.cluster
    unweighted = omitted_ratio(derived.influence_curve, derived.omitted_curve, codes)
    assert abs(derived.bound_ratio - unweighted) > 1e-6


def test_an_omitted_curve_that_is_not_finite_gives_a_ratio_of_zero() -> None:
    curve = np.array([1.0, -1.0, 0.5])
    assert omitted_ratio(curve, np.array([0.0, np.inf, 0.0])) == 0.0
    assert omitted_ratio(curve, None) == 1.0
    assert omitted_ratio(np.zeros(3), np.zeros(3)) == 1.0


# ------------------------------------------------------------------ probabilities read as 0


def _zero_frame() -> pd.DataFrame:
    """Two visits, with rows whose own cell shows no other row that did what they did.

    The thin stratum 1 holds one row treated at visit 1 in 300.  Each of the small strata 10 to
    21 holds one in 12.  Stratum 2 holds one row treated at visit 2 after a treated visit 1, and
    stratum 3 one treated row that stays in the study.  With folds and cell means, a lone row's
    training folds hold no other, so its probability is estimated as exactly 0.
    """
    rng = np.random.default_rng(4)
    small = np.repeat(np.arange(10.0, 22.0), 12)
    w = np.concatenate([np.repeat([0.0, 1.0, 2.0, 3.0], 300), small])
    n = w.size
    a1, a2 = rng.binomial(1, 0.5, n), rng.binomial(1, 0.5, n)
    c1 = np.ones(n, dtype=int)
    thin = np.flatnonzero(w == 1.0)
    a1[thin] = 0
    a1[thin[0]] = a2[thin[0]] = 1
    first = np.flatnonzero(w >= 10.0)[::12]
    a1[w >= 10.0] = a2[w >= 10.0] = 0
    a1[first] = a2[first] = 1
    second = np.flatnonzero((w == 2.0) & (a1 == 1))
    a2[second] = 0
    a2[second[0]] = 1
    kept = np.flatnonzero((w == 3.0) & (a1 == 1))
    c1[kept[1:]] = 0
    a2[kept[0]] = 1
    y = rng.binomial(1, 0.3 + 0.1 * a1 + 0.2 * a2 + 0.02 * np.minimum(w, 5.0)).astype(float)
    frame = pd.DataFrame({"W": w, "A1": a1, "C1": c1, "A2": a2, "C2": 1, "Y": y})
    frame["weight"] = rng.uniform(0.5, 1.5, n)
    frame[["A2", "C2", "Y"]] = frame[["A2", "C2", "Y"]].where(frame["C1"] == 1)
    return frame


def _zero_fit(method: type = LTMLE, folds: int = 3) -> Any:
    estimator = method(
        {"always": (1, 1), "never": (0, 0)},
        g_bounds=(0.1, 1.0),
        n_folds=folds,
        outcome_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=CellProbabilities(),
        censoring_learner=CellMeans(),
        simultaneous=False,
        random_state=0,
    )
    columns = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W"],
        "time_varying": [[], []],
        "censoring": ["C1", "C2"],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", RuntimeWarning)
        return estimator.fit(_zero_frame(), weights="weight", **columns)


def _check_zero(result: Any) -> None:
    """A follower's 0 withholds what reads the row, and nothing else."""
    fits = {fit.regimen.label: fit for fit in result.repeats[0].fits.values()}
    raw = fits["always"].cumulative_unbounded
    read = [
        np.asarray(step.trained_on, dtype=bool) & (raw[:, step.time - 1] == 0.0)
        for step in fits["always"].steps
    ]
    # Rows of the thin and the small strata at visit 1, and one more of stratum 2 at visit 2.
    assert read[0].sum() >= 10 and read[1].sum() == read[0].sum() + 1
    curve = fits["always"].omitted_curve_scaled
    # Every such row is infinite, also one that reads a 0 at both visits, and none is ``nan``.
    np.testing.assert_array_equal(np.isposinf(curve), read[0] | read[1])
    assert np.isfinite(curve[~(read[0] | read[1])]).all()
    assert result[ALWAYS].bound_ratio == 0.0 and result[ALWAYS].inference == TRUNCATED
    # The rows that read a 0 for the other arm take nothing from ``never``.
    assert fits["never"].omitted_curve_scaled is None
    assert result[NEVER].bound_ratio == 1.0 and result[NEVER].inference == SHOWN


@pytest.mark.parametrize("method", [LTMLE, SDR])
def test_a_probability_of_zero_withholds_the_interval_that_reads_it(method: type) -> None:
    """The raw weight of the row does not exist, so nothing bounds what the clip left out."""
    _check_zero(_zero_fit(method))


def test_the_zero_witness_catches_a_row_that_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    shipped = sequential_module.omitted_curve

    def finite(steps: Any, raw: Any, bounded: Any, factor: Any) -> Any:
        return shipped(steps, np.where(raw == 0.0, bounded, raw), bounded, factor)

    monkeypatch.setattr(sequential_module, "omitted_curve", finite)
    with pytest.raises(AssertionError):
        _check_zero(_zero_fit())


def test_a_zero_counts_by_what_divides_by_it_and_not_by_the_residual() -> None:
    """A row of weight 0 enters no estimate. A row whose residual is 0 does, and its 1 / 0 too."""
    fit = next(fit for fit in _two(n_folds=1).fits.values() if fit.regimen.label == "always")
    row = int(np.flatnonzero(fit.steps[0].trained_on)[0])
    raw, bounded = np.array(fit.cumulative_unbounded), np.array(fit.cumulative)
    raw[row, 0], bounded[row, 0] = 0.0, 0.05
    first = fit.steps[0]
    exact = np.where(np.arange(len(raw)) == row, first.targeted, first.pseudo_outcome)
    for steps in (fit.steps, (replace(first, pseudo_outcome=exact), *fit.steps[1:])):
        factor = np.ones(len(raw))
        assert np.isposinf(sequential_module.omitted_curve(steps, raw, bounded, factor)[row])
        factor[row] = 0.0
        assert np.isfinite(sequential_module.omitted_curve(steps, raw, bounded, factor)[row])


def test_a_fit_in_sample_reads_no_zero() -> None:
    result = _zero_fit(folds=1)
    assert 0.0 < result[ALWAYS].bound_ratio < 1.0


def test_a_zero_after_the_event_is_not_read() -> None:
    """A row whose event came first is at risk at no later node, so its 0 there counts nowhere."""
    rng = np.random.default_rng(5)
    n = 400
    frame = pd.DataFrame({"W": rng.normal(size=n), "A1": rng.binomial(1, 0.5, n)})
    frame["Y1"] = rng.binomial(1, 0.3, n).astype(float)
    frame["A2"] = np.where(frame["Y1"] == 1.0, np.nan, rng.binomial(1, 0.5, n))
    frame["Y2"] = np.maximum(frame["Y1"], rng.binomial(1, 0.3, n))
    result = _quiet(
        lambda: LTMLE(
            {"always": (1, 1)},
            outcome_learner=LogisticRegression(),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            simultaneous=False,
        ).fit(
            frame,
            outcome=["Y1", "Y2"],
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], []],
        )
    )
    fit = next(fit for fit in result.fits.values() if fit.horizon == 2)
    treated = (frame["A1"] == 1).to_numpy()
    followed = treated & (frame["A2"] == 1).to_numpy()
    for rows, infinite in ((treated & (frame["Y1"] == 1.0).to_numpy(), False), (followed, True)):
        row = int(np.flatnonzero(rows)[0])
        raw, bounded = np.array(fit.cumulative_unbounded), np.array(fit.cumulative)
        raw[row, 1], bounded[row, 1] = 0.0, 0.01
        curve = sequential_module.omitted_curve(fit.steps, raw, bounded, np.ones(n))
        assert (curve is not None and bool(np.isinf(curve[row]))) is infinite


def test_a_repeated_fit_reports_its_smallest_ratio() -> None:
    frame = _law(3_000, share=0.3, treated=(0.215, 0.5), mean=(0.8, 0.4), seed=0)
    result = one_node(frame, (0.25, 1.0), n_folds=3, repeats=3)
    draws = [draw.estimates[ALWAYS] for draw in result._repeats]
    ratios = [draw.bound_ratio for draw in draws]
    assert sum(ratio < BOUND_RATIO_CUT for ratio in ratios) == 1
    assert result[ALWAYS].bound_ratio == min(ratios)
    assert result[ALWAYS].inference == TRUNCATED


def test_a_working_model_files_its_cells_and_gives_each_coefficient_its_ratio() -> None:
    result = _two(n_folds=1, msm=MODEL)
    assert any(fit.omitted_curve_scaled is not None for fit in result.fits.values())
    for estimate in result.estimates.values():
        assert estimate.bound_ratio is not None and estimate.omission_reach is not None
        assert (estimate.inference == TRUNCATED) == (
            estimate.bound_ratio < 0.95 and estimate.omission_reach >= 0.65
        )


def test_a_replay_keeps_the_status_and_a_lower_bound_gives_the_interval_back() -> None:
    result = one_node(_few(), (0.05, 1.0))
    curve = result.diagnostics.truncation_curve([0.05, 0.001]).to_frame()
    fitted = curve[curve["is_fitted_bound"]]
    assert (fitted["delta_from_fitted"] == 0.0).all()
    assert not {"ci_lower", "std_err"} & set(curve.columns)
    assert result[ALWAYS].inference == TRUNCATED
    assert one_node(_few(), (0.001, 1.0))[ALWAYS].inference == SHOWN


def test_a_saved_result_keeps_the_ratio_and_the_curve(tmp_path: Any) -> None:
    result = one_node(_few(), (0.05, 1.0))
    result.save(tmp_path / "fit")
    back = load(tmp_path / "fit")[ALWAYS]
    assert back.bound_ratio == result[ALWAYS].bound_ratio
    assert np.array_equal(back.omitted_curve, result[ALWAYS].omitted_curve)


# ----------------------------------------------------------------------- derived estimates


def _shared() -> Any:
    """``Z`` moves both levels alike, so their difference loses more than either level."""
    rng = np.random.default_rng(0)
    n = 4_000
    s, z = rng.binomial(1, 0.2, n), rng.binomial(1, 0.5, n)
    a = rng.binomial(1, np.where(s == 1, 0.06, 0.6))
    y = 16.0 * z + 0.9 * a + 0.5 * s + rng.normal(size=n)
    frame = pd.DataFrame({"S": s, "Z": z, "A1": a, "Y": y})
    estimator = LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        g_bounds=(0.1, 1.0),
        n_folds=1,
        outcome_learner=LinearRegression(),
        treatment_learner=CellProbabilities(),
        simultaneous=False,
        random_state=0,
    )
    columns = {"outcome": "Y", "treatment": ["A1"], "baseline": ["S", "Z"]}
    return _quiet(lambda: estimator.fit(frame, **columns))


def _check_derived(result: Any) -> None:
    fitted = result["ate_regimen[always vs never]"]
    assert result[ALWAYS].inference == result[NEVER].inference == SHOWN
    assert fitted.bound_ratio < BOUND_RATIO_CUT and fitted.inference == TRUNCATED
    derived = result.contrast(lambda x: x[0] - x[1], [ALWAYS, NEVER], name="d")
    assert derived.inference == TRUNCATED
    assert derived.bound_ratio == pytest.approx(fitted.bound_ratio, rel=1e-6)
    assert derived.support.label == fitted.support.label
    assert derived.reference_df == fitted.reference_df
    np.testing.assert_allclose(derived.omitted_curve, fitted.omitted_curve, rtol=1e-6, atol=1e-6)


def test_a_contrast_is_withheld_by_its_own_ratio_when_both_levels_are_shown() -> None:
    _check_derived(_shared())


def test_a_ratio_of_two_shown_levels_reads_its_own_omitted_curve() -> None:
    result = _shared()
    ratio = _quiet(lambda: result.ratio(ALWAYS, NEVER))
    one, other = result[ALWAYS], result[NEVER]
    omitted = one.omitted_curve / one.psi
    if other.omitted_curve is not None:
        omitted = omitted - other.omitted_curve / other.psi
    np.testing.assert_allclose(ratio.omitted_curve, omitted, rtol=1e-9, atol=1e-9)
    assert ratio.bound_ratio < BOUND_RATIO_CUT and ratio.inference == TRUNCATED


def _both() -> Any:
    """One stratum rarely takes the arm and another almost always does, so both levels clip."""
    rng = np.random.default_rng(5)
    n = 6_000
    s = rng.integers(0, 3, n)
    a = rng.binomial(1, np.array([0.06, 0.5, 0.92])[s])
    y = 5.0 + 0.9 * a + 0.5 * s + rng.normal(size=n)
    frame = pd.DataFrame({"S": s, "A1": a, "Y": y, "weight": rng.uniform(0.5, 1.5, n)})
    estimator = LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        g_bounds=(0.1, 1.0),
        n_folds=1,
        outcome_learner=CellMeans(),
        treatment_learner=CellProbabilities(),
        simultaneous=False,
        random_state=0,
    )
    columns = {"outcome": "Y", "treatment": ["A1"], "baseline": ["S"], "weights": "weight"}
    return _quiet(lambda: estimator.fit(frame, **columns))


def test_a_contrast_and_a_ratio_read_the_omitted_curve_of_both_levels() -> None:
    result = _both()
    one, other = result[ALWAYS], result[NEVER]
    # Each curve is material, and they sit on different rows, so a lost or added one shows.
    assert np.abs(one.omitted_curve).max() > 1.0 and np.abs(other.omitted_curve).max() > 1.0
    difference = one.omitted_curve - other.omitted_curve
    derived = result.contrast(lambda x: x[0] - x[1], [ALWAYS, NEVER], name="d")
    for estimate in (result["ate_regimen[always vs never]"], derived):
        np.testing.assert_allclose(estimate.omitted_curve, difference, rtol=1e-6, atol=1e-6)
        assert estimate.bound_ratio == pytest.approx(_by_hand(estimate), rel=1e-9)
    ratio = _quiet(lambda: result.ratio(ALWAYS, NEVER))
    relative = one.omitted_curve / one.psi - other.omitted_curve / other.psi
    np.testing.assert_allclose(ratio.omitted_curve, relative, rtol=1e-9, atol=1e-9)


def test_a_total_over_causes_is_withheld_by_its_own_ratio() -> None:
    """Each incidence keeps its interval, and their sum does not."""
    rng = np.random.default_rng(1)
    n = 6_000
    s = rng.binomial(1, 0.15, n)
    a = rng.binomial(1, np.where(s == 1, 0.15, 0.5))
    u, p = rng.random(n), np.where(s == 1, 0.25, 0.48)
    frame = pd.DataFrame({"S": s, "A1": a, "R": 1.0 * (u < p), "D": 1.0 * ((u >= p) & (u < 2 * p))})
    estimator = LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        g_bounds=(0.18, 1.0),
        n_folds=1,
        outcome_learner=CellMeans(),
        pseudo_learner=CellMeans(),
        treatment_learner=CellProbabilities(),
        simultaneous=False,
        random_state=0,
    )
    result = _quiet(
        lambda: estimator.fit(
            frame,
            outcome={"relapse": ["R"], "death": ["D"]},
            treatment=["A1"],
            baseline=["S"],
            time_varying=[[]],
        )
    )
    names = [name for name in result.estimates if name.startswith("cif_regimen[always")]
    assert len(names) == 2 and {result[name].inference for name in names} == {SHOWN}
    total = result.contrast(lambda x: x[0] + x[1], names, name="total")
    assert total.bound_ratio < BOUND_RATIO_CUT
    table = result.incidence_total()
    row = table[table["regimen"] == "always"].iloc[0]
    assert row["inference"] == TRUNCATED and np.isnan(row["std_err"])
    assert row["total"] == pytest.approx(total.psi, rel=1e-12)
    assert row["plugin_std_err"] == pytest.approx(total.plugin_std_error, rel=1e-9)


def test_two_levels_that_read_the_same_zero_do_not_cancel() -> None:
    hidden = np.array([np.inf, 0.5, 0.0])
    total = combined_omission([hidden, -hidden, np.array([1.0, 1.0, 1.0])])
    assert total.tolist() == [np.inf, 1.0, 1.0]
    assert combined_omission([]) is None


def test_the_operations_show_no_interval_when_few_rows_are_clipped() -> None:
    """At 0.1% clipped, each reader of the fit takes the status from the ratio."""
    result = one_node(_few(), (0.05, 1.0))
    frame = result.to_frame().set_index("estimand")
    assert frame.loc[[ALWAYS, CONTRAST], ["ci_lower", "ci_upper"]].isna().all().all()
    assert frame.loc[NEVER, ["ci_lower", "ci_upper"]].notna().all()
    assert TRUNCATED in _quiet(result.summary)
    assert _quiet(lambda: result.ratio(ALWAYS, NEVER)).inference == TRUNCATED
    _quiet(result.assess)


def test_the_derived_witness_catches_a_contrast_that_drops_its_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(results_module, "omitted_ratio", lambda *_: 1.0)
    with pytest.raises(AssertionError):
        _check_derived(_shared())


def test_a_change_of_scale_scales_the_curve_and_keeps_the_ratio() -> None:
    fitted = _shared()["ate_regimen[always vs never]"]
    tripled = Transform("triple", lambda x: 3.0 * x, lambda x: x / 3.0, lambda x: 3.0)
    scaled = transform_estimate(fitted, tripled)
    assert scaled.bound_ratio == fitted.bound_ratio
    np.testing.assert_allclose(scaled.omitted_curve, 3.0 * fitted.omitted_curve)


def test_a_contrast_of_estimates_without_a_ratio_gets_none() -> None:
    curves = np.random.default_rng(3).normal(size=(2, 200))
    pair = [
        make_estimate(f"ey{i}", 0.5, curve, n=200, rule_widened=False)
        for i, curve in enumerate(curves)
    ]
    named = {estimate.name: estimate for estimate in pair}
    derived = results_module.smooth_contrast(named, lambda x: x[0] - x[1], list(named), n=200)
    assert derived.bound_ratio is None and derived.omitted_curve is None


def test_a_cluster_jackknife_keeps_the_status() -> None:
    frame = _law(1_500, share=0.3, treated=(0.1, 0.5), seed=2)
    frame["id"] = np.arange(len(frame)) % 30
    result = _quiet(
        lambda: LTMLE(
            {"always": 1, "never": 0},
            g_bounds=(0.25, 1.0),
            n_folds=1,
            simultaneous=False,
            random_state=0,
            cluster_variance="jackknife",
            outcome_learner=GLM(),
            treatment_learner=GLM(),
        ).fit(frame, outcome="Y", treatment=["A1"], baseline=["W"], id="id")
    )
    assert result[ALWAYS].bound_ratio < BOUND_RATIO_CUT and result[ALWAYS].inference == TRUNCATED
    assert result[NEVER].bound_ratio == 1.0 and result[NEVER].inference != TRUNCATED


# ------------------------------------------------------------------------- what a user reads


def _refit_design(frame: pd.DataFrame, route: str) -> tuple[dict[str, Any], dict[str, Any]]:
    groups = 25
    group = np.arange(len(frame)) % groups
    options: dict[str, Any] = {"cluster_variance": "jackknife"}
    if route == "jackknife":
        frame["id"] = group
        columns: dict[str, Any] = {"id": "id"}
    else:
        names = tuple(f"jk{g}" for g in range(groups))
        for g, name in enumerate(names):
            frame[name] = np.where(group == g, 0.0, groups / (groups - 1))
        frame["wt"] = 1.0
        design = ReplicateDesign(columns=names, type="JK1")
        columns, options = {"replicates": design, "weights": "wt"}, {"replicate_variance": "refit"}
    return columns, options


def _withheld_diagnostic(estimate: Any, status: str) -> None:
    from cleverly.exceptions import CapabilityError

    assert estimate.inference == status
    assert not estimate.supplies_inference
    with pytest.raises(CapabilityError):
        _ = estimate.ci
    assert np.isfinite(estimate.plugin_std_error) and estimate.plugin_std_error > 0.0


def _restricted_diagnostics(result: Any, status: str, *names: str) -> None:
    for name in names:
        _, weights = result.restricted_weights[name]
        assert any(abs(w) > 0 and result[k].inference == status for k, w in weights.items())
        assert any(abs(w) > 0 and result[k].supplies_inference for k, w in weights.items())
        _withheld_diagnostic(result[name], status)


@pytest.mark.parametrize("route", ["jackknife", "refit"])
def test_a_function_of_a_withheld_and_a_shown_risk_keeps_a_diagnostic(route: str) -> None:
    """The withheld risk has no covariance over the refits, and the fit must not stop at that."""
    frame = group_law(1_500)
    columns, options = _refit_design(frame, route)
    data = LongitudinalData.from_frame(frame, **GROUP_COLUMNS, **columns)
    result = _truncation_fit(data, options, 2)
    risks = [name for name in result.estimates if name.startswith("risk_regimen[")]
    withheld = [name for name in risks if result[name].inference == TRUNCATED]
    shown = [name for name in risks if result[name].supplies_inference]
    assert withheld and shown
    level = "rmst_regimen[never @ t=2]"
    difference = "rmst_regimen[always vs never @ t=2]"
    assert result.restricted_weights[level][1] == {"risk_regimen[never @ t=1]": -1.0}
    assert result["risk_regimen[never @ t=1]"].inference == TRUNCATED
    _withheld_diagnostic(result[level], TRUNCATED)
    _restricted_diagnostics(result, TRUNCATED, difference)
    pair = ["risk_regimen[always @ t=2]", "risk_regimen[always @ t=1]"]
    assert pair[0] in withheld and pair[1] in shown
    # The jackknife route has 25 clusters, where no study measured a curve on the shipped code.
    labels = {"jackknife": "unmeasured_estimand_plugin", "refit": "influence_curve"}
    assert result[pair[1]].inference == labels[route]
    for estimate in (result.contrast(lambda p: p[0] - p[1], pair), result.ratio(*pair)):
        _withheld_diagnostic(estimate, TRUNCATED)
    # Two shown risks still read the refits.
    if len(shown) > 1:
        both = result.contrast(lambda p: p[0] - p[1], shown[:2])
        record = both.jackknife if route == "jackknife" else both.replicate.covariance
        assert record is not None


def _truncation_fit(data: LongitudinalData, options: dict[str, Any], horizon: int) -> Any:
    return _quiet(
        lambda: LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            restricted_horizons=[horizon],
            g_bounds=(0.2, 1.0),
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            pseudo_learner=LinearRegression(),
            n_folds=1,
            simultaneous=False,
            random_state=0,
            **options,
        ).fit(data)
    )


@pytest.mark.parametrize("route", ["jackknife", "refit"])
def test_truncated_and_shown_risks_enter_the_same_mean(route: str) -> None:
    frame = group_law(1_500)
    # A third visit gives both earlier risks positive integration time.
    rng = np.random.default_rng(0)
    frame["A3"] = np.where(frame.Y2 == 0, rng.binomial(1, 0.5, len(frame)), np.nan)
    frame["Y3"] = np.maximum(frame.Y2, rng.binomial(1, 0.18, len(frame)))
    columns, options = _refit_design(frame, route)
    data = LongitudinalData.from_frame(
        frame, outcome=["Y1", "Y2", "Y3"], treatment=["A1", "A2", "A3"], baseline=["W"], **columns
    )
    result = _truncation_fit(data, options, 3)
    _restricted_diagnostics(
        result, TRUNCATED, "rmst_regimen[always @ t=3]", "rmst_regimen[always vs never @ t=3]"
    )


def test_the_status_warning_prints_the_ratio_under_five_percent_clipped() -> None:
    from cleverly.longitudinal.estimator import _omission_text

    frame = _few()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"always": 1, "never": 0},
            g_bounds=(0.05, 1.0),
            n_folds=1,
            random_state=0,
            outcome_learner=LogisticRegression(C=1e6),
            treatment_learner=LogisticRegression(C=1e6),
        ).fit(frame, outcome="Y", treatment=["A1"], baseline=["W"])
    texts = [str(item.message) for item in caught]
    assert not any(text.startswith("Cumulative mechanism truncation") for text in texts)
    always = result[ALWAYS]
    ratio = f"{ALWAYS} ({_omission_text(always)})"
    assert sum(ratio in text for text in texts) == 1
    assert NEVER not in next(text for text in texts if ratio in text)


def test_an_estimator_without_the_status_files_no_ratio() -> None:
    result = one_node(_few())
    fit = next(iter(result.fits.values()))
    omission = estimator_module._omission(result.data, result.scaler, "off", np.ones(3), fit)
    assert set(omission) == {None}


@pytest.mark.parametrize("route", ["jackknife", "refit"])
@pytest.mark.parametrize(
    "isotonic,status", [(True, "constant_node_plugin"), (False, "out_of_range_plugin")]
)
def test_a_boundary_risk_keeps_derived_diagnostics(route: str, isotonic: bool, status: str) -> None:
    from tests.unit import test_event_free_node as boundary

    frame = boundary._event_frame()
    columns, options = _refit_design(frame, route)
    data = LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=["W"],
        grid=[1, 2, 3, 4],
        **columns,
    )
    estimator = boundary._estimator(
        n_folds=1, simultaneous=False, restricted_horizons=[4], isotonic=isotonic, **options
    )
    result = _quiet(lambda: estimator.fit(data))
    _restricted_diagnostics(
        result, status, "rmst_regimen[control @ t=4]", "rmst_regimen[control vs treated @ t=4]"
    )
    withheld = "risk_regimen[control @ t=1]"
    shown = ["risk_regimen[treated @ t=1]", "risk_regimen[treated @ t=2]"]
    assert result[withheld].inference == status
    for key in shown:
        assert result[key].supplies_inference
        assert result[key].inference == (
            "unmeasured_estimand_plugin" if route == "jackknife" else "influence_curve"
        )
    mixed = result.contrast(lambda p: p[0] - p[1], [withheld, shown[0]])
    _withheld_diagnostic(mixed, status)
    both = result.contrast(lambda p: p[0] - p[1], shown)
    record = both.jackknife if route == "jackknife" else both.replicate
    assert record is not None and record.covariance is not None
    for key in shown:
        source = result[key].jackknife if route == "jackknife" else result[key].replicate
        assert record.covariance.same_as(source.covariance)
