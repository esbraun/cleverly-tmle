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

from cleverly import load
from cleverly.inference import results as results_module
from cleverly.inference.influence import BOUND_RATIO_CUT, influence_variance, omitted_ratio
from cleverly.interventions import Stochastic
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen
from cleverly.longitudinal import estimator as estimator_module
from cleverly.longitudinal import sequential as sequential_module
from cleverly.msm import MSM
from tests import discrete_law_longitudinal_mtp as long_law
from tests import longitudinal_mtp as mtp
from tests.discrete_law_hazard_time_varying import CellMeans, CellProbabilities
from tests.unit import _tuned_sweep_kinds as tuned_sweep
from tests.unit import test_longitudinal_learned_regimen as learned
from tests.unit import test_longitudinal_mixed_node as long_tests
from tests.unit.test_longitudinal_bounds import _fit as one_node
from tests.unit.test_longitudinal_bounds import _law

TRUNCATED, SHOWN = "truncated_cumulative_plugin", "influence_curve"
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


def _tuned(target: str) -> Any:
    """A shift of a continuous dose with a tuned cap; the bound clips the retention only."""
    frame = tuned_sweep.lawq.sample(1_200, 3)
    rng = np.random.default_rng(1)
    dose = frame["A1"] - frame["A1"].mean()
    frame["C1"] = rng.binomial(1, expit(2.0 * dose)).astype(float)
    frame["C2"] = 1.0
    frame.loc[frame["C1"] == 0.0, ["L2", "A2", "C2", "Y"]] = np.nan
    return tuned_sweep._panel_fit(
        [tuned_sweep._quantile_regimen(target)],
        frame,
        g_bounds=(0.4, 1.0),
        columns={"censoring": ["C1", "C2"]},
        censoring_learner=LogisticRegression(),
    )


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
        first = fit.steps[0]
        head = first.targeted if route.startswith("sdr") else first.value
        raw = np.array(head, dtype=float)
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


def _no_weights(steps: Any, raw: Any, bounded: Any, reference: Any, factor: Any) -> Any:
    return OMITTED(steps, raw, bounded, reference, np.ones_like(factor))


OMITTED = sequential_module.omitted_curve


@pytest.mark.parametrize(
    ("route", "mutant"), [("ltmle_weighted", _one_visit), ("ltmle_weighted", _no_weights)]
)
def test_the_curve_witness_catches_a_dropped_part(
    monkeypatch: pytest.MonkeyPatch, route: str, mutant: Any
) -> None:
    monkeypatch.setattr(sequential_module, "omitted_curve", mutant)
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


class _BlindCells(CellProbabilities):
    """Cell probabilities that give the treated arm 0 in stratum 1, whatever they saw."""

    def predict_proba(self, X: Any) -> np.ndarray:
        out = np.array(super().predict_proba(X))
        blind = np.asarray(X, dtype=float)[:, 0] == 1.0
        out[blind] = [1.0, 0.0]
        return out


def _zero_fit(method: type = LTMLE, folds: int = 3, learner: Any = None) -> Any:
    estimator = method(
        {"always": (1, 1), "never": (0, 0)},
        g_bounds=(0.1, 1.0),
        n_folds=folds,
        outcome_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=learner or CellProbabilities(),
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
    return _quiet(lambda: estimator.fit(_zero_frame(), weights="weight", **columns))


def _hand_reference(result: Any) -> tuple[np.ndarray, set[str]]:
    """``(n, 2)`` cumulative probability of ``always`` with each 0 replaced, and what replaced it."""
    frame, mechanism = _zero_frame(), result.repeats[0].mechanism
    weight = np.asarray(result.data.weights, dtype=float)
    a1, a2, c1 = (frame[name].to_numpy() for name in ("A1", "A2", "C1"))
    everyone, stayed = np.ones(len(frame), dtype=bool), c1 == 1
    first = [frame["W"].to_numpy()]
    chosen: set[str] = set()

    def factor(raw: np.ndarray, did: np.ndarray, risk: np.ndarray, cell: list[Any]) -> np.ndarray:
        """The raw factor, a 0 of a row that ``did`` it read by hand from the frame."""
        out, pool = np.array(raw, dtype=float), risk & (raw == 0.0)
        for row in np.flatnonzero(pool & did):
            share = weight[pool & did].sum() / weight[pool].sum()
            own = risk & np.logical_and.reduce([column == column[row] for column in cell])
            whole = weight[own & did].sum() / weight[own].sum()
            chosen.add("share" if share < whole else "whole")
            out[row] = min(share, whole)
        return out

    treat = mechanism.treatment_observed
    one = factor(treat[0][:, 1], a1 == 1, everyone, first)
    one = one * factor(mechanism.censoring_observed[0], stayed, everyone, [*first, a1])
    two = one * factor(treat[1][:, 1], a2 == 1, stayed, [*first, a1])
    return np.column_stack([one, two * mechanism.censoring_observed[1]]), chosen


def _check_zero(method: type) -> None:
    result = _zero_fit(method)
    fits = {fit.regimen.label: fit for fit in result.repeats[0].fits.values()}
    fit, never = fits["always"], fits["never"]
    reference, chosen = _hand_reference(result)
    assert chosen == {"share", "whole"}
    want, zeros = np.zeros(len(reference)), []
    for step in fit.steps:
        column, rows = step.time - 1, np.asarray(step.trained_on, dtype=bool)
        zeros.append(int(np.sum(fit.cumulative_unbounded[rows, column] == 0.0)))
        gap = 1.0 / reference[rows, column] - 1.0 / fit.cumulative[rows, column]
        want[rows] += ((step.pseudo_outcome - step.targeted)[rows]) * gap
    want *= np.asarray(result.data.weights, dtype=float)
    # Rows of the thin and the small strata at visit 1, and one more of stratum 2 at visit 2.
    assert zeros[0] >= 10 and zeros[1] == zeros[0] + 1
    np.testing.assert_allclose(fit.omitted_curve_scaled, want, rtol=1e-9, atol=1e-9)
    assert 0.0 < result[ALWAYS].bound_ratio < BOUND_RATIO_CUT
    # The rows that read a 0 for the other arm take nothing from ``never``.
    assert never.omitted_curve_scaled is None and result[NEVER].bound_ratio == 1.0


@pytest.mark.parametrize("method", [LTMLE, SDR])
def test_a_zero_is_read_as_the_smaller_of_its_two_estimates(method: type) -> None:
    _check_zero(method)


@pytest.mark.parametrize(
    "mutant",
    [
        lambda share, in_sample: np.zeros_like(in_sample),
        lambda share, in_sample: np.full_like(in_sample, share),
        lambda share, in_sample: in_sample,
        np.maximum,
    ],
    ids=["left in place", "the share alone", "the learner alone", "the larger one"],
)
def test_the_zero_witness_catches_another_reading(
    monkeypatch: pytest.MonkeyPatch, mutant: Any
) -> None:
    monkeypatch.setattr(sequential_module, "_stand_in", mutant)
    with pytest.raises(AssertionError):
        _check_zero(LTMLE)


def test_a_zero_that_the_learner_keeps_on_every_row_withholds() -> None:
    result = _zero_fit(learner=_BlindCells())
    assert result[ALWAYS].bound_ratio == 0.0 and result[ALWAYS].inference == TRUNCATED
    assert np.isinf(result[ALWAYS].omitted_curve).any()
    assert result[NEVER].bound_ratio == 1.0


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
    mechanism, data = result.repeats[0].mechanism, result.data
    for event, read in ((1.0, False), (0.0, True)):
        row = int(np.flatnonzero(frame["Y1"] == event)[0])
        second = np.array(mechanism.treatment_observed[1])
        second[row] = 0.0
        blind = replace(mechanism, treatment_observed=(mechanism.treatment_observed[0], second))
        assert blind.reads_a_zero(data) is read


@pytest.mark.usefixtures("exact_grid_law")
def test_a_zero_of_a_density_ratio_stays() -> None:
    """A mixed node on the density route has no arm probability to put in place of a 0."""
    result = _quiet(
        lambda: LTMLE(
            mtp.mixed_regimens(("natural", "dose up")),
            reference="natural",
            **long_tests.settings(
                g_bounds=(0.01, 1.0),
                outcome_learner=LogisticRegression(),
                pseudo_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                ratio="density",
            ),
        ).fit(long_law.mixed_wide_sample(900, 11), **long_tests.COLUMNS)
    )
    mechanism, data = result.repeats[0].mechanism, result.data
    first = {label: np.array(value) for label, value in mechanism.treatment[0].items()}
    for value in first.values():
        value[0] = 0.0
    blind = replace(mechanism, treatment=(first, *mechanism.treatment[1:]))
    raw = np.ones((data.n, data.n_times))
    raw[0] = 0.0
    filled = blind.zero_filled(data, raw)
    np.testing.assert_array_equal(filled, raw)


def test_the_learners_run_again_only_when_a_row_reads_a_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One more mechanism fit with a 0, none without one, and no estimate reads it."""
    calls: list[bool] = []
    shipped = sequential_module.fit_mechanism

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["folds"].is_single)
        return shipped(*args, **kwargs)

    monkeypatch.setattr(sequential_module, "fit_mechanism", counted)
    result = _zero_fit()
    assert calls == [True]
    calls.clear()
    _zero_fit(folds=1)
    _two(n_folds=3)
    assert calls == []
    monkeypatch.setattr(sequential_module.Mechanism, "reads_a_zero", lambda self, data: False)
    without = _zero_fit()
    for name, estimate in result.estimates.items():
        assert estimate.psi == without[name].psi
        assert np.array_equal(estimate.influence_curve, without[name].influence_curve)


# ------------------------------------------------------- repeats, replay, a saved artifact


def test_a_repeated_fit_reports_its_smallest_ratio() -> None:
    frame = _law(600, share=0.3, treated=(0.21, 0.5), mean=(0.8, 0.4), seed=4)
    result = one_node(frame, (0.25, 1.0), n_folds=3, repeats=3)
    draws = [draw.estimates[ALWAYS] for draw in result.repeats]
    ratios = [draw.bound_ratio for draw in draws]
    assert sum(ratio < BOUND_RATIO_CUT for ratio in ratios) == 1
    assert result[ALWAYS].bound_ratio == min(ratios)
    assert result[ALWAYS].inference == TRUNCATED


def test_a_replay_keeps_the_status_and_a_lower_bound_gives_the_interval_back() -> None:
    result = one_node(_few(), (0.05, 1.0))
    curve = result.diagnostics.truncation_curve([0.05, 0.001]).to_frame()
    fitted = curve[curve["is_fitted_bound"]]
    assert (fitted["delta_from_fitted"] == 0.0).all()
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


def test_the_derived_witness_catches_a_contrast_that_drops_its_curve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(results_module, "omitted_ratio", lambda *_: 1.0)
    with pytest.raises(AssertionError):
        _check_derived(_shared())


# ------------------------------------------------------------------------- what a user reads


def test_the_status_warning_prints_the_ratio_under_five_percent_clipped() -> None:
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
    ratio = f"{ALWAYS} (bound_ratio {result[ALWAYS].bound_ratio:.2f})"
    assert sum(ratio in text for text in texts) == 1
    assert NEVER not in next(text for text in texts if ratio in text)


def test_an_estimator_without_the_status_files_no_ratio() -> None:
    assert estimator_module._bound_ratio(np.ones(3), None, None, "off") is None
