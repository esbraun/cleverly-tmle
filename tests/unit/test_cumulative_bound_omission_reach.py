"""The omission reach: a low bound ratio withholds only where the clipped part can matter.

The ratio is noisy where two or three followers are clipped.  ``omission_reach`` is the error that
the bound could hide, in standard errors: the clipped mass of the population at each node times the
size of the residuals there and later.  An interval is withheld when the ratio is below 0.95 and
the reach at least 0.65.

:func:`_rebuilt` computes the reach a second time, from the observed-history predictions and not
from the plan's own record, and with one part changed for each mutant that it must catch.  The laws
are ones on which an earlier definition showed intervals that miss.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor

from cleverly.inference.influence import (
    BOUND_RATIO_CUT,
    REACH_CUT,
    bound_hides,
    deciding_draw,
    influence_variance,
    make_estimate,
    omission_reach,
)
from cleverly.interventions import Stochastic
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen
from cleverly.longitudinal import _omission as omission_module
from tests.discrete_law_hazard_time_varying import CellMeans, CellProbabilities
from tests.unit import test_cumulative_bound_omission as ratio_tests
from tests.unit import test_cumulative_bound_omission_hazard as hazard_tests

TRUNCATED, SHOWN = "truncated_cumulative_plugin", "influence_curve"
ALWAYS, NEVER = "ey_regimen[always]", "ey_regimen[never]"
CONTRAST = "ate_regimen[always vs never]"


def _quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def _coin(share: float = 0.3, name: str = "coin") -> Stochastic:
    """A known policy that treats with probability ``share``."""

    def density(history: pd.DataFrame) -> np.ndarray:
        return np.tile([1.0 - share, share], (len(history), 1))

    return Stochastic(density, name, density_kind="known")


# ------------------------------------------------------------------------ rebuilt by hand


def _panel(n: int = 3_000) -> pd.DataFrame:
    """Two nodes with dropout that reads the arm, every variable binary."""
    rng = np.random.default_rng(11)
    w = rng.binomial(1, 0.3, n)
    a1 = rng.binomial(1, np.where(w == 1, 0.12, 0.5))
    c1 = rng.binomial(1, np.where(a1 == 1, 0.6, 0.95))
    x = rng.binomial(1, 0.3 + 0.3 * w)
    a2 = rng.binomial(1, np.where(x == 1, 0.25, 0.6))
    c2 = rng.binomial(1, np.where(a2 == 1, 0.7, 0.95))
    y = rng.binomial(1, 0.2 + 0.4 * w + 0.2 * x)
    frame = pd.DataFrame(
        {"W": w, "A1": a1, "C1": c1, "X": x, "A2": a2, "C2": c2, "Y": y}, dtype=float
    )
    frame.loc[frame["C1"] == 0.0, ["X", "A2", "C2", "Y"]] = np.nan
    frame.loc[frame["C2"] == 0.0, "Y"] = np.nan
    frame["weight"] = rng.uniform(0.5, 1.5, n)
    return frame


def _by_x(history: pd.DataFrame) -> np.ndarray:
    return (history["X"] == 1).to_numpy(dtype=int)


PLANS: dict[str, Any] = {
    "always": (1, 1),
    "rule": DynamicRegimen("rule", (1, _by_x), rule_kind="known"),
    "coin": DynamicRegimen("coin", (_coin(0.4, "one"), _coin(0.7, "two"))),
    "mixed": DynamicRegimen("mixed", (1, _coin(0.7, "two"))),
    "mixed_late": DynamicRegimen("mixed_late", (_coin(0.4, "one"), 1)),
}


@cache
def _fitted(route: str) -> Any:
    """The plans on the panel, with a constant outcome model."""
    method, folds, weights = {
        "ltmle": (LTMLE, 1, False),
        "weighted": (LTMLE, 1, True),
        "folds": (LTMLE, 5, True),
        "sdr": (SDR, 1, True),
        "sdr_folds": (SDR, 5, False),
    }[route]
    estimator = method(
        PLANS,
        reference="always",
        g_bounds=(0.15, 1.0),
        n_folds=folds,
        outcome_learner=DummyClassifier(),
        pseudo_learner=DummyRegressor(),
        treatment_learner=CellProbabilities(),
        censoring_learner=CellProbabilities(),
        simultaneous=False,
        random_state=1,
    )
    columns: dict[str, Any] = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "censoring": ["C1", "C2"],
        "baseline": ["W"],
        "time_varying": [[], ["X"]],
    }
    if weights:
        columns["weights"] = "weight"
    return _quiet(lambda: estimator.fit(_panel(), **columns))


def _cells(frame: pd.DataFrame, by: list[str], of: str, rows: np.ndarray, w: np.ndarray) -> Any:
    """The weighted share of ``of`` in each cell of ``by``, on ``rows``."""
    kept = frame.loc[rows, by].assign(up=(w * frame[of])[rows], down=w[rows])
    sums = kept.groupby(by)[["up", "down"]].sum()
    return (sums["up"] / sums["down"]).to_dict()


def _look(table: Any, columns: list[Any], n: int) -> np.ndarray:
    keys = zip(*(np.broadcast_to(np.asarray(c, dtype=float), n) for c in columns), strict=True)
    return np.array([table.get(key, np.nan) for key in keys])


def _rebuilt(result: Any, label: str, mutant: str | None = None) -> float:
    """The error of one in-sample plan from cell shares of the frame, or that of a mutant."""
    frame = _panel()
    n = len(frame)
    w = np.asarray(result.data.weights, dtype=float)
    share = {"coin": (0.4, 0.7), "mixed": (None, 0.7), "mixed_late": (0.4, None)}.get(
        label, (None, None)
    )
    second = _by_x(frame).astype(float) if label == "rule" else np.ones(n)
    assigned = (np.ones(n), second)
    everyone, stayed = np.ones(n, dtype=bool), (frame["C1"] == 1.0).to_numpy()
    history = (["W"], ["W", "A1", "X"])
    rows_at = (everyone, stayed)
    fit = next(f for f in result.fits.values() if f.regimen.label == label)
    bound = 0.15
    before, omega, top = np.ones(n), np.ones(n), np.ones(n)
    follows = everyone.copy()
    masses, sizes = [], []
    for t in (0, 1):
        arm, stay = ("A1", "C1") if t == 0 else ("A2", "C2")
        past = [frame[name] for name in history[t]]
        took = frame[arm].to_numpy()
        table = _cells(frame, history[t], arm, rows_at[t], w)
        table = {k if isinstance(k, tuple) else (k,): v for k, v in table.items()}
        treat = _look(table, past, n)
        keeps = _cells(frame, [*history[t], arm], stay, rows_at[t], w)

        def reach_of(
            code: Any, past: Any = past, treat: Any = treat, keeps: Any = keeps
        ) -> np.ndarray:
            code = np.broadcast_to(np.asarray(code, dtype=float), n)
            return np.where(code == 1.0, treat, 1.0 - treat) * _look(keeps, [*past, code], n)

        def short(raw: np.ndarray) -> np.ndarray:
            return np.maximum(1.0 - raw / bound, 0.0)

        at_risk = rows_at[t] & follows
        if share[t] is None:
            code = took if mutant == "observed_arm" else assigned[t]
            missing = short(before * reach_of(code))
        else:
            q = share[t]
            if mutant == "observed_retention":
                own = _look(keeps, [*past, np.nan_to_num(took)], n)
                missing = q * short(before * treat * own)
                missing = missing + (1.0 - q) * short(before * (1.0 - treat) * own)
            else:
                missing = q * short(before * reach_of(1.0))
                missing = missing + (1.0 - q) * short(before * reach_of(0.0))
        own_raw = before * reach_of(np.nan_to_num(took))
        numerator = (
            (took == assigned[t]).astype(float)
            if share[t] is None
            else np.where(took == 1.0, share[t], 1.0 - share[t])
        )
        stays = at_risk & (numerator > 0.0) & (frame[stay] == 1.0).to_numpy()
        counted = stays if mutant == "followers" else at_risk
        weight = np.ones(n) if mutant == "no_omega" else omega
        masses.append(float(np.sum((w * weight * missing)[counted]) / n))
        top = top * numerator
        step = fit.steps[t]
        e2 = np.asarray(step.pseudo_outcome - step.targeted, dtype=float) ** 2
        limited = np.maximum(own_raw, bound)
        low = stays & (own_raw < bound)
        zero = low & (own_raw <= 0.0)
        some = low & ~zero
        by = {
            "followers": (stays, w * top / limited),
            "taken": (some, w * top * (1.0 / np.where(some, own_raw, 1.0) - 1.0 / limited)),
            "zero": (zero, w * top),
            "plain": (low, w * top),
        }
        read = [
            np.sqrt(np.average(e2[rows], weights=v[rows])) if rows.any() else 0.0
            for name, (rows, v) in by.items()
            if mutant != f"no_{name}"
        ]
        sizes.append(
            max(read) if mutant != "smallest" else min((x for x in read if x > 0.0), default=0.0)
        )
        before, follows = own_raw, stays
        omega = np.where(stays, (1.0 if mutant == "no_numerator" else top) / limited, 0.0)
    if mutant == "one_visit":
        return masses[0] * (sizes[0] + sizes[1])
    if mutant == "own_visit_only":
        return masses[0] * sizes[0] + masses[1] * sizes[1]
    return masses[0] * (sizes[0] + sizes[1]) + masses[1] * sizes[1]


def _filed(result: Any, label: str) -> float:
    return next(
        float(f.omission_error_scaled) for f in result.fits.values() if f.regimen.label == label
    )


@pytest.mark.parametrize("route", ["ltmle", "weighted", "sdr"])
@pytest.mark.parametrize("label", list(PLANS))
def test_the_reach_is_the_one_rebuilt_from_the_frame(route: str, label: str) -> None:
    result = _fitted(route)
    error = _filed(result, label)
    assert error == pytest.approx(_rebuilt(result, label), rel=1e-9)
    estimate = result[f"ey_regimen[{label}]"]
    # The outcome is binary, so its scale is the unit scale.
    assert estimate.omission_error == pytest.approx(error, rel=1e-12)
    assert estimate.omission_reach == pytest.approx(
        error / np.sqrt(influence_variance(estimate.influence_curve)), rel=1e-9
    )


@pytest.mark.parametrize(
    ("mutant", "label"),
    [
        ("followers", "always"),
        ("observed_arm", "always"),
        ("observed_arm", "rule"),
        ("observed_arm", "mixed_late"),
        ("observed_retention", "coin"),
        ("observed_retention", "mixed"),
        ("no_omega", "always"),
        ("no_numerator", "coin"),
        ("one_visit", "always"),
        ("own_visit_only", "always"),
        ("smallest", "always"),
    ],
)
def test_the_rebuilt_reach_catches_a_changed_part(mutant: str, label: str) -> None:
    result = _fitted("weighted")
    assert _rebuilt(result, label, mutant) != pytest.approx(_filed(result, label), rel=1e-3)


@pytest.mark.parametrize("route", ["folds", "sdr_folds"])
def test_a_cross_fitted_reach_is_near_the_one_in_sample(route: str) -> None:
    folds, whole = _fitted(route), _fitted("ltmle")
    for label in PLANS:
        ours, theirs = _filed(folds, label), _filed(whole, label)
        assert np.isfinite(ours) and ours == pytest.approx(theirs, rel=0.35)


def test_the_retention_at_each_arm_moves_no_other_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The extra predictions come from the models that are fitted anyway."""
    from cleverly.longitudinal import sequential

    before = _fitted("folds")
    monkeypatch.setattr(sequential, "_policy_arms", lambda *args: 0)
    after = _fitted.__wrapped__("folds")
    assert after.repeats[0].mechanism.retention_by_arm == (None, None)
    arms = before.repeats[0].mechanism.retention_by_arm
    assert [a.shape for a in arms] == [(3_000, 2), (3_000, 2)]
    for name, estimate in before.estimates.items():
        np.testing.assert_array_equal(estimate.influence_curve, after[name].influence_curve)
    assert after["ey_regimen[coin]"].omission_reach == np.inf
    assert after["ey_regimen[always]"].omission_reach == before["ey_regimen[always]"].omission_reach


# --------------------------------------------------------------------- the size of the error


class _PooledMeans(RegressorMixin, BaseEstimator):
    """Means of the stratum 2 and of the other strata together."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _PooledMeans:
        key = np.asarray(X, dtype=float)[:, 0] == 2.0
        self.means_ = [float(np.mean(np.asarray(y)[key == c])) for c in (False, True)]
        return self

    def predict(self, X: Any) -> np.ndarray:
        key = np.asarray(X, dtype=float)[:, 0] == 2.0
        return np.where(key, self.means_[1], self.means_[0])


class _OneTinyShare(ClassifierMixin, BaseEstimator):
    """The share of each stratum, except a fixed tiny one for the stratum 2."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _OneTinyShare:
        key, y = np.asarray(X, dtype=float)[:, 0], np.asarray(y)
        self.classes_ = np.unique(y)
        self.shares_ = {c: float(np.mean(y[key == c])) for c in np.unique(key)}
        self.shares_[2.0] = 0.00004
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p = np.array([self.shares_[c] for c in np.asarray(X, dtype=float)[:, 0]])
        return np.column_stack([1.0 - p, p])


@cache
def _quiet_follower() -> Any:
    """One follower with a tiny probability and no residual beside 12 that are off by a half."""
    s = np.repeat([0, 1, 2], [60_000, 120, 10])
    within = np.concatenate([np.arange(60_000), np.arange(120), np.arange(10)])
    a = (within < np.array([30_000, 12, 1])[s]).astype(int)
    noise = np.where(np.arange(s.size) % 2, 0.49, 0.51)
    y = np.select([s == 0, s == 1], [noise, a], 0.5)
    return _one_node(
        pd.DataFrame({"W": s.astype(float), "A": a, "Y": y}),
        0.4,
        outcome=_PooledMeans(),
        treatment=_OneTinyShare(),
    )


def _one_node(
    frame: pd.DataFrame,
    lower: float,
    *,
    outcome: Any = None,
    treatment: Any = None,
    folds: int = 1,
    upper: float = 1.0,
    columns: dict[str, Any] | None = None,
    **settings: Any,
) -> Any:
    outcome = DummyRegressor() if outcome is None else outcome
    estimator = LTMLE(
        {"never": (0,), "always": (1,)},
        reference="never",
        g_bounds=(lower, upper),
        n_folds=folds,
        outcome_learner=outcome,
        pseudo_learner=outcome,
        treatment_learner=CellProbabilities() if treatment is None else treatment,
        simultaneous=False,
        random_state=1,
        **settings,
    )
    roles = {"outcome": "Y", "treatment": ["A"], "baseline": ["W"], "time_varying": [[]]}
    return _quiet(lambda: estimator.fit(frame, **roles, **(columns or {})))


def _groups(seed: int, n: int = 20_000) -> pd.DataFrame:
    """A clipped group whose mean the outcome model misses, and four thin ones where it is right.

    With folds, a thin group often has no follower in some training rows, and its held-out
    follower then has a raw probability of 0.
    """
    rng = np.random.default_rng([344, seed])
    s = rng.choice(3, n, p=[0.99, 0.006, 0.004])
    a = (rng.random(n) < np.array([0.6, 0.065, 0.05])[s]).astype(int)
    w = np.where(s == 2, 2 + rng.integers(4, size=n), s).astype(float)
    return pd.DataFrame({"W": w, "A": a, "Y": 4.0 * a * (s == 1) + rng.standard_normal(n)})


@cache
def _zero_beside_others() -> Any:
    return _one_node(_groups(4), 0.1, folds=5, q_bounds=(-11.0, 11.0))


def _without(name: str) -> Callable[..., float]:
    """:func:`residual_size` with one reading left out, or lost when a raw 0 exists."""

    def size(step: Any, raw: Any, bounded: Any, weights: Any) -> float:
        squares = np.asarray(step.pseudo_outcome - step.targeted) ** 2
        weight = weights * step.clever
        rows = np.asarray(step.trained_on, dtype=bool) & (weight > 0.0)
        low = rows & (raw < bounded)
        zero, some = low & (raw <= 0.0), low & (raw > 0.0)
        taken = weight * (bounded / np.where(some, raw, 1.0) - 1.0)
        read = {"followers": (rows, weight), "taken": (some, taken)}
        read |= {"zero": (zero, weight * bounded), "plain": (low, weight * bounded)}
        if name == "replaced_by_a_zero":
            if zero.any():
                del read["taken"]
            del read["plain"]
        else:
            del read[name]
        return max(
            float(np.sqrt(np.average(squares[r], weights=v[r]))) if r.any() else 0.0
            for r, v in read.values()
        )

    return size


def test_one_quiet_follower_does_not_hide_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _quiet_follower()
    truth = 120 / 60_130
    contrast = result[CONTRAST]
    assert contrast.bound_ratio == pytest.approx(0.183, abs=0.001)
    # The interval misses by five standard errors.
    assert abs(contrast.psi - truth) > 5.0 * contrast.plugin_std_error
    assert contrast.omission_reach > 5.0 and contrast.inference == TRUNCATED
    monkeypatch.setattr(omission_module, "residual_size", _without("plain"))
    assert _quiet_follower.__wrapped__()[CONTRAST].inference == SHOWN


def test_a_raw_zero_does_not_replace_the_other_clipped_followers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contrast = _zero_beside_others()[CONTRAST]
    assert contrast.bound_ratio == 0.0
    assert contrast.omission_reach == pytest.approx(0.6877, abs=0.002)
    assert contrast.inference == TRUNCATED
    # Without the reading by the weight taken, the reading of all clipped followers is lower.
    monkeypatch.setattr(omission_module, "residual_size", _without("taken"))
    changed = _zero_beside_others.__wrapped__()[CONTRAST]
    assert changed.omission_reach == pytest.approx(0.6003, abs=0.002)
    assert not bound_hides(changed.bound_ratio, changed.omission_reach)


@cache
def _mix() -> Any:
    """Many followers a little under the bound, where the model is right, and a few far under."""
    rng = np.random.default_rng([341, 0])
    n = 20_000
    s = rng.choice(3, n, p=[0.89, 0.1, 0.01])
    a = (rng.random(n) < np.array([0.6, 0.38, 0.1])[s]).astype(int)
    y = 5.0 * (s == 2) + rng.standard_normal(n)
    return _one_node(pd.DataFrame({"W": s.astype(float), "A": a, "Y": y}), 0.4)


def test_many_followers_under_the_bound_do_not_hide_a_few(monkeypatch: pytest.MonkeyPatch) -> None:
    kept = _mix()[ALWAYS]
    assert kept.bound_ratio < BOUND_RATIO_CUT and kept.inference == TRUNCATED
    monkeypatch.setattr(omission_module, "residual_size", _without("taken"))
    assert _mix.__wrapped__()[ALWAYS].omission_reach < 0.8 * kept.omission_reach


def test_the_error_of_a_later_node_counts() -> None:
    """A group with a rare first treatment that then stays on it.

    Its mass sits at the first node and its residual at the second.
    """
    rng = np.random.default_rng([341, 0])
    n = 32_000
    s = rng.random(n) < 0.035
    a1 = rng.random(n) < np.where(s, 0.01, 0.6)
    a2 = rng.random(n) < np.where(a1, 0.95, 0.3)
    y = rng.random(n) < np.where(s, 0.75, 0.35)
    frame = pd.DataFrame({"W": s, "A1": a1, "A2": a2, "Y": y}).astype(float)

    estimator = LTMLE(
        {"never": (0, 0), "always": (1, 1)},
        reference="never",
        g_bounds=(0.2, 1.0),
        n_folds=1,
        outcome_learner=DummyClassifier(),
        pseudo_learner=DummyRegressor(),
        treatment_learner=CellProbabilities(),
        simultaneous=False,
        random_state=1,
    )
    columns = {"outcome": "Y", "treatment": ["A1", "A2"], "baseline": ["W"]}
    result = _quiet(lambda: estimator.fit(frame, time_varying=[[], []], **columns))
    kept = result[ALWAYS]
    assert kept.bound_ratio < BOUND_RATIO_CUT and kept.inference == TRUNCATED
    truth = 0.035 * 0.75 + 0.965 * 0.35
    assert abs(kept.psi - truth) > 1.96 * kept.plugin_std_error
    # The first node's own residual is that of a mean carried back, which is nearly 0.
    fit = next(f for f in result.fits.values() if f.regimen.label == "always")
    first, second = (
        omission_module.residual_size(
            step, fit.cumulative_unbounded[:, t], fit.cumulative[:, t], result.data.weights
        )
        for t, step in enumerate(fit.steps)
    )
    assert first < 0.1 * second


# ------------------------------------------------------------- the arms of a random plan


@cache
def _rare_arm(engine: str, pooling: str | None = None, plans: tuple[str, ...] = ("random",)) -> Any:
    """A rare arm that drops out often, under a policy that takes it with probability 0.2.

    The shares are exact: 2% treated, of whom 20% stay, and everyone else stays.
    """
    n = 40_000
    w = np.repeat([0.0, 1.0], n // 2)
    i = np.arange(n) % (n // 2)
    a = (i < 400).astype(float)
    c = np.where(a == 1.0, i < 80, True).astype(float)
    y = np.where(c == 1.0, np.arange(n) % 2, np.nan)
    hazard = engine == "hazard"
    settings: dict[str, Any] = {"survival_model": "hazard"} if hazard else {}
    if pooling is not None:
        settings["hazard_pooling"] = pooling
    estimator = LTMLE(
        {name: (1,) if name == "treated" else (_coin(0.2, "random"),) for name in plans},
        g_bounds=(0.018, 1.0),
        n_folds=1,
        outcome_learner=CellProbabilities() if hazard else CellMeans(),
        treatment_learner=CellProbabilities(),
        censoring_learner=CellProbabilities(),
        simultaneous=False,
        random_state=1,
        **settings,
    )
    frame = pd.DataFrame({"W": w, "A": a, "C": c, "Y": y})
    columns: dict[str, Any] = {"treatment": ["A"], "baseline": ["W"], "censoring": ["C"]}
    outcome: Any = ["Y"] if hazard else "Y"
    return _quiet(lambda: estimator.fit(frame, outcome=outcome, time_varying=[[]], **columns))


@pytest.mark.parametrize("engine", ["iterated", "hazard"])
def test_the_mass_of_a_random_plan_reads_the_retention_at_each_arm(engine: str) -> None:
    result = _rare_arm(engine)
    # The policy gives the rare arm 0.2, and the bound 0.018 replaces 0.02 * 0.2.
    truth = 0.2 * (1.0 - 0.004 / 0.018)
    (fit,) = result.fits.values()
    size = 1.0 if engine == "hazard" else 0.5
    assert fit.omission_error_scaled == pytest.approx(truth * size, rel=1e-3)
    (estimate,) = result.estimates.values()
    assert estimate.bound_ratio == pytest.approx(0.328, abs=0.001)
    assert estimate.inference == TRUNCATED


def test_the_retention_of_the_observed_arm_would_show_that_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def observed(data: Any, plan: Any, mechanism: Any, time: int, before: Any) -> Any:
        kept = np.asarray(mechanism.censoring_observed[time - 1])[:, None]
        return before[:, None] * np.asarray(mechanism.treatment_observed[time - 1]) * kept

    monkeypatch.setattr(omission_module, "_arm_probabilities", observed)
    (estimate,) = _rare_arm.__wrapped__("iterated").estimates.values()
    assert estimate.omission_reach < REACH_CUT and estimate.inference == SHOWN


def _three_arms(n: int = 6_000) -> pd.DataFrame:
    """Two visits of three arms with an event at each, for a plan that never draws arm 0."""
    rng = np.random.default_rng(5)
    w = rng.binomial(1, 0.4, n)
    shares = np.array([[0.4, 0.35, 0.25], [0.6, 0.3, 0.1]])[w].cumsum(axis=1)
    a1 = np.minimum((rng.random(n)[:, None] > shares).sum(axis=1), 2)
    y1 = rng.binomial(1, 0.1 + 0.05 * w)
    a2 = np.minimum((rng.random(n)[:, None] > shares).sum(axis=1), 2)
    y2 = np.maximum(y1, rng.binomial(1, 0.15 + 0.05 * w))
    gone = y1 == 1
    frame = {"W": w, "A1": a1, "Y1": y1, "A2": np.where(gone, np.nan, a2), "Y2": y2}
    return pd.DataFrame(frame).astype(float)


def _hazard_mass(frame: pd.DataFrame, density: tuple[float, ...], bound: float) -> list[float]:
    """The mass at each visit from cell shares, for one law of the arm at both visits."""
    w, everyone = frame["W"].to_numpy(), np.ones(len(frame), dtype=bool)
    before, weight, rows = np.ones(len(frame)), np.ones(len(frame)), everyone
    top, out = np.ones(len(frame)), []
    for arm, risk in (("A1", everyone), ("A2", (frame["Y1"] == 0).to_numpy())):
        took = np.nan_to_num(frame[arm].to_numpy(), nan=-1.0).astype(int)
        share = np.zeros((len(frame), 3))
        # The model of the second arm reads the first one.
        cells = w if arm == "A1" else w * 3 + frame["A1"].to_numpy()
        for value in np.unique(cells):
            cell = risk & (cells == value)
            share[cells == value] = [np.mean(took[cell] == code) for code in range(3)]
        raw = before[:, None] * share
        rows = rows & risk
        short = np.maximum(1.0 - raw / bound, 0.0) @ np.array(density)
        out.append(float(np.sum((weight * short)[rows]) / len(frame)))
        code = np.maximum(took, 0)
        before = raw[np.arange(len(frame)), code]
        top = top * np.array(density)[code]
        rows = rows & (took >= 0) & (top > 0.0)
        weight = top / np.maximum(before, bound)
    return out


@pytest.mark.parametrize("density", [(0.0, 0.7, 0.3), (0.0, 0.0, 1.0)])
def test_the_mass_of_a_hazard_fit_is_the_one_rebuilt_from_the_frame(
    density: tuple[float, ...],
) -> None:
    """A random plan reads its density at every visit, and a static one its arm on every row."""
    frame, bound = _three_arms(), 0.2

    def arms(history: pd.DataFrame) -> np.ndarray:
        return np.tile(density, (len(history), 1))

    drawn = Stochastic(arms, "drawn", density_kind="known")
    plan = (2, 2) if density[2] == 1.0 else (drawn, drawn)
    estimator = LTMLE(
        {"plan": plan},
        survival_model="hazard",
        g_bounds=(bound, 1.0),
        n_folds=1,
        outcome_learner=CellProbabilities(),
        treatment_learner=CellProbabilities(),
        simultaneous=False,
        random_state=1,
    )
    columns: dict[str, Any] = {"treatment": ["A1", "A2"], "baseline": ["W"]}
    result = _quiet(
        lambda: estimator.fit(frame, outcome=["Y1", "Y2"], time_varying=[[], []], **columns)
    )
    masses = _hazard_mass(frame, density, bound)
    assert min(masses) > 0.05
    errors = {f.horizon: f.omission_error_scaled for f in result.fits.values()}
    assert errors[1] == pytest.approx(masses[0], rel=1e-9)
    assert errors[2] == pytest.approx(sum(masses), rel=1e-9)


def test_the_arm_predictions_run_only_where_the_rule_does() -> None:
    from cleverly.longitudinal import SequentialIPW

    estimator = SequentialIPW(
        {"coin": PLANS["coin"]},
        g_bounds=(0.15, 1.0),
        treatment_learner=CellProbabilities(),
        censoring_learner=CellProbabilities(),
        simultaneous=False,
    )
    columns: dict[str, Any] = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "censoring": ["C1", "C2"],
        "baseline": ["W"],
        "time_varying": [[], ["X"]],
    }
    result = _quiet(lambda: estimator.fit(_panel(), **columns))
    assert result.repeats[0].mechanism.retention_by_arm == (None, None)


# ------------------------------------------------------------------ the errors of a contrast


def test_a_contrast_counts_a_clipped_arm_that_nobody_took() -> None:
    """The arm ``always`` clips a group in which no row took it: its own ratio is 1."""
    s = np.repeat([0, 1, 2], [3_878, 72, 50])
    within = np.concatenate([np.arange(3_878), np.arange(72), np.arange(50)])
    a = np.select([s == 0, s == 1], [within % 2 == 0, False], within >= 4).astype(int)
    noise = np.where(within // 2 % 2 == 0, 1.0, -1.0)
    y = noise + np.select([s == 1, s == 2], [1.5, -1.5], 0.0)
    result = _one_node(pd.DataFrame({"W": s.astype(float), "A": a, "Y": y}), 0.2)
    always, never, contrast = result[ALWAYS], result[NEVER], result[CONTRAST]
    assert always.bound_ratio == 1.0 and never.bound_ratio < BOUND_RATIO_CUT
    assert always.omission_error > 0.0 and always.inference == SHOWN
    both = always.omission_error + never.omission_error
    assert contrast.omission_error == pytest.approx(both, rel=1e-12)
    spread = np.sqrt(influence_variance(contrast.influence_curve))
    assert contrast.omission_reach == pytest.approx(both / spread, rel=1e-9)
    # With the error of ``never`` alone the contrast would be shown.
    assert never.omission_error / spread < REACH_CUT < contrast.omission_reach
    assert contrast.inference == TRUNCATED


def test_a_clustered_fit_and_its_contrasts_divide_by_the_cluster_error() -> None:
    frame = ratio_tests._law(4_000, share=0.3, treated=(0.1, 0.5), seed=2)
    # Rows of one cluster have the same outcome model error, so the two standard errors differ.
    frame = frame.rename(columns={"A1": "A"}).sort_values(["W", "Y"])
    frame["id"] = np.arange(4_000) // 8
    result = _one_node(frame, 0.25, outcome=DummyClassifier(), columns={"id": "id"})
    codes = result.data.cluster
    derived = result.contrast(lambda v: v[0] - v[1], [ALWAYS, NEVER], name="d")
    for estimate in (result[ALWAYS], result[CONTRAST], derived):
        curve = estimate.influence_curve
        by_cluster = np.sqrt(influence_variance(curve, codes))
        assert by_cluster > 1.05 * np.sqrt(influence_variance(curve))
        assert estimate.omission_reach == pytest.approx(
            estimate.omission_error / by_cluster, rel=1e-9
        )


def test_an_upper_bound_that_clips_one_arm_of_a_random_plan_leaves_no_reach() -> None:
    frame = pd.DataFrame(
        {
            "W": np.arange(2_000) < 1_000,
            "A": np.arange(2_000) % 50 != 0,
            "Y": np.arange(2_000) // 2 % 2,
        }
    )
    estimator = LTMLE(
        {"random": (_coin(0.2, "random"),)},
        g_bounds=(0.05, 0.95),
        n_folds=1,
        outcome_learner=CellMeans(),
        treatment_learner=CellProbabilities(),
        simultaneous=False,
    )
    columns = {"outcome": "Y", "treatment": ["A"], "baseline": ["W"], "time_varying": [[]]}
    result = _quiet(lambda: estimator.fit(frame.astype(float), **columns))
    (fit,) = result.fits.values()
    assert fit.omission_error_scaled == np.inf


@pytest.mark.parametrize("engine", ["iterated", "hazard"])
def test_the_retention_at_each_arm_holds_the_eliminated_competing_factor(engine: str) -> None:
    """At the arm that a row took it is the retention of the row: both factors, multiplied."""
    rng = np.random.default_rng(8)
    n = 4_000
    w = rng.binomial(1, 0.5, n)
    a = rng.binomial(1, 0.4, n)
    c = rng.binomial(1, np.where(a == 1, 0.7, 0.9))
    d = np.where(c == 1, rng.binomial(1, np.where(a == 1, 0.3, 0.1)), np.nan)
    y = np.where((c == 1) & (d == 0), rng.binomial(1, 0.3 + 0.2 * w), np.where(d == 1, 0, np.nan))
    frame = pd.DataFrame({"W": w, "A": a, "C": c, "D": d, "Y": y}).astype(float)
    estimator = LTMLE(
        {"coin": (_coin(0.6),)},
        g_bounds=(0.3, 1.0),
        n_folds=1,
        outcome_learner=CellProbabilities(),
        treatment_learner=CellProbabilities(),
        censoring_learner=CellProbabilities(),
        simultaneous=False,
        random_state=1,
        **({"survival_model": "hazard"} if engine == "hazard" else {"pseudo_learner": CellMeans()}),
    )
    columns: dict[str, Any] = {
        "outcome": {"event": ["Y"], "death": ["D"]},
        "treatment": ["A"],
        "censoring": ["C"],
        "baseline": ["W"],
        "time_varying": [[]],
        "eliminate": ["death"],
    }
    mechanism = _quiet(lambda: estimator.fit(frame, **columns)).repeats[0].mechanism
    (arms,), (observed,) = mechanism.retention_by_arm, mechanism.censoring_observed
    np.testing.assert_allclose(arms[np.arange(n), a], observed, rtol=1e-12)
    assert np.mean(arms[:, 1]) == pytest.approx(0.7 * 0.7, abs=0.05)


# -------------------------------------------------------- where the ratio decides alone


def _declared_retention() -> Any:
    frame = _panel()
    kept = np.where(frame["A1"] == 1.0, 0.6, 0.95)
    later = np.where(frame["A2"] == 1.0, 0.7, 0.95)
    estimator = LTMLE(
        {"coin": PLANS["coin"]},
        g_bounds=(0.15, 1.0),
        n_folds=1,
        outcome_learner=DummyClassifier(),
        pseudo_learner=DummyRegressor(),
        treatment_learner=CellProbabilities(),
        simultaneous=False,
        random_state=1,
    )
    columns: dict[str, Any] = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "censoring": ["C1", "C2"],
        "baseline": ["W"],
        "time_varying": [[], ["X"]],
        "censoring_probabilities": {"C1": kept, "C2": later},
    }
    return _quiet(lambda: estimator.fit(frame, **columns))


def _upper_bound() -> Any:
    """Every follower of one half has 0.995, which the upper bound 0.95 lowers."""
    rng = np.random.default_rng([340, 0, 0])
    n = 40_000
    w = rng.binomial(1, 0.5, n)
    a = rng.binomial(1, np.where(w == 1, 0.995, 0.6))
    y = rng.binomial(1, np.where(w == 1, 0.7, 0.3))
    frame = pd.DataFrame({"W": w.astype(float), "A": a, "Y": y})
    return _one_node(frame, 0.05, outcome=DummyClassifier(), upper=0.95)


UNDEFINED: dict[str, tuple[Callable[[], Any], str]] = {
    "upper_bound": (_upper_bound, ALWAYS),
    "pooled_retention": (lambda: _rare_arm("iterated", "pooled"), "ey_regimen[random]"),
    "declared_retention": (_declared_retention, "ey_regimen[coin]"),
    "tuned_cap": (lambda: ratio_tests._tuned("population"), "ey_regimen[q]"),
    "fold_average": (lambda: ratio_tests._tuned("fold_average"), "ey_regimen[q]"),
    "separable": (lambda: hazard_tests._fit("separable", 0.35)[0], "sep"),
    "modified_policy": (lambda: hazard_tests._fit("policy", 0.35)[0], "up"),
    "trimmed": (lambda: hazard_tests._fit("trimmed", 0.35)[0], "a1"),
}


@pytest.mark.parametrize("route", list(UNDEFINED))
def test_a_fit_without_a_reach_is_decided_by_the_ratio_alone(route: str) -> None:
    make, name = UNDEFINED[route]
    result = make()
    clipped = [f for f in result.fits.values() if f.omitted_curve_scaled is not None]
    # A route name in place of an estimate name reads every fit of that regimen.
    label = name.removeprefix("ey_regimen[").removesuffix("]")
    own = [f for f in clipped if f.regimen.label == label or label == "q"]
    assert own and all(f.omission_error_scaled == np.inf for f in own)
    read = [
        e
        for key, e in result.estimates.items()
        if e.bound_ratio is not None and e.omission_reach == np.inf
    ]
    assert read
    withheld = [e for e in read if e.bound_ratio < BOUND_RATIO_CUT]
    assert all(not e.supplies_inference for e in withheld)
    if route in ("upper_bound", "pooled_retention", "declared_retention"):
        assert result[name].bound_ratio < BOUND_RATIO_CUT
        assert result[name].inference == TRUNCATED


def test_pooled_retention_leaves_a_static_plan_its_reach() -> None:
    result = _rare_arm("iterated", "pooled", ("treated", "random"))
    assert np.isfinite(_filed(result, "treated")) and _filed(result, "random") == np.inf


# ------------------------------------------------------------------ both conditions decide


@pytest.mark.parametrize(
    ("ratio", "reach", "hidden"),
    [
        (0.5, 0.64, False),
        (0.5, 0.65, True),
        (0.95, 5.0, False),
        (0.949, 0.65, True),
        (0.0, 0.1, False),
        (0.0, np.inf, True),
    ],
)
def test_an_interval_is_withheld_by_both_conditions(
    ratio: float, reach: float, hidden: bool
) -> None:
    assert bound_hides(ratio, reach) is hidden


def _stratum(share: float, *, seed: int = 3, folds: int = 5) -> Any:
    """One follower in a stratum of the given share, so that its own fold reads a raw 0."""
    rng = np.random.default_rng(seed)
    n = 6_000
    size = int(n * share)
    w = np.where(np.arange(n) < size, 1.0, 0.0)
    a = np.where(w == 1.0, np.arange(n) == 0, rng.random(n) < 0.5).astype(int)
    y = rng.standard_normal(n)
    return _one_node(
        pd.DataFrame({"W": w, "A": a, "Y": y}), 0.05, folds=folds, q_bounds=(-7.0, 7.0)
    )


def test_a_raw_zero_on_a_small_stratum_leaves_the_interval() -> None:
    small, large = _stratum(0.005)[ALWAYS], _stratum(0.2)[ALWAYS]
    assert small.bound_ratio == large.bound_ratio == 0.0
    assert small.omission_reach < REACH_CUT and small.inference == SHOWN
    assert large.omission_reach > REACH_CUT and large.inference == TRUNCATED


def test_a_high_ratio_shows_an_interval_whatever_the_reach() -> None:
    """Half of the followers a little under the bound: a large mass, and nothing left out."""
    frame = ratio_tests._law(40_000, share=0.77, treated=(0.24, 0.5), seed=1)
    result = ratio_tests.one_node(frame, (0.25, 1.0))
    always = result[ALWAYS]
    assert always.bound_ratio > BOUND_RATIO_CUT and always.omission_reach > REACH_CUT
    assert always.inference == SHOWN


def _estimate(name: str, curve: np.ndarray, omitted: np.ndarray, error: float) -> Any:
    from cleverly.inference.influence import omitted_ratio

    return make_estimate(
        name,
        1.0,
        curve,
        n=curve.size,
        rule_widened=False,
        inference=SHOWN,
        omitted_curve=omitted,
        bound_ratio=omitted_ratio(curve, omitted),
        omission_error=error,
        omission_reach=omission_reach(error, curve),
    )


@pytest.mark.parametrize(("shared", "expected"), [(0.95, True), (-0.95, False)])
def test_a_contrast_adds_errors_and_not_reaches(shared: float, expected: bool) -> None:
    """Two levels of reach 0.4: their difference has a small or a large standard error."""
    from cleverly.inference.results import smooth_contrast

    rng = np.random.default_rng(1)
    n = 4_000
    one, noise = rng.standard_normal((2, n))
    one = one - one.mean()
    other = shared * one + np.sqrt(1.0 - shared**2) * (noise - noise.mean())
    omitted = rng.standard_normal(n) * 2.0
    error = 0.4 / np.sqrt(n)
    levels = {
        "a": _estimate("a", one, omitted, error),
        "b": _estimate("b", other, -omitted, error),
    }
    assert all(level.omission_reach == pytest.approx(0.4, rel=0.05) for level in levels.values())
    derived = smooth_contrast(levels, lambda x: x[0] - x[1], ["a", "b"], name="d", n=levels["a"].n)
    spread = np.sqrt(influence_variance(one - other))
    assert derived.omission_error == pytest.approx(2.0 * error, rel=1e-6)
    assert derived.omission_reach == pytest.approx(2.0 * error / spread, rel=1e-6)
    assert (derived.omission_reach >= REACH_CUT) is expected
    assert derived.bound_ratio < BOUND_RATIO_CUT
    assert (derived.inference == TRUNCATED) is expected


def test_a_level_without_a_reach_leaves_a_contrast_without_one_unless_its_slope_is_zero() -> None:
    from cleverly.inference.results import smooth_contrast

    rng = np.random.default_rng(1)
    curve, omitted = rng.standard_normal((2, 500))
    levels = {
        "a": _estimate("a", curve, omitted, np.inf),
        "b": _estimate("b", curve[::-1].copy(), omitted, 0.001),
    }
    both = smooth_contrast(levels, lambda x: x[0] - x[1], ["a", "b"], name="d", n=levels["a"].n)
    one = smooth_contrast(
        levels, lambda x: x[1] + 0.0 * x[0], ["a", "b"], name="d", n=levels["a"].n
    )
    assert both.omission_reach == np.inf and np.isfinite(one.omission_reach)


def test_a_repeated_fit_reports_the_draw_that_withholds_it() -> None:
    def draw(ratio: float, reach: float) -> Any:
        base = _estimate("a", np.array([1.0, -1.0, 2.0, -2.0]), np.zeros(4), 0.0)
        from dataclasses import replace

        return replace(base, bound_ratio=ratio, omission_reach=reach)

    withheld = deciding_draw([draw(0.2, 0.1), draw(0.8, 0.8), draw(0.9, 0.9)])
    assert (withheld.bound_ratio, withheld.omission_reach) == (0.8, 0.8)
    shown = deciding_draw([draw(0.7, 0.2), draw(0.2, 0.1)])
    assert (shown.bound_ratio, shown.omission_reach) == (0.2, 0.1)


def test_a_repeated_fit_holds_the_largest_error_of_its_draws() -> None:
    frame = _groups(4, 4_000)
    result = _one_node(frame, 0.1, folds=3, q_bounds=(-11.0, 11.0), repeats=3)
    errors = [draw.estimates[ALWAYS].omission_error for draw in result._repeats]
    assert min(errors) < max(errors) == result[ALWAYS].omission_error


def test_a_change_of_scale_keeps_the_reach() -> None:
    from cleverly.inference.delta import Transform
    from cleverly.inference.results import transform_estimate

    always = _mix()[ALWAYS]
    twice = Transform("twice", lambda x: 2.0 * x, lambda x: x / 2.0, lambda x: 2.0)
    mapped = transform_estimate(always, twice)
    assert mapped.omission_reach == always.omission_reach
    assert mapped.omission_error == pytest.approx(2.0 * always.omission_error)
    # A function of a mapped estimate reads the error on the scale of its curve, once.
    from cleverly.inference.results import smooth_contrast

    half = smooth_contrast({"m": mapped}, lambda x: x[0] / 2.0, ["m"], name="h", n=always.n)
    shrunk = np.std(half.influence_curve) / np.std(always.influence_curve)
    assert half.omission_error == pytest.approx(shrunk * always.omission_error, rel=1e-5)
    assert half.omission_reach == pytest.approx(always.omission_reach, rel=1e-5)
    # A falling scale has a negative slope, and the error keeps its size.
    turned = transform_estimate(
        always, Transform("turned", lambda x: -x, lambda x: -x, lambda x: -1.0)
    )
    assert turned.omission_error == pytest.approx(always.omission_error)


def test_the_followers_with_a_raw_zero_have_a_reading_of_their_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Their residuals are the largest, and the other clipped followers would dilute them."""
    frame = _groups(4)
    treated = frame["A"] == 1
    frame.loc[treated & (frame["W"] == 1), "Y"] -= 2.0
    frame.loc[treated & (frame["W"] >= 2), "Y"] = 3.0

    def always() -> Any:
        return _one_node(frame, 0.1, folds=5, q_bounds=(-11.0, 11.0))[ALWAYS]

    kept = always()
    assert kept.omission_reach == pytest.approx(0.7767, abs=0.002) and kept.inference == TRUNCATED
    monkeypatch.setattr(omission_module, "residual_size", _without("zero"))
    changed = always()
    assert changed.omission_reach == pytest.approx(0.6308, abs=0.002)
    assert changed.inference == SHOWN


def test_a_withheld_estimate_of_a_weighted_clustered_fit_keeps_its_standard_error() -> None:
    """The rule decides which intervals are shown and moves no standard error."""
    frame = _groups(4, 6_000)
    frame["id"] = np.arange(len(frame)) // 100
    frame["v"] = np.where(frame["id"] == 1, 5.0, 1.0)
    result = _one_node(frame, 0.1, columns={"weights": "v", "id": "id"})
    derived = result.contrast(lambda x: x[0] - x[1], [ALWAYS, NEVER], name="d")
    for estimate in (result[ALWAYS], result[CONTRAST], derived):
        assert estimate.inference == TRUNCATED
        variance = influence_variance(
            estimate.influence_curve, result.data.cluster, result.data.weights
        )
        assert estimate.plugin_std_error == pytest.approx(np.sqrt(variance), rel=1e-9)
    assert derived.bound_ratio == pytest.approx(result[CONTRAST].bound_ratio, rel=1e-6)
    assert derived.omission_reach == pytest.approx(result[CONTRAST].omission_reach, rel=1e-6)


@pytest.mark.parametrize(
    ("ratio", "reach", "text"),
    [
        (0.949, 0.651, "bound_ratio 0.94, omission_reach 0.65"),
        (0.95, 0.649, "bound_ratio 0.95, omission_reach 0.64"),
        (0.57, 0.65, "bound_ratio 0.57, omission_reach 0.65"),
        (np.nextafter(0.95, 0), np.nextafter(0.65, 0), "bound_ratio 0.94, omission_reach 0.64"),
        (np.nextafter(0.95, 1), np.nextafter(0.65, 1), "bound_ratio 0.95, omission_reach 0.65"),
    ],
)
def test_the_warning_prints_each_number_on_its_side_of_the_cut(
    ratio: float, reach: float, text: str
) -> None:
    from types import SimpleNamespace

    from cleverly.longitudinal.estimator import _omission_text

    assert _omission_text(SimpleNamespace(bound_ratio=ratio, omission_reach=reach)) == text
