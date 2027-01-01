"""A longitudinal working model's targeting does not read how the user codes its basis (X351).

``tests/unit/test_projection_basis.py`` checks the solvers that the iterated-mean route shares with
a point fit.  Here are the fits of that route, and the hazard walk, whose declared rules and metric
are its own.  Every learner is a constant, so the targeting step is all that a recoding could move.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier

from cleverly.fluctuation._basis import Whitening
from cleverly.longitudinal import LTMLE, estimator, hazard
from cleverly.longitudinal import msm as longitudinal_msm
from cleverly.msm import MSM
from tests.unit._source_mutation import mutate

RULES = ("scaled_var", "sample_size")
TERMS = ("one", "a", "W", "a:W")


def frame(n: int = 300, seed: int = 0, effect: float = 0.6, causes: int = 1) -> pd.DataFrame:
    """Two nodes of an absorbing event whose risk varies with the modifier ``W``.

    With two causes, some of the events of ``Y1`` and ``Y2`` are the second cause's, ``D1`` and
    ``D2``.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)

    def risk(k: int) -> np.ndarray:
        return np.asarray(expit(-1.2 + 0.3 * k + a * (-0.4 + effect * w) + 0.5 * effect * w))

    first = rng.binomial(1, risk(0))
    second = np.where(first == 1, 1, rng.binomial(1, risk(1)))
    data = pd.DataFrame({"W": w, "A": a, "Y1": first, "Y2": second, "C1": 1, "C2": 1})
    if causes == 2:
        other = rng.binomial(1, 0.4, n)
        for node in ("1", "2"):
            data["D" + node] = data["Y" + node] * other
            data["Y" + node] *= 1 - other
    return data


def fit(data: pd.DataFrame, *, basis: Any = None, **settings: Any) -> Any:
    """An LTMLE fit of the interaction model, on the design times ``basis``.

    A column ``wt`` of the data is read as its weights, a column ``c`` as its clusters, and
    ``D1`` and ``D2`` as the events of a second cause.
    """

    def design(label: Any, horizon: int, x: Any) -> np.ndarray:
        w = np.asarray(x["W"], dtype=float)
        a = float(str(label) == "treat")
        columns = np.column_stack([np.ones_like(w), np.full_like(w, a), w, a * w])
        return columns if basis is None else columns @ basis

    learners: dict[str, Any] = {
        name: DummyClassifier()
        for name in ("outcome_learner", "treatment_learner", "censoring_learner")
    }
    if "survival_model" not in settings:
        learners["pseudo_learner"] = DummyRegressor()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            {"treat": 1, "control": 0},
            n_folds=1,
            msm=MSM(design=design, terms=TERMS, design_kind="known", link="logit"),
            **(learners | settings),
        ).fit(
            data,
            treatment="A",
            outcome={"y": ["Y1", "Y2"], "d": ["D1", "D2"]} if "D1" in data else ["Y1", "Y2"],
            baseline=["W"],
            censoring=["C1", "C2"],
            time_varying=[[], []],
            weights="wt" if "wt" in data else None,
            id="c" if "c" in data else None,
        )


def check_coding(settings: dict[str, Any], change: str, atol: float, seed: int = 0) -> None:
    """The interaction and its error agree with the plain coding, in standard errors."""
    data = frame(seed=seed)
    plain = list(fit(data, **settings).estimates.values())[-1]
    basis, unit = None, 1.0
    if change == "design":
        basis, unit = 1e-4 * np.eye(4), 1e-4
    elif change == "units":
        data, unit = data.assign(W=1e-4 * data["W"]), 1e-4
    elif change == "age":
        data, unit = data.assign(W=50.0 + 10.0 * data["W"]), 10.0
    else:
        # The modifier shifted by that many SDs, beside an intercept in the same units.
        shift = float(change)
        basis = np.kron([[shift, shift], [0.0, 1.0]], np.eye(2))
    moved = list(fit(data, basis=basis, **settings).estimates.values())[-1]
    error = plain.plugin_std_error
    assert moved.psi * unit == pytest.approx(plain.psi, abs=atol * error)
    assert moved.plugin_std_error * unit == pytest.approx(error, abs=atol * error)


@pytest.mark.parametrize(
    "settings",
    [
        {"step_bound": 0.05},
        {"step_bound": 0.05, "step_search": False, "iterate": "best"},
        {"step_bound": 0.05, "stopping": "scaled_var"},
        {"stopping": "scaled_var"},
        {"stopping": "sample_size"},
    ],
    ids=lambda settings: "-".join(str(value) for value in settings.values()),
)
def test_an_iterated_mean_is_the_same_at_every_coding(settings: dict[str, Any]) -> None:
    for change in ("age", "units", "1000"):
        check_coding({"max_iter": 500, **settings}, change, 1e-6)


def test_a_node_walked_on_raw_columns_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        longitudinal_msm,
        longitudinal_msm,
        "fit_regimens_msm",
        [("free_basis=True,", "free_basis=False,")],
    )
    monkeypatch.setattr(estimator, "fit_regimens_msm", longitudinal_msm.fit_regimens_msm)
    with pytest.raises(AssertionError):
        check_coding({"max_iter": 500, "step_bound": 0.05}, "age", 1e-6)


HAZARD = {"survival_model": "hazard", "targeting": "one_step"}


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize(
    ("change", "atol"),
    [("age", 1e-6), ("units", 1e-6), ("design", 1e-6), ("1000", 1e-6), ("10000", 1e-5)],
)
def test_a_hazard_walk_under_a_rule_is_the_same_at_every_coding(
    rule: str, change: str, atol: float
) -> None:
    check_coding({**HAZARD, "stopping": rule}, change, atol)


def test_a_ridge_on_the_columns_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ridge scaled to each column still reads a shift of the modifier."""

    init = hazard._TermRule.__init__

    def without_ridge(self: Any, *args: Any) -> None:
        init(self, *args)
        p = self._spread.shape[0]
        trace = np.trace(self._spread) / (1.0 + hazard.SIGMA_FLOOR)
        spread = self._spread - hazard.SIGMA_FLOOR * trace / p * np.eye(p)
        factor = self.gram.factor
        self.raw = factor.T @ spread @ factor

    def solve(self: Any, flat: np.ndarray) -> np.ndarray:
        size = np.sqrt(np.diag(self.raw))
        scaled = self.raw / np.outer(size, size) + hazard.SIGMA_FLOOR * np.eye(size.size)
        return np.asarray(np.linalg.solve(scaled, flat / size) / size)

    monkeypatch.setattr(hazard._TermRule, "__init__", without_ridge)
    monkeypatch.setattr(hazard._TermRule, "solve", solve)
    with pytest.raises(AssertionError):
        check_coding({**HAZARD, "stopping": "scaled_var"}, "10000", 1e-5)


def check_hidden_group() -> None:
    """A shift of the feature does not hide a rare group's unsolved equation.

    Eight light units carry the feature and have no event, so no finite coefficient solves their
    equation, and a tight clip leaves its score tiny.  In the column ``W + 1`` the other units
    enlarge the scale, and the relative score of the column falls below 1e-10.
    """
    rare = np.arange(120) < 8
    data = frame(n=120).assign(wt=np.where(rare, 5e-4, 1.0))
    data.loc[rare, "A"] = np.arange(8) % 2
    data.loc[rare, ["Y1", "Y2"]] = 0
    records: list[Any] = []
    walk = hazard.walk_curve

    def short(*args: Any, **kwargs: Any) -> Any:
        state, record = walk(*args, **(kwargs | {"max_steps": 2}))
        records.append(record)
        return state, record

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hazard, "walk_curve", short)
        for shift in (0.0, 1.0):
            fit(
                data.assign(W=rare + shift),
                **HAZARD,
                stopping="scaled_var",
                step_size=0.02,
                alpha=0.9999995,
                outcome_learner=DecisionTreeClassifier(random_state=0),
            )
    plain, shifted = records
    assert shifted.relative_score <= 1e-10 < plain.relative_score
    assert not plain.converged
    assert not shifted.converged
    assert shifted.n_iter == plain.n_iter


def test_a_hidden_group_is_not_called_solved() -> None:
    check_hidden_group()


def test_a_solved_test_on_the_columns_as_coded_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hazard._TermRule, "_statistic", lambda *_: 0.0)
    with pytest.raises(AssertionError):
        check_hidden_group()


# ---- The rule against a reference ---------------------------------------------------------------


def uneven(clustered: bool) -> pd.DataFrame:
    """Two causes and uneven weights, by rows or by clusters of about three."""
    rng = np.random.default_rng(5)
    data = frame(n=90, causes=2).assign(wt=rng.uniform(0.2, 3.0, 90))
    return data.assign(c=rng.integers(0, 30, 90)) if clustered else data


def captured(rule: str, data: pd.DataFrame, **settings: Any) -> tuple[tuple[Any, ...], Any, Any]:
    """The arguments of one hazard walk, its last state, and the fit that ran it."""
    seen: list[Any] = []
    walk = hazard.walk_curve

    def spy(*args: Any, **kwargs: Any) -> Any:
        state, record = walk(*args, **kwargs)
        seen.append((args, kwargs["combination"], state, record))
        return state, record

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hazard, "walk_curve", spy)
        result = fit(data, **HAZARD, stopping=rule, **settings)
    (args, combination, state, record), *others = seen
    assert not others
    return (*args[:3], combination, state), record, result


def check_covariate(data: pd.DataFrame | None = None) -> None:
    """The covariate is the slope of the walk's score in each event, and so is its Gram matrix."""
    data = frame(n=60) if data is None else data
    (start, inputs, horizons, combination, state), record, _ = captured("sample_size", data)
    causes = inputs.n_causes
    for at in (start, state):
        covariate = combination.covariate(at, inputs, horizons)(np.arange(inputs.n))
        score, _ = hazard._walk_scores(at, inputs, horizons, combination)
        slopes = np.zeros_like(covariate)
        events = np.asarray(inputs.events, dtype=float)
        for unit, node, cause in zip(
            *np.nonzero(np.repeat(inputs.at_risk[:, :, None], causes, 2)), strict=True
        ):
            bumped = events.copy()
            bumped[unit, node, cause] += 1.0
            moved, _ = hazard._walk_scores(
                at, replace(inputs, events=bumped), horizons, combination
            )
            slope = (moved - score).reshape(-1) * inputs.n / inputs.weights[unit]
            slopes[unit, node * causes + cause] = slope
        at_risk = np.repeat(inputs.at_risk, causes, axis=1)
        np.testing.assert_allclose(covariate * at_risk[:, :, None], slopes, atol=1e-9)
        if at is start:
            rows = np.sqrt(inputs.weights / inputs.n)[:, None, None] * slopes
            rows = rows.reshape(-1, slopes.shape[-1])
            gram = rows.T @ rows
    final, _ = hazard._walk_scores(state, inputs, horizons, combination)
    s = final.reshape(-1)
    units = data["c"].nunique() if "c" in data else inputs.n
    ratio = units * float(np.sqrt(s @ np.linalg.solve(gram, s)))
    assert record.rule_ratio == pytest.approx(ratio, rel=1e-6)
    np.testing.assert_allclose(record.thresholds, np.sqrt(np.diag(gram)) / units, rtol=1e-8)


def test_the_sample_size_rule_reads_the_covariate_at_the_start() -> None:
    check_covariate()
    for clustered in (False, True):
        check_covariate(uneven(clustered))


def test_a_gram_matrix_without_the_weights_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        hazard,
        hazard,
        "_whitened",
        [("np.asarray(inputs.weights, dtype=float)", "np.ones(inputs.n)")],
    )
    check_covariate()
    with pytest.raises(AssertionError):
        check_covariate(uneven(False))


def check_weighted_ratio(clustered: bool) -> None:
    """The ``scaled_var`` ratio is that of the rows' shares of the weighted score.

    The score is linear in the weights, so a row's share is its weight times the slope of the
    score in that weight.
    """
    data = uneven(clustered)
    (_, inputs, horizons, combination, state), record, _ = captured("scaled_var", data)

    def score(weights: np.ndarray) -> np.ndarray:
        moved = replace(inputs, weights=weights)
        return hazard._walk_scores(state, moved, horizons, combination)[0].reshape(-1)

    n, at = inputs.n, score(inputs.weights)
    shares = (
        n * inputs.weights[:, None] * np.stack([score(inputs.weights + e) - at for e in np.eye(n)])
    )
    np.testing.assert_allclose(shares.mean(axis=0), at, atol=1e-12)
    codes = data["c"].to_numpy() if clustered else np.arange(n)
    total = pd.DataFrame(shares).groupby(codes).sum().to_numpy()
    units = total.shape[0]
    spread = np.cov(total.T * units / n)
    rate = np.sqrt(units) * np.log(units)
    ratio = float(np.sqrt(at @ np.linalg.solve(spread, at))) * rate
    assert record.converged and ratio > 0.1
    assert record.rule_ratio == pytest.approx(ratio, rel=1e-6)
    np.testing.assert_allclose(record.thresholds, np.sqrt(np.diag(spread)) / rate, rtol=1e-8)


@pytest.mark.parametrize("clustered", [False, True])
def test_the_scaled_rule_reads_the_weighted_score_parts(clustered: bool) -> None:
    check_weighted_ratio(clustered)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("combine(terms * weights)", "combine(terms)"),
        ("np.allclose(weights, 1.0, rtol=0.0, atol=1e-12)", "True"),
    ],
    ids=["unweighted", "reported"],
)
def test_other_contributions_under_weights_are_caught(
    old: str, new: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mutate(monkeypatch, hazard, hazard._TermRule, "judge", [(old, new)])
    with pytest.raises(AssertionError):
        check_weighted_ratio(False)


def check_solved_walk() -> None:
    """One cluster holds every unit of a feature, so its ratio is ``log m`` until it is solved."""
    data = frame(n=120, causes=2)
    feature = np.arange(120) < 30
    data = data.assign(W=feature * 1.0, c=np.where(feature, 0, np.arange(120)))
    for shift in (0.0, 1.0):
        *_, record, _ = captured("scaled_var", data.assign(W=data["W"] + shift))
        assert record.converged and record.relative_score <= 1e-10 and np.any(record.score)
        assert (np.abs(record.score) <= record.thresholds).all()


def test_a_solved_walk_meets_the_rule() -> None:
    check_solved_walk()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("ratio = statistic", "pass"),
        ("np.maximum(thresholds, self._solved * span * bar)", "thresholds"),
    ],
    ids=["no exit", "no floor"],
)
def test_a_rule_without_its_solved_part_is_caught(
    old: str, new: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    mutate(monkeypatch, hazard, hazard._TermRule, "judge", [(old, new)])
    with pytest.raises(AssertionError):
        check_solved_walk()


def check_tolerance_is_not_read() -> None:
    data = frame(n=120)
    exact, loose = (captured("scaled_var", data, tol=tol)[1] for tol in (1e-10, 0.2))
    np.testing.assert_array_equal(loose.score, exact.score)
    assert (loose.converged, loose.n_iter) == (exact.converged, exact.n_iter)


def test_a_rule_on_the_hazard_walk_does_not_read_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_tolerance_is_not_read()
    mutate(monkeypatch, hazard, hazard._TermRule, "__init__", [("min(tol, RULE_TOL)", "tol")])
    with pytest.raises(AssertionError):
        check_tolerance_is_not_read()


def test_a_matrix_rebuilt_at_the_current_hazards_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = hazard._TermRule.judge

    def rebuilt(self: Any, state: Any, inputs: Any, horizons: Any, *args: Any) -> Any:
        x = self._combination.covariate(state, inputs, horizons)(np.arange(inputs.n))
        w = np.repeat(np.asarray(inputs.weights, dtype=float), x.shape[1])
        self.gram = Whitening.of(x.reshape(-1, x.shape[-1]), w, inputs.n)
        return judge(self, state, inputs, horizons, *args)

    monkeypatch.setattr(hazard._TermRule, "judge", rebuilt)
    with pytest.raises(AssertionError):
        check_covariate()


def check_reported_curve(causes: int = 1) -> None:
    """The ``scaled_var`` ratio is the joint one of the influence curves the fit reports."""
    data = frame(effect=1.5, causes=causes)
    (_, inputs, *_), record, result = captured("scaled_var", data)
    curves = np.stack([e.influence_curve for e in result.estimates.values()], axis=1)
    assert curves.shape == (inputs.n, causes * len(TERMS))
    n, mean = inputs.n, curves.mean(axis=0)
    spread = np.cov(curves.T)
    ratio = np.sqrt(mean @ np.linalg.solve(spread, mean)) * np.sqrt(n) * np.log(n)
    assert record.rule_ratio == pytest.approx(ratio, rel=1e-6)
    # So each coefficient ends within 1 / log(n) of the standard error the fit reports.
    assert record.converged
    assert (np.abs(mean) <= np.sqrt(np.diag(spread) / n) / np.log(n) * (1 + 1e-9)).all()


@pytest.mark.usefixtures("first_order_projection")
def test_the_scaled_rule_reads_the_reported_curves() -> None:
    for causes in (1, 2):
        check_reported_curve(causes)


@pytest.mark.usefixtures("first_order_projection")
def test_the_curves_of_one_cause_for_both_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        hazard,
        hazard._TermRule,
        "judge",
        [
            (
                "self._combination.project(state, inputs, horizons, j)",
                "self._combination.project(state, inputs, horizons, 0)",
            ),
            (
                "                        j,\n                        weights,",
                "                        0,\n                        weights,",
            ),
        ],
    )
    with pytest.raises(AssertionError):
        check_reported_curve(2)


@pytest.mark.usefixtures("first_order_projection")
def test_curves_centred_cell_by_cell_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """They vary more when the risk varies with the modifier, so the rule would pass too early."""

    def centred(self: Any, terms: Any, plug: Any, projection: Any, cause: int, w: Any) -> Any:
        residual = terms[self.regimen, cause, self.horizon].T
        bracket = residual + plug - plug.mean(axis=0)
        return np.einsum("ikp,ik->ip", self.model.weighted_design, w[:, None] * bracket)

    reported = hazard.MSMTargets.reported_contributions
    judge = hazard._TermRule.judge

    def judged(self: Any, *args: Any) -> Any:
        hazard.MSMTargets.reported_contributions = centred  # type: ignore[method-assign]
        try:
            return judge(self, *args)
        finally:
            hazard.MSMTargets.reported_contributions = reported  # type: ignore[method-assign]

    monkeypatch.setattr(hazard._TermRule, "judge", judged)
    with pytest.raises(AssertionError):
        check_reported_curve()


@pytest.mark.parametrize("light", [False, True])
def test_relative_hidden_group(light: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.assessment import _score_item
    from cleverly.longitudinal._summary import _hazard_lines

    n, m = (300, 20) if light else (120, 8)
    group = np.arange(n) < m
    data = frame(n, seed=[8, 1] if light else 0)
    data["W"] = group + (2010.0 if light else 1.0)
    data["wt"] = np.where(group, 1e-4 if light else 0.001, 1.0)
    k = np.arange(m)
    data.loc[group, "A"] = k % 2
    data.loc[group, "Y1"] = (k % 5 == 0).astype(int) if light else 0
    data.loc[group, "Y2"] = ((k % 5 == 0) | (k % 3 == 0)).astype(int) if light else 0
    walk = hazard.walk_curve
    records = []

    def short(*args: Any, **kwargs: Any) -> Any:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            state, record = walk(*args, **(kwargs | {"max_steps": budget, "warn": True}))
        records.append((record, caught))
        return state, record

    monkeypatch.setattr(hazard, "walk_curve", short)
    for budget in (0, 2):
        result = fit(
            data,
            **HAZARD,
            outcome_learner=DecisionTreeClassifier(max_depth=1 if light else None, random_state=0),
            **({} if light else {"step_size": 0.02, "alpha": 0.9999995}),
        )
        record, caught = records[-1]
        assert not record.converged
        if budget:
            assert record.n_iter > 0
            continue
        assert record.relative_score <= record.tol < record.coding_bound
        assert record.failure is not None
        assert any(
            w.category is hazard.ConvergenceWarning
            and f"{record.coding_bound:.3g}" in str(w.message)
            for w in caught
        )
        report = result.diagnostics.score_equations()
        assert not report.passed and all(not row.converged for row in report.rows)
        assert f"{record.coding_bound:.2g}" in " ".join(_hazard_lines(result))
        assert f"{record.coding_bound:.3g}" in _score_item(report, result).detail


def test_current_coding_bound() -> None:
    data = uneven(False)
    data.loc[:9, "wt"] = 0.0
    (_, inputs, horizons, combination, state), record, _ = captured("relative", data)
    x = combination.covariate(state, inputs, horizons)(np.arange(inputs.n))
    weighted = x * np.sqrt(inputs.weights / inputs.n)[:, None, None]
    _, values, vt = np.linalg.svd(weighted.reshape(-1, x.shape[-1]), full_matrices=False)
    transform = vt.T / values
    largest = np.linalg.norm(x[inputs.weights > 0] @ transform, axis=-1).max()
    expected = largest * np.linalg.norm(record.score @ transform)
    assert record.coding_bound == pytest.approx(expected, rel=1e-8, abs=1e-20)


def test_relative_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    (start, inputs, horizons, combination, _), fit_record, _ = captured(
        "relative", frame(), step_size=0.02
    )

    def walk(**options: Any) -> Any:
        return hazard.walk_curve(
            start,
            inputs,
            horizons,
            fit_record.targets,
            step_size=0.02,
            combination=combination,
            tol=0.5,
            **options,
        )[1]

    monkeypatch.setattr(hazard, "relative_score", lambda *_: 0.5)
    monkeypatch.setattr(hazard, "_coding_bound", lambda *_: 0.5)
    assert walk(max_steps=0).converged
    for value in (np.nan, np.inf):
        monkeypatch.setattr(hazard, "_coding_bound", lambda *_, b=value: b)
        with pytest.warns(hazard.ConvergenceWarning):
            failed = walk()
        assert not failed.converged and failed.n_iter == 0 and failed.coding_bound == np.inf

    def broken(*args: Any) -> float:
        raise np.linalg.LinAlgError

    monkeypatch.setattr(hazard, "_coding_bound", broken)
    with pytest.warns(hazard.ConvergenceWarning):
        assert walk().coding_bound == np.inf
    monkeypatch.setattr(hazard, "relative_score", lambda *_: np.inf)
    failed = walk(warn=False)
    assert not failed.converged and failed.n_iter == 0 and failed.coding_bound is None

    monkeypatch.setattr(hazard, "relative_score", lambda *_: 0.0)
    seen = []

    def bound(model: Any, state: Any, *args: Any) -> float:
        seen.append(state)
        return 1.0 if state is seen[0] else 2.0 if state is seen[1] else 3.0

    offer = hazard.BestIterate.offer

    def keep_first(self: Any, k: int, norm: float, state: Any) -> None:
        if k == 1:
            offer(self, k, norm, state)

    monkeypatch.setattr(hazard.BestIterate, "offer", keep_first)
    monkeypatch.setattr(hazard, "_coding_bound", bound)
    restored = walk(max_steps=2, iterate="best", warn=False)
    assert restored.n_iter == 2 and restored.best_iterate == 1
    assert seen[-1] is seen[1] and restored.coding_bound == 2.0


def test_positive_mass_leverage(monkeypatch: pytest.MonkeyPatch) -> None:
    (state, inputs, horizons, combination, _), record, _ = captured(
        "relative", frame().assign(wt=lambda d: (d.index > 0).astype(float)), step_size=0.02
    )
    rows = np.zeros((inputs.n, 1, record.score.size))

    def covariate(*args: Any) -> Any:
        return lambda index: rows[index]

    monkeypatch.setattr(type(combination), "covariate", covariate)
    score = np.ones_like(record.score)
    assert hazard._coding_bound(combination, state, inputs, horizons, score) == 0.0
    rows[:, 0, 0] = 1.0
    rows[0, 0, 0] = 100.0
    assert hazard._coding_bound(combination, state, inputs, horizons, score) == pytest.approx(
        inputs.n / inputs.weights.sum()
    )
