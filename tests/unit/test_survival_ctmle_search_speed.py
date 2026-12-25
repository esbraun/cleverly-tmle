"""The faster parts of ``SurvivalCTMLE``'s search give the bits of the parts they replace (X140).

A Newton step reads its design once, where it read it twice.  A trial of the search is scored
on the cells it can move, where it was built and targeted on every level and node.  Nothing the
search decides or reports may move, so every comparison here is for equality.
"""

from __future__ import annotations

import tracemalloc
import warnings
from collections.abc import Callable, Iterator
from dataclasses import fields, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cleverly.longitudinal import LongitudinalData, SurvivalCTMLE
from cleverly.longitudinal import collaborative as module
from cleverly.longitudinal import hazard as hazard_module
from tests.unit._source_mutation import mutate
from tests.unit.test_survival_ctmle import Pick, _heavy_censoring, _plan, _selector
from tests.unit.test_survival_ctmle_retention import _arrays

# ------------------------------------------------------------------ one sweep a Newton step

Blocks = Callable[[], Iterator[tuple[slice, np.ndarray]]]


def _two_pass_newton(blocks: Blocks, active: Any, target: Any, weights: Any) -> module._Logistic:
    """``_newton_passes`` at eccc61e2: a deviance pass, then a score pass at the same point."""
    width = int(np.count_nonzero(active))
    coef = np.zeros(width)
    converged = False
    deviance = _two_pass_deviance(blocks, coef, target, weights)
    for _ in range(module._GLM_MAX_ITER):
        score = np.zeros(width)
        information = np.zeros((width, width))
        for at, x in blocks():
            mu = expit(x @ coef)
            w = weights[at]
            score += x.T @ (w * (target[at] - mu))
            information += (x * (w * mu * (1.0 - mu))[:, None]).T @ x
        try:
            move = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            move = np.linalg.lstsq(information, score, rcond=None)[0]
        if not np.all(np.isfinite(move)):
            break
        # Halve a step whose deviance is not finite; a finite full step is taken as Newton
        # takes it, so a well-posed fit follows the GLM iteration exactly.
        for _ in range(module._GLM_HALVINGS):
            trial = _two_pass_deviance(blocks, coef + move, target, weights)
            if np.isfinite(trial):
                break
            move = move / 2.0
        else:
            break
        coef = coef + move
        deviance = trial
        if np.max(np.abs(move)) <= module._GLM_TOL * (1.0 + np.max(np.abs(coef))):
            converged = True
            break
    if not np.isfinite(deviance):
        converged = False
    for at, x in blocks():
        eta = x @ coef
        if np.any(np.abs(eta[weights[at] > 0]) > module._SEPARATION_ETA):
            converged = False
            break
    return module._Logistic(
        np.asarray(coef, dtype=float), np.asarray(active, dtype=bool), converged
    )


def _two_pass_deviance(blocks: Blocks, coef: Any, target: Any, weights: Any) -> float:
    total = 0.0
    with np.errstate(all="ignore"):
        for at, x in blocks():
            eta = x @ coef
            total += np.sum(weights[at] * (np.logaddexp(0.0, eta) - target[at] * eta))
        value = float(2.0 * total)
    return value if np.isfinite(value) else np.inf


def _fits(blocks: Blocks, active: Any, target: Any, weights: Any) -> module._Logistic:
    """The shipped fit, after a check that it equals the two-pass one.

    Where the two-pass fit gives no warning, the shipped one gives none.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reference = _two_pass_newton(blocks, active, target, weights)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if caught else "error")
        fit = module._newton_passes(blocks, active, target, weights)
    np.testing.assert_array_equal(fit.coef, reference.coef)
    assert fit.converged == reference.converged
    return fit


def _cut(x: np.ndarray, size: int) -> Blocks:
    return lambda: ((slice(a, a + size), x[a : a + size]) for a in range(0, len(x), size))


def test_a_newton_fit_keeps_the_bits_of_two_passes() -> None:
    """Heavy-tailed columns and strong effects, so that some fits are separated, halve a step
    or meet a near-singular information; a tenth of the weights are zero."""
    rng = np.random.default_rng(0)
    converged = {True: 0, False: 0}
    for draw in range(240):
        x = np.column_stack([np.ones(60), rng.standard_t(1.5, size=(60, 4))])
        if draw % 4 == 0:
            x[:, -1] = np.float32(1.8 * x[:, 1] + 32)
        effect = rng.normal(size=5) * rng.choice([0.5, 2.0, 8.0])
        target = (rng.random(60) < expit(x @ effect)).astype(float)
        weights = rng.exponential(size=60) * (rng.random(60) > 0.1)
        fit = _fits(_cut(x, 60 if draw % 2 else 17), np.ones(5, dtype=bool), target, weights)
        converged[fit.converged] += 1
    assert min(converged.values()) > 20


def test_a_halved_step_and_a_deviance_that_is_never_finite_keep_their_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.column_stack([np.ones(40), np.linspace(-1.0, 1.0, 40)])
    target = (np.arange(40) % 3 == 0).astype(float)
    active, weights = np.ones(2, dtype=bool), np.ones(40)
    solve = np.linalg.solve
    # Each fit solves its first step with a step so long that the deviance overflows.
    calls = iter(range(10**6))
    first: list[int] = []

    def long_first(a: Any, b: Any) -> Any:
        move = solve(a, b)
        fresh = bool(np.array_equal(a, first_information))
        first.append(int(fresh))
        next(calls)
        return move + 1e308 if fresh else move

    first_information = x.T @ (x * 0.25)
    monkeypatch.setattr(np.linalg, "solve", long_first)
    fit = _fits(_cut(x, 40), active, target, weights)
    assert sum(first) == 2 and np.all(np.isfinite(fit.coef)) and np.any(fit.coef != 0.0)
    asked = _sums(monkeypatch)
    with np.errstate(over="raise", invalid="raise"):
        module._newton_passes(_cut(x, 40), active, target, weights)
    # The last step makes no score.  A rejected step is as long as the coefficient it reaches,
    # which no convergence test passes, so it asks for the sums while its deviance is finite.
    assert asked[0] == "all" and asked[-1] == "none" and set(asked[1:-1]) == {"finite"}
    monkeypatch.undo()
    # An infinite weight leaves no finite deviance: the fit stays at zero, unconverged.
    weights[3] = np.inf
    fit = _fits(_cut(x, 40), active, target, weights)
    assert not fit.converged and np.array_equal(fit.coef, np.zeros(2))


def _sums(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record which sums each sweep that follows is asked for."""
    asked: list[str] = []
    sweep = module._sweep

    def spy(*args: Any, sums: Any = "all") -> Any:
        asked.append(sums)
        out = sweep(*args, sums=sums)
        if sums == "none" or not np.isfinite(out.deviance):
            # One block, so a rejected step sums nothing either.
            assert not out.score.any() and not out.information.any()
        return out

    monkeypatch.setattr(module, "_sweep", spy)
    return asked


def test_the_step_at_the_iteration_limit_makes_no_score(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.column_stack([np.ones(40), np.linspace(-1.0, 1.0, 40)])
    target = (np.arange(40) % 3 == 0).astype(float)
    monkeypatch.setattr(module, "_GLM_MAX_ITER", 2)
    asked = _sums(monkeypatch)
    fit = module._newton_passes(_cut(x, 40), np.ones(2, dtype=bool), target, np.ones(40))
    assert not fit.converged and asked == ["all", "finite", "none"]


def test_a_newton_step_reads_its_design_once() -> None:
    """The start and each step are one pass, so a fit of k steps makes k + 1."""
    rng = np.random.default_rng(1)
    x = np.column_stack([np.ones(300), rng.normal(size=(300, 3))])
    target = rng.binomial(1, expit(x @ np.array([0.2, 0.5, -0.4, 0.1]))).astype(float)
    passes = {"new": 0, "old": 0}

    def counting(which: str) -> Blocks:
        def blocks() -> Iterator[tuple[slice, np.ndarray]]:
            passes[which] += 1
            return iter([(slice(None), x)])

        return blocks

    active, weights = np.ones(4, dtype=bool), np.ones(300)
    module._newton_passes(counting("new"), active, target, weights)
    _two_pass_newton(counting("old"), active, target, weights)
    # The two-pass fit adds a score pass a step and the separation pass at the end.
    steps = passes["new"] - 1
    assert steps >= 4 and passes["old"] == 2 * steps + 2


# ------------------------------------------------------- a trial equals the position it scores


def _panel(
    n: int,
    n_times: int,
    seed: int,
    *,
    w: int = 4,
    strong: float = 1.0,
    kind: str = "plain",
    censoring: float = -3.0,
    weights: bool = False,
) -> LongitudinalData:
    """One sample with ``w`` covariates, half of them binary, of one ``kind`` of redundancy."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, w))
    x[:, w // 2 :] = x[:, w // 2 :] > 0
    if kind == "heavy":
        x[:, 0] = rng.standard_t(1.2, size=n)
        x[:, 2] = x[:, 0] + 1e-4 * rng.normal(size=n)
        x[:, 3] = x[:, 0] + 1e-4 * rng.normal(size=n)
    if kind == "complement":
        x[:, 0] = x[:, 0] > 0
        x[:, 2] = 1.0 - x[:, 0]
    if kind == "affine":
        x[:, 2] = -1.7 * x[:, 0] + 0.3
    index = strong * (0.5 * np.clip(x[:, 0], -5.0, 5.0) - 0.4 * x[:, 1])
    a = rng.binomial(1, expit(np.clip(index, -9.0, 9.0)))
    if kind == "treatment":
        x[:, 2] = 2.0 * a + 1.0
    time, event = np.full(n, float(n_times)), np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for k in range(1, n_times + 1):
        hit = alive & (rng.random(n) < expit(-2.5 + 0.5 * index / strong - 0.4 * a))
        if kind == "cells":
            # No event at the first node on arm 0, and every event at the last on arm 1.
            hit = (hit & ~((k == 1) & (a == 0))) | (alive & (k == n_times) & (a == 1))
        time[hit], event[hit] = k, 1
        alive &= ~hit
        if k == n_times or kind == "uncensored":
            continue
        gone = alive & (rng.random(n) < expit(censoring + 0.4 * index + 0.2 * a))
        time[gone] = k
        alive &= ~gone
    frame = pd.DataFrame(x, columns=[f"W{i}" for i in range(w)])
    frame["A"], frame["time"], frame["event"] = a, time, event
    data = LongitudinalData.from_time_to_event(
        frame, time="time", event="event", treatment="A", baseline=list(frame.columns[:w])
    )
    if weights:
        size = np.random.default_rng(5).lognormal(sigma=2.0, size=n)
        size[: n // 10] = 0.0
        data = replace(data, weights=size / size.mean())
    return data


def _search(data: LongitudinalData, horizon: int, **kwargs: Any) -> Any:
    settings: dict[str, Any] = {"selection_folds": 2, "random_state": 0, **kwargs}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SurvivalCTMLE(
            {"a1": 1, "a0": 0},
            reference="a0",
            outcome_learner=LogisticRegression(),
            horizons=[horizon],
            **settings,
        ).fit(data)


def _same(left: float, right: float) -> bool:
    return left == right or (np.isnan(left) and np.isnan(right))


class _Witness:
    """Scores every trial of a search by :meth:`position` too, and counts what differs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, trials: Any = module._Trials) -> None:
        self.trials = self.differ = self.fallbacks = self.limit = self.clipped = 0
        self.arms: set[int] = set()
        self.starts: dict[Any, Any] = {}
        #: Per pass, the start's risk and the trials' risks.
        self.risks: list[tuple[float, list[float]]] = []
        witness = self

        class Checked(trials):  # type: ignore[misc]
            def begin(self, start: Any, accepted: Any) -> None:
                super().begin(start, accepted)
                self.whole_start = start
                witness.risks.append((witness.position(self, accepted).risk, []))

            def score(self, terms: Any) -> Any:
                got = super().score(terms)
                want = witness.position(self, terms)
                witness.trials += 1
                witness.arms.add(self.level)
                witness.limit += not want.record.converged
                witness.clipped += want.clipped > 0
                witness.risks[-1][1].append(want.risk)
                if got is None:
                    witness.fallbacks += 1
                    return None
                witness.differ += not (
                    _same(got.risk, want.risk)
                    and got.clipped == want.clipped
                    and got.converged == want.record.converged
                    and got.n_iter == want.record.n_iter
                )
                return got

        monkeypatch.setattr(module, "_Trials", Checked)

    @staticmethod
    def position(trials: Any, terms: Any) -> Any:
        return trials.selector.position(
            trials.plan,
            trials.branch,
            trials.train,
            terms,
            None,
            trials.whole_start,
            trials.horizon,
            trials.weights,
            0,
        )


_DESIGNS: dict[str, tuple[dict[str, Any], int, dict[str, Any]]] = {
    "heavy_tailed": ({"n": 200, "n_times": 4, "seed": 5, "kind": "heavy", "strong": 5.0}, 4, {}),
    "heavy_no_penalty": (
        {"n": 200, "n_times": 9, "seed": 6, "kind": "heavy", "strong": 5.0},
        5,
        {"penalty": False},
    ),
    "affine_copy": ({"n": 300, "n_times": 9, "seed": 1, "kind": "affine"}, 4, {}),
    "complement": ({"n": 300, "n_times": 7, "seed": 2, "kind": "complement"}, 7, {}),
    "treatment_copy": ({"n": 300, "n_times": 9, "seed": 3, "kind": "treatment"}, 9, {}),
    "uncensored": ({"n": 300, "n_times": 5, "seed": 4, "kind": "uncensored"}, 3, {}),
    "first_node": ({"n": 300, "n_times": 17, "seed": 7}, 1, {}),
    "past_eight_nodes": ({"n": 400, "n_times": 17, "seed": 8}, 9, {}),
    "sixteen_nodes": ({"n": 400, "n_times": 16, "seed": 9}, 16, {}),
    "weights": ({"n": 300, "n_times": 4, "seed": 22, "strong": 6.0, "weights": True}, 3, {}),
    "held_cells_and_weights": (
        {"n": 400, "n_times": 4, "seed": 12, "kind": "cells", "weights": True},
        4,
        {},
    ),
    "outer_split": ({"n": 400, "n_times": 4, "seed": 11}, 3, {"n_folds": 2}),
    "held_cells": ({"n": 400, "n_times": 4, "seed": 12, "kind": "cells"}, 4, {}),
    "one_iteration": ({"n": 250, "n_times": 4, "seed": 13, "strong": 4.0}, 3, {"max_iter": 1}),
    "low_bound": (
        {"n": 300, "n_times": 4, "seed": 14, "strong": 6.0},
        2,
        {"g_bounds": (1e-6, 1.0)},
    ),
}


#: The designs where a trial's risk ties the start of its pass exactly.
_TIES = ("affine_copy", "complement", "treatment_copy", "uncensored")


@pytest.mark.parametrize("name", _DESIGNS)
def test_every_trial_of_a_search_equals_the_position_it_stands_for(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Risk, clip count, iteration count and convergence, for equality, on both arms."""
    panel, horizon, settings = _DESIGNS[name]
    if name == "sixteen_nodes":
        # Several row blocks, the last of them short.
        monkeypatch.setattr(hazard_module, "_WALK_BLOCK", 37)
        monkeypatch.setattr(module, "_G2_BLOCK_ROWS", 37)
    witness = _Witness(monkeypatch)
    _search(_panel(**panel), horizon, **settings)
    assert witness.trials > 40 and witness.arms == {0, 1}
    assert witness.differ == 0
    if name in ("heavy_tailed", "one_iteration"):
        assert witness.limit > 0, "no trial stopped at the iteration limit"
    if name == "weights":
        assert 0 < witness.fallbacks < witness.trials
    if name == "held_cells":
        assert witness.clipped > 0, "the held full cell must reach the loss clip"
    if name in _TIES:
        assert any(start in risks for start, risks in witness.risks), "no exact tie with the start"


def _heavy_selector() -> tuple[module._HazardSelector, Any]:
    selector = _selector(_heavy_censoring(), Pick((0, 1, 3, 4), 5))
    return selector, _plan(selector, "a1")


@pytest.mark.parametrize("case", ["held_censoring", "empty_arm"])
def test_the_trials_of_a_crafted_selection_fold_equal_their_positions(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fold with one censoring node held at each kind, and a fold with no row of the arm."""
    selector, plan = _heavy_selector()
    m = selector.mechanisms
    if case == "held_censoring":
        # No training row is censored at the first node, and every one at risk is at the last.
        last = selector.data.n_times - 1
        train = ~(m.eligible[:, 0] & m.censored[:, 0])
        train &= ~m.eligible[:, last] | m.censored[:, last]
        kinds = {kind for _, _, kind in m.node_status(0, train & m.positive)[2]}
        assert kinds == {module.NO_CENSORING, module.ALL_CENSORED}
    else:
        train = m.observed != selector.arm(plan)
    witness = _Witness(monkeypatch)
    path = selector.path(plan, selector.data.n_times, case, train)
    assert witness.trials > 8 and witness.differ == 0
    if case == "empty_arm":
        assert {position.record.n_iter for position in path} == {0}


def test_a_held_cell_with_a_row_of_no_weight_gives_no_warning() -> None:
    """There the unclipped loss term is zero times infinity, and the clipped form is the one the
    position reads."""
    data = _panel(400, 4, 12, kind="cells", weights=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", RuntimeWarning)
        result = SurvivalCTMLE(
            {"a1": 1, "a0": 0},
            reference="a0",
            outcome_learner=LogisticRegression(),
            horizons=[4],
            selection_folds=2,
            random_state=0,
        ).fit(data)
    assert any(sum(record.clipped) > 0 for record in result.selection.values())


# ----------------------------------------------------------------- what the comparison catches


_MUTATIONS: dict[str, tuple[Any, str, str, str, str]] = {
    # The finite-difference step of the solve reads the largest covariate over all rows.
    "other_arm_dropped": (
        module._Trials,
        "score",
        "inverse=inverse, cut=",
        "inverse=np.where(self.on[:, None, None], inverse, 0.0), cut=",
        "heavy_tailed",
    ),
    "other_arm_loss_left_out": (
        module._Trials,
        "_other_cells",
        "cells[self.on] = 0.0",
        "cells[:] = 0.0",
        "affine_copy",
    ),
    "other_arm_clip_not_counted": (
        module._Trials,
        "_loss",
        "self.others + int(",
        "int(",
        "held_cells",
    ),
    "penalty_on_the_arm": (
        module._Trials,
        "score",
        "self.weights,",
        "self.weights * self.on,",
        "affine_copy",
    ),
    "last_node_dropped": (
        module._Trials,
        "_loss",
        "cells[self.rows, : self.horizon] = own",
        "cells[self.rows, : self.horizon - 1] = own[:, :-1]",
        "affine_copy",
    ),
    "node_product_shared": (
        module._Mechanisms,
        "retention_at",
        "design @ fit.coef",
        "design[:, 1:] @ fit.coef[1:] + fit.coef[0]",
        "affine_copy",
    ),
}


@pytest.mark.parametrize("mutation", _MUTATIONS)
def test_a_trial_that_computes_less_or_in_another_order_differs(
    mutation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, name, old, new, design = _MUTATIONS[mutation]
    mutate(monkeypatch, module, owner, name, [(old, new)])
    panel, horizon, settings = _DESIGNS[design]
    witness = _Witness(monkeypatch)
    _search(_panel(**panel), horizon, **settings)
    assert witness.differ > 0


# ------------------------------------------------- the search equals one without the trials


def _captured(monkeypatch: pytest.MonkeyPatch, name: str) -> tuple[Any, Any, Any, Any]:
    """The estimates, records, selected positions and path counts of one search."""
    seen: list[Any] = []
    run = module.run_selection

    def capture(selector: Any, horizons: Any) -> Any:
        out = run(selector, horizons)
        seen.append((*out[1:], dict(selector.counts)))
        return out

    panel, horizon, settings = _DESIGNS[name]
    with monkeypatch.context() as patch:
        patch.setattr(module, "run_selection", capture)
        frame = _search(_panel(**panel), horizon, **settings).to_frame()
    ((records, positions, counts),) = seen
    return frame, records, positions, counts


def _assert_same_search(left: Any, right: Any) -> None:
    pd.testing.assert_frame_equal(left[0], right[0], check_exact=True)
    assert left[1].keys() == right[1].keys()
    for key, record in left[1].items():
        for field in fields(record):
            if field.name != "folds":
                np.testing.assert_equal(
                    getattr(record, field.name), getattr(right[1][key], field.name), field.name
                )
        for (name, a), (_, b) in zip(_arrays(left[2][key]), _arrays(right[2][key]), strict=True):
            assert a.tobytes() == b.tobytes(), name


@pytest.mark.parametrize(
    "name", ["heavy_tailed", "affine_copy", "uncensored", "weights", "held_cells", "outer_split"]
)
def test_the_search_equals_one_that_scores_every_trial_by_its_position(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    shipped = _captured(monkeypatch, name)
    monkeypatch.setattr(module._Trials, "score", lambda self, terms: None)
    reference = _captured(monkeypatch, name)
    _assert_same_search(shipped, reference)
    for key, run in shipped[3].items():
        want = reference[3][key]
        assert (run.solves, run.candidates, run.rebuilt) == (want.solves, want.candidates, 0)
        assert want.full == want.solves
        assert run.full < want.full / 2


@pytest.mark.parametrize("shift", ["one_ulp", "wrong_winner"])
def test_a_pass_whose_winner_scores_another_risk_is_scored_by_its_positions(
    shift: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One unit in the last place on every trial, or a pass's last trial scored far too low."""
    want = _captured(monkeypatch, "affine_copy")
    built: list[Any] = []
    position = module._HazardSelector.position
    score, begin = module._Trials.score, module._Trials.begin
    last: dict[str, Any] = {}

    def shifted(self: Any, terms: Any) -> Any:
        got = score(self, terms)
        assert got is not None
        if shift == "one_ulp":
            return got._replace(risk=float(np.nextafter(got.risk, -np.inf)))
        first = last.pop("pass", None) is self
        return got._replace(risk=got.risk - 1.0) if first else got

    def starts(self: Any, *args: Any) -> None:
        last["pass"] = self
        begin(self, *args)

    def spy(self: Any, plan: Any, branch: str, train: Any, terms: Any, *rest: Any) -> Any:
        move, _, horizon, _, n_steps = rest
        built.append((plan.label, horizon, branch, terms, move, n_steps))
        return position(self, plan, branch, train, terms, *rest)

    monkeypatch.setattr(module._Trials, "score", shifted)
    monkeypatch.setattr(module._Trials, "begin", starts)
    monkeypatch.setattr(module._HazardSelector, "position", spy)
    got = _captured(monkeypatch, "affine_copy")
    _assert_same_search(got, want)
    assert len(built) == len(set(built)) == sum(run.full for run in got[3].values())
    # Every trial of every pass was built, which only the rescoring does.
    assert all(run.full == run.solves and run.rebuilt == 0 for run in got[3].values())
    assert all(run.full < run.solves for run in want[3].values())


# --------------------------------------------------------------------------- the memory


def test_a_trial_holds_no_array_of_every_level_and_node() -> None:
    """At 40 nodes and horizon 5 a trial's traced peak is a small part of a position's."""
    data = _panel(4000, 40, 3, w=3, censoring=-4.0)
    selector = _selector(data, Pick((0, 1), 4))
    plan = _plan(selector, "a1")
    trials = module._Trials(selector, plan, 5, "full", None, data.weights)
    none: tuple[str, ...] = ()
    terms = [(none, ("W0",)), (none, ("W1",)), (none, ("W2",))]
    # Every mechanism fit is made and cached first, and numpy's one-time allocations with it.
    trials.begin(selector.start, (none, none))
    for pair in terms:
        trials.score(pair)
        position = selector.position(
            plan, "full", None, pair, None, selector.start, 5, data.weights, 0
        )
    del position
    trials = module._Trials(selector, plan, 5, "full", None, data.weights)

    def peak(run: Callable[[], Any]) -> int:
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            out = run()
            found = tracemalloc.get_traced_memory()[1] - base
            del out
        finally:
            tracemalloc.stop()
        return found

    whole = peak(
        lambda: selector.position(
            plan, "full", None, terms[1], None, selector.start, 5, data.weights, 0
        )
    )

    def first() -> Any:
        trials.begin(selector.start, (none, none))
        return trials.score(terms[0])

    assert peak(first) < whole / 2
    assert peak(lambda: trials.score(terms[1])) < whole / 4
