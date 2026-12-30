"""The stacked initial of the Deep LTMLE joint path (``LTMLE(joint_initial="stack")``).

Each cell's initial is :math:`\\operatorname{expit}(w_t \\operatorname{logit} N_t + (1 - w_t)
\\operatorname{logit} S_t)`, with ``w_t`` chosen on held-out risk against the common target
:math:`\\tilde Z_t = Y_t + (1 - Y_t) \\tilde Q_{t+1}`.  The network is the seam stub
(``tests/unit/_joint_seam_support.py``), the shipped fit's own numbers, so no PyTorch training
runs.  Each part that can vanish when the two candidates agree (the weight's direction, the
common target, a fold constant, the clip) has a test on candidates that differ.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import numpy as np
import pytest

import cleverly.longitudinal.joint as joint_module
import cleverly.longitudinal.sequential as sequential_module
from cleverly._support import _longitudinal_nuisance_learners
from cleverly.exceptions import CapabilityError, MethodConfigurationError
from cleverly.learners import GLM
from cleverly.learners.torch import TDTransformer
from cleverly.longitudinal import LTMLE
from cleverly.longitudinal.estimator import longitudinal_truncation_curve
from cleverly.longitudinal.joint import STACK_GRID, StackRecord, stack_cell
from cleverly.longitudinal.sequential import _pseudo_outcome, seed_carried
from tests.unit._joint_seam_support import REGIMENS, fit_kwargs, shipped_stub, simulate

N = 1500
NODES = 3
HORIZONS = (2, 3)


@functools.cache
def _frame() -> Any:
    return simulate(N, n_nodes=NODES, seed=4)


@functools.cache
def _shipped() -> Any:
    return LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        alpha=ALPHA,
        random_state=7,
    ).fit(_frame(), **fit_kwargs(NODES))


def _stacked(**kwargs: Any) -> LTMLE:
    return LTMLE(
        REGIMENS,
        n_folds=3,
        horizons=HORIZONS,
        joint_learner=TDTransformer(),
        joint_initial="stack",
        random_state=7,
        **{"outcome_learner": GLM(), "alpha": ALPHA, **kwargs},
    )


#: The fit's probability bound, which the stack clips both candidates to.
ALPHA = 0.9995


@functools.cache
def _captured(
    network_shift: float = 0.0, recursion_shift: float = 0.0, *, discard: bool = False
) -> tuple[Any, list[dict[str, Any]]]:
    """A stacked fit and each cell's inputs.

    Both candidates are the same GLM recursion unless their logits are scaled before the
    stack.  ``discard=True`` is a mutation that drops the stack's output and keeps the network.
    """
    calls: list[dict[str, Any]] = []
    original = joint_module.stack_cell

    def record(data: Any, plan: Any, horizon: int, network: Any, recursion: Any, **kw: Any) -> Any:
        if network_shift:
            network = _scaled(network, network_shift)
        if recursion_shift:
            recursion = _scaled(recursion, recursion_shift)
        calls.append(
            {"data": data, "plan": plan, "horizon": horizon, "network": network, **kw}
            | {"recursion": recursion}
        )
        stacked, kept = original(data, plan, horizon, network, recursion, **kw)
        return (network, kept) if discard else (stacked, kept)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(joint_module, "fit_networks", shipped_stub(_shipped()))
        patch.setattr(joint_module, "stack_cell", record)
        result = _stacked().fit(_frame(), **fit_kwargs(NODES))
    return result, calls


def _cell(index: int = 1) -> dict[str, Any]:
    return _captured()[1][index]


def _shifted(initial: Any, shift: float) -> Any:
    """``initial`` with every node's logit moved by ``shift``: a worse candidate."""
    moved = {}
    for time, values in initial.initial.items():
        p = np.clip(values, 1e-6, 1 - 1e-6)
        moved[time] = 1.0 / (1.0 + np.exp(-(np.log(p) - np.log1p(-p) + shift)))
    return dataclasses.replace(initial, initial=moved, constant_folds={})


def _scaled(initial: Any, factor: float) -> Any:
    """``initial`` with every node's logit multiplied by ``factor``.

    A constant logit shift would not do here: the pooled fluctuation's intercept absorbs it, so
    the estimate would not move.
    """
    moved = {}
    for time, values in initial.initial.items():
        p = np.clip(values, 1e-6, 1 - 1e-6)
        moved[time] = 1.0 / (1.0 + np.exp(-(np.log(p) - np.log1p(-p)) * factor))
    return dataclasses.replace(initial, initial=moved, constant_folds={})


def _run(cell: dict[str, Any], network: Any, recursion: Any) -> tuple[Any, StackRecord]:
    return stack_cell(
        cell["data"],
        cell["plan"],
        cell["horizon"],
        network,
        recursion,
        folds=cell["folds"],
        scaler=cell["scaler"],
        alpha=ALPHA,
    )


def _logit(p: Any) -> Any:
    p = np.clip(p, 1 - ALPHA, ALPHA)
    return np.log(p) - np.log1p(-p)


def _bce(z: Any, p: Any, w: Any) -> float:
    return float(np.sum(w * -(z * np.log(p) + (1 - z) * np.log1p(-p))) / np.sum(w))


def _common_target(cell: dict[str, Any], later: Any, time: int) -> Any:
    data, masks, horizon = cell["data"], cell["plan"].masks(cell["data"]), cell["horizon"]
    if time == horizon:
        carried = seed_carried(data, cell["scaler"], horizon=horizon)
    else:
        carried = np.where(masks.at_risk(time + 1), later, 0.5)
    return np.asarray(_pseudo_outcome(data, carried, time, None), dtype=float)


# ------------------------------------------------------------------------------- the choice


def test_equal_candidates_keep_the_network_clipped() -> None:
    result, calls = _captured()
    assert calls, "the stacked fit must stack every cell"
    for key, record in result.repeats[0].joint.stacks.items():
        assert set(record.weights.values()) == {1.0}, key
    cell = calls[0]
    stacked, _ = _run(cell, cell["network"], cell["recursion"])
    for time, values in stacked.initial.items():
        free = ~np.isin(
            np.asarray(cell["folds"].assignment),
            [f - 1 for f in stacked.constant_folds.get(time, ())],
        )
        at_risk = cell["plan"].masks(cell["data"]).at_risk(time)
        expected = np.clip(cell["network"].initial[time], 1 - ALPHA, ALPHA)
        np.testing.assert_allclose(values[at_risk & free], expected[at_risk & free], rtol=1e-12)


def test_equal_candidates_reproduce_the_shipped_estimates() -> None:
    result, _ = _captured()
    for name, estimate in result.estimates.items():
        assert estimate.psi == pytest.approx(_shipped().estimates[name].psi, abs=1e-6)


@pytest.mark.parametrize("worse", ["recursion", "network"])
def test_the_weight_moves_toward_the_better_candidate(worse: str) -> None:
    cell = _cell()
    good = cell["network"]
    bad = _shifted(good, 1.5)
    network, recursion = (good, bad) if worse == "recursion" else (bad, good)
    _, record = _run(cell, network, recursion)
    weights = np.array(list(record.weights.values()))
    # A mutation that returned 1 - w would put every weight on the wrong side.
    if worse == "recursion":
        assert np.all(weights >= 0.8)
    else:
        assert np.all(weights <= 0.2)
    for time in record.weights:
        # Equal up to rounding when the chosen weight sits at an end of the grid.
        assert (
            record.stacked_risk[time]
            <= min(record.network_risk[time], record.recursion_risk[time]) + 1e-12
        )


def _grid_choice(z: Any, rows: Any, weights: Any, network: Any, recursion: Any) -> float:
    """The grid weight with the least risk, the largest of any tie."""
    n_logit, s_logit = _logit(network)[rows], _logit(recursion)[rows]
    risks = np.array(
        [
            _bce(z[rows], 1 / (1 + np.exp(-(s_logit + w * (n_logit - s_logit)))), weights[rows])
            for w in STACK_GRID
        ]
    )
    return float(np.max(STACK_GRID[risks <= risks.min() * (1 + 1e-12)]))


def test_the_weight_minimizes_the_risk_against_the_common_target() -> None:
    cell = _cell()
    good, horizon = cell["network"], cell["horizon"]
    # The network is wrong at the horizon only and the recursion everywhere else, so the
    # horizon's weight leaves 1 and the common target parts from the network's one-step one.
    late, early = _shifted(good, 1.5), _shifted(good, 0.4)
    network = dataclasses.replace(
        good, initial={**good.initial, horizon: late.initial[horizon]}, constant_folds={}
    )
    recursion = dataclasses.replace(
        early, initial={**early.initial, horizon: good.initial[horizon]}
    )
    stacked, record = _run(cell, network, recursion)
    assert record.weights[horizon] <= 0.2
    masks = cell["plan"].masks(cell["data"])
    weights = np.asarray(cell["data"].weights, dtype=float)
    one_step_differs = False
    for time in range(cell["horizon"], 0, -1):
        rows = masks.following(time) & (weights > 0)
        n_t, s_t = network.initial[time], recursion.initial[time]
        z = _common_target(cell, stacked.initial.get(time + 1), time)
        assert record.weights[time] == pytest.approx(
            _grid_choice(z, rows, weights, n_t, s_t), abs=1e-12
        )
        # Mutation: score against the one-step target the network's own next node composes.
        if time < cell["horizon"]:
            z_one = _common_target(cell, network.initial[time + 1], time)
            mutated = _grid_choice(z_one, rows, weights, n_t, s_t)
            one_step_differs |= abs(mutated - record.weights[time]) > 1e-12
    assert one_step_differs, "the law must separate the common target from the one-step one"


def test_the_regression_target_is_the_common_target() -> None:
    cell = _cell()
    stacked, _ = _run(cell, cell["network"], _shifted(cell["network"], 0.8))
    for time in range(1, cell["horizon"] + 1):
        expected = _common_target(cell, stacked.initial.get(time + 1), time)
        np.testing.assert_array_equal(stacked.regression_target[time], expected)
    assert all(diagnostics == () for diagnostics in stacked.diagnostics.values())


def test_a_constant_fold_keeps_its_constant_and_leaves_the_risk() -> None:
    cell = _cell()
    network = cell["network"]
    recursion = _shifted(network, 0.8)
    time = cell["horizon"]
    assignment = np.asarray(cell["folds"].assignment)
    held = assignment == 0
    at_risk = cell["plan"].masks(cell["data"]).at_risk(time)
    constant = dataclasses.replace(
        recursion,
        initial={**recursion.initial, time: np.where(held, 1.0, recursion.initial[time])},
        constant_folds={time: (1,)},
    )
    stacked, record = _run(cell, network, constant)
    assert stacked.constant_folds[time] == (1,)
    np.testing.assert_array_equal(stacked.initial[time][held & at_risk], 1.0)
    assert record.recursion_constant_folds == {time: (1,)}
    # The risk reads only the other folds, so it matches the fit on candidates without the fold.
    _, plain = _run(cell, network, recursion)
    masks = cell["plan"].masks(cell["data"])
    weights = np.asarray(cell["data"].weights, dtype=float)
    rows = masks.following(time) & ~held & (weights > 0)
    z = _common_target(cell, None, time)
    assert record.network_risk[time] == pytest.approx(
        _bce(z[rows], np.clip(network.initial[time], 1 - ALPHA, ALPHA)[rows], weights[rows])
    )
    assert record.network_risk[time] != pytest.approx(plain.network_risk[time])


def test_a_zero_one_candidate_is_clipped_before_the_logit() -> None:
    cell = _cell()
    network = cell["network"]
    hard = {time: np.where(values > 0.5, 1.0, 0.0) for time, values in network.initial.items()}
    stacked, record = _run(cell, network, dataclasses.replace(network, initial=hard))
    for values in stacked.initial.values():
        assert np.all(np.isfinite(values)) and np.all((values > 0) & (values < 1))
    assert all(np.isfinite(risk) for risk in record.recursion_risk.values())


# ------------------------------------------------------------------------------- the fit


#: Logit scales: a network too steep and a recursion too flat, so the stack lands inside
#: ``(0, 1)``.
SHIFTS = (2.5, 0.3)


def test_two_different_candidates_move_the_weights_and_the_estimate() -> None:
    result, calls = _captured(*SHIFTS)
    stacks = result.repeats[0].joint.stacks
    weights = [w for record in stacks.values() for w in record.weights.values()]
    assert any(0.0 < w < 1.0 for w in weights)
    for cell in calls:
        expected, _ = _run(cell, cell["network"], cell["recursion"])
        stitched = result.repeats[0].joint.stitched[(cell["plan"].label, cell["horizon"])]
        for time, values in expected.initial.items():
            np.testing.assert_array_equal(stitched.initial[time], values)
    # Mutation: a fit that drops the stack's output and keeps the network's initials.
    network_only, _ = _captured(*SHIFTS, discard=True)
    gap = max(
        abs(estimate.psi - network_only.estimates[name].psi)
        for name, estimate in result.estimates.items()
    )
    assert gap > 1e-4


@pytest.mark.parametrize("shifts", [(0.0, 0.0), SHIFTS])
def test_the_targeting_solves_the_score_equation(shifts: tuple[float, float]) -> None:
    result, _ = _captured(*shifts)
    for estimate in result.estimates.values():
        assert abs(float(np.mean(estimate.influence_curve))) < 1e-6


def test_a_truncation_replay_retargets_the_stacked_initials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stacked, _ = _captured(*SHIFTS)
    plain, _ = _captured(*SHIFTS, discard=True)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a truncation replay must refit neither candidate")

    monkeypatch.setattr(joint_module, "fit_networks", refuse)
    monkeypatch.setattr(joint_module, "untargeted_fold_recursions", refuse)
    monkeypatch.setattr(sequential_module, "untargeted_fold_recursions", refuse)
    fitted = longitudinal_truncation_curve(stacked, [(0.01, 1.0)])
    for name, estimate in stacked.estimates.items():
        row = fitted[fitted["estimand"] == name]
        assert float(row["psi"].iloc[0]) == pytest.approx(estimate.psi, abs=1e-12)
    # At a bound that truncates, the replay of the stacked fit still reads its own initials.
    moved = np.asarray(longitudinal_truncation_curve(stacked, [0.3])["psi"], dtype=float)
    other = np.asarray(longitudinal_truncation_curve(plain, [0.3])["psi"], dtype=float)
    assert np.max(np.abs(moved - other)) > 1e-4
    psi = np.array([stacked.estimates[name].psi for name in stacked.estimates])
    curve = longitudinal_truncation_curve(stacked, [0.3])
    assert np.max(np.abs(np.asarray(curve["psi"], dtype=float) - psi)) > 1e-6, "0.3 truncates"


def test_the_support_key_names_the_construction_and_no_setting() -> None:
    result, _ = _captured()
    options = result.config.support_key.options
    options = tuple(entry for entry in options if "alpha" not in entry[0])
    assert options[-3:] == (
        ("joint_learner", "deep_ltmle"),
        ("joint_initial", "stack"),
        ("single_split_folds", 3),
    )
    text = repr(result.config.support_key)
    assert "td_lambda" not in text and "n_networks" not in text


class _Keyed(Exception):
    """Carries the key a fit reached, so the fit stops before any learner runs."""


def _row(nodes: int, regimens: Any = REGIMENS, **settings: Any) -> str | None:
    """The support row a joint fit of ``nodes`` censored survival nodes matches, or ``None``."""
    import cleverly.longitudinal.estimator as estimator_module
    from cleverly._support import classify_key, longitudinal_key

    def reached(estimator: Any, data: Any, **kwargs: Any) -> None:
        for name in ("source", "plans"):
            kwargs.pop(name, None)
        raise _Keyed(longitudinal_key(estimator, data, **kwargs))

    estimator = LTMLE(
        regimens,
        n_folds=5,
        horizons=(nodes - 2, nodes),
        joint_learner=TDTransformer(),
        random_state=0,
        **settings,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(estimator_module, "classify_longitudinal_fit", reached)
        with pytest.raises(_Keyed) as keyed:
            estimator.fit(simulate(400, n_nodes=nodes, seed=1), **fit_kwargs(nodes))
    key, learners = keyed.value.args[0]
    row = classify_key(key, learners).row
    return None if row is None else row.id


def test_only_a_stacked_five_node_fit_matches_its_row() -> None:
    """``G68`` keys structure alone: the stack, five censored survival nodes, cross-fitting.

    The plain joint fit, a stacked fit at three nodes and a declared ``alpha`` are its negative
    controls. ``"auto"``, the default, matches the row.
    """
    stacked = {"joint_initial": "stack", "outcome_learner": GLM()}
    assert _row(5, **stacked) == "G68"
    assert _row(5, **stacked, alpha="auto") == "G68"
    assert _row(5, **stacked, alpha=0.9995) != "G68"
    assert _row(5) != "G68"
    assert _row(3, joint_initial="stack", outcome_learner=GLM()) != "G68"


def test_the_stacked_row_keys_any_static_plan_or_known_rule() -> None:
    """``G68`` keys the regimen kind, so a non-constant static plan and a known rule match it.

    The library maps every static plan and every known deterministic rule to the ``static``
    key (``regimen_kinds``), and the user guide says so (X167-F2). The study measured only
    always against never treat, which the row's limits text names.
    """
    from cleverly.longitudinal import DynamicRegimen

    stop = {"stop": (1, 1, 1, 1, 0), "never": 0}
    assert _row(5, stop, joint_initial="stack", outcome_learner=GLM()) == "G68"
    while_positive = DynamicRegimen(
        "treat while L > 0",
        tuple(
            (lambda history, t=t: (history[f"L{t}"].to_numpy() > 0).astype(float))
            for t in range(1, 6)
        ),
        rule_kind="known",
    )
    rule = [while_positive, DynamicRegimen("never", (0.0,) * 5, rule_kind="known")]
    assert _row(5, rule, joint_initial="stack", outcome_learner=GLM()) == "G68"


def test_the_stacked_recursion_learners_reach_the_qualifiers() -> None:
    outcome, pseudo = GLM(), GLM()
    estimator = _stacked(outcome_learner=outcome, pseudo_learner=pseudo)
    from cleverly.longitudinal import LongitudinalData

    data = LongitudinalData.from_frame(_frame(), **fit_kwargs(NODES))
    used = _longitudinal_nuisance_learners(estimator, data, ())
    assert any(learner is outcome for learner in used)
    assert any(learner is pseudo for learner in used)
    network = _stacked(outcome_learner=outcome, pseudo_learner=pseudo)
    network.joint_initial = "network"
    assert not any(
        learner is pseudo for learner in _longitudinal_nuisance_learners(network, data, ())
    )


def test_the_preview_counts_both_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", shipped_stub(_shipped()))
    plan = _stacked()._planned_fits(_frame(), **fit_kwargs(NODES))
    rows = {row.role: row.fits for row in plan.rows}
    assert rows["joint_learner"] == 3
    assert rows.get("outcome_learner", 0) > 0 and rows.get("pseudo_learner", 0) > 0


# ------------------------------------------------------------------------------- refusals


def test_one_fold_is_refused() -> None:
    with pytest.raises(CapabilityError, match="one-fold fit has none"):
        LTMLE(REGIMENS, n_folds=1, joint_learner=TDTransformer(), joint_initial="stack")


def test_a_stack_without_a_joint_learner_is_refused() -> None:
    with pytest.raises(MethodConfigurationError, match="no `joint_learner` is set"):
        LTMLE(REGIMENS, joint_initial="stack")


def test_an_unknown_initial_is_refused() -> None:
    with pytest.raises(ValueError, match="joint_initial must be"):
        LTMLE(REGIMENS, joint_learner=TDTransformer(), joint_initial="average")


def test_the_stack_accepts_the_recursion_learners_and_the_network_does_not() -> None:
    LTMLE(REGIMENS, joint_learner=TDTransformer(), joint_initial="stack", pseudo_learner=GLM())
    with pytest.raises(MethodConfigurationError, match="have nothing to fit"):
        LTMLE(REGIMENS, joint_learner=TDTransformer(), outcome_learner=GLM())


@pytest.mark.parametrize("name", ["SDR", "IPSI", "SequentialGComputation", "SequentialIPW"])
def test_other_estimators_refuse_the_stack(name: str) -> None:
    import cleverly.longitudinal as longitudinal

    regimens = {"tilt": 2.0} if name == "IPSI" else REGIMENS
    with pytest.raises(CapabilityError, match="replaces the untargeted iterated-mean recursion"):
        getattr(longitudinal, name)(regimens, joint_initial="stack")


def test_an_ltmle_subclass_refuses_the_stack() -> None:
    from cleverly.longitudinal import SurvivalCTMLE

    with pytest.raises(CapabilityError, match="accepted by `LTMLE` itself, not a subclass"):
        SurvivalCTMLE(REGIMENS, joint_learner=TDTransformer(), joint_initial="stack")


def test_each_draw_of_a_repeated_stacked_fit_stacks_on_its_own_folds() -> None:
    """``repeats=2``: each draw chooses its own weights on its own folds, so the draws' stack
    records differ, and both draws report one for every cell."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(joint_module, "fit_networks", shipped_stub(_shipped()))
        result = _stacked(repeats=2).fit(_frame(), **fit_kwargs(NODES))
    assert result.n_repeats == 2
    first, second = (draw.joint for draw in result.repeats)
    assert first is not None and second is not None
    assert first.stacks.keys() == second.stacks.keys() and first.stacks
    assert any(first.stacks[key] != second.stacks[key] for key in first.stacks)


def test_the_nuisance_diagnostics_report_the_stack() -> None:
    result, _ = _captured(*SHIFTS)
    stacks = result.diagnostics.nuisance_models().stacks
    assert stacks == result.repeats[0].joint.stacks and stacks
    assert _shipped().diagnostics.nuisance_models().stacks == {}


def test_kept_learners_file_the_recursion_under_its_usual_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(joint_module, "fit_networks", shipped_stub(_shipped()))
    result = _stacked(keep_learners=True).fit(_frame(), **fit_kwargs(NODES))
    keys = {(key.nuisance, key.node, key.regimen, key.horizon) for key in result.fitted_learners}
    expected = {
        ("outcome" if node == horizon else "pseudo_outcome", node, regimen, horizon)
        for regimen in REGIMENS
        for horizon in HORIZONS
        for node in range(1, horizon + 1)
    }
    assert expected <= keys
