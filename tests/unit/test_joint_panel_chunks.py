"""The joint learner's chunked token path gives the inputs and fits of the full padded arrays.

Roadmap X167-F1 stores a panel's tokens as compact blocks and builds the padded, standardized
``float32`` rows the network reads in small chunks.  The reference functions below are the
full-array code they replace, copied verbatim from the pin (cleverly-tmle ``4b50873d``) apart
from reading compact tokens through ``padded()``.  Every check is exact equality.  The byte
budget is forced down so chunks of a few rows run, the panel size is not a multiple of the
chunk and the last chunk holds one unit; the deliberate mutations at the end show that each
check fails when a block offset, a regimen substitution, the mask order, the carried sum, the
last chunk or the ensemble mean is wrong.
"""

from __future__ import annotations

import functools
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from cleverly.learners.torch import TDTransformer  # noqa: E402
from cleverly.learners.torch import transformer as transformer_module  # noqa: E402
from cleverly.learners.torch.transformer import (  # noqa: E402
    attention_mask,
    censoring_position,
    covariate_position,
    module_heads,
    outcome_position,
    token_layout,
    treatment_position,
)
from cleverly.longitudinal import LTMLE, DynamicRegimen  # noqa: E402
from cleverly.longitudinal import joint as joint_module  # noqa: E402
from cleverly.utils.bounds import OutcomeScaler  # noqa: E402

#: The training fold of fold 0 holds 156 units and its held-out fold 157, each one past a
#: multiple of its forced chunk below, so each forced chunking ends on a chunk of one unit.
N = 313
NODES = 3
HORIZONS = (2, 3)
SMALL = {"d_model": 8, "n_heads": 2, "n_layers": 1, "d_ff": 16, "max_epochs": 3}

#: Units per chunk the forced budgets aim at: ``build`` padded rows, or ``forward`` rows of
#: the network's forward pass.
FORCED = {"build": 5, "forward": 4}


# ---------------------------------------------------------------------------- the law


#: The witness law's block widths: node t's covariates, and the baseline's.
WIDTHS = (3, 1, 2)
BASELINE = 2


def _frame(
    n: int = N, seed: int = 11, widths: tuple[int, ...] = WIDTHS, baseline: int = BASELINE
) -> pd.DataFrame:
    """A survival panel with censoring, blocks of widths 3, 1 and 2 (or ``widths``), nonzero
    covariate means, and an unequal weight column."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, (n, max(baseline, 1)))
    cols: dict[str, Any] = {f"W{j + 1}": (3.0 - 5.0 * j) + w[:, j] for j in range(baseline)}
    arm = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    observed = np.ones(n, dtype=bool)
    for t in range(1, len(widths) + 1):
        live = alive & observed
        block = 1.5 + 0.4 * arm[:, None] + rng.normal(size=(n, max(widths[t - 1], 1)))
        for j in range(widths[t - 1]):
            cols[f"L{t}_{j}"] = np.where(live, block[:, j], np.nan)
        lp = -0.5 + 1.5 * arm + 0.3 * np.tanh(block[:, 0] - 1.5) + 0.4 * w[:, 0]
        treated = (rng.uniform(size=n) < 1 / (1 + np.exp(-lp))).astype(float)
        censored = rng.uniform(size=n) < 0.08
        ly = -2.2 + 0.4 * (block[:, 0] - 1.5) - 0.5 * treated + 0.2 * t
        event = (rng.uniform(size=n) < 1 / (1 + np.exp(-ly))).astype(float)
        cols[f"A{t}"] = np.where(live, treated, np.nan)
        stay = live & ~censored
        cols[f"C{t}"] = np.where(live, stay.astype(float), np.nan)
        outcome = np.where(stay, event, np.nan)
        cols[f"Y{t}"] = np.where(~alive & observed, 1.0, outcome)
        observed = observed & ~(live & censored)
        alive = alive & ~(stay & (event == 1))
        arm = treated
    cols["wt"] = rng.uniform(0.3, 2.5, n)
    return pd.DataFrame(cols)


def _columns(widths: tuple[int, ...] = WIDTHS, baseline: int = BASELINE) -> dict[str, Any]:
    nodes = range(1, len(widths) + 1)
    return {
        "outcome": [f"Y{t}" for t in nodes],
        "treatment": [f"A{t}" for t in nodes],
        "baseline": [f"W{j + 1}" for j in range(baseline)],
        "time_varying": [[f"L{t}_{j}" for j in range(widths[t - 1])] for t in nodes],
        "censoring": [f"C{t}" for t in nodes],
    }


#: Always treat, and a known rule that treats at nodes 2 and 3 when the node's first
#: covariate exceeds its mean: per-unit arms.
REGIMENS = {
    "always": 1,
    "rule": DynamicRegimen(
        "rule",
        (1, lambda h: h["L2_0"] > 1.5, lambda h: h["L3_0"] > 1.5),
        rule_kind="known",
    ),
}


def _ltmle(learner: TDTransformer) -> LTMLE:
    return LTMLE(REGIMENS, n_folds=2, horizons=HORIZONS, joint_learner=learner, random_state=7)


class _Captured(Exception):
    pass


@functools.cache
def _panel() -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The witness law's seam inputs."""
    return _capture(_frame())


def _capture(
    frame: pd.DataFrame, estimator: LTMLE | None = None, columns: dict[str, Any] | None = None
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The data, followers, arms, weights and fold assignment the joint path hands the
    learner, captured at the seam."""
    captured: dict[str, Any] = {}

    def capture(data: Any, plans: Any, horizons: Any, *, folds: Any, **_: Any) -> Any:
        captured["data"] = data
        captured["arms"], captured["followers"] = joint_module._plan_inputs(data, plans)
        captured["weights"] = np.asarray(data.weights, dtype=float)
        captured["assignment"] = np.asarray(folds.assignment)
        raise _Captured

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(joint_module, "fit_networks", capture)
        with pytest.raises(_Captured):
            (estimator or _ltmle(TDTransformer())).fit(
                frame, weights="wt", **(columns or _columns())
            )
    return (
        captured["data"],
        captured["followers"],
        captured["arms"],
        captured["weights"],
        captured["assignment"],
    )


def _tokens() -> Any:
    return joint_module.panel_tokens(_panel()[0])


def _fold() -> np.ndarray:
    """Fold 0's training units: not contiguous."""
    assignment = _panel()[4]
    rows = np.flatnonzero(assignment != 0)
    assert np.any(np.diff(rows) > 1)
    return rows


def _force(patch: pytest.MonkeyPatch, budget: str | None) -> None:
    """Set the byte budget so a chunk holds ``FORCED[budget]`` units; ``None`` keeps it."""
    if budget is None:
        return
    tokens = _tokens()
    if budget == "build":
        size = FORCED["build"] * tokens.length * tokens.token_width * 8
    else:
        spec = _fitted(None).spec_
        passes = spec.n_regimens + 1
        activations = (
            passes * spec.n_layers * (8 * spec.d_model + spec.d_ff + spec.n_heads * spec.n_tokens)
        )
        per_unit = spec.n_tokens * (4 * spec.token_width * passes + 4 * activations)
        size = per_unit * FORCED["forward"] + per_unit // 2
    patch.setattr(transformer_module, "_chunk_bytes", lambda: size)


# ---------------------------------------------------------------------------- the pin


@functools.cache
def _pin() -> dict[str, Any]:
    """``panel_tokens`` at the pin on the witness law, as dense arrays."""
    return _pin_of(_panel()[0])


def _pin_of(data: Any) -> dict[str, Any]:
    """``panel_tokens`` at the pin, as dense arrays."""
    scaler = OutcomeScaler.identity()
    n, n_nodes = data.n, data.n_times
    blocks = [data.baseline, *data.time_varying]
    width = max([1, *(block.shape[1] for block in blocks)])
    length = 1 + 4 * n_nodes
    values = np.zeros((n, length, width))
    visible = np.zeros((n, length), dtype=bool)
    baseline = np.nan_to_num(np.asarray(data.baseline, dtype=float))
    values[:, 0, : baseline.shape[1]] = baseline
    visible[:, 0] = True
    uncensored = np.asarray(data.uncensored, dtype=bool)
    if data.event is not None:
        cumulative = np.asarray(data.event, dtype=bool)
        event = cumulative & ~np.concatenate([np.zeros((n, 1), dtype=bool), cumulative[:, :-1]], 1)
    else:
        event = np.zeros((n, n_nodes), dtype=bool)
    at_risk = np.zeros((n, n_nodes), dtype=bool)
    treatment = np.zeros((n, n_nodes))
    for time in range(1, n_nodes + 1):
        entering = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
        at_risk[:, time - 1] = entering
        codes = np.nan_to_num(np.asarray(data.treatment[:, time - 1], dtype=float))
        treatment[:, time - 1] = np.where(entering, codes, 0.0)
        covariates = np.nan_to_num(np.asarray(data.time_varying[time - 1], dtype=float))
        values[:, covariate_position(time), : covariates.shape[1]] = covariates
        values[:, treatment_position(time), 0] = treatment[:, time - 1]
        values[:, censoring_position(time), 0] = uncensored[:, time - 1]
        values[:, outcome_position(time), 0] = event[:, time - 1]
        for position in (
            covariate_position(time),
            treatment_position(time),
            censoring_position(time),
        ):
            visible[:, position] = entering
        visible[:, outcome_position(time)] = entering & uncensored[:, time - 1]
    values = np.where(visible[..., None], values, 0.0)
    if data.is_survival:
        final = np.zeros(n)
    else:
        observed = data.uncensored_through(n_nodes)
        raw = np.nan_to_num(np.asarray(data.outcome, dtype=float))
        final = np.where(observed, np.clip(scaler.scale(raw), 0.0, 1.0), 0.0)
    return {
        "values": values,
        "visible": visible,
        "treatment": treatment,
        "uncensored": uncensored & at_risk,
        "event": event & at_risk & uncensored,
        "at_risk": at_risk,
        "final": final,
    }


def _pin_token_scale(
    values: np.ndarray, visible: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    present = visible[..., None] * weights[:, None, None]
    total = present.sum(axis=0)
    safe = np.where(total > 0.0, total, 1.0)
    centre = (values * present).sum(axis=0) / safe
    spread = np.sqrt((((values - centre[None]) ** 2) * present).sum(axis=0) / safe)
    scale = np.where(spread > 1e-12, spread, 1.0)
    return np.where(total > 0.0, centre, 0.0), scale


def _pin_regimen_values(values: np.ndarray, arms: np.ndarray, n_nodes: int) -> np.ndarray:
    passed = values.copy()
    for time in range(1, n_nodes + 1):
        passed[:, treatment_position(time), 0] = arms[:, time - 1]
        passed[:, censoring_position(time), 0] = 1.0
    return passed


def _pin_standardized(learner: Any, values: np.ndarray, visible: np.ndarray) -> np.ndarray:
    scaled = (values - learner.centre_[None]) / learner.scale_[None]
    return np.where(visible[..., None], scaled, 0.0)


def _pin_fit_tensors(learner: Any, rows: np.ndarray, masks: np.ndarray, arms: np.ndarray) -> Any:
    pin = _pin()
    values, visible = pin["values"][rows], pin["visible"][rows]
    observed = _pin_standardized(learner, values, visible)
    counterfactual = np.stack(
        [
            _pin_standardized(learner, _pin_regimen_values(values, arms[r], NODES), visible)
            for r in range(arms.shape[0])
        ],
        axis=1,
    )
    return (
        torch.as_tensor(observed, dtype=torch.float32),
        torch.as_tensor(counterfactual, dtype=torch.float32),
        torch.as_tensor(attention_mask(visible), dtype=torch.bool),
        torch.as_tensor(np.transpose(masks, (1, 0, 2)), dtype=torch.bool),
        torch.as_tensor(pin["at_risk"][rows], dtype=torch.bool),
        torch.as_tensor(pin["treatment"][rows], dtype=torch.float32),
        torch.as_tensor(1.0 - pin["uncensored"][rows], dtype=torch.float32),
        torch.as_tensor(pin["event"][rows], dtype=torch.float32),
        torch.as_tensor(pin["final"][rows], dtype=torch.float32),
    )


def _pin_heads(
    learner: Any, rows: np.ndarray, arms: np.ndarray | None, size: int
) -> list[np.ndarray]:
    """``predict_heads`` at the pin with ``predict_batch_size=size``: per network, the
    standardized inputs of ``size`` units per forward pass, then the members' ``np.mean``.

    torch's kernels need not give a unit the same bits in batches of different sizes, so the
    chunked path is compared with the pin at the same chunk size: the pin's own default chunk
    of 4096 when the byte budget allows it, and the forced chunk otherwise."""
    pin = _pin()
    values, visible = pin["values"][rows], pin["visible"][rows]
    if arms is not None:
        values = _pin_regimen_values(values, arms, NODES)
    types_, nodes = token_layout(NODES)
    everyone = []
    for network in [learner, *learner.members_]:
        parts = []
        for start in range(0, len(rows), size):
            part = slice(start, start + size)
            batch = transformer_module.TokenBatch(
                torch.as_tensor(
                    _pin_standardized(network, values[part], visible[part]), dtype=torch.float32
                ),
                torch.as_tensor(types_),
                torch.as_tensor(nodes),
                torch.as_tensor(attention_mask(visible[part]), dtype=torch.bool),
            )
            with torch.no_grad():
                heads = module_heads(network._fitted_module(), batch)
            parts.append([heads.q, heads.treatment, heads.censoring])
        everyone.append(
            [np.concatenate([p[k].double().numpy() for p in parts], axis=0) for k in range(3)]
        )
    return [np.mean([h[k] for h in everyone], axis=0) for k in range(3)]


# ---------------------------------------------------------------------------- fits


@functools.cache
def _fitted(budget: str | None) -> TDTransformer:
    """Three networks fitted on fold 0's training units at a budget (halving two is exact,
    so a mean over two cannot tell the association of the ensemble mean)."""
    _, followers, arms, weights, _ = _panel()
    rows = _fold()
    learner = TDTransformer(**SMALL, n_networks=3, random_state=3)
    with pytest.MonkeyPatch.context() as patch:
        if budget is not None:
            _force(patch, budget)
        return learner.fit_panel(
            _tokens(), followers[:, rows], arms[:, rows], HORIZONS, weights[rows], rows=rows
        )


def _held_out() -> np.ndarray:
    return np.flatnonzero(_panel()[4] == 0)


# ---------------------------------------------------------------------------- witnesses


def _tokens_match() -> bool:
    tokens, pin = _tokens(), _pin()
    rows = _fold()
    arms = _panel()[2]
    checks = [np.array_equal(tokens.padded(), pin["values"])]
    checks.append(np.array_equal(tokens.padded(rows), pin["values"][rows]))
    for r in range(arms.shape[0]):
        reference = _pin_regimen_values(pin["values"], arms[r], NODES)
        checks.append(np.array_equal(tokens.padded(rows, arm=arms[r][rows]), reference[rows]))
        checks.append(np.array_equal(transformer_module.regimen_values(tokens, arms[r]), reference))
    for name in ("visible", "treatment", "uncensored", "event", "at_risk", "final"):
        checks.append(np.array_equal(getattr(tokens, name), pin[name]))
    return all(checks)


def _scale_matches() -> bool:
    tokens, pin = _tokens(), _pin()
    rows, weights = _fold(), _panel()[3]
    centre, scale = transformer_module._token_scale(tokens, weights[rows], rows)
    reference = _pin_token_scale(pin["values"][rows], pin["visible"][rows], weights[rows])
    return np.array_equal(centre, reference[0]) and np.array_equal(scale, reference[1])


def _batches_match() -> bool:
    _, followers, arms, weights, _ = _panel()
    tokens, rows = _tokens(), _fold()
    learner = TDTransformer(**SMALL)
    reference = _pin()
    learner.centre_, learner.scale_ = _pin_token_scale(
        reference["values"][rows], reference["visible"][rows], weights[rows]
    )
    batch = learner._fit_batches(torch, tokens, rows, followers[:, rows], arms[:, rows])
    pinned = _pin_fit_tensors(learner, rows, followers[:, rows], arms[:, rows])
    order = np.random.default_rng(0).permutation(len(rows))[:41]
    got = batch(order)
    return all(
        g.dtype == p.dtype and torch.equal(g, p[order]) for g, p in zip(got, pinned, strict=True)
    )


def _predictions_match(budget: str | None) -> bool:
    """``predict_panel`` at a budget equals the pin's full-array heads, at the read positions."""
    learner = _fitted(None)
    tokens, arms, test = _tokens(), _panel()[2], _held_out()
    with pytest.MonkeyPatch.context() as patch:
        _force(patch, budget)
        got = learner.predict_panel(tokens, arms[:, test], HORIZONS, rows=test)
        size = learner._predict_rows()
    assert size == FORCED["forward"] if budget else size >= len(test)
    times = range(1, NODES + 1)
    c_at = [censoring_position(t) for t in times]
    l_at = [covariate_position(t) for t in times]
    a_at = [treatment_position(t) for t in times]
    sigmoid = transformer_module._sigmoid
    q, treatment, censoring = _pin_heads(learner, test, None, size)
    checks = [
        np.array_equal(got.q_observed, sigmoid(np.transpose(q[:, c_at], (2, 3, 0, 1)))),
        np.array_equal(got.treatment, sigmoid(treatment[:, l_at])),
        np.array_equal(got.censoring, sigmoid(censoring[:, a_at])),
    ]
    for r in range(arms.shape[0]):
        q, treatment, censoring = _pin_heads(learner, test, arms[r][test], size)
        checks.append(
            np.array_equal(got.q_regimen[r], sigmoid(np.transpose(q[:, c_at, r], (2, 0, 1))))
        )
        checks.append(np.array_equal(got.treatment_regimen[r], sigmoid(treatment[:, l_at])))
        checks.append(np.array_equal(got.censoring_regimen[r], sigmoid(censoring[:, a_at])))
    return all(checks)


# ---------------------------------------------------------------------------- tests


def test_the_law_reaches_every_case_the_witness_needs() -> None:
    data, followers, arms, weights, _ = _panel()
    tokens = _tokens()
    assert data.baseline.flags.f_contiguous and not data.baseline.flags.c_contiguous
    assert [block.shape[1] for block in tokens.covariates] == [3, 1, 2]
    assert len(np.unique(weights)) == data.n
    assert not tokens.uncensored[tokens.at_risk].all()  # censoring
    rule = arms[1][tokens.at_risk[:, 1], 1]
    assert 0.0 < rule.mean() < 1.0  # per-unit arms
    centre, _ = transformer_module._token_scale(tokens, weights)
    assert np.all(np.abs(centre[covariate_position(1)]) > 0.5)  # nonzero centres
    assert followers.any(axis=(1, 2)).all()
    assert len(_fold()) % FORCED["build"] == 1  # a last build chunk of one unit
    assert len(_held_out()) % FORCED["forward"] == 1  # a last forward chunk of one unit


@pytest.mark.parametrize("budget", [None, "build"])
def test_compact_tokens_build_the_pins_padded_values(
    monkeypatch: pytest.MonkeyPatch, budget: str | None
) -> None:
    _force(monkeypatch, budget)
    assert _tokens_match()


@pytest.mark.parametrize("budget", [None, "build"])
def test_the_carried_weighted_scale_is_the_pins(
    monkeypatch: pytest.MonkeyPatch, budget: str | None
) -> None:
    _force(monkeypatch, budget)
    rows = transformer_module._build_rows(_tokens())
    assert rows == FORCED["build"] if budget else rows > N
    assert _scale_matches()


@pytest.mark.parametrize("budget", [None, "build"])
def test_training_batches_are_rows_of_the_pins_full_tensors(
    monkeypatch: pytest.MonkeyPatch, budget: str | None
) -> None:
    _force(monkeypatch, budget)
    assert _batches_match()


@pytest.mark.parametrize("budget", [None, "forward"])
def test_ensemble_predictions_are_the_pins_full_array_heads(budget: str | None) -> None:
    assert _predictions_match(budget)


def test_rows_predict_what_a_gathered_fold_copy_predicts() -> None:
    learner = _fitted(None)
    tokens, arms, test = _tokens(), _panel()[2], _held_out()
    by_rows = learner.predict_panel(tokens, arms[:, test], HORIZONS, rows=test)
    gathered = learner.predict_panel(tokens.subset(test), arms[:, test], HORIZONS)
    for name in vars(by_rows):
        assert np.array_equal(getattr(by_rows, name), getattr(gathered, name)), name


@pytest.mark.parametrize("budget", ["build", "forward"])
def test_a_fit_does_not_depend_on_the_budget(budget: str) -> None:
    default, forced = _fitted(None), _fitted(budget)
    for left, right in zip([default, *default.members_], [forced, *forced.members_], strict=True):
        assert left.state_.keys() == right.state_.keys()
        assert all(np.array_equal(left.state_[k], right.state_[k]) for k in left.state_)
        assert np.array_equal(left.centre_, right.centre_)
        assert np.array_equal(left.scale_, right.scale_)
        assert (left.n_epochs_, left.best_epoch_) == (right.n_epochs_, right.best_epoch_)
        assert left.training_record == right.training_record


def test_an_ltmle_fit_does_not_depend_on_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    frame, learner = _frame(), TDTransformer(**SMALL, n_networks=2, random_state=0)
    default = _ltmle(learner).fit(frame, weights="wt", **_columns())
    _force(monkeypatch, "build")
    forced = _ltmle(learner).fit(frame, weights="wt", **_columns())
    assert default.estimates.keys() == forced.estimates.keys()
    for name, estimate in default.estimates.items():
        assert estimate.psi == forced.estimates[name].psi, name
        assert estimate.variance == forced.estimates[name].variance, name


def test_a_fitted_learner_holds_no_panel() -> None:
    """The pickle of a fitted learner does not grow with the panel's size."""
    sizes = []
    for n in (500, 2000):
        data, followers, arms, _, _ = _capture(_frame(n, seed=5))
        tokens = joint_module.panel_tokens(data)
        learner = TDTransformer(**SMALL, patience=10, random_state=0)
        fitted = learner.fit_panel(tokens, followers, arms, HORIZONS)
        sizes.append(len(pickle.dumps(fitted)))
    assert abs(sizes[1] - sizes[0]) < 1024


# ---------------------------------------------------------------------------- mutations


#: Block shapes the main law does not reach: (covariate widths per node, baseline width).
EDGE_SHAPES = [((0,), 2), ((1,), 1), ((0, 2), 2), ((1, 1), 1), ((1, 0, 1), 1)]


@pytest.mark.parametrize(("widths", "baseline"), EDGE_SHAPES)
def test_edge_shapes_build_the_pins_tokens_and_scale(
    widths: tuple[int, ...], baseline: int
) -> None:
    """One node, one-column and empty blocks, and one regimen: the compact tokens, their
    regimen substitution and the carried scale equal the pin's dense arrays."""
    nodes = len(widths)
    estimator = LTMLE(
        {"always": 1}, n_folds=2, horizons=(nodes,), joint_learner=TDTransformer(), random_state=7
    )
    frame = _frame(120, widths=widths, baseline=baseline)
    data, _, arms, weights, assignment = _capture(frame, estimator, _columns(widths, baseline))
    tokens, pin = joint_module.panel_tokens(data), _pin_of(data)
    rows = np.flatnonzero(assignment != 0)
    assert np.array_equal(tokens.padded(), pin["values"])
    reference = _pin_regimen_values(pin["values"], arms[0], nodes)
    assert np.array_equal(tokens.padded(rows, arm=arms[0][rows]), reference[rows])
    centre, scale = transformer_module._token_scale(tokens, weights[rows], rows)
    expected = _pin_token_scale(pin["values"][rows], pin["visible"][rows], weights[rows])
    assert np.array_equal(centre, expected[0]) and np.array_equal(scale, expected[1])


def test_a_single_regimen_fit_does_not_depend_on_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one regimen and an empty block, one-unit build and forward chunks give the fit one
    chunk gives."""
    widths, baseline = (1, 0, 1), 1
    frame, columns = _frame(120, widths=widths, baseline=baseline), _columns(widths, baseline)
    learner = TDTransformer(**SMALL, random_state=0)

    def fit() -> Any:
        return LTMLE(
            {"always": 1}, n_folds=2, horizons=(3,), joint_learner=learner, random_state=7
        ).fit(frame, weights="wt", **columns)

    default = fit()
    monkeypatch.setattr(transformer_module, "_chunk_bytes", lambda: 1)
    forced = fit()
    assert default.estimates.keys() == forced.estimates.keys()
    for name, estimate in default.estimates.items():
        assert estimate.psi == forced.estimates[name].psi, name
        assert estimate.variance == forced.estimates[name].variance, name


def _wrap_padded(patch: pytest.MonkeyPatch, mutate: Any) -> None:
    original = transformer_module.PanelTokens.padded

    def padded(self: Any, rows: Any = None, *, arm: Any = None, scale: Any = None, out: Any = None):
        values = original(self, rows, arm=arm, scale=scale, out=out)
        return mutate(original, self, rows, arm, scale, values)

    patch.setattr(transformer_module.PanelTokens, "padded", padded)


def _shift_block(original: Any, tokens: Any, rows: Any, arm: Any, scale: Any, values: Any) -> Any:
    position = covariate_position(1)
    values[:, position] = np.roll(values[:, position], 1, axis=-1)
    return values


def _drop_substitution(column: str) -> Any:
    def mutate(original: Any, tokens: Any, rows: Any, arm: Any, scale: Any, values: Any) -> Any:
        if arm is None:
            return values
        plain = original(tokens, rows, scale=scale)
        offset = 0 if column == "treatment" else 1
        at = [treatment_position(t) + offset for t in range(1, tokens.n_nodes + 1)]
        values[:, at, 0] = plain[:, at, 0]
        return values

    return mutate


def _mask_first(original: Any, tokens: Any, rows: Any, arm: Any, scale: Any, values: Any) -> Any:
    if scale is None:
        return values
    raw = original(tokens, rows, arm=arm)
    return (raw - scale[0][None]) / scale[1][None]


def _chunk_sum(total: Any, work: Any, size: int) -> Any:
    """Sum the chunk on its own, then add it: a different association."""
    chunk = work[1 : size + 1].sum(axis=0)
    return np.asarray(chunk if total is None else total + chunk)


def _drop_last_row(total: Any, work: Any, size: int) -> Any:
    partial = size < work.shape[0] - 1
    return _ORIGINAL_CARRY(total, work, size - 1 if partial else size)


_ORIGINAL_CARRY = transformer_module._carry


def _divided_mean(
    self: Any,
    torch_: Any,
    tokens: Any,
    rows: Any,
    arms: Any,
    buffer: Any,
    *,
    hidden: bool = False,
) -> tuple[Any, ...]:
    networks = [self, *getattr(self, "members_", ())]
    total: list[Any] = []
    for network in networks:
        batch = network._chunk_input(torch_, tokens, rows, arms, buffer)
        heads = module_heads(network._fitted_module(), batch)
        values = [h.double().numpy() / len(networks) for h in (heads.q, heads.treatment)]
        values.append(heads.censoring.double().numpy() / len(networks))
        total = values if not total else [a + v for a, v in zip(total, values, strict=True)]
    return (*total, None)


class TestMutations:
    """Each check fails when the component it witnesses is wrong."""

    def test_a_shifted_block_offset_breaks_the_token_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _wrap_padded(monkeypatch, _shift_block)
        assert not _tokens_match()

    @pytest.mark.parametrize("column", ["treatment", "censoring"])
    def test_a_dropped_substitution_breaks_the_token_and_prediction_checks(
        self, monkeypatch: pytest.MonkeyPatch, column: str
    ) -> None:
        _wrap_padded(monkeypatch, _drop_substitution(column))
        assert not _tokens_match()
        assert not _predictions_match(None)

    def test_masking_before_standardizing_breaks_the_batch_and_prediction_checks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _wrap_padded(monkeypatch, _mask_first)
        assert not _batches_match()
        assert not _predictions_match(None)

    def test_a_chunk_wise_sum_breaks_the_scale_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _force(monkeypatch, "build")
        assert _scale_matches()
        monkeypatch.setattr(transformer_module, "_carry", _chunk_sum)
        assert not _scale_matches()

    def test_dropping_the_last_partial_chunks_row_breaks_the_scale_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _force(monkeypatch, "build")
        monkeypatch.setattr(transformer_module, "_carry", _drop_last_row)
        assert not _scale_matches()

    def test_dividing_each_member_before_summing_breaks_the_prediction_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(TDTransformer, "_chunk_heads", _divided_mean)
        assert not _predictions_match(None)
