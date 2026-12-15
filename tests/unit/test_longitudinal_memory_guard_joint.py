"""The memory guard's joint-learner phase (Deep LTMLE, X167-F1).

An ``LTMLE`` with a ``joint_learner`` fits one network per fold on the whole panel before the
recursion. Before X167-F1 the guard did not read that phase at all and admitted joint fits whose
resident peak ran to many times its prediction. These tests hold:

- the installed joint literals against the joint calibration records, a refit of them, and the
  reference;
- that every record reads at least its floor and, where the reading bounds it, at most
  :data:`FACTOR`;
- the parameter count against the network it counts;
- a traced fit whose token arrays the computed part covers;
- the mutation that drops the joint terms, which reads under the resident peaks;
- the in-range predicate, the preview, and the refusal of a joint fit, whose stated figure holds
  the joint phase (without it the figure falls back to the bare panel's).
"""

from __future__ import annotations

import gc
import itertools
import re
import tracemalloc
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from cleverly.longitudinal import LTMLE, _memory_guard
from cleverly.longitudinal._memory_guard import LongitudinalMemoryError
from tests.diagnostics.x106_j2d_memory import generate

torch = pytest.importorskip("torch")

from cleverly.learners.torch import TDTransformer  # noqa: E402
from cleverly.learners.torch._transformer_module import TDTransformerModule  # noqa: E402
from cleverly.learners.torch.transformer import JointSpec  # noqa: E402
from tests.unit.test_joint_panel_chunks import REGIMENS, SMALL, _columns, _frame  # noqa: E402

REFERENCE = Path(__file__).parents[2] / "docs" / "technical-reference" / "longitudinal-tmle.md"


def _floor(row: dict[str, Any]) -> float:
    """A margined prediction's floor over its reading: the margin over a traced peak (the
    unmargined count covers every traced byte), 1.10 over a resident one (plan A6 rule 1)."""
    traced = row["kind"] == "traced"
    return _memory_guard.MARGIN if traced else _memory_guard.LEARNER_RESIDENT_FLOOR


# ------------------------------------------------------------------ the records


def test_the_installed_joint_literals_are_the_joint_records() -> None:
    assert generate.joint_constants() == _memory_guard.JOINT
    assert generate.joint_range() == _memory_guard.JOINT_RANGE
    assert min(_memory_guard.JOINT.values()) > 0.0


def test_the_joint_constants_are_the_linear_program_on_the_records() -> None:
    assert generate.joint_fit() == generate.joint_constants()


def test_the_reference_carries_the_joint_table() -> None:
    assert generate.joint_table() in REFERENCE.read_text()


def test_the_reference_quotes_the_joint_readings() -> None:
    text = " ".join(REFERENCE.read_text().split())
    missing = [phrase for phrase in generate.joint_phrases() if phrase not in text]
    assert not missing, missing


def _between(row: dict[str, Any]) -> None:
    counts = generate.joint_counts(row)
    phase = _memory_guard.MARGIN * _memory_guard.joint_bytes(counts) / row["joint"]
    whole = _memory_guard.predicted_bytes(counts) / row["whole"]
    floor = _floor(row) - 1e-9
    assert phase >= floor and whole >= floor, (row["cell"], phase, whole)
    if generate.joint_ceiling(row):
        assert phase <= _memory_guard.FACTOR, (row["cell"], phase)
        assert whole <= _memory_guard.FACTOR, (row["cell"], whole)


def _worker_shares(rows: list[dict[str, Any]]) -> None:
    rows = [row for row in rows if row.get("per_worker") is not None]
    assert rows
    c = _memory_guard.JOINT
    for row in rows:
        counts = generate.joint_counts(row)
        _, _, worker, batch, stored = _memory_guard._joint_parts(counts)
        one = worker + c["activation"] * batch + c["residual"] * stored
        share = _memory_guard.WORKER_BYTES + c["torch_worker"] + one
        floor = _memory_guard.LEARNER_RESIDENT_FLOOR * row["per_worker"]
        assert _memory_guard.MARGIN * share >= floor - 1.0, row["cell"]


def test_every_joint_cell_reads_between_its_floor_and_the_factor() -> None:
    """The joint phase and the whole call, each over its own reading."""
    for row in generate.joint_cells():
        _between(row)


def test_each_worker_share_reads_at_least_the_resident_floor() -> None:
    _worker_shares(generate.joint_cells())


#: The replacement cells that missed their joint-phase floors after the refit (plan A7): both
#: twins of the small network and the default network's resident cell, each at 100,000 units
#: and 400 covariates.
MISSED = {
    "held-n100000-p400-T5-R2-tiny-rss",
    "held-n100000-p400-T5-R2-tiny-traced",
    "held-n100000-p400-T5-R2-default-rss",
}


def test_every_held_out_cell_reads_between_its_floor_and_the_factor() -> None:
    """Plan A6 rules 1 and 2 on the held-out run, joined or not (rule 4 reads every held-out
    cell again after the refit), with the worker share of the four-worker cells; the cells
    that missed after the refit are pinned by the next test instead."""
    rows = generate.held_cells()
    assert len(rows) == 39 and sum(row["joined"] for row in rows) == 6
    assert {row["cell"] for row in rows if row["missed"]} == MISSED
    kept = [row for row in rows if not row["missed"]]
    for row in kept:
        _between(row)
    _worker_shares(kept)


def test_the_missed_cells_read_under_a_floor_and_outside_the_range() -> None:
    """Plan A7: a miss after the refit is A6's second miss. The record stays a miss (it reads
    under its floor at the installed constants, so the pin cannot go stale silently), and the
    range no longer covers its unit count."""
    for row in generate.held_cells():
        if not row["missed"]:
            continue
        with pytest.raises(AssertionError):
            _between(row)
        reason = _memory_guard.outside_range(generate.joint_counts(row))
        assert reason is not None and "100,000 units" in reason, row["cell"]


def test_after_the_second_miss_the_range_is_the_calibration_box() -> None:
    """A6 rule 4 and A7: no held-out cell extends the range, so it is the calibration cells'
    box (2,000 to 30,000 units, ten folds), and the joined 300,000-unit cell lies outside it."""
    rows = {row["cell"]: row for row in generate.held_cells()}
    assert not any(row["extends"] for row in rows.values())
    assert _memory_guard.JOINT_RANGE["n"] == (2000, 30000)
    assert _memory_guard.JOINT_RANGE["folds"] == (10, 10)
    joined = rows["held-n300000-p100-T5-R2-tiny-rss"]
    assert joined["joined"]
    reason = _memory_guard.outside_range(generate.joint_counts(joined))
    assert reason is not None and "300,000 units" in reason


def test_dropping_the_joint_terms_reads_under_the_resident_peaks() -> None:
    """The mutation control: without the joint terms the guard's estimate before the margin
    falls short of most resident peaks, and of every one-worker peak below 30,000 units."""
    short = []
    for row in generate.joint_cells():
        if row["kind"] == "traced":
            continue
        counts = generate.joint_counts(row)
        bare = _memory_guard.predicted_bytes(replace(counts, joint=None)) / _memory_guard.MARGIN
        if counts.n < 30_000 and counts.jobs == 1:
            assert bare < row["whole"], row["cell"]
        short.append(bare < row["whole"])
    assert sum(short) > len(short) / 2


# ------------------------------------------------------------------ the counted network


def test_the_parameter_count_is_the_network_s() -> None:
    for width, nodes, regimens, horizons, d_model, layers in itertools.product(
        (3, 17), (2, 5), (1, 3), (1, 2), (8, 32), (1, 2)
    ):
        tokens = 1 + 4 * nodes
        heads, d_ff = (2, 16) if d_model == 8 else (4, 64)
        spec = JointSpec(
            token_width=width,
            n_tokens=tokens,
            n_nodes=nodes,
            n_regimens=regimens,
            n_horizons=horizons,
            d_model=d_model,
            n_heads=heads,
            n_layers=layers,
            d_ff=d_ff,
        )
        module = TDTransformerModule(spec, torch.Generator().manual_seed(0))
        counted = _memory_guard.joint_parameters(
            width, d_model, nodes, layers, d_ff, regimens * horizons
        )
        assert counted == sum(p.numel() for p in module.parameters())


# ------------------------------------------------------------------ a traced fit


def _joint_fit(monkeypatch: pytest.MonkeyPatch, n: int, **kwargs: Any) -> Any:
    seen: dict[str, Any] = {}
    checked = _memory_guard.check_fit

    def spy(estimator: Any, data: Any, **kw: Any) -> Any:
        seen["p"] = checked(estimator, data, **kw)
        return seen["p"]

    monkeypatch.setattr(_memory_guard, "check_fit", spy)
    learner = TDTransformer(**{**SMALL, "max_epochs": 2})
    estimator = LTMLE(
        REGIMENS, n_folds=2, horizons=(3,), joint_learner=learner, random_state=7, **kwargs
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(_frame(n), weights="wt", **_columns())
    return seen["p"]


def test_the_computed_part_covers_a_traced_joint_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """At 2,000 units the joint phase's Python-allocated peak (the token arrays, the panel and
    the predictions) sits under the phase's computed part alone, PyTorch's constants left out;
    the recursion's estimate without the joint terms reads under it before the margin."""
    _joint_fit(monkeypatch, 2000)  # warm: imports and torch's first-call buffers
    gc.collect()
    tracemalloc.start()
    try:
        prediction = _joint_fit(monkeypatch, 2000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    counts = prediction.counts
    computed = _memory_guard.joint_bytes(
        counts, {**_memory_guard.JOINT, "torch": 0.0, "torch_worker": 0.0}
    )
    assert computed >= peak
    assert prediction.predicted >= _memory_guard.MARGIN * peak
    bare = _memory_guard.predict(replace(counts, joint=None)).predicted / _memory_guard.MARGIN
    assert bare < computed


# ------------------------------------------------------------------ range, preview, refusal


def _counts(**changes: Any) -> Any:
    row = next(r for r in generate.joint_cells() if r["cell"].endswith("j1-rss"))
    return replace(generate.joint_counts(row), **changes)


def test_a_calibrated_joint_fit_is_in_range() -> None:
    """The whole-call readings cover every calibration record, so none gets extrapolation text
    (a held-out cell that joined the fit may lie outside: it never widens the range)."""
    for row in generate.joint_cells():
        if row.get("joined"):
            continue
        assert _memory_guard.outside_range(generate.joint_counts(row)) is None, row["cell"]


@pytest.mark.parametrize(
    "changes", [{"learned_nodes": 1}, {"levels": 3}, {"msm": True}, {"joint": None}]
)
def test_the_family_box_applies_off_the_joint_setup(changes: dict[str, Any]) -> None:
    """Off the setup the joint cells measured, the recursion family's own box applies again."""
    reason = _memory_guard.outside_range(_counts(**changes))
    assert reason is not None and "410 design columns" in reason


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"n": 1000}, "1,000 units"),
        ({"bootstrap": 20}, "with the joint learner"),
        ({"horizons": (3, 5)}, "with the joint learner"),
    ],
)
def test_a_joint_fit_past_the_joint_box_is_named(changes: dict[str, Any], named: str) -> None:
    reason = _memory_guard.outside_range(_counts(**changes))
    assert reason is not None and named in reason


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"batch_size": 4096}, "batch_size=4,096"),
        ({"d_ff": 2048}, "d_ff=2048"),
        ({"heads": 8}, "8 attention heads"),
        ({"stack": True}, "a stacked initial fit"),
    ],
)
def test_a_joint_field_past_the_box_is_named(changes: dict[str, Any], named: str) -> None:
    wide = _counts(joint=replace(_counts().joint, **changes))
    reason = _memory_guard.outside_range(wide)
    assert reason is not None and f"{named} with the joint learner" in reason


@pytest.mark.parametrize("initial", ["network", "stack"])
def test_the_guard_reads_the_initial_fit(monkeypatch: pytest.MonkeyPatch, initial: str) -> None:
    """The estimator's ``joint_initial`` reaches the joint counts (the stacked initial fit was
    not calibrated, so it must not read as covered)."""
    seen: dict[str, Any] = {}
    counted = _memory_guard.joint_counts

    class _Stop(Exception):
        pass

    def spy(*args: Any, **kw: Any) -> Any:
        seen["counts"] = counted(*args, **kw)
        raise _Stop

    monkeypatch.setattr(_memory_guard, "joint_counts", spy)
    estimator = LTMLE(
        REGIMENS,
        n_folds=2,
        horizons=(3,),
        joint_learner=TDTransformer(**SMALL),
        joint_initial=initial,
    )
    with pytest.raises(_Stop), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(_frame(200), weights="wt", **_columns())
    assert seen["counts"].stack is (initial == "stack")


def test_a_fold_count_off_the_calibration_is_named() -> None:
    reason = _memory_guard.outside_range(_counts(folds=20))
    assert reason is not None and "20 folds with the joint learner" in reason


def test_the_preview_names_the_joint_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    prediction = _joint_fit(monkeypatch, 300)
    assert prediction.joint >= prediction.recursion > 0
    note = _memory_guard.preview_note(prediction)
    assert "the joint learner" in note


def test_the_refusal_names_the_joint_learner() -> None:
    learner = TDTransformer(**SMALL)
    estimator = LTMLE(REGIMENS, n_folds=2, horizons=(3,), joint_learner=learner, max_memory_bytes=1)
    with pytest.raises(LongitudinalMemoryError) as raised, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(_frame(300), weights="wt", **_columns())
    message = str(raised.value)
    assert "the joint learner" in message
    # The stated figure holds the joint phase: without it, it falls back to the bare panel's
    # tens of MiB, under the margined PyTorch intercept alone.
    stated = re.search(r"about [\d.]+ [KMG]iB \(([\d,]+) bytes\)", message)
    assert stated is not None
    figure = int(stated.group(1).replace(",", ""))
    assert figure >= _memory_guard.MARGIN * _memory_guard.JOINT["torch"]
