"""A blip result keeps its node fits without their sub-panels (X137 part 3, X165-F11).

Each node's sub-panel holds that node's full-history design as its baseline, so a fit that
kept every node's panel would hold about one design per node.  The node loop drops a node's
panel before the next node fits, and the result's :class:`~cleverly.longitudinal.blip.NodeFits`
rebuilds a panel, bit for bit, when a fit is read.
"""

from __future__ import annotations

import gc
import types
import warnings
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cleverly
from cleverly.learners import GLM
from cleverly.longitudinal import BlipProjection, BlipProjectionResult, LongitudinalData
from cleverly.longitudinal.blip import NodeFits

NODES = 3
COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": [f"A{s}" for s in range(1, NODES + 1)],
    "baseline": ["W"],
    "time_varying": [[f"L{s}"] for s in range(1, NODES + 1)],
}


def _frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {"W": rng.standard_normal(n)}
    previous = np.zeros(n)
    for s in range(1, NODES + 1):
        columns[f"L{s}"] = rng.standard_normal(n) + 0.3 * previous
        columns[f"A{s}"] = rng.binomial(1, 1 / (1 + np.exp(-0.5 * columns[f"L{s}"]))).astype(float)
        previous = columns[f"A{s}"]
    columns["Y"] = rng.binomial(1, 1 / (1 + np.exp(-(columns["W"] + previous - 0.5)))).astype(float)
    return pd.DataFrame(columns)


def _blip(**settings: Any) -> BlipProjection:
    return BlipProjection(
        **{
            "outcome_learner": GLM(family="binomial"),
            "treatment_learner": GLM(family="binomial"),
            "n_folds": 2,
            "random_state": 0,
            **settings,
        }
    )


def _fit(**settings: Any) -> BlipProjectionResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _blip(**settings).fit(_frame(), **COLUMNS)


@pytest.fixture(scope="module")
def result() -> BlipProjectionResult:
    return _fit()


def _filled(cell: Any) -> bool:
    """Whether a closure cell holds a value (an unassigned one raises on read)."""
    try:
        _ = cell.cell_contents
    except ValueError:
        return False
    return True


def _arrays(root: Any) -> list[np.ndarray]:
    """Every ndarray that ``root`` holds, by ``gc.get_referents``.

    The walk stops at a module, and reads a function's closure and defaults but not its
    globals: through those it would reach every module, and with them any array another
    test left alive in the process, which the result does not hold.
    """
    seen: set[int] = set()
    found: list[np.ndarray] = []
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in seen or isinstance(item, type | types.ModuleType):
            continue
        seen.add(id(item))
        if isinstance(item, types.FunctionType):
            stack.extend(cell.cell_contents for cell in item.__closure__ or () if _filled(cell))
            stack.extend((*(item.__defaults__ or ()), *(item.__kwdefaults__ or {}).values()))
            continue
        if isinstance(item, np.ndarray):
            found.append(item)
            if item.base is not None:
                stack.append(item.base)
            continue
        if isinstance(item, weakref.ref | weakref.WeakValueDictionary):
            continue
        stack.extend(gc.get_referents(item))
    return found


def test_only_one_node_panel_is_alive_while_a_node_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """When node ``k + 1`` fits, node ``k``'s sub-panel baseline has been freed."""
    original = BlipProjection._fit_node
    held: list[tuple[int, weakref.ref[np.ndarray]]] = []
    checked: list[int] = []

    def fit_node(self: BlipProjection, prepared: LongitudinalData, node: Any, *a: Any) -> Any:
        gc.collect()
        for time, baseline in held:
            assert baseline() is None, f"node {time}'s sub-panel is alive at node {node.time}"
            checked.append(time)
        fit = original(self, prepared, node, *a)
        held.append((node.time, weakref.ref(fit.data.baseline)))
        return fit

    monkeypatch.setattr(BlipProjection, "_fit_node", fit_node)
    _fit()
    # Node 2 checks node 1's panel, node 3 checks nodes 1 and 2.
    assert checked == [1, 1, 2]


def test_the_result_holds_no_node_history_design(result: BlipProjectionResult) -> None:
    """No array of a node's ``n_k x width`` history design is reachable from the result."""
    data = result.data
    shapes = {
        (int(rows.sum()), data.history_width(time, include_current=False))
        for time in range(2, NODES + 1)
        for rows in [data.uncensored_through(time - 1) & data.event_free_through(time - 1)]
    }
    shapes |= {(result.node_fits[k].data.baseline.shape) for k in range(1, NODES)}
    gc.collect()
    found = {array.shape for array in _arrays(result)}
    assert not found & shapes, found & shapes


def test_node_fits_is_a_sequence(result: BlipProjectionResult) -> None:
    fits = result._node_fits
    assert isinstance(fits, NodeFits)
    assert len(fits) == NODES
    assert len(list(fits)) == NODES
    assert [fit.data.n_times for fit in fits] == [NODES - k for k in range(NODES)]
    assert fits[-1].data.n_times == 1
    assert len(fits[1:]) == NODES - 1
    with pytest.raises(IndexError):
        fits[NODES]


def test_a_held_fit_is_not_rebuilt_and_a_released_one_is(result: BlipProjectionResult) -> None:
    fits = result._node_fits
    held = fits[1]
    assert fits[1] is held
    panel = weakref.ref(held.data)
    del held
    gc.collect()
    assert panel() is None
    assert fits[1].data is not None


@pytest.mark.parametrize("k", range(NODES))
def test_a_rebuilt_fit_is_the_node_fit(result: BlipProjectionResult, k: int) -> None:
    fit = result._node_fits[k]
    slim = result._node_fits.slim[k]
    assert slim.data is None
    assert fit.assessment_cache is slim.assessment_cache
    sub, _ = result.data.from_node(result.config.nodes[k].time)
    assert fit.data.baseline.tobytes() == sub.baseline.tobytes()
    assert fit.data.baseline_names == sub.baseline_names
    assert fit.estimates == slim.estimates


def test_a_saved_result_rebuilds_its_node_fits(
    result: BlipProjectionResult, tmp_path: Path
) -> None:
    path = tmp_path / "blip.pkl"
    result.save(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = cleverly.load(path)
    for k in range(NODES):
        assert loaded._node_fits.slim[k].data is None
        rebuilt = loaded.node_fits[k].data.baseline
        assert rebuilt.tobytes() == result.node_fits[k].data.baseline.tobytes()


def test_an_in_sample_history_check_rebuilds_no_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    """The history check's in-sample refusal reads the fold count off the slim fits."""
    from cleverly.validation import _learner_families

    fitted = _fit(n_folds=1)
    calls: list[int] = []
    original = LongitudinalData.from_node

    def counting(self: LongitudinalData, time: int) -> Any:
        calls.append(time)
        return original(self, time)

    monkeypatch.setattr(LongitudinalData, "from_node", counting)
    check = _learner_families.blip_history_check(
        fitted, 0, False, basis=None, measured="", would_show="", cannot_show=""
    )
    assert check.status == "refused"
    assert calls == []


def _count_rebuilds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = LongitudinalData.from_node

    def counting(self: LongitudinalData, time: int) -> Any:
        calls.append(time)
        return original(self, time)

    monkeypatch.setattr(LongitudinalData, "from_node", counting)
    return calls


def test_the_score_report_rebuilds_no_panel(
    result: BlipProjectionResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The score report reads the working-model fits alone, off the slim node fits."""
    calls = _count_rebuilds(monkeypatch)
    result.score_report()
    assert calls == []


def test_assess_rebuilds_no_more_panels_than_its_readers_need(
    result: BlipProjectionResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``assess()`` rebuilds a sub-panel only for the readers that read one.

    On three nodes the readers that need ``fit.data`` rebuild 22 panels, one node at a time; the
    readers that need only the slim fits rebuild none.  A reader moved back from
    ``node_fits.slim`` to ``node_fits`` adds a rebuild per node and fails this pin.
    """
    calls = _count_rebuilds(monkeypatch)
    result.assess()
    assert len(calls) <= 22, calls


def test_the_calibration_check_reads_the_fold_count_off_the_slim_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The calibration check rebuilds only the panels its weight reading reads.

    Ten rebuilds on three nodes: the reading's own, one node at a time.  The in-sample test
    reads the slim fits; read off ``node_fits`` it adds a rebuild and fails this pin.
    """
    result = _fit()  # its own fit: no rebuilt fit another test still holds
    result.diagnostics.nuisance_models()  # cached, so only the check's own reads are counted
    calls = _count_rebuilds(monkeypatch)
    result.diagnostics.learners(checks=("calibration",))
    assert len(calls) <= 10, calls
