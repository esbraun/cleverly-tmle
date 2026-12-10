"""The node-wise hazard walk in row blocks is the unblocked walk, bit for bit (X137 part 2c).

The walk computes its row-local arithmetic one block of :data:`hazard._WALK_BLOCK` rows at a
time and keeps the memory layout of every reduction across the units.  Two comparisons pin it:

* At every block size the walk gives the records of the walk in one block (:data:`ONE_BLOCK`
  rows, more than any fixture holds), taken on the same platform.  This holds wherever the
  tests run.
* The walk in one block gives the records of :mod:`tests.unit._hazard_walk_support`, taken at
  ``55f03a8b`` before any walk function was blocked.  Those records hold the bits of that
  platform's ``exp``, ``log``, ``expit``, ``xlogy`` and ``linalg.solve``, which differ between
  CPUs (the golden run's AVX-512 Xeon and the CI runners' AMD EPYC give other bits), so this
  comparison runs only where :func:`~tests.unit._hazard_walk_support.environment` gives the
  golden bits, and says so where it does not.

Two deliberate mutations, a block read one row off and score terms in C order, must move the
records, so the comparison sees the blocks and the layout.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from cleverly.longitudinal import hazard as hz
from cleverly.longitudinal.hazard import HazardState

from . import _hazard_walk_support as support

#: One block: more rows than any fixture holds, the synthetic walks and the 240-unit fits.
ONE_BLOCK = 10**6
#: Block sizes for the synthetic walks: one row, a size that divides no fixture's ``n``
#: (47, 53, 61 and 131 are prime) and a power of two.
WALK_SIZES = (1, 7, 16)
#: The block size for the end-to-end fits of 240 units, which does not divide ``n``.  A block
#: of one row costs minutes there, and the synthetic walks cover it.
FIT_SIZES = (97,)


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    return dict(json.loads(support.GOLDEN_PATH.read_text()))


@pytest.fixture(scope="module")
def golden_platform(golden: dict[str, Any]) -> bool:
    """Whether this platform's primitives give the bits of the golden run."""
    return bool(_comparable(support.environment()) == _comparable(golden["environment"]))


def _walk_records(walks: dict[str, support.Walk], names: Any = None) -> dict[str, Any]:
    return {
        name: support.walk_records(walk)
        for name, walk in walks.items()
        if names is None or name in names
    }


@pytest.fixture(scope="module")
def one_block_walks() -> dict[str, Any]:
    """The records of every synthetic walk in one block, on this platform."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hz, "_WALK_BLOCK", ONE_BLOCK)
        return _walk_records(support.walks())


@pytest.fixture(scope="module")
def one_block_fits() -> dict[str, Any]:
    """The records of every end-to-end fit in one block, on this platform."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hz, "_WALK_BLOCK", ONE_BLOCK)
        return {name: support.fit_record(name) for name in support.FITS}


@pytest.fixture
def walk_fixtures() -> dict[str, support.Walk]:
    """Fresh fixtures: a record reads the start state's arrays, which the state then keeps."""
    return support.walks()


def _comparable(record: Any) -> Any:
    """``record`` with the strides of axes of length one dropped.

    numpy gives an axis of length one any stride, and no reduction's order reads it.
    """
    if isinstance(record, dict):
        if "strides" in record and "shape" in record:
            record = dict(record)
            record["strides"] = [
                s for s, n in zip(record["strides"], record["shape"], strict=True) if n > 1
            ]
        return {key: _comparable(value) for key, value in record.items()}
    if isinstance(record, list):
        return [_comparable(value) for value in record]
    return record


def _moved(got: dict[str, Any], want: dict[str, Any]) -> list[str]:
    """The keys of the second level whose records differ."""
    return [
        f"{name}.{key}"
        for name in want
        for key in want[name]
        if _comparable(got[name].get(key)) != _comparable(want[name][key])
    ]


def _require_golden_platform(golden_platform: bool) -> None:
    if not golden_platform:
        pytest.skip(
            "this CPU's exp/log/expit/xlogy/solve give other bits than the golden run's, so "
            "every golden record moves with the platform; the blocked walk is compared with "
            "the one-block walk on this platform instead"
        )


def test_the_golden_records_cover_every_fixture(golden: dict[str, Any]) -> None:
    assert set(golden["walks"]) == set(support.walks())
    assert set(golden["fits"]) == set(support.FITS)


def test_the_one_block_walk_is_the_golden_walk(
    golden: dict[str, Any], golden_platform: bool, one_block_walks: dict[str, Any]
) -> None:
    _require_golden_platform(golden_platform)
    moved = _moved(one_block_walks, golden["walks"])
    assert not moved, f"{moved}: the platform primitives give the golden bits, so the walk moved"


def test_the_one_block_fits_are_the_golden_fits(
    golden: dict[str, Any], golden_platform: bool, one_block_fits: dict[str, Any]
) -> None:
    _require_golden_platform(golden_platform)
    moved = _moved(one_block_fits, golden["fits"])
    assert not moved, f"{moved}: the platform primitives give the golden bits, so a fit moved"


@pytest.mark.parametrize("size", WALK_SIZES)
def test_the_blocked_walk_is_the_one_block_walk(
    size: int,
    one_block_walks: dict[str, Any],
    walk_fixtures: dict[str, support.Walk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hz, "_WALK_BLOCK", size)
    moved = _moved(_walk_records(walk_fixtures), one_block_walks)
    assert not moved, moved


@pytest.mark.parametrize("size", FIT_SIZES)
def test_the_blocked_fits_are_the_one_block_fits(
    size: int, one_block_fits: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hz, "_WALK_BLOCK", size)
    got = {name: support.fit_record(name) for name in support.FITS}
    moved = _moved(got, one_block_fits)
    assert not moved, moved


def test_a_block_read_one_row_off_moves_the_records(
    one_block_walks: dict[str, Any],
    walk_fixtures: dict[str, support.Walk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation control: every block after the first reads the state one row too early."""
    block = HazardState.block

    def off_by_one(self: HazardState, start: int, stop: int) -> HazardState:
        if start > 0:
            start, stop = start - 1, stop - 1
        return block(self, start, stop)

    monkeypatch.setattr(hz, "_WALK_BLOCK", 7)
    monkeypatch.setattr(HazardState, "block", off_by_one)
    names = ("competing", "paths", "slot_weighted")
    moved = _moved(_walk_records(walk_fixtures, names), {n: one_block_walks[n] for n in names})
    for name in names:
        assert f"{name}.scores" in moved
        assert f"{name}.walk" in moved


def test_score_terms_in_c_order_move_the_competing_scores(
    one_block_walks: dict[str, Any],
    walk_fixtures: dict[str, support.Walk],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation control: C-ordered terms at two causes change the order the score mean adds in.

    The held layout is (H, n, R, J); in C order the units lie last.  At one cause the two
    differ only on the axes the comparison already reads, so the witness is a fixture with
    two causes, and the record that moves is the score's values, not only the strides.
    """
    names = ("competing", "trimmed_competing")
    assert all(walk_fixtures[name].inputs.n_causes == 2 for name in names)
    monkeypatch.setattr(hz, "_terms_buffer", lambda shape, memory: np.empty(shape))
    got = _walk_records(walk_fixtures, names)
    moved = _moved(got, {n: one_block_walks[n] for n in names})
    assert "competing.scores" in moved, moved


def _states_of_walk(walk: support.Walk, monkeypatch: pytest.MonkeyPatch) -> Iterator[HazardState]:
    """The start state, every candidate the walk moved to, and the final state."""
    made: list[HazardState] = []
    settled = HazardState._settled

    def keep(self: HazardState, logits: Any, bounds: tuple[float, float]) -> HazardState:
        state = settled(self, logits, bounds)
        made.append(state)
        return state

    monkeypatch.setattr(HazardState, "_settled", keep)
    shape = (walk.inputs.n_regimens, walk.inputs.n_causes, len(walk.horizons))
    final, fit = hz.walk_curve(
        walk.state,
        walk.inputs,
        walk.horizons,
        tuple(("r", None, h) for h in range(int(np.prod(shape)))),  # type: ignore[arg-type]
        step_size=0.5,
        tol=1e-12,
        max_steps=support.MAX_STEPS,
        warn=False,
    )
    assert fit.n_iter > 0 and made
    yield walk.state
    yield from made
    yield final


@pytest.mark.parametrize("name", ["competing", "paths", "slot_weighted", "bounded"])
def test_the_walk_holds_no_state_arrays(
    name: str, walk_fixtures: dict[str, support.Walk], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The walk reads the state arrays of row blocks: a whole state keeps its logits alone."""
    monkeypatch.setattr(hz, "_WALK_BLOCK", 16)
    walk = walk_fixtures[name]
    for state in _states_of_walk(walk, monkeypatch):
        assert state.logits.shape[0] == walk.inputs.n
        assert not {"hazards", "survival", "incidence"} & set(vars(state))


def test_a_read_state_array_is_kept(walk_fixtures: dict[str, support.Walk]) -> None:
    """Control of the laziness test: reading one array fills the instance's dictionary."""
    state = HazardState(walk_fixtures["competing"].state.logits.copy())
    assert "incidence" not in vars(state)
    incidence = state.incidence
    assert {"hazards", "survival", "incidence"} <= set(vars(state))
    assert state.incidence is incidence
    np.testing.assert_array_equal(state.block(3, 9).incidence, incidence[3:9])
