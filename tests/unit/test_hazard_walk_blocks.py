"""The node-wise hazard walk in row blocks is the unblocked walk, bit for bit (X137 part 2c).

The walk computes its row-local arithmetic one block of :data:`hazard._WALK_BLOCK` rows at a
time and keeps the memory layout of every reduction across the units.  Two comparisons pin it:

* At every block size the walk gives the records of the walk in one block (:data:`ONE_BLOCK`
  rows, more than any fixture holds), taken on the same platform.  This holds wherever the
  tests run.
* The walk in one block gives the records of :mod:`tests.unit._hazard_walk_support`, taken at
  ``55f03a8b`` before any walk function was blocked.  Those records hold the bits of that
  platform's ``exp``, ``log``, ``expit``, ``xlogy`` and ``linalg.solve``, which differ between
  CPUs (the golden run's AVX-512 Xeon and the CI runners' AMD EPYC give other bits), so the
  bits are compared only where :func:`~tests.unit._hazard_walk_support.environment` gives the
  golden bits.  Everywhere, the levels, the losses and the estimates are compared at
  :data:`SCALAR_RTOL`.

The golden records also predate the closed form of the score scale (X137 part E), which moves the
last digits of a scale. The golden comparison therefore selects the loop over the nodes, and
:func:`test_the_closed_scale_gives_the_loops_walk` compares the two.

Two deliberate mutations, a block read one row off and score terms in C order, must move the
records, so the comparison sees the blocks and the layout.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from fractions import Fraction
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


@pytest.fixture(scope="module")
def loop_walks() -> dict[str, Any]:
    """The one-block walks as the golden ones ran.

    Their score scale is summed over the nodes, and no step is refused for its loss.  The
    golden runs predate that check, and it refuses a step of ``slot_weighted``, whose hazards
    are random.  ``tests/unit/test_outcome_floor_hazard.py`` tests the check.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hz, "_WALK_BLOCK", ONE_BLOCK)
        patch.setattr(hz, "_scale_is_closed", _never)
        patch.setattr(hz, "loss_limit", lambda initial, **_: np.inf)
        return _walk_records(support.walks())


@pytest.fixture(scope="module")
def loop_fits() -> dict[str, Any]:
    """The one-block fits with the score scale summed over the nodes, as the golden ones."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hz, "_WALK_BLOCK", ONE_BLOCK)
        patch.setattr(hz, "_scale_is_closed", _never)
        return {name: support.fit_record(name) for name in support.FITS}


def _never(state: Any, inputs: Any) -> bool:
    return False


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


#: The scalar records of a walk that hold values rather than digests: the levels at the start
#: and at the end, and the losses.  The scores of a converged walk are rounding, so they are not
#: compared across platforms.
WALK_SCALARS = (
    ("influence", "levels"),
    ("walk_loss", "all"),
    ("walk_loss", "first"),
    ("walk", "initial_levels"),
    ("walk", "walk_loss_trace"),
    ("walk", "levels"),
)
#: Relative tolerance of the scalars between platforms, as in ``test_hazard_block_pin.py``.
SCALAR_RTOL = 1e-9


def _values(record: Any) -> list[float]:
    return [float.fromhex(value) for value in ([record] if isinstance(record, str) else record)]


def _assert_scalars(got: Any, want: Any, label: str) -> None:
    np.testing.assert_allclose(
        _values(got), _values(want), rtol=SCALAR_RTOL, atol=0.0, err_msg=label
    )


def _assert_golden_walks(got: dict[str, Any], want: dict[str, Any]) -> None:
    for name, record in want.items():
        for part, key in WALK_SCALARS:
            _assert_scalars(got[name][part][key], record[part][key], f"{name}.{part}.{key}")


def _assert_golden_fits(got: dict[str, Any], want: dict[str, Any]) -> None:
    for name, record in want.items():
        assert set(got[name]) == set(record)
        for estimand, fit in record.items():
            _assert_scalars(got[name][estimand]["psi"], fit["psi"], f"{name}.{estimand}")


def test_the_golden_records_cover_every_fixture(golden: dict[str, Any]) -> None:
    assert set(golden["walks"]) == set(support.walks())
    assert set(golden["fits"]) == set(support.FITS)


def test_the_one_block_walk_is_the_golden_walk(
    golden: dict[str, Any], golden_platform: bool, loop_walks: dict[str, Any]
) -> None:
    _assert_golden_walks(loop_walks, golden["walks"])
    if golden_platform:
        moved = _moved(loop_walks, golden["walks"])
        assert not moved, f"{moved}: the primitives give the golden bits, so the walk moved"


def test_the_one_block_fits_are_the_golden_fits(
    golden: dict[str, Any], golden_platform: bool, loop_fits: dict[str, Any]
) -> None:
    _assert_golden_fits(loop_fits, golden["fits"])
    if golden_platform:
        moved = _moved(loop_fits, golden["fits"])
        assert not moved, f"{moved}: the primitives give the golden bits, so a fit moved"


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


# --------------------------------------------------------------- the closed score scale


#: The fixtures whose score scale takes the closed form: a held design of one or two causes,
#: without trimmed weights, node bounds or several treatment nodes.
CLOSED = {
    "single_node",
    "full_cell",
    "empty_cell",
    "full_and_empty_competing",
    "slot_weighted",
    "competing",
    "msm",
    "declared_rule",
    "declared_rule_unit_weights",
    "best_iterate",
}


def _agrees(got: Any, want: Any, *, spread: float | None = None) -> None:
    """Relative agreement of 1e-9, or 1e-9 of a curve's standard deviation."""
    if spread is None:
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-15)
    else:
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9 * spread)


def test_the_closed_scale_covers_the_held_designs(walk_fixtures: dict[str, support.Walk]) -> None:
    """Trimmed, bounded and multinode fixtures keep the loop, and so do three causes."""
    seen = {
        name
        for name, walk in walk_fixtures.items()
        if not walk.inputs.multinode and hz._scale_is_closed(walk.state, walk.inputs)
    }
    assert seen == CLOSED
    three = support.held_walk(21, causes=3)
    assert not hz._scale_is_closed(three.state, three.inputs)


@pytest.mark.parametrize("name", sorted(CLOSED))
def test_the_closed_scale_gives_the_loops_walk(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every walk the closed form reaches keeps its steps, its estimates and its curves."""

    def run() -> tuple[Any, ...]:
        walk = support.walks()[name]
        shape = (walk.inputs.n_regimens, walk.inputs.n_causes, len(walk.horizons))
        scale = hz.scores(walk.state, walk.inputs, walk.horizons)[1]
        final, fit = hz.walk_curve(
            walk.state,
            walk.inputs,
            walk.horizons,
            tuple(("r", None, h) for h in range(int(np.prod(shape)))),  # type: ignore[arg-type]
            step_size=0.5,
            tol=1e-12,
            combination=walk.combination,
            **{"max_steps": support.MAX_STEPS, "warn": False, **walk.options},
        )
        return scale, fit, *hz.influence(final, walk.inputs, walk.horizons)

    scale, fit, levels, curves = run()
    monkeypatch.setattr(hz, "_scale_is_closed", _never)
    loop_scale, loop_fit, loop_levels, loop_curves = run()
    _agrees(scale, loop_scale)
    _agrees(levels, loop_levels)
    _agrees(curves, loop_curves, spread=float(np.std(loop_curves)))
    for flag in ("n_iter", "converged", "failure", "best_iterate"):
        assert getattr(fit, flag) == getattr(loop_fit, flag), flag


@pytest.mark.parametrize("name", list(support.FITS))
def test_the_closed_scale_gives_the_loops_fit(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    result = support.fit_result(name)
    monkeypatch.setattr(hz, "_scale_is_closed", _never)
    loop = support.fit_result(name)
    assert list(result.estimates) == list(loop.estimates)
    for key, estimate in result.estimates.items():
        _agrees(estimate.psi, loop.estimates[key].psi)
        _agrees(estimate.std_error, loop.estimates[key].std_error)
        want = loop.influence_curves[key]
        _agrees(result.influence_curves[key], want, spread=float(np.std(want)))
    for key, fit in result.fits.items():
        assert fit.hazard.n_iter == loop.fits[key].hazard.n_iter


def _scales(hazards: Any, causes: int, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    """The mean scales of ``(n, T, J)`` hazards: closed, looped, and exact in rationals.

    Every unit is at risk at every node, with inverse weights drawn at random.
    """
    n, times = hazards.shape[:2]
    rng = np.random.default_rng(5)
    walk = support.held_walk(5, n=n, times=times, levels=1, causes=causes, regimens=1)
    full = hazards.sum(axis=-1) == 1.0
    inputs = dataclasses.replace(
        walk.inputs,
        at_risk=np.ones((n, times), dtype=bool),
        events=np.zeros((n, times, causes)),
        inverse=1.0 / rng.uniform(0.2, 0.9, size=(n, times, 1)),
        q=np.ones((1, n, 1)),
        weights=np.ones(n),
    )
    survival = np.cumprod(1.0 - hazards.sum(axis=-1), axis=1)
    before = np.column_stack([np.ones(n), survival[:, :-1]])
    state = HazardState(np.zeros((n, times, 1, causes)))
    # The state's arrays are cached reads, so the test sets the ones it wants.
    vars(state).update(
        hazards=hazards[:, :, None, :],
        survival=survival[:, :, None],
        incidence=np.cumsum(before[:, :, None] * hazards, axis=1)[:, :, None, :],
    )
    monkeypatch.setattr(HazardState, "block", lambda self, start, stop: self)
    horizons = tuple(range(1, times + 1))
    closed = hz._score_parts(state, inputs, horizons)[1][0]
    with monkeypatch.context() as patch:
        patch.setattr(hz, "_scale_is_closed", _never)
        loop = hz._score_parts(state, inputs, horizons)[1][0]
    exact = np.zeros((causes, times))
    for j in range(causes):
        for t in range(times):
            total = Fraction(0)
            for i in range(n):
                alive, incidence, path = Fraction(1), Fraction(0), []
                for k in range(t + 1):
                    node = [Fraction(float(value)) for value in hazards[i, k]]
                    incidence += alive * node[j]
                    alive *= 0 if full[i, k] else 1 - sum(node)
                    path.append((alive, incidence))
                for k, (left, reached) in enumerate(path):
                    c = (incidence - reached) / left if left else Fraction(0)
                    size = abs(1 - c) + (causes - 1) * abs(c)
                    total += Fraction(float(inputs.inverse[i, k, 0])) * size
            exact[j, t] = float(total / n)
    return closed, loop, exact


@pytest.mark.parametrize("causes", [1, 2])
@pytest.mark.parametrize("cells", ["ordinary", "hazard_one", "vanishing"])
def test_the_closed_scale_is_the_loops_mean(
    cells: str, causes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scale against the loop, and against rational arithmetic where survival vanishes.

    With survival under 1e-12 the loop subtracts nearly equal incidences, so its own digits
    are rounding noise. There the closed form must be the closer one.
    """
    rng = np.random.default_rng(11)
    n, times = 30, 12 if cells == "vanishing" else 5
    low, high = (0.88, 0.97) if cells == "vanishing" else (0.03, 0.4)
    total = rng.uniform(low, high, size=(n, times))
    share = rng.dirichlet(np.ones(causes), size=(n, times))
    hazards = total[:, :, None] * share
    if cells == "hazard_one":
        hazards[::3, 2] = 0.0
        hazards[::3, 2, 0] = 1.0
    closed, loop, exact = _scales(hazards, causes, monkeypatch)
    if cells == "vanishing":
        assert np.cumprod(1.0 - total, axis=1).min() < 1e-12
        assert np.all(np.abs(closed - exact) <= np.abs(loop - exact) + 4e-16 * exact)
    else:
        np.testing.assert_allclose(closed, loop, rtol=1e-9)
    np.testing.assert_allclose(closed, exact, rtol=1e-12)


def test_the_term_of_a_node_without_survivors_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control: without its :math:`S(k) = 0` term the closed form misses the scale."""
    rng = np.random.default_rng(12)
    hazards = rng.uniform(0.03, 0.4, size=(30, 5, 1))
    hazards[::3, 2] = 1.0
    original = hz._closed_scale

    def without(mass: Any, survival: Any, n_causes: int, horizons: Any) -> Any:
        return original(np.where(survival > 0.0, mass, 0.0), survival, n_causes, horizons)

    monkeypatch.setattr(hz, "_closed_scale", without)
    closed, _, exact = _scales(hazards, 1, monkeypatch)
    assert np.max(np.abs(closed / exact - 1.0)) > 0.05
