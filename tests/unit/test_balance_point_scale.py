"""X143 part 3: point ``covariate_balance`` reads one copy of the table, with every value kept.

``tests/unit/_balance_frozen_point`` is a frozen copy of ``balance.py`` and ``_balance_bands.py``
from before the rewrite. Every table here must equal the frozen one bit for bit (floats compared
as their bytes, NaN equal to NaN), on fitted point results that reach each path: two and three
arms, the ATE, ATT and ATC, a categorical covariate, declared functions, a cluster, replicate and
case-control designs, missing treatments, the direct (Riesz representer) path, with and without
bands. Values are compared at one BLAS thread setting, the one the session runs.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import tests.unit._balance_frozen_point._balance_bands as frozen_bb
import tests.unit._balance_frozen_point.balance as frozen
from cleverly.datasets import make_binary_outcome, make_multi_arm
from cleverly.estimators import TMLE
from cleverly.sensitivity import _balance_bands as bb
from cleverly.sensitivity import balance as live


def _bits(value: Any) -> Any:
    """``value`` with every float replaced by its bytes, so equality is bitwise and NaN-safe."""
    if isinstance(value, float | np.floating):
        return np.float64(value).tobytes()
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, np.ascontiguousarray(value).tobytes())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            [_bits(getattr(value, f.name)) for f in dataclasses.fields(value)],
        )
    if isinstance(value, dict):
        return {str(key): _bits(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_bits(item) for item in value]
    return repr(value)


def _quiet(make: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make()


def _logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=1000)


def _tmle(estimand: str = "ate", **options: Any) -> TMLE:
    settings: dict[str, Any] = {"n_folds": 3, "estimands": (estimand,), "random_state": 0}
    settings.update(options)
    return TMLE(outcome_learner=_logistic(), treatment_learner=_logistic(), **settings)


def _multi_arm(estimand: str, n: int, seed: int) -> Any:
    frame = make_multi_arm(n=n, seed=seed)[0]
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=_logistic(),
        q_bounds=(-30.0, 30.0),
        n_folds=2,
        estimands=(estimand,),
        random_state=0,
    )
    return estimator.fit(frame, outcome="Y", treatment="A").single()


def _fits() -> dict[str, Callable[[], Any]]:
    def binary(estimand: str, n: int = 600, seed: int = 3) -> Callable[[], Any]:
        def make() -> Any:
            frame = make_binary_outcome(n=n, seed=seed)[0]
            frame["site"] = np.random.default_rng(seed).choice(["north", "south", "west"], n)
            return _tmle(estimand).fit(frame, outcome="Y", treatment="A").single()

        return make

    def missing() -> Any:
        frame = make_binary_outcome(n=600, seed=3)[0]
        rng = np.random.default_rng(0)
        frame["site"] = rng.choice(["north", "south", "west"], len(frame))
        seen = (rng.random(len(frame)) < 0.85).astype(int)
        frame["R"] = seen
        frame.loc[seen == 0, "A"] = np.nan
        return (
            _tmle(cross_fit=False)
            .fit(frame, outcome="Y", treatment="A", treatment_delta="R")
            .single()
        )

    def clustered() -> Any:
        frame = make_binary_outcome(n=600, seed=4)[0]
        frame["team"] = np.arange(600) // 5
        return _tmle().fit(frame, outcome="Y", treatment="A", id="team").single()

    def designs(name: str) -> Callable[[], Any]:
        def make() -> Any:
            from tests.unit.test_balance_bands_designs import _case_control_fit, _replicate_fit

            if name == "replicate":
                return _replicate_fit()
            return _case_control_fit(name == "matched")

        return make

    def weighted(estimand: str, arms: int) -> Callable[[], Any]:
        def make() -> Any:
            if arms == 2:
                frame = make_binary_outcome(n=900, seed=7)[0]
                estimator = _tmle(estimand)
            else:
                frame = make_multi_arm(n=900, seed=8)[0]
                estimator = TMLE(
                    outcome_learner=LinearRegression(),
                    treatment_learner=_logistic(),
                    q_bounds=(-30.0, 30.0),
                    n_folds=3,
                    estimands=(estimand,),
                    random_state=0,
                )
            frame["w"] = np.random.default_rng(arms).uniform(0.3, 2.5, len(frame))
            return estimator.fit(frame, outcome="Y", treatment="A", weights="w").single()

        return make

    def direct() -> Any:
        from tests.unit import _riesz_kinds

        return _riesz_kinds.fit_direct_ate()

    fits: dict[str, Callable[[], Any]] = {
        f"binary-{estimand}": binary(estimand) for estimand in ("ate", "att", "atc")
    }
    fits["binary-large"] = binary("ate", n=9000, seed=8)
    fits.update({f"3arm-{e}": lambda e=e: _multi_arm(e, 900, 5) for e in ("ate", "att", "atc")})
    fits["3arm-large"] = lambda: _multi_arm("ate", 12000, 6)
    fits["2arm-weighted-att"] = weighted("att", 2)
    fits["3arm-weighted-ate"] = weighted("ate", 3)
    fits["missing"] = missing
    fits["cluster"] = clustered
    fits["replicate"] = designs("replicate")
    fits["case-control"] = designs("case-control")
    fits["matched"] = designs("matched")
    fits["direct"] = direct
    return fits


_FITS = _fits()
_CALLS: dict[str, dict[str, Any]] = {
    "bands": {"random_state": 1},
    "no-draws": {"draws": 0},
    "functions": {"random_state": 1, "functions": {"f": lambda f: f[f.columns[0]] * 2.0 + 1.0}},
}


@pytest.fixture(scope="module")
def fitted() -> Iterator[dict[str, Any]]:
    cache: dict[str, Any] = {}

    def get(name: str) -> Any:
        if name not in cache:
            cache[name] = _quiet(_FITS[name])
        return cache[name]

    yield {"get": get}


def _both(result: Any, **kwargs: Any) -> tuple[Any, Any]:
    def run(module: Any) -> Any:
        try:
            return _quiet(lambda: module.covariate_balance(result, **kwargs))
        except Exception as error:  # the same refusal, raised by both
            return (type(error).__name__, str(error))

    return run(live), run(frozen)


@pytest.mark.parametrize("call", sorted(_CALLS))
@pytest.mark.parametrize("name", sorted(_FITS))
def test_a_table_is_the_frozen_table(fitted: dict[str, Any], name: str, call: str) -> None:
    result = fitted["get"](name)
    before = np.array(result.data.covariates, copy=True)
    new, old = _both(result, **_CALLS[call])
    assert _bits(new) == _bits(old)
    # The table is built from the data's columns and centred in place; the data never moves.
    assert np.array_equal(before, result.data.covariates, equal_nan=True)
    assert np.asarray(result.data.covariates).tobytes() == before.tobytes()


def test_the_paths_are_reached(fitted: dict[str, Any]) -> None:
    """The fits hold what the names claim: bands, several group blocks, three arms, a gap."""
    table = _quiet(lambda: live.covariate_balance(fitted["get"]("binary-large"), random_state=1))
    assert table.band_note is None
    assert table.n > 8192  # past numpy's reduction buffer
    three = _quiet(lambda: live.covariate_balance(fitted["get"]("3arm-ate"), random_state=1))
    assert len(three.contrasts) == 3
    gap = fitted["get"]("missing")
    assert int(np.isfinite(np.asarray(gap.data.treatment, float)).sum()) < gap.data.n
    assert getattr(fitted["get"]("direct").nuisance, "riesz", None) is not None


@pytest.fixture
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Groups split into several column blocks with a short last one."""
    monkeypatch.setattr(live, "_GROUP_ELEMENTS", 997)


@pytest.mark.parametrize("name", ["binary-ate", "3arm-att", "direct", "binary-large"])
def test_small_blocks_give_the_frozen_table(
    fitted: dict[str, Any], small_blocks: None, name: str
) -> None:
    new, old = _both(fitted["get"](name), random_state=1)
    assert _bits(new) == _bits(old)


# ------------------------------------------------------------------------ the group moments


@pytest.mark.parametrize("order", ["C", "F"])
def test_group_moments_are_the_per_column_moments(order: str) -> None:
    rng = np.random.default_rng(0)
    for n, columns, elements in [(20000, 7, 2**18), (3000, 300, 2**18), (500, 41, 97)]:
        matrix = np.array(rng.lognormal(size=(n, columns)), order=order)
        matrix[rng.random(n) < 0.01, 0] = np.nan
        matrix[:5, 1] = np.inf
        matrix[:, 2] = 3.0  # constant: zero variance
        weights = rng.uniform(0.0, 2.0, size=n)
        rows = np.flatnonzero(rng.random(n) < 0.6)
        old = live._GROUP_ELEMENTS
        try:
            live._GROUP_ELEMENTS = elements
            with np.errstate(invalid="ignore"):  # the infinite column warns as the old call did
                means, variances = live._group_moments(matrix, rows, weights)
                only, nothing = live._group_moments(matrix, rows, weights, means_only=True)
        finally:
            live._GROUP_ELEMENTS = old
        with np.errstate(invalid="ignore"):
            expected = [
                frozen._weighted_moments(matrix[rows, j], weights[rows]) for j in range(columns)
            ]
        assert _bits(means) == _bits(np.array([m for m, _ in expected]))
        assert _bits(variances) == _bits(np.array([v for _, v in expected]))
        assert _bits(only) == _bits(means)
        assert np.isnan(nothing).all()


def test_degenerate_groups_read_as_before() -> None:
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(40, 3))
    weights = rng.uniform(0.5, 1.5, size=40)
    single = np.array([7])  # one row: a nonpositive spread, NaN variances
    means, variances = live._group_moments(matrix, single, weights)
    expected = [frozen._weighted_moments(matrix[single, j], weights[single]) for j in range(3)]
    assert _bits(means) == _bits(np.array([m for m, _ in expected]))
    assert np.isnan(variances).all()
    zero = np.zeros(40)
    for means_only in (False, True):  # a zero weight total raises where the old call raised
        with pytest.raises(ZeroDivisionError), np.errstate(all="ignore"):
            live._group_moments(matrix, np.arange(10), zero, means_only=means_only)
    with pytest.raises(ZeroDivisionError), np.errstate(all="ignore"):
        frozen._weighted_moments(matrix[:10, 0], zero[:10])
    # The old call warned on the mean before it raised; under warnings as errors, so do both.
    for means_only in (False, True):
        with pytest.raises(RuntimeWarning), warnings.catch_warnings():
            warnings.simplefilter("error")
            live._group_moments(matrix, np.arange(10), zero, means_only=means_only)
    with pytest.raises(RuntimeWarning), warnings.catch_warnings():
        warnings.simplefilter("error")
        frozen._weighted_moments(matrix[:10, 0], zero[:10])


# ---------------------------------------------------------------------------- the table


def test_the_table_is_the_old_stack(fitted: dict[str, Any]) -> None:
    for name in ("binary-ate", "missing"):
        data = fitted["get"](name).data
        recorded = np.isfinite(np.asarray(data.treatment, dtype=float))
        declared = (["g"], np.arange(data.n, dtype=float)[:, None] / 7.0)
        names, matrix = live._table_columns(data, declared, recorded)
        old_names, old = frozen._table_columns(data, declared)
        assert names == old_names
        assert matrix.flags.c_contiguous
        assert _bits(matrix) == _bits(old[recorded])


def test_a_refill_is_a_fresh_centred_table(fitted: dict[str, Any]) -> None:
    """``_refill`` on a partial ``rows`` (a missing treatment) writes the centred table again."""
    data = fitted["get"]("missing").data
    recorded = np.isfinite(np.asarray(data.treatment, dtype=float))
    assert not recorded.all()
    _, source = live._table_source(data, ([], np.empty((data.n, 0))))
    base = np.asarray(data.weights, dtype=float)[recorded]
    matrix = np.empty((int(recorded.sum()), len(source)))
    live._fill_table(source, recorded, matrix)
    expected = bb.layout(np.ones((base.size, 2)), np.ones((base.size, 2)), base, matrix, ()).matrix
    lay = bb.layout(np.ones((base.size, 2)), np.ones((base.size, 2)), base, matrix, (), owned=True)
    assert lay.centre is not None
    refill = live._refill(source, recorded, lay.centre)
    scratch = np.full_like(lay.matrix, np.nan)
    refill(scratch)
    assert _bits(scratch) == _bits(expected)


def test_the_spread_pass_leaves_the_table_as_it_found_it(fitted: dict[str, Any]) -> None:
    """After ``null_form``, and after an error inside the product, the table is refilled."""
    result = fitted["get"]("3arm-ate")
    captured: dict[str, Any] = {}
    original = bb.null_form

    def spy(lay: Any, *args: Any, **kwargs: Any) -> Any:
        before = lay.matrix.copy()
        out = original(lay, *args, **kwargs)
        captured["same"] = lay.matrix.tobytes() == before.tobytes()
        captured["refill"] = lay.refill is not None

        # An error after the in-place subtract (np.square fails) must still leave the table
        # refilled: the subtract has already written into it.
        def fail(*_: Any, **__: Any) -> Any:
            raise RuntimeError("square failed")

        with pytest.MonkeyPatch.context() as square:
            square.setattr(np, "square", fail)
            try:
                original(lay, *args, **kwargs)
            except RuntimeError as error:
                captured["raised"] = str(error)
        captured["after_error"] = lay.matrix.tobytes() == before.tobytes()
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bb, "null_form", spy)
        import cleverly.sensitivity._balance_bands as module

        patch.setattr(module, "null_form", spy)
        _quiet(lambda: live.covariate_balance(result, draws=0))
        lay = _layout_of(result)
        captured.clear()
        spy(lay, np.asarray(_observed(result)))
    assert captured == {
        "same": True,
        "refill": True,
        "raised": "square failed",
        "after_error": True,
    }


def test_the_clip_check_runs_before_the_moments(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero or unbounded clipped score is refused before any moment pass, as on main.

    Main's first moment pass came after ``smd``'s clip check, so where a bad score and an empty
    arm meet, main raised the clip check's error; the moment pass now runs before ``smd`` and
    must not raise first.
    """
    order: list[str] = []

    class Refused(Exception):
        pass

    def check(clipped: Any) -> None:
        order.append("check")
        raise Refused

    moments = live._group_moments

    def counted(*args: Any, **kwargs: Any) -> Any:
        order.append("moments")
        return moments(*args, **kwargs)

    monkeypatch.setattr(live, "check_clipped", check)
    monkeypatch.setattr(live, "_group_moments", counted)
    with pytest.raises(Refused):
        _quiet(lambda: live.covariate_balance(fitted["get"]("binary-ate"), draws=0))
    assert order == ["check"]


def _observed(result: Any) -> Any:
    propensity = result.repeats[0].nuisance.propensity
    held = np.asarray(result.data.treatment, dtype=float)
    held = held[np.isfinite(held)]
    return propensity.columns_for(held).astype(np.int8)


def _layout_of(result: Any) -> Any:
    """The layout the live call builds, with its refill."""
    seen: dict[str, Any] = {}
    original = live.smd

    def keep(lay: Any, treatment: Any) -> Any:
        seen["lay"] = lay
        return original(lay, treatment)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live, "smd", keep)
        _quiet(lambda: live.covariate_balance(result, draws=0))
    return seen["lay"]


# ------------------------------------------------------------------------ mutation controls


def _differs(fitted: dict[str, Any], names: tuple[str, ...] = ("binary-ate", "3arm-ate")) -> bool:
    for name in names:
        new, old = _both(fitted["get"](name), random_state=1)
        if _bits(new) != _bits(old):
            return True
    return False


def _row_order_block_moments(values: np.ndarray, weights: np.ndarray) -> Any:
    """``_block_moments`` with every sum taken along rows of a C-ordered copy."""
    c = np.ascontiguousarray(values)
    total = float(weights.sum())
    product = weights[:, None] * c
    mean = np.add.reduce(product, axis=0) / total
    spread = total - float(np.sum(weights**2)) / total
    if spread <= 0.0:
        return mean, np.full(c.shape[1], np.nan)
    deviation = weights[:, None] * (c - mean) ** 2
    return mean, np.add.reduce(deviation, axis=0) / spread


def test_a_row_ordered_block_reduction_is_seen(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "_block_moments", _row_order_block_moments)
    assert _differs(fitted, ("binary-large", "3arm-large"))


def test_permuted_group_rows_are_seen(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = live._group_moments

    def permuted(matrix: Any, rows: Any, weights: Any, **kwargs: Any) -> Any:
        return original(matrix, rows[::-1].copy(), weights, **kwargs)

    monkeypatch.setattr(live, "_group_moments", permuted)
    assert _differs(fitted, ("binary-large", "3arm-large"))


def test_moments_read_after_the_centring_are_seen(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = live._group_moments

    def centred(matrix: Any, rows: Any, weights: Any, **kwargs: Any) -> Any:
        return original(matrix - np.mean(matrix, axis=0), rows, weights, **kwargs)

    monkeypatch.setattr(live, "_group_moments", centred)
    assert _differs(fitted)


def test_a_refill_without_the_centre_is_seen(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def uncentred(columns: Any, rows: Any, centre: Any) -> Any:
        return lambda out: live._fill_table(columns, rows, out)

    monkeypatch.setattr(live, "_refill", uncentred)
    assert _differs(fitted)


_REFILLS = {
    "binary-ate": 2,
    "binary-att": 1,
    "binary-atc": 1,
    "3arm-ate": 3,
    "3arm-att": 2,
    "3arm-atc": 1,
    "replicate": 2,
}


@pytest.mark.parametrize(("name", "expected"), sorted(_REFILLS.items()))
def test_spreads_are_computed_once_per_arm(
    fitted: dict[str, Any], monkeypatch: pytest.MonkeyPatch, name: str, expected: int
) -> None:
    """One table refill per spread arm in a whole call, not one per arm and contrast.

    A cache that recomputed a spread would give the same values, so this count is the only
    witness that each arm's spread is formed once. An ATE spreads over every arm; an ATT's
    contrasts each spread over their own focal arm and the reference; an ATC's over the
    reference alone.
    """
    calls: list[int] = []
    build = live._refill

    def counted(*args: Any) -> Callable[[np.ndarray], None]:
        fill = build(*args)

        def refill(out: np.ndarray) -> None:
            calls.append(1)
            fill(out)

        return refill

    monkeypatch.setattr(live, "_refill", counted)
    _quiet(lambda: live.covariate_balance(fitted["get"](name), random_state=1))
    assert len(calls) == expected


def test_the_frozen_bands_module_is_the_old_one() -> None:
    """The oracle's band module is the pre-rewrite one: no refill, a copy per spread arm."""
    assert "refill" not in {f.name for f in dataclasses.fields(frozen_bb.BalanceLayout)}
