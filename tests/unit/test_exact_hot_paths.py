"""Faster forms of internal computations return exactly what the plain forms return.

Each test keeps the plain form as a reference and compares bitwise on inputs chosen to reach
the cases where a shortcut could differ: tie blocks and NaNs for the weighted AUC, ties and
NaN event times for the Breslow counts, pattern counts on either side of the term count for
the constant-cell check, odd widths and non-contiguous views for the band's Mammen multiplier fill.
"""

from __future__ import annotations

import importlib
import warnings
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from cleverly.estimators.tmle import _coefficients_on_constant_cells
from cleverly.inference import _projection_leverage as projection_leverage
from cleverly.inference.multiplier import (
    _MAMMEN_HIGH,
    _MAMMEN_LOW,
    _MAMMEN_THRESHOLD,
    _fill_multipliers,
)
from cleverly.survival.cox import _risk_sets
from cleverly.validation.nuisance import _weighted_auc

# The package exports a function named ``tmle``, which shadows the module attribute.
tmle = importlib.import_module("cleverly.estimators.tmle")

# ----------------------------------------------------------------------------------------
# Weighted AUC


def _auc_reference(predicted: np.ndarray, actual: np.ndarray, weights: np.ndarray) -> float:
    positive = actual == 1.0
    if not positive.any() or positive.all():
        return float("nan")
    order = np.argsort(predicted, kind="stable")
    p_sorted = predicted[order]
    y_sorted = positive[order]
    w_sorted = weights[order]
    ranks = np.empty(p_sorted.shape[0], dtype=float)
    cumulative = np.cumsum(w_sorted)
    start = 0
    while start < p_sorted.shape[0]:
        stop = start
        while stop + 1 < p_sorted.shape[0] and p_sorted[stop + 1] == p_sorted[start]:
            stop += 1
        below = cumulative[start - 1] if start > 0 else 0.0
        block = cumulative[stop] - below
        ranks[start : stop + 1] = below + 0.5 * block
        start = stop + 1
    weight_positive = w_sorted[y_sorted].sum()
    weight_negative = w_sorted[~y_sorted].sum()
    if weight_positive <= 0 or weight_negative <= 0:
        return float("nan")
    concordant = float(np.sum(w_sorted[y_sorted] * ranks[y_sorted]))
    concordant -= 0.5 * weight_positive**2
    return float(concordant / (weight_positive * weight_negative))


def _auc_inputs() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(20261114)
    n = 2_000
    actual = rng.binomial(1, 0.3, n).astype(float)
    weights = rng.uniform(0.2, 3.0, n)
    zero = weights.copy()
    zero[rng.random(n) < 0.1] = 0.0
    unique = rng.random(n)
    tied = np.round(rng.random(n), 1)
    with_nan = unique.copy()
    with_nan[[3, 17]] = np.nan
    signed = np.where(rng.random(n) < 0.5, 0.0, -0.0)
    return [
        ("unique", unique, actual, weights),
        ("ten levels", tied, actual, weights),
        ("all tied", np.full(n, 0.4), actual, weights),
        ("zero weights", tied, actual, zero),
        ("two NaNs", with_nan, actual, weights),
        ("signed zeros", signed, actual, weights),
        ("one row per block", np.arange(n, dtype=float), actual, weights),
        ("no positives", unique, np.zeros(n), weights),
        ("no negative weight", unique, actual, np.where(actual == 1.0, weights, 0.0)),
    ]


@pytest.mark.parametrize("case", _auc_inputs(), ids=lambda case: case[0])
def test_weighted_auc_is_bitwise_the_tie_block_loop(case) -> None:
    _, predicted, actual, weights = case
    expected = _auc_reference(predicted, actual, weights)
    found = _weighted_auc(predicted, actual, weights)
    assert np.isnan(expected) == np.isnan(found)
    if not np.isnan(expected):
        assert found == expected


def test_weighted_auc_ties_take_half_credit() -> None:
    # One positive tied with one negative of equal weight: AUC 0.5 exactly.
    assert _weighted_auc(np.array([0.3, 0.3]), np.array([1.0, 0.0]), np.ones(2)) == 0.5


# ----------------------------------------------------------------------------------------
# Breslow event counts


def _deaths_reference(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    events = event > 0
    times = np.unique(time[events])
    return np.array([np.count_nonzero(events & (time == t)) for t in times], dtype=float)


@pytest.mark.parametrize(
    "case",
    [
        "continuous",
        "tied",
        "nan event times",
        "signed zero",
        "one event",
        "all events",
        "no events",
    ],
)
def test_breslow_counts_match_the_row_scan(case: str) -> None:
    rng = np.random.default_rng(7)
    n = 500
    time = rng.exponential(2.0, n)
    event = rng.binomial(1, 0.6, n).astype(float)
    if case == "tied":
        time = np.round(time, 1)
    elif case == "nan event times":
        time[np.flatnonzero(event)[:2]] = np.nan
    elif case == "signed zero":
        time[np.flatnonzero(event)[:3]] = [0.0, -0.0, 0.0]
    elif case == "one event":
        event[:] = 0.0
        event[5] = 1.0
    elif case == "all events":
        event[:] = 1.0
    elif case == "no events":
        event[:] = 0.0
    sets = _risk_sets(time, event)
    expected = _deaths_reference(time, event)
    assert sets.deaths.dtype == expected.dtype
    np.testing.assert_array_equal(sets.deaths, expected, strict=True)
    assert np.array_equal(sets.times, np.unique(time[event > 0]), equal_nan=True)


# ----------------------------------------------------------------------------------------
# Constant-cell check of a projection


def _cells_reference(outcome, treatment, qualifying, positive, *, msm, contrast):
    """The check without the early exit, as it stood before."""
    if contrast is not None:
        design = np.asarray(contrast.design, dtype=float)
        signature = design
    elif msm is not None:
        design = np.asarray(msm.design, dtype=float)
        weights = np.asarray(msm.weights, dtype=float)
        signature = np.concatenate([design.reshape(design.shape[0], -1), weights], axis=1)
    else:
        return frozenset()
    rows = np.flatnonzero(positive)
    if rows.size == 0:
        return frozenset()
    _, first, label = np.unique(signature[rows], axis=0, return_index=True, return_inverse=True)
    label = np.asarray(label).reshape(-1)
    terms = design.shape[-1]

    def constant(pattern, arms):
        members = rows[label == pattern]
        for arm in arms:
            cell = members[qualifying[members] & (treatment[members] == arm)]
            if cell.size and np.unique(outcome[cell]).size == 1:
                return True
        return False

    cells, flags = [], []
    for pattern, row in enumerate(rows[first]):
        if contrast is not None:
            cells.append(design[row])
            flags.append(constant(pattern, contrast.pair))
            continue
        for position, arm in enumerate(msm.arms):
            if weights[row, position] > 0.0:
                cells.append(design[row, position])
                flags.append(constant(pattern, (arm,)))
        if len(cells) > terms:
            return frozenset()
    if len(cells) != terms or not any(flags):
        return frozenset()
    try:
        inverse = np.linalg.inv(np.vstack(cells))
    except np.linalg.LinAlgError:
        return frozenset()
    reads = np.abs(inverse) > 1e-10 * np.abs(inverse).max()
    hit = np.asarray(flags, dtype=bool)
    return frozenset(float(j) for j in range(terms) if bool(np.any(reads[j] & hit)))


def _indicator_design(levels: np.ndarray, count: int) -> np.ndarray:
    """An intercept plus indicators of levels 1 .. count - 1, so ``count`` terms."""
    columns = [np.ones(levels.size)] + [(levels == k).astype(float) for k in range(1, count)]
    return np.column_stack(columns)


@pytest.mark.parametrize("block", [1, 3, 7, 4096])
def test_projection_check_matches_the_full_loop_on_random_designs(monkeypatch, block) -> None:
    # Blocks of 1, 3 and 7 rows cross the scan's block boundary (X159-F5).
    monkeypatch.setattr(projection_leverage, "_PATTERN_BLOCK", block)
    rng = np.random.default_rng(20261114)
    nonempty = 0
    for _ in range(600):
        n = int(rng.integers(6, 40))
        terms = int(rng.integers(1, 5))
        patterns = int(rng.integers(1, terms + 3))
        levels = rng.integers(0, patterns, n)
        if rng.random() < 0.5:
            design = _indicator_design(levels, terms)
        else:
            design = rng.choice([0.0, -0.0, 0.5, 1.0], size=(n, terms))
            design[:, 0] = 1.0
        treatment = rng.integers(0, 2, n).astype(float)
        binary = rng.random() < 0.5
        outcome = rng.integers(0, 2, n).astype(float) if binary else rng.normal(size=n)
        positive = rng.random(n) > 0.15
        qualifying = positive & (rng.random(n) > 0.1)
        contrast = SimpleNamespace(design=design, pair=(1.0, 0.0))
        expected = _cells_reference(
            outcome, treatment, qualifying, positive, msm=None, contrast=contrast
        )
        found = _coefficients_on_constant_cells(
            outcome, treatment, qualifying, positive, msm=None, contrast=contrast
        )
        assert found == expected
        nonempty += bool(found)
    assert nonempty > 20  # the comparison reaches saturated designs with a constant cell


def _saturated_case(patterns: int, terms: int):
    """A projection over ``patterns`` levels with the outcome constant in level 0's arm 1."""
    levels = np.repeat(np.arange(patterns), 8)
    treatment = np.tile(np.array([0.0, 1.0]), levels.size // 2)
    outcome = np.where(levels == 0, 1.0, np.tile([0.0, 1.0, 1.0, 0.0], levels.size // 4))
    outcome = np.where((levels == 0) & (treatment == 0.0), np.arange(levels.size) % 2, outcome)
    design = np.column_stack(
        [np.ones(levels.size)] + [(levels == k).astype(float) for k in range(1, terms)]
    )
    contrast = SimpleNamespace(design=design, pair=(1.0, 0.0))
    ones = np.ones(levels.size, dtype=bool)
    return outcome.astype(float), treatment, ones, ones, contrast


def test_a_saturated_projection_still_reports_its_constant_cell() -> None:
    # Mutation control: P == q must run the loop. An exit at P >= q would return no code here.
    outcome, treatment, qualifying, positive, contrast = _saturated_case(3, 3)
    found = _coefficients_on_constant_cells(
        outcome, treatment, qualifying, positive, msm=None, contrast=contrast
    )
    assert found
    assert found == _cells_reference(
        outcome, treatment, qualifying, positive, msm=None, contrast=contrast
    )


def test_more_patterns_than_terms_skips_the_cell_scan(monkeypatch) -> None:
    calls = 0
    original = tmle._pattern_has_constant_cell

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(tmle, "_pattern_has_constant_cell", counted)
    rng = np.random.default_rng(3)
    n = 10_000
    modifier = rng.uniform(-1, 1, n)
    contrast = SimpleNamespace(design=np.column_stack([np.ones(n), modifier]), pair=(1.0, 0.0))
    ones = np.ones(n, dtype=bool)
    found = _coefficients_on_constant_cells(
        rng.integers(0, 2, n).astype(float),
        rng.integers(0, 2, n).astype(float),
        ones,
        ones,
        msm=None,
        contrast=contrast,
    )
    assert found == frozenset()
    assert calls == 0
    # The saturated case does call it, so a zero count above is not vacuous.
    outcome, treatment, qualifying, positive, saturated = _saturated_case(3, 3)
    _coefficients_on_constant_cells(
        outcome, treatment, qualifying, positive, msm=None, contrast=saturated
    )
    assert calls == 3


@pytest.mark.parametrize("block", [1, 3, 7, 4096])
def test_working_model_check_is_unchanged(monkeypatch, block) -> None:
    monkeypatch.setattr(projection_leverage, "_PATTERN_BLOCK", block)
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(8, 40))
        levels = rng.integers(0, 3, n)
        arms = (0.0, 1.0)
        terms = int(rng.integers(2, 4))
        design = np.zeros((n, 2, terms))
        for k, arm in enumerate(arms):
            design[:, k, 0] = 1.0
            design[:, k, 1] = arm
            if terms == 3:
                design[:, k, 2] = arm * (levels == 1)
        weights = (rng.random((n, 2)) > 0.3).astype(float)
        msm = SimpleNamespace(design=design, weights=weights, arms=arms)
        treatment = rng.integers(0, 2, n).astype(float)
        outcome = rng.integers(0, 2, n).astype(float)
        positive = rng.random(n) > 0.1
        qualifying = positive.copy()
        expected = _cells_reference(
            outcome, treatment, qualifying, positive, msm=msm, contrast=None
        )
        found = _coefficients_on_constant_cells(
            outcome, treatment, qualifying, positive, msm=msm, contrast=None
        )
        assert found == expected


def test_a_saturated_working_model_reports_its_constant_cell() -> None:
    # One pattern with both arms weighted gives two cells for two terms: saturated. Arm 1's
    # outcome is constant, so the coefficient on the arm reads a constant cell.
    n = 20
    design = np.zeros((n, 2, 2))
    design[:, :, 0] = 1.0
    design[:, 1, 1] = 1.0
    msm = SimpleNamespace(design=design, weights=np.ones((n, 2)), arms=(0.0, 1.0))
    treatment = np.tile([0.0, 1.0], n // 2)
    outcome = np.where(treatment == 1.0, 1.0, np.arange(n) % 2).astype(float)
    ones = np.ones(n, dtype=bool)
    found = _coefficients_on_constant_cells(outcome, treatment, ones, ones, msm=msm, contrast=None)
    assert found
    assert found == _cells_reference(outcome, treatment, ones, ones, msm=msm, contrast=None)


@pytest.mark.parametrize("block", [1, 3, 7, 4096])
def test_positions_read_the_rows_of_the_whole_design(monkeypatch, block) -> None:
    # X159-F5: the caller passes the full design and the rows it reads, not a subset copy.
    monkeypatch.setattr(projection_leverage, "_PATTERN_BLOCK", block)
    rng = np.random.default_rng(20261218)
    for _ in range(300):
        n = int(rng.integers(10, 60))
        terms = int(rng.integers(1, 5))
        levels = rng.integers(0, int(rng.integers(1, terms + 3)), n)
        design = _indicator_design(levels, terms)
        rows = np.sort(rng.choice(n, size=int(rng.integers(6, n + 1)), replace=False))
        treatment = rng.integers(0, 2, rows.size).astype(float)
        outcome = rng.integers(0, 2, rows.size).astype(float)
        positive = rng.random(rows.size) > 0.15
        whole = SimpleNamespace(design=design, pair=(1.0, 0.0))
        subset = SimpleNamespace(design=design[rows], pair=(1.0, 0.0))
        expected = _cells_reference(
            outcome, treatment, positive, positive, msm=None, contrast=subset
        )
        found = _coefficients_on_constant_cells(
            outcome, treatment, positive, positive, msm=None, contrast=whole, positions=rows
        )
        assert found == expected


def test_the_pattern_scan_holds_a_block_not_the_design() -> None:
    # X159-F5: np.unique over the whole basis held about five copies of it. The block scan
    # holds one block and a key per pattern; the reference shows the witness can fail.
    import tracemalloc

    n, terms = 160_000, 64
    levels = np.arange(n) % terms
    design = _indicator_design(levels, terms)
    contrast = SimpleNamespace(design=design, pair=(1.0, 0.0))
    treatment = (np.arange(n) % 2).astype(float)
    outcome = ((np.arange(n) // 2) % 2).astype(float)
    ones = np.ones(n, dtype=bool)

    if tracemalloc.is_tracing():
        pytest.skip("an outer tracemalloc session is running")

    def peak(function) -> int:
        tracemalloc.start()
        try:
            function(outcome, treatment, ones, ones, msm=None, contrast=contrast)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert peak(_coefficients_on_constant_cells) < 0.25 * design.nbytes
    assert peak(_cells_reference) > design.nbytes


def test_the_score_weights_are_the_plain_form_at_any_block(monkeypatch) -> None:
    # X159-F5: the blocked score weights and scale against their plain forms, bitwise, with
    # blocks that split the rows unevenly.
    from cleverly.fluctuation import _score

    rng = np.random.default_rng(5)
    h = rng.normal(size=(1001, 7))
    h[::9] = -0.0
    weights = rng.normal(size=1001)
    mask = rng.random(1001) > 0.3
    plain_weights = np.abs(weights[mask])[:, None] * np.abs(h[mask])
    plain = np.zeros_like(h)
    plain[mask] = plain_weights
    for block in (1, 13, 4096):
        monkeypatch.setattr(_score, "_SCORE_BLOCK", block)
        assert np.array_equal(_score.absolute_score_weights(h, weights, mask), plain_weights)
        assert np.array_equal(_score.score_scale(h, weights, mask), plain.mean(axis=0))


@pytest.mark.parametrize("scale", ["difference", "log_ratio"])
def test_a_projection_s_influence_curves_do_not_depend_on_the_block(monkeypatch, scale) -> None:
    # X159-F5: the curves are built a block of rows at a time; blocks of 7 rows and one block
    # give the same fit to rounding.
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    import cleverly
    from cleverly.bases import Additive, Linear, Modifiers, interactions
    from cleverly.inference import influence

    rng = np.random.default_rng(7)
    n = 600
    x = rng.normal(size=(n, 3))
    a = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.4 * a + 0.3 * x[:, 0] + 0.3 * a * x[:, 1]))))
    frame = pd.DataFrame(x, columns=["x0", "x1", "x2"]).assign(a=a, y=y)
    modifiers = Modifiers(["x0", "x1"], domains={"x0": (-5, 5), "x1": (-5, 5)}, outside="clip")
    model = interactions(Additive(Linear(["x0"]), Linear(["x1"])), order=2)
    study = cleverly.CausalStudy(
        frame,
        design=cleverly.PointTreatment(outcome="y", treatment="a", adjustment=["x0", "x1", "x2"]),
    )
    effect = study.identify(cleverly.ConditionalContrast(modifiers, model=model, scale=scale))

    def fit():
        result = effect.estimate(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
        )
        return result.to_frame().select_dtypes("number").to_numpy(dtype=float)

    whole = fit()
    monkeypatch.setattr(influence, "_INFLUENCE_BLOCK", 7)
    blocked = fit()
    assert np.allclose(blocked, whole, rtol=1e-12, atol=1e-15, equal_nan=True)


def test_a_singular_projection_jacobian_raises_without_a_warning(monkeypatch) -> None:
    # The blocked curves keep np.linalg.solve's refusal of an exactly singular Jacobian, and
    # scipy's LinAlgWarning does not come first (X159-F5 review).
    import dataclasses

    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    import cleverly
    from cleverly import effect_modification
    from cleverly.bases import Linear, Modifiers

    original = effect_modification.EffectModificationSet.project
    calls = 0

    def singular(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        fit = original(self, *args, **kwargs)
        return dataclasses.replace(fit, jacobian=np.zeros_like(fit.jacobian))

    monkeypatch.setattr(effect_modification.EffectModificationSet, "project", singular)
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(size=(n, 2))
    a = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.4 * a + 0.3 * x[:, 0]))))
    frame = pd.DataFrame(x, columns=["x0", "x1"]).assign(a=a, y=y)
    study = cleverly.CausalStudy(
        frame, design=cleverly.PointTreatment(outcome="y", treatment="a", adjustment=["x0", "x1"])
    )
    modifiers = Modifiers(["x0"], domains={"x0": (-5, 5)}, outside="clip")
    effect = study.identify(cleverly.ConditionalContrast(modifiers, model=Linear(["x0"])))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
            effect.estimate(
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                random_state=0,
            )
    assert calls > 0


# Mammen multiplier fill: the band's draws, written into the buffer in fewer passes.

SHAPES = [(1, 1), (1, 7), (1, 9), (3, 1), (5, 8), (4, 1001), (257, 33)]


def _reference_fill(rng: np.random.Generator, out: np.ndarray) -> None:
    """The Mammen branch as it was written before the change, verbatim."""
    flags = rng.integers(0, 2**32, size=out.shape, dtype=np.uint32) < _MAMMEN_THRESHOLD
    np.copyto(out, _MAMMEN_HIGH)
    np.copyto(out, _MAMMEN_LOW, where=flags)


VIEWS = ["contiguous", "leading block", "strided", "transposed", "fortran"]


def _view(name: str) -> tuple[np.ndarray, np.ndarray]:
    """A buffer prefilled with NaN, and the part of it a fill must write."""
    base = np.full((12, 70), np.nan, order="F" if name == "fortran" else "C")
    target = {
        "contiguous": base,
        "leading block": base[:5],
        "strided": base[::2, ::3],
        "transposed": base.T,
        "fortran": base,
    }[name]
    return base, target


@pytest.mark.parametrize("shape", SHAPES)
def test_mammen_fill_is_bitwise_the_reference(shape: tuple[int, int]) -> None:
    rng, twin = np.random.default_rng(31), np.random.default_rng(31)
    out, expected = np.full(shape, np.nan), np.full(shape, np.nan)
    _fill_multipliers(rng, out, "mammen")
    _reference_fill(twin, expected)
    assert out.tobytes() == expected.tobytes()
    # The generator is left where the reference leaves it, so the next block is unchanged.
    assert rng.bit_generator.state == twin.bit_generator.state


@pytest.mark.parametrize("name", VIEWS)
def test_mammen_fill_writes_every_element_of_a_view(name: str) -> None:
    (base, target), (twin_base, twin_target) = _view(name), _view(name)
    rng, twin = np.random.default_rng(32), np.random.default_rng(32)
    _fill_multipliers(rng, target, "mammen")
    _reference_fill(twin, twin_target)
    assert base.tobytes() == twin_base.tobytes()
    assert not np.isnan(target).any()
    assert rng.bit_generator.state == twin.bit_generator.state


def test_mammen_points_are_exact_in_the_two_pass_write() -> None:
    # Both steps are exact, not rounded: LOW - HIGH and (LOW - HIGH) + HIGH are doubles.
    low, high = Fraction(float(_MAMMEN_LOW)), Fraction(float(_MAMMEN_HIGH))
    step = _MAMMEN_LOW - _MAMMEN_HIGH
    assert Fraction(float(step)) == low - high
    assert Fraction(float(step + _MAMMEN_HIGH)) == low
    assert -0.0 + _MAMMEN_HIGH == _MAMMEN_HIGH
    out = np.empty((7, 500))
    _fill_multipliers(np.random.default_rng(33), out, "mammen")
    bits = set(np.unique(out.view(np.uint64)).tolist())
    assert bits == set(np.array([_MAMMEN_LOW, _MAMMEN_HIGH]).view(np.uint64).tolist())


def test_mammen_reference_catches_swapped_points() -> None:
    # Mutation control: a fill with the two points swapped, or with HIGH - LOW as the step,
    # differs from the reference, so the byte test above can see either mistake.
    rng, twin = np.random.default_rng(34), np.random.default_rng(34)
    expected = np.empty((3, 50))
    _reference_fill(twin, expected)
    flags = rng.integers(0, 2**32, size=(3, 50), dtype=np.uint32) < _MAMMEN_THRESHOLD
    swapped = flags * (_MAMMEN_HIGH - _MAMMEN_LOW) + _MAMMEN_LOW
    wrong_step = flags * (_MAMMEN_HIGH - _MAMMEN_LOW) + _MAMMEN_HIGH
    assert swapped.tobytes() != expected.tobytes()
    assert wrong_step.tobytes() != expected.tobytes()
