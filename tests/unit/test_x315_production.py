"""X315. Fixed partitions and exact support decisions on final variance arrays."""

import itertools
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from cleverly.estimators import _propensity_calibration as cal
from tests.diagnostics.x315_block_noise import mechanism as diagnostic
from tests.diagnostics.x315_block_noise.mechanism_support import audit, support, veto


def _inputs(scores, counts):
    raw = np.repeat(scores, np.sum(counts, axis=1), axis=0)
    columns = np.concatenate([np.repeat(np.arange(len(row)), row) for row in counts])
    return diagnostic.Inputs(
        raw,
        raw,
        raw,
        columns,
        np.ones(len(raw)),
        0,
        {"mean_bounds": None, "conditional_bounds": None, "auto_bound": 0.01},
    )


def _check(x, branch):
    """The audited development decision at fb2d39d7d9ed, including every encoded pair."""
    expected, record = diagnostic.diagnose(x, "guarded", x.raw, x.raw, None)
    assert record["branch"] == str(branch)
    actual = replace(x, options={**x.options, "guard": True}).version(20)
    for field in ("mean", "conditional", "max_weight_ratio"):
        np.testing.assert_allclose(
            getattr(actual, field), getattr(expected, field), atol=1e-10, rtol=1e-9
        )
    assert not np.array_equal(actual.mean, x.version(180 - branch).mean)
    return actual


def test_two_levels_pool_with_shape_and_balance():
    x = _inputs([[0.55, 0.45], [0.45, 0.55]], [[120, 80], [80, 120]])
    pooled = _check(x, 160)
    scale = (80 / Fraction(9, 20) + 120 / Fraction(11, 20)) / 400
    for a in (0, 1):
        own = x.columns == a
        old = x.version(20).mean[:, a]
        np.testing.assert_allclose(old, np.where(x.raw[:, a] < 0.5, 0.4, 0.6))
        g = pooled.mean[:, a]
        np.testing.assert_allclose(g, x.raw[:, a] * float(scale), rtol=1e-9, atol=1e-10)
        assert g.max() / g.min() == pytest.approx(11 / 9, rel=1e-9)
        assert (1 / g[own]).sum() == pytest.approx(400, rel=1e-9)
        odds = pooled.conditional[own, 1 - a] / pooled.conditional[own, a]
        np.testing.assert_allclose(odds, 1 / g[own] - 1, rtol=1e-9, atol=1e-10)
        assert odds.sum() == pytest.approx(200, rel=1e-9)
    order = np.arange(400) * 137 % 400
    shuffled = replace(
        x,
        raw=x.raw[order],
        mean=x.mean[order],
        conditional=x.conditional[order],
        columns=x.columns[order],
        weights=8 * x.weights,
    )
    other = _check(shuffled, 160)
    np.testing.assert_allclose(other.mean, pooled.mean[order], rtol=1e-9, atol=1e-10)


def test_rare_region_keeps_resolution():
    x = _inputs([[0.8, 0.2], [0.5, 0.5]], [[1980, 20], [1000, 1000]])
    kept = _check(x, 20)
    np.testing.assert_allclose(kept.mean[:2000, 1], 1 / 100, atol=1e-10, rtol=1e-9)
    assert x.version(160).mean[0, 1] > 0.1


def test_positive_rows_and_weighted_frequency_cutoffs():
    y = np.repeat([1.0, 0.0, 1.0, 0.0], [20, 300, 300, 20])
    ids = np.repeat([0, 1], 320)
    w = np.ones(640)
    for value, ok in [(0.5, False), (1.0, True), (2.0, True)]:
        w[0] = value
        # 20/320 = (320/640)/8 exactly with unit weights.
        assert bool(cal._can_pool(y, w, ids)) is ok
        assert bool(cal._can_pool(y, w * 8, ids)) is ok
    for n in (159, 160, 161):
        weights = np.ones(640)
        weights[: 200 - n] = 0
        carriers = (np.arange(640) < 200).astype(float)
        assert bool(cal._can_pool(carriers, weights, ids * 0)) is (n >= 160)
    for mass in (0.0, 1.0):
        w[20:320] = mass
        assert not cal._can_pool(y, w, ((y == 0) & (ids == 0)).astype(int))


def test_nonreference_pair_alone_vetoes():
    x = _inputs([[0.09, 0.55, 0.36], [0.12, 0.35, 0.53]], [[20, 740, 240], [200, 60, 740]])
    # Marginal 20/1000 > .11/8, but 20/760 < (220/1020)/8. Numeric bounds
    # isolate this one frequency screen from all support transitions.
    bounds = (0.3, 0.7)
    shape = x.raw.clip(*bounds)
    x = replace(
        x,
        mean=shape,
        conditional=shape,
        options={"mean_bounds": bounds, "conditional_bounds": bounds, "auto_bound": 0.01},
    )
    screens = {k: level.screen() for k, level, _, _ in x.components(20, x.raw, x.raw)}
    assert {k: v for k, v in screens.items() if v} == {"pair:0:1": "rare_level"}
    counts = x.compare()
    assert veto(counts["20"], counts["160"]) is None
    for ref in range(3):
        kept = _check(replace(x, reference=ref), 20)
        np.testing.assert_array_equal(kept.mean, x.version(20).mean)


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_undefined_on_pair_rank_vetoes_every_reference(weight, monkeypatch):
    x = _inputs([[0.3, 0.36, 0.34], [0.36, 0.3, 0.34]], [[90, 110, 100], [110, 90, 100]])
    bounds = (0.25, 0.75)
    x = replace(
        x, options={"mean_bounds": bounds, "conditional_bounds": bounds, "auto_bound": 0.01}
    )
    with np.errstate(all="raise"):
        for observed in (0, 1):
            raw = x.raw.copy()
            weights = x.weights.copy()
            row = np.flatnonzero(x.columns == observed)[0]
            weights[row] = weight
            raw[row] = [1, 0, 0]
            shape = raw.clip(*bounds)
            current = replace(x, raw=raw, mean=shape, conditional=shape, weights=weights)
            for ref in range(3):
                case = replace(current, reference=ref)
                baseline, pooled = case.version(20), case.version(160)
                assert not np.array_equal(baseline.mean, pooled.mean)
                actual = replace(case, options={**case.options, "guard": True}).version(20)
                # The only undefined pair is 1/2. A row of arm 0 is outside it.
                expected = pooled if observed == 0 else baseline
                np.testing.assert_array_equal(actual.mean, expected.mean)
                np.testing.assert_array_equal(actual.conditional, expected.conditional)
                assert np.isfinite(actual.conditional).all()
                assert (actual.conditional > 0).all()
        # No other guard forces this fallback.
        monkeypatch.setattr(cal, "_pair_ranks_defined", lambda raw, columns: True)
        bypass = replace(current, options={**current.options, "guard": True}).version(20)
        np.testing.assert_array_equal(bypass.mean, current.version(160).mean)
        with pytest.raises(ValueError, match="defined raw pair ranks"):
            current.pair(1, 2, 20, x.raw, x.raw)


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("bounds", [None, (0.3, 0.7)])
def test_undefined_pair_baseline_ties_only_the_undefined_row(clustered, bounds):
    # A small fit. The three true carrier fractions are 1/4, 1/2 and 3/4.
    # The middle group includes a carrier whose raw pair share is undefined.
    x = _inputs(
        [[0.6, 0, 0.4], [0.4, 0.3, 0.3], [0.2, 0.6, 0.2]], [[0, 25, 75], [0, 50, 50], [0, 75, 25]]
    )
    raw = x.raw.copy()
    raw[100] = [1, 0, 0]
    shape = raw.clip(0.2, 0.8)
    cluster = np.arange(300) if clustered else None
    with np.errstate(all="raise"):
        for a, b in ((1, 2), (2, 1)):
            _, rank, _, _ = cal._pair_inputs(raw, shape, a, b, x.columns)
            expected = np.repeat([0, 0.5, 0.75], 100)
            rates = np.repeat([0.25, 0.5, 0.75], 100)
            if a == 2:
                expected, rates = 1 - expected, 1 - rates
            np.testing.assert_allclose(rank, expected, atol=1e-15)
            assert rank[100] == rank[101] == 0.5
            if bounds is not None:
                rates = rates.clip(*bounds)
            odds = cal.pair_odds(
                raw, shape, a, b, x.columns, x.weights, 20, cluster=cluster, bounds=bounds
            )
            np.testing.assert_allclose(odds, np.where(x.columns == a, 1 / rates - 1, 0))


def _reader(a, kind, ratio, *, n=200, arms=2):
    """Change just the first carrier's final weight, never the flat block."""
    values = np.full((arms * n, arms), 0.5)
    v = cal.VarianceMechanism(values.copy(), values.copy(), 1.0)
    matrix = v.mean if kind == "mean" else v.conditional
    matrix[a, a] /= ratio
    return v


@pytest.mark.parametrize("kind", ["mean", "pair"])
@pytest.mark.parametrize("a", [0, 1])
def test_each_transition_is_a_veto_in_both_directions(kind, a):
    columns, w = np.tile([0, 1], 200), np.ones(400)
    name = f"mean:{a}" if kind == "mean" else f"ref:0:pair:{a}:{1 - a}"
    # K crosses 160 well before concentration. Then both labels are sparse
    # but concentration changes, and finally concentration masks a stable sparse label.
    versions = [_reader(a, kind, r) for r in (1, 6, 30, 40)]
    metrics = []
    for v in versions:
        read = support(v, columns, w, 0)
        assert read == audit(v, columns, w, 0)
        metrics.append((read[name]["sparse"], read[name]["carrier_concentrated"]))
    assert metrics == [(False, False), (True, False), (True, True), (True, True)]
    for old, new in itertools.pairwise(versions):
        for left, right in ((old, new), (new, old)):
            assert bool(cal._same_support(left, right, columns, w, 0)) is (new is versions[-1])
    w[columns == a] = 0
    assert not cal._same_support(versions[0], versions[0], columns, w, 0)


def test_carrier_crossing_and_unrelated_sparse_pair_are_not_vetoes():
    columns, w = np.tile([0, 1, 2], 200), np.ones(600)
    old, new = (_reader(1, "pair", r, arms=3) for r in (1, 3))
    for v in (old, new):
        v.conditional[2, 2] /= 6
    for v, below in ((old, False), (new, True)):
        read = support(v, columns, w, 0)
        assert read["ref:0:pair:2:0"]["sparse"]
        target = read["ref:0:pair:1:0"]
        assert (target["carrier_count"] < 160) is below
        assert not target["sparse"]
    assert cal._same_support(old, new, columns, w, 0)


def test_label_and_concentration_equality():
    # Exactly 160 equally weighted carriers pass. A single unequal row drops K below.
    columns, w = np.tile([0, 1], 160), np.ones(320)
    baseline, changed = (_reader(0, "mean", r, n=160) for r in (1, 1.1))
    assert not cal._same_support(baseline, changed, columns, w, 0)
    # Exactly two carriers attain the concentration boundary (A=B=1/2).
    columns, w = np.tile([0, 1], 2), np.ones(4)
    baseline, changed = (_reader(0, "mean", r, n=2) for r in (1, 1.1))
    assert not cal._same_support(baseline, changed, columns, w, 0)


def test_reference_permutation_and_unrequested_pair_transition(monkeypatch):
    x = _inputs([[0.3, 0.36, 0.34], [0.36, 0.3, 0.34]], [[90, 110, 100], [110, 90, 100]])
    for ref in range(3):
        pooled = _check(replace(x, reference=ref), 160)
        np.testing.assert_array_equal(pooled.mean, x.version(160).mean)

    original = cal._same_support

    def damage_other_reference(old, new, columns, weights, reference, **options):
        if reference == 1:
            # Alter only 2:1 at reference 1. Its two encoded columns are
            # placeholders for the requested reference 0.
            new.conditional[columns == 2, 1] *= 0.01
            new.conditional[np.flatnonzero(columns == 2)[0], 1] = 0.5
        return original(old, new, columns, weights, reference, **options)

    monkeypatch.setattr(cal, "_same_support", damage_other_reference)
    kept = replace(x, options={**x.options, "guard": True}).version(20)
    np.testing.assert_array_equal(kept.mean, x.version(20).mean)


def test_equal_merge_cost_favors_lower_neighbor():
    # Equal masses on the outsides, equal rate gaps of 1/8, only the middle
    # misses 160. An upper-neighbour tie break gives the opposite partition.
    x = _inputs([[0.6, 0.4], [0.5, 0.5], [0.4, 0.6]], [[320, 192], [64, 64], [192, 320]])
    _, ids = cal.calibrate(x.raw[:, 1], x.columns, x.weights, 160)
    np.testing.assert_array_equal(ids, np.repeat([0, 1], [640, 512]))
    _check(x, 160)


def test_weighted_frequency_reverses_the_whole_fit():
    x = _inputs([[0.56, 0.44], [0.44, 0.56]], [[300, 20], [20, 300]])
    x = replace(
        x,
        options={
            "mean_bounds": (0.44, 0.56),
            "conditional_bounds": (0.44, 0.56),
            "auto_bound": 0.01,
        },
    )
    _check(x, 160)
    w = x.weights.copy()
    w[300] = 0.5
    weighted = replace(x, weights=w)
    counts = weighted.compare()
    assert veto(counts["20"], counts["160"]) is None
    _check(weighted, 20)


def test_masked_transition_and_nonfinite_counts_still_veto():
    from cleverly._inference_status import SPARSE_ARM_STATUS, precedent_status

    columns, w = np.tile([0, 1], 200), np.ones(400)
    old, new = (_reader(0, "mean", r) for r in (6, 1))
    hidden = "working_mechanism_plugin"
    for v, sparse in ((old, True), (new, False)):
        read = support(v, columns, w, 0)["mean:0"]
        assert read["sparse"] is sparse
        status = SPARSE_ARM_STATUS if sparse else "influence_curve"
        assert precedent_status([hidden, status]) == hidden
    assert not cal._same_support(old, new, columns, w, 0)
    for matrix in (new.mean, new.conditional):
        matrix[0, 0] = np.nan
        assert not cal._same_support(new, new, columns, w, 0)
        matrix[0, 0] = 0.5
