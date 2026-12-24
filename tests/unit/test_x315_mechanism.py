"""Exact controls for the X315 development mechanism. No draws or fits."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from cleverly.estimators._nuisance import Propensity
from tests.diagnostics.x315_block_noise import mechanism as m
from tests.diagnostics.x315_block_noise.mechanism import tmle
from tests.diagnostics.x315_block_noise.mechanism_blocks import (
    Blocks,
    difference,
    h_statistic,
    membership,
    transfer,
)
from tests.diagnostics.x315_block_noise.mechanism_support import veto


def groups(low=80, score=0.45):
    y = np.repeat([1, 0, 1, 0], [low, 200 - low, 200 - low, low])
    g = np.repeat([score, 1 - score], 200)
    raw = np.column_stack((1 - g, g))
    return m.Inputs(
        raw,
        raw,
        raw,
        y,
        np.ones(400),
        0,
        {"mean_bounds": None, "conditional_bounds": None, "auto_bound": 0.01},
    )


def test_support_bypass(monkeypatch):
    x = groups(20, 0.4)
    p = np.full_like(x.raw, 0.5)
    result, record = m.diagnose(x, "guarded", p, p, None)
    assert record["branch"] == "20" and record["reason"].startswith("sparse:")
    assert record["changed"] == []
    counts = record["diagnostics"]["support"]
    for a in range(2):
        name = f"mean:{a}"
        for k, ratio, sparse in (("20", 9, True), ("160", 1.5, False)):
            read = counts[k][name]
            assert read["label_count"] == pytest.approx(
                (20 * ratio**2 + 180) ** 2 / (20 * ratio**4 + 180)
            )
            assert read["sparse"] is sparse
            assert read["carrier_concentrated"] is False
        mask = x.columns == a
        residual = np.tile([-1, 1], 100)
        for v, total in [
            (result, 20 * 100 + 180 * (10 / 9) ** 2),
            (x.version(160), 20 * (20 / 7) ** 2 + 180 * (40 / 21) ** 2),
        ]:
            curve = residual / v.mean[mask, a]
            assert curve.sum() == pytest.approx(0)
            assert (curve**2).sum() == pytest.approx(total)
    monkeypatch.setattr(m, "veto", lambda *_: None)
    with pytest.raises(ValueError, match="guard audit"):
        m.diagnose(x, "guarded", p, p, None)


def test_bridge_and_fixed_levels():
    x = groups()
    p = np.full(400, 0.5)
    q = np.repeat([0.45, 0.55], 200)
    ids = np.repeat([0, 1], 200)
    block = Blocks(q, p, x.columns, x.weights, ids, None)
    pooled = replace(block, ids=ids * 0)
    empirical = np.repeat([0.4, 0.6], 200)
    np.testing.assert_allclose(block.factor(x.columns), 2 * empirical)
    np.testing.assert_allclose(pooled.factor(x.columns), 1)
    np.testing.assert_allclose(block.calibrated(p), p)
    np.testing.assert_allclose(block.calibrated(empirical), empirical)
    pieces = block.pieces(p, q)
    for key in ("assignment", "composition"):
        np.testing.assert_allclose(pieces[key], np.repeat([-0.1, 0.1], 200))
    diff = difference(block, pooled, p, q)
    assert diff["assignment_x_composition"] == pytest.approx(0.01)
    assert diff["rms_observed"] == pytest.approx(0.2)
    for version in ("p20", "q20", "p160", "q160"):
        result, _ = m.diagnose(x, version, np.column_stack((p, p)), x.raw, None)
        expected = p if version.startswith("p") and version.endswith("20") else x.raw[:, 1]
        if version == "p160":
            expected = x.raw[:, 1] * (0.5 / 0.45 + 0.5 / 0.55) / 2
        np.testing.assert_allclose(result.mean[:, 1], expected)
        np.testing.assert_allclose(result.mean[:, 0], expected[::-1])


def test_weight_and_mask_mutations():
    w = np.array([2.0, 1.0, 3.0, 0.0])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    p = np.array([0.5, 0.5, 0.5, np.nan])
    shape = np.full(4, 0.5)
    ids = np.zeros(4, dtype=int)
    b = Blocks(shape, shape, y, w, ids, None)
    np.testing.assert_allclose(b.calibrated(y), 1 / 3)
    np.testing.assert_allclose(b.calibrated(1 - y), 2 / 3)
    assert b.summary(p, p, y)["min_true"] == 0.5
    assert not np.allclose(replace(b, w=np.ones(4)).calibrated(y), b.calibrated(y))
    order = [3, 2, 0, 1]
    perm = replace(b, w=w[order], indicator=y[order])
    np.testing.assert_allclose(perm.factor(y[order]), b.factor(y)[order])
    empty = replace(b, ids=np.array([0, 1, 1, 2]))
    info = empty.summary(p, p, y)
    assert info["unsupported_blocks"] == 2 and info["factors"]["excluded_mass"] == 4
    np.testing.assert_allclose(empty.calibrated(y), [np.nextafter(1.0, 0.0), 0.5, 0.5, 0.5])
    assert info["cap_hits"] == 1
    assert replace(empty, bounds=(0.2, 0.8)).summary(p, p, y)["bound_hits"] == 1
    assert membership(ids, b.carriers) == membership(ids + 4, b.carriers)
    assert membership(ids, b.carriers) == membership(empty.ids, b.carriers)


def test_h_enumeration_and_transfer():
    fixed = []
    selected = []
    for y in product((0, 1), repeat=2):
        args = (np.ones(2), np.array(y), np.full(2, 0.5))
        fixed.append(h_statistic([0, 0], *args))
        selected.append(h_statistic(y, *args))
    assert np.mean(fixed) == 0
    assert np.mean(selected) == 0.125
    np.testing.assert_array_equal(
        transfer([0, 0.5, 0.51, 1], np.array([0.25, 0.75]), np.arange(2)), [0, 0, 1, 1]
    )


def test_all_references():
    x = groups()
    raw = np.tile([0.2, 0.3, 0.5], (600, 1))
    x = replace(
        x,
        raw=raw,
        mean=raw,
        conditional=raw,
        columns=np.tile([0, 1, 2], 200),
        weights=np.tile([1.0, 2.0, 4.0], 200),
    )
    counts = x.compare()
    assert len(counts["20"]) == 15
    for ref in range(3):
        v = x.version(20, ref)
        for a, b in ((ref, (ref + 1) % 3), ((ref + 1) % 3, ref)):
            own = x.columns == a
            np.testing.assert_allclose(
                v.conditional[own, b] / v.conditional[own, a], 2.0 ** (b - a)
            )
            read = counts["20"][f"ref:{ref}:pair:{a}:{b}"]
            assert read["label_count"] == pytest.approx(400)
            assert read["carrier_count"] == pytest.approx(200)


def test_veto_members():
    old = {
        "sparse": True,
        "carrier_count": 140.0,
        "carrier_concentrated": False,
        "flat_concentrated": False,
    }
    for name in ("mean:1", "ref:0:pair:1:0", "ref:1:pair:0:1"):

        def compare(name=name, **diff):
            return veto({name: old}, {name: {**old, **diff}})

        assert compare(carrier_count=180.0) is None
        assert compare(carrier_count=None)
        assert compare(sparse=False)
        assert compare(carrier_concentrated=True)
        assert compare(flat_concentrated=True)


def test_thresholds():
    y = np.repeat([1, 0, 1, 0], [20, 300, 300, 20])
    s = np.full(640, 0.5)
    w = np.ones_like(s)
    b = Blocks(s, s, y, w, np.repeat([0, 1], 320), None)
    assert b.screen() is None
    w[0] = 0.5
    assert b.screen() == "rare_level"
    assert replace(b, w=5 * w).screen() == "rare_level"
    assert replace(b, w=np.ones_like(w)).screen() is None
    one = replace(b, ids=np.zeros(640, dtype=int), indicator=np.arange(640) < 160)
    assert one.screen() is None
    w[0] = 0
    assert one.screen() == "few_carriers"


def test_scoped_override_and_eligibility():
    x = groups()
    p = np.full_like(x.raw, 0.5)
    engine = tmle.TMLE(cross_fit=False)
    data = SimpleNamespace(
        treatment_kind="discrete",
        is_continuous_treatment=False,
        has_intermediate=False,
        arm_codes=(0.0, 1.0),
        treatment=x.columns,
        weights=x.weights,
        effective_n=400.0,
        cluster=None,
        strata=None,
        replicates=None,
        delta_name=None,
        treatment_delta_name=None,
        has_missing_outcome=False,
        has_missing_treatment=False,
    )
    nuisance = SimpleNamespace(
        propensity=Propensity(x.raw, data.arm_codes),
        riesz=None,
        regimes=None,
        policies=None,
        incremental=None,
        msm=None,
        effect_modification=None,
        treatment_observation=None,
    )

    def read():
        return engine._variance_mechanism(
            data, nuisance, (0.01, 0.99), (0.01, 0.99), 0.0, auto_mean=True, auto_conditional=True
        )

    original = tmle.TMLE._variance_mechanism
    callee = tmle.variance_mechanism
    production = read()
    baseline = x.version(20)
    assert not np.allclose(production.mean, baseline.mean)
    for name in ("raw", "20", "override20", "guarded", "80", "160", "p20", "q20", "p160", "q160"):
        with m.override(name, p, p) as trace:
            result = read()
            again = read()
            assert (result is None) == (name == "raw")
            if result is not None:
                np.testing.assert_array_equal(result.mean, again.mean)
            if name in ("20", "override20"):
                np.testing.assert_array_equal(result.mean, baseline.mean)
                np.testing.assert_array_equal(result.conditional, baseline.conditional)
            if name == "guarded":
                np.testing.assert_array_equal(result.mean, production.mean)
                np.testing.assert_array_equal(result.conditional, production.conditional)
                assert trace.record()["branch"] == "160"
                assert set(trace.record()["changed"]) == {
                    "mean:0",
                    "mean:1",
                    "pair:0:1",
                    "pair:1:0",
                }
            np.testing.assert_array_equal(trace.weights, x.weights)
    for field in (
        "cluster",
        "strata",
        "replicates",
        "delta_name",
        "treatment_delta_name",
        "has_missing_outcome",
        "has_missing_treatment",
    ):
        blocked = SimpleNamespace(**{**vars(data), field: True})
        assert not m.eligible(engine, blocked)
    with pytest.raises(IndexError), m.override("guarded", p[:3], p):
        read()
    assert tmle.TMLE._variance_mechanism is original
    assert tmle.variance_mechanism is callee
