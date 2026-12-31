"""Factor trials of separable risk differences, X334 T11."""

from dataclasses import replace

import numpy as np
import pytest

from cleverly.inference._hidden import (
    Node,
    PolicyRecord,
    Population,
    _factor_gaps,
    _groups,
    hidden_variance,
)
from cleverly.inference.delta import reference_quantile
from cleverly.longitudinal.separable import SeparableTarget, _FactorRecord, _FactorTrials


def _trial_records():
    n = 400
    arm = np.repeat([1, 0], 200)
    death, event = np.zeros((2, n, 2), dtype=bool)
    death[:10, 0] = death[10:20, 1] = True
    death[200:220, 0] = death[238:250, 1] = True
    event[220:238, 0] = event[250:265, 1] = True
    risk = np.ones_like(death)
    risk[:, 1] = ~(death[:, 0] | event[:, 0])
    d = np.broadcast_to([[20 / 200, 10 / 200], [12 / 162, 10 / 190]], (n, 2, 2))
    h = np.broadcast_to([[18 / 180, 0], [15 / 150, 0]], (n, 2, 2))
    g = np.full((n, 2), 0.5)
    none = np.zeros((2, 2), bool)
    trials = _FactorTrials(
        risk,
        (death, event),
        (d, h),
        (g, g),
        (g, g),
        np.stack([d, (1 - d) * h], axis=-1),
        0,
        (-30.0, 30.0),
        (none, none, h[0] == 0, none),
    )
    node = Node(arm, g, g, risk[:, 0])
    pop = Population(
        np.arange(n), np.ones(n), event.any(axis=1).astype(float), (2, "Y"), (node, node)
    )

    def plan(levels):
        target = SeparableTarget(str(levels), levels, "event", "Y", 2)
        chances = np.broadcast_to(np.isin([0, 1], levels).astype(float), g.shape)
        return PolicyRecord(
            pop,
            (chances, chances),
            (g, g),
            (g[:, 0], g[:, 0]),
            factor_levels=levels,
            factors=_FactorRecord(trials, target),
        )

    return plan((0, 1)), plan((1, 0)), plan((0, 0))


def test_swapped_and_static():
    one, swapped, static = _trial_records()
    expected = (0.9 * (1 - 0.025 ** (1 / 190)) / reference_quantile(0.05)) ** 2
    assert expected == pytest.approx(7.79564959e-5, rel=1e-9)
    for other, psi, variance, death_mass in [
        (swapped, -0.176, 7.7353e-4, 0.2707631578947368),
        (static, -0.165, 6.88875e-4, 0.26433333333333336),
    ]:
        assert one.shared(other) and not one.identical(other)
        assert hidden_variance(one, other, 0.05) == pytest.approx(expected, abs=1e-15)
        assert hidden_variance(other, one, 0.05) == pytest.approx(expected, abs=1e-15)
        groups = _groups(one, other, 0.05)
        assert len(groups) == 3
        score = sum(sign * e for _, sign, e, _ in groups)
        assert np.sum(score**2) / 400**2 == pytest.approx(variance, abs=1e-15)
        gaps = _factor_gaps(one, other)
        assert sum(abs(g).sum() for j, _, g in gaps if j == 0) / 400 == pytest.approx(death_mass)
        assert one.factors.trials.events[1][200:].sum() / 200 == pytest.approx(0.165)
        assert next(v for j, s, _, v in groups if j == 1 and s == 1) == pytest.approx(
            expected, abs=1e-15
        )
        # Integrate the two conditional Y hazards with the comparator's D survival.
        d, h = other.factors.trials.targeted
        a, b = other.factor_levels
        y = (1 - d[0, :, a]) * h[0, :, b]
        assert -(y[0] + (1 - d[0, 0, a] - y[0]) * y[1]) == pytest.approx(psi)


def test_first_death_has_no_gap():
    one, _, static = _trial_records()

    def first(r):
        f = r.factors
        target = replace(f.target, role="competing", cause="D", horizon=1)
        return replace(
            r, population=replace(r.population, target=(1, "D")), factors=replace(f, target=target)
        )

    assert first(one).identical(first(static))
    assert hidden_variance(first(one), first(static), 0.05) == 0


def test_g49_signed_scores_recover_the_curve():
    from tests.unit.test_measured_targets import _fit

    result = _fit("G49.in_sample")
    a, b = [result[f"cif_regimen[{arm}, relapse @ t=2]"] for arm in ("sep10", "sep01")]
    one, zero = a._record, b._record
    assert one.factors.trials is zero.factors.trials
    assert hidden_variance(one, zero, 0.05) == 0
    trials = one.factors.trials
    d, h = trials.targeted

    def risk(r):
        x, y = r.factor_levels
        inc = (1 - d[:, :2, x]) * h[:, :2, y]
        return inc[:, 0] + (1 - d[:, 0, x] - inc[:, 0]) * inc[:, 1]

    score = sum(sign * e for _, sign, e, _ in _groups(one, zero, 0.05))
    w = one.population.weights
    expected = (score + w * (risk(one) - risk(zero) - (a.psi - b.psi))) / w.mean()
    np.testing.assert_allclose(expected, a.influence_curve - b.influence_curve, rtol=0, atol=1e-14)


def test_weighted_censored_trials_and_raw_order():
    """Five totals computed independently with evidence/separable.py parts and added."""
    one, swapped, static = _trial_records()
    trials = one.factors.trials
    d, _ = trials.targeted
    w = np.where(np.arange(400) % 3 == 0, 2.0, 0.5)
    raw = np.full((400, 2, 2), 0.5)
    raw[200:260, 0, 1] = 0.001
    bounded = np.maximum(raw, 0.1)
    risk = trials.at_risk.copy()
    risk[30:50] = False
    q = np.full_like(d, 0.02)
    q[80:150, :, 1] = 0.6
    shared = replace(
        trials,
        at_risk=risk,
        raw=tuple(raw.transpose(2, 0, 1)),
        bounded=tuple(bounded.transpose(2, 0, 1)),
        hazards=np.stack([d, (1 - d) * q], axis=3),
    )

    def plan(x, role):
        target = replace(x.factors.target, role=role)
        return replace(
            x,
            population=replace(x.population, weights=w),
            factors=replace(x.factors, trials=shared, target=target),
        )

    for role, values in (
        ("event", (0.0067650296381128495, 0.004720658590831818)),
        ("competing", (0.005377677120228476, 2.5902104750791913e-05)),
    ):
        for other, value in zip((swapped, static), values, strict=True):
            assert hidden_variance(plan(one, role), plan(other, role), 0.05) == pytest.approx(
                value, abs=1e-15
            )

    # The bound ties every first-visit Y trial at level one. Only the raw
    # mechanism isolates the 60 high-mass rows without a follower.
    raw[:, :, 1] = 0.1
    raw[200:260, 0, 1] = 0.001
    bounded[:, :, 1] = 0.1
    assert hidden_variance(plan(one, "event"), plan(swapped, "event"), 0.05) == pytest.approx(
        0.004720658590831818, abs=1e-15
    )
