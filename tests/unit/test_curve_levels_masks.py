"""Small direct fits on enumerated histories. No worker or study stream is involved."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest

from cleverly.longitudinal import estimator
from cleverly.longitudinal._node_widths import WidthLog
from tests.studies import canonical_point_survival_crossfit as split
from tests.studies import canonical_point_survival_curve_crossfit as split_hazard
from tests.studies import canonical_survival_node_bounds as bounded
from tests.studies import point_survival_curve_properties as curve
from tests.studies import point_survival_hazard_properties as hazard
from tests.studies import point_survival_policies_properties as policy
from tests.studies import point_survival_properties as mean
from tests.studies import survival_node_bounds_law as law
from tests.studies import survival_node_bounds_properties as bounds


@pytest.fixture
def logs(monkeypatch):
    captured = []

    class Observed(WidthLog):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured.append(self)

    monkeypatch.setattr(estimator, "WidthLog", Observed)
    return captured


def _read(logs, role):
    log = logs.pop().widths
    assert log.unread is None and log.ratios
    assert all(r.role == role and not r.lower_bound for r in log.ratios)
    return log


def _wide(visits, arms, *, evolving=False):
    # Each history has an event at each possible time and extra survivors.
    # Arm zero is largest so a static arm cannot mimic the policy minimum.
    rows = []
    for a, w, x in product(range(arms), range(2), range(4)):
        for history in product((0, 1), repeat=visits - 1 if evolving else 0):
            for event in range(1, visits + 4 + (arms - 1 - a) + w):
                row = {"A" if arms != 6 else "D": a, "W1": w, "W2": x}
                for t in range(1, visits + 1):
                    if evolving and t > 1:
                        row[f"L{t}"] = history[t - 2] if event >= t else np.nan
                    row[f"C{t}"] = 1.0 if event >= t else np.nan
                    row[f"Y{t}"] = float(t == event) if event >= t else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("constant", [False, True])
def test_evolving_plan_horizon_and_fractional_response(logs, constant):
    frame = _wide(3, 3, evolving=True)
    if constant:
        frame.loc[(frame.A == 2) & (frame.Y3 == 1), "Y3"] = 0
    mean.fit_label("three_arm_t3", frame)
    log = _read(logs, "outcome")
    for k in (1, 2, 3):
        for a in (0, 1, 2):
            ratios = log.read([f"arm{a}"], [None], k)
            visits = set(range(1, k + 1))
            if constant and k == 3 and a == 2:
                visits.remove(3)
            assert {(r.visit, r.ratio.unit) for r in ratios} == set(
                product(visits, ("plan_rows", "events"))
            )
            for r in ratios:
                assert (r.plan, r.horizon, r.cause) == (f"arm{a}", k, None)
                t = r.visit
                assert r.ratio.columns == {1: 7, 2: 15, 3: 31}[t]
                risk = frame[(a == frame.A) & frame[f"Y{t}"].notna()]
                # With saturation and no censoring each fractional regression
                # preserves the total number of subsequent events in this arm.
                events = risk[[f"Y{j}" for j in range(t, k + 1)]].sum().sum()
                expected = (
                    len(risk)
                    if r.ratio.unit == "plan_rows"
                    else 4 * min(events, len(risk) - events)
                )
                assert r.ratio.units == pytest.approx(expected)


def _long(visits, causes):
    rows = []
    for a, w, x in product(range(2), range(2), range(4)):
        for t, cause in product(range(1, visits + 1), range(1, causes + 1)):
            rows.append((a, w, x, t, cause))
        rows.extend([(a, w, x, visits, 0)] * (4 + w + a))
    return pd.DataFrame(rows, columns=["A", "W1", "W2", "time", "event"])


def _key(r):
    return r.plan, r.cause, r.horizon, r.visit, r.ratio.unit


def _check(ratios, expected):
    """Check multiplicities before looking up any individual regression."""
    assert Counter(map(_key, ratios)) == Counter(expected.keys()), "ratio roster"
    for r in ratios:
        columns, units = expected[_key(r)]
        assert r.ratio.columns == columns
        assert r.ratio.units == pytest.approx(units), f"wrong units for {_key(r)}"


def _kish(mass):
    return mass.sum() ** 2 / (mass**2).sum()


@pytest.mark.parametrize("label", ["weighted_t5", "clustered_t5"])
def test_no_l_changes_units_only(logs, label):
    frame = _long(5, 1)
    frame["id"] = np.arange(len(frame)) // 2
    mean.fit_label(label, frame)
    log = _read(logs, "outcome")
    clustered = label == "clustered_t5"
    # Each two-person cluster lies entirely in one arm. The first follower
    # indicator alone has chi-square 160 on 79 df, inherited by every prefix.
    assert frame.groupby("id")["A"].nunique().eq(1).all()
    expected = {}
    for a, k in product((0, 1), range(1, 6)):
        for t in range(1, k + 1):
            risk = frame[(a == frame.A) & (frame.time >= t)]
            weights = 1 + (0 if clustered else 0.5) * risk.W1
            key = (f"arm{a}", None, k, t)
            if clustered:
                masses = weights.groupby(risk["id"]).sum()
                expected[*key, "plan_clusters"] = (7, _kish(masses))
            else:
                expected[*key, "plan_rows"] = (7, _kish(weights))
            # Within each saturated W stratum the fractional response preserves
            # subsequent event totals. Both w and w squared are constant there.
            event = (risk.event == 1) & (risk.time <= k)
            expected[*key, "events"] = (7, 4 * min(_kish(weights[event]), _kish(weights[~event])))
    _check(log.ratios, expected)


@pytest.mark.parametrize(("label", "arms", "width"), [("policy_t5", 2, 15), ("mtp_t5", 6, 47)])
def test_single_policy_block(logs, label, arms, width):
    frame = _wide(5, arms)
    policy.fit_label(label, frame)
    log = _read(logs, "outcome")
    expected = {}
    intervention = "baseline policy" if arms == 2 else "baseline minus one"
    for plan, k in product(("natural course", intervention), range(1, 6)):
        for t in range(1, k + 1):
            risk = frame[frame[f"Y{t}"].notna()]
            # q(1|W)=1 excludes untreated followers in these two strata only.
            # The modified policy reads every observed dose, including dose five.
            if plan == "baseline policy":
                risk = risk[~((risk.W1 == 1) & (risk.W2 >= 2) & (risk.A == 0))]
            minimum = risk.groupby("A" if arms == 2 else "D").size().min()
            events = risk[[f"Y{j}" for j in range(t, k + 1)]].sum().sum()
            key = (plan, None, k, t)
            expected[*key, "level_rows"] = (7, minimum)
            expected[*key, "plan_rows"] = (width, len(risk))
            expected[*key, "events"] = (width, 4 * min(events, len(risk) - events))
    _check(log.ratios, expected)
    missing = (intervention, None, 5, 2, "level_rows")
    with pytest.raises(AssertionError, match="ratio roster"):
        _check([r for r in log.ratios if _key(r) != missing], expected)


@pytest.mark.parametrize("owner", [hazard, curve])
def test_shared_competing_risk_rows_exclude_earlier_cause(logs, owner):
    frame = _long(4, 2)
    # Death is absent at the last visit. There is no fitted regression to log.
    frame.loc[(frame.time == 4) & (frame.event == 2), "event"] = 0
    owner.fit_label("competing_t4", frame)
    log = _read(logs, "hazard")
    expected = {}
    for cause, code in (("relapse", 1), ("death", 2)):
        for t in range(1, 5 if code == 1 else 4):
            earlier = (frame.time == t) & (frame.event == 1) & (code == 2)
            risk = frame[(frame.time >= t) & ~earlier]
            events = ((risk.time == t) & (risk.event == code)).sum()
            expected[None, cause, None, t, "risk_rows"] = (15, len(risk))
            expected[None, cause, None, t, "events"] = (15, 4 * min(events, len(risk) - events))
            for a in (0, 1):
                expected[f"arm{a}", cause, None, t, "level_rows"] = (7, (a == risk.A).sum())
    _check(log.ratios, expected)
    selected = log.read(["arm0"], ["death"], 3)
    _check(
        selected,
        {key: value for key, value in expected.items() if key[0] in (None, "arm0") and key[3] <= 3},
    )
    pooled = expected[None, "death", None, 2, "risk_rows"][1]
    wrong = [
        replace(r, ratio=replace(r.ratio, units=pooled))
        if _key(r) == ("arm0", "death", None, 2, "level_rows")
        else r
        for r in log.ratios
    ]
    with pytest.raises(AssertionError, match="wrong units"):
        _check(wrong, expected)


def test_s3_distinguishes_static_dynamic_and_stochastic_masks(logs):
    frame = _wide(3, 3)
    curve.fit_label("policy_t3", frame)
    log = _read(logs, "hazard")
    expected = {}
    for t in range(1, 4):
        risk = frame[frame[f"Y{t}"].notna()]
        events = risk[f"Y{t}"].sum()
        expected[None, None, None, t, "risk_rows"] = (6, len(risk))
        expected[None, None, None, t, "events"] = (6, 4 * min(events, len(risk) - events))
        expected["arm0", None, None, t, "level_rows"] = (4, (risk.A == 0).sum())
        expected["rule", None, None, t, "level_rows"] = (4, (risk.A == risk.W1).sum())
        expected["policy", None, None, t, "level_rows"] = (4, risk.groupby("A").size().min())
    _check(log.ratios, expected)


def test_outer_splits_have_no_training_ratios(logs):
    frame = _wide(3, 3, evolving=True)
    frame = pd.concat([frame] * 3, ignore_index=True)
    split.fit("three_arm", frame)
    mean.fit_label("three_arm_t3", frame, n_folds=split.N_FOLDS)
    split_hazard.fit(_long(5, 1))
    assert logs == []


def test_bound_necessity_width_and_pair(logs):
    estimates = []
    for restriction in ("declared", bounds.NECESSITY_BOUNDS):
        fit = bounded.fit(
            bounded.MEAN_MODEL,
            law.exact_frame(),
            weights="weight",
            bounds=restriction,
            **bounds.necessity_learners(),
        )
        assert bounds._converged(bounded.MEAN_MODEL, fit)
        log = _read(logs, "outcome")
        assert {r.ratio.columns for r in log.ratios} == {3}
        estimates.append(fit.psi(bounds.F5_ARM1))
    sd = law.efficiency_sd(bounds.F5_ARM1, intercept_only=True) / np.sqrt(bounds.NECESSITY_N)
    displacement = (np.asarray(estimates) - law.TRUTH[bounds.F5_ARM1]) / sd
    assert abs(displacement[0]) < 1e-3
    assert displacement[1] == pytest.approx(0.604, abs=5e-3)


@pytest.mark.parametrize("label", ["survival_t5", "competing_t4", "continuous_t4", "end_of_study"])
def test_static_baseline_only(logs, label):
    if label == "end_of_study":
        frame = _long(2, 1).rename(columns={"event": "Y"}).assign(C1=1.0, C2=1.0)
    elif label == "continuous_t4":
        frame = _long(4, 1)
        frame["time"] = frame.time.map({1: 0.5, 2: 1.0, 3: 2.0, 4: 3.0})
    else:
        frame = _long(4, 2) if label == "competing_t4" else _long(5, 1)
    mean.fit_label(label, frame)
    log = _read(logs, "outcome")
    assert {r.ratio.columns for r in log.ratios} == {7}
