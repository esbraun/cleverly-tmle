"""Small direct fits on enumerated histories. No worker or study stream is involved."""

from __future__ import annotations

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


@pytest.mark.parametrize("label", ["weighted_t5", "clustered_t5"])
def test_no_l_changes_units_only(logs, label):
    frame = _long(5, 1)
    frame["id"] = np.arange(len(frame)) // 2
    mean.fit_label(label, frame)
    log = _read(logs, "outcome")
    assert {r.ratio.columns for r in log.ratios} == {7}
    if label == "clustered_t5":
        assert any(r.ratio.unit.endswith("clusters") for r in log.ratios)
    else:
        for r in log.ratios:
            if r.ratio.unit == "plan_rows":
                risk = frame[(int(r.plan[-1]) == frame.A) & (frame.time >= r.visit)]
                weights = 1 + 0.5 * risk.W1
                assert r.ratio.units == pytest.approx(weights.sum() ** 2 / (weights**2).sum())


@pytest.mark.parametrize(("label", "arms", "width"), [("policy_t5", 2, 15), ("mtp_t5", 6, 47)])
def test_single_policy_block(logs, label, arms, width):
    frame = _wide(5, arms)
    policy.fit_label(label, frame)
    log = _read(logs, "outcome")
    assert {r.plan for r in log.ratios} == set(policy.study.REGIMENS[policy.SCENARIO_OF[label]])
    assert {r.ratio.unit for r in log.ratios} == {"level_rows", "plan_rows", "events"}
    for r in log.ratios:
        assert r.ratio.columns == (7 if r.ratio.unit == "level_rows" else width)
        risk = frame[frame[f"Y{r.visit}"].notna()]
        # q(1|W)=1 excludes untreated followers in these two strata only.
        # The modified policy reads every observed dose, including dose five.
        if arms == 2 and r.plan == "baseline policy":
            risk = risk[~((risk.W1 == 1) & (risk.W2 >= 2) & (risk.A == 0))]
        if r.ratio.unit == "level_rows":
            assert r.ratio.units == risk.groupby("A" if arms == 2 else "D").size().min()
        elif r.ratio.unit == "plan_rows":
            assert r.ratio.units == len(risk)


@pytest.mark.parametrize("owner", [hazard, curve])
def test_shared_competing_risk_rows_exclude_earlier_cause(logs, owner):
    frame = _long(4, 2)
    # Death is absent at the last visit. There is no fitted regression to log.
    frame.loc[(frame.time == 4) & (frame.event == 2), "event"] = 0
    owner.fit_label("competing_t4", frame)
    log = _read(logs, "hazard")
    assert {r.cause for r in log.ratios if r.visit == 4} == {"relapse"}
    selected = log.read(["arm0"], ["death"], 3)
    assert {(r.cause, r.visit) for r in selected} == set(product(("relapse", "death"), range(1, 4)))
    for r in selected:
        assert r.ratio.columns == (7 if r.ratio.unit == "level_rows" else 15)
        if r.ratio.unit == "risk_rows":
            earlier = (frame.time == r.visit) & (frame.event == 1) & (r.cause == "death")
            assert r.ratio.units == ((frame.time >= r.visit) & ~earlier).sum()


def test_s3_distinguishes_static_dynamic_and_stochastic_masks(logs):
    frame = _wide(3, 3)
    curve.fit_label("policy_t3", frame)
    log = _read(logs, "hazard")
    assert {r.plan for r in log.ratios if r.ratio.unit == "level_rows"} == {
        "arm0",
        "rule",
        "policy",
    }
    for r in log.ratios:
        assert r.ratio.columns == (4 if r.ratio.unit == "level_rows" else 6)
        if r.ratio.unit == "level_rows":
            risk = frame[frame[f"Y{r.visit}"].notna()]
            assert (
                r.ratio.units
                == {
                    "arm0": (risk.A == 0).sum(),
                    "rule": (risk.A == risk.W1).sum(),
                    "policy": risk.groupby("A").size().min(),
                }[r.plan]
            )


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
