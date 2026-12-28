"""The shift of a contrast whose policies share an unseen treatment history (X355).

``net_by_hand`` forms the shift unit by unit from the design of the laws here.  It shares no code
with :mod:`cleverly.inference.unseen_history`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from cleverly.inference.unseen_history import LastVisitErrors, UnseenShift, UnseenShifts
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen, SequentialIPW

from ._unseen_history_support import (
    GROUP_COLUMNS,
    LATE_COLUMNS,
    UNSEEN,
    Constant,
    drawn,
    group_law,
    late_plan,
    late_start,
    logistic,
    quiet,
    record,
    share_of,
    table,
)

LEARNERS: dict[str, Any] = {
    "outcome_learner": logistic(),
    "pseudo_learner": LinearRegression(),
    "treatment_learner": logistic(),
    "censoring_learner": logistic(),
    "random_state": 0,
    "simultaneous": False,
}
ROUTES: dict[str, tuple[Any, dict[str, Any]]] = {
    "LTMLE": (LTMLE, {"n_folds": 1}),
    "five folds": (LTMLE, {"n_folds": 5}),
    "SDR": (SDR, {"n_folds": 1}),
}

#: ``(first, late, stay)``: the chance of level 1 at visit 1, and at visit 2 after level 0 and 1.
#: ``narrow`` sends no unit from (1) to (1, 0), so its regression leaves those followers out.
PLANS = {"wide": (0.5, 0.3, 0.5), "even": (0.8, 0.3, 0.5), "narrow": (0.7, 0.4, 1.0)}


def plan(name: str, first: float, late: float, stay: float) -> DynamicRegimen:
    def second(h: Any) -> np.ndarray:
        return share_of(np.where(np.asarray(h["A1"]) == 1, stay, late), h)

    # One late start for all is a label: a level of its own and no draw.
    at_two: Any = 1 if late == stay == 1.0 else drawn(second, f"{name} 2")
    return DynamicRegimen(name, (drawn(lambda h: share_of(first, h), f"{name} 1"), at_two))


def panel(scale: float = 0.0) -> pd.DataFrame:
    """Nobody without treatment at visit 1 has it at visit 2.  Each probability is declared .5."""
    frame = table({(0, 0): 400, (1, 0): 200, (1, 1): 200}, seed=4)
    rng = np.random.default_rng(6)
    chance = 0.2 + 0.2 * frame["W"] + 0.3 * frame["A2"] * frame["W"] + 0.2 * (1 - frame["A1"])
    frame["Y"] = (rng.random(len(frame)) < chance).astype(int)
    if scale:
        frame["Y"] = scale * (frame["Y"] + rng.normal(size=len(frame)))
    return frame.assign(half=0.5)


def fitted(frame: pd.DataFrame, plans: dict[str, Any], route: str = "LTMLE", **extra: Any) -> Any:
    weights = "weight" if "weight" in frame else None
    estimator, options = ROUTES[route]
    regimens = {name: plan(name, *values) for name, values in plans.items()}
    known = {node: {0: "half", 1: "half"} for node in ("A1", "A2")}
    return quiet(
        lambda: estimator(regimens, **(LEARNERS | options | extra)).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            treatment_probabilities=known,
            weights=weights,
            mechanism_law=None if weights is None else "target",
        )
    )


def mean(name: str) -> str:
    return f"ey_regimen[{name}]"


def net_by_hand(
    result: Any, frame: pd.DataFrame, plans: dict[str, Any], slopes: Sequence[float], sds: Any
) -> float:
    """Over the units without treatment at visit 1: what two or more means can move together."""
    predicted, scale = [], float(np.ptp(frame["Y"])) if frame["Y"].nunique() > 2 else 1.0
    for name in plans:
        step = next(f for f in result.fits.values() if f.regimen.label == name).steps[1]
        by_arm = step.targeted_by_arm
        predicted.append(step.targeted if by_arm is None else by_arm[:, 1])
    total = 0.0
    weight = frame.get("weight", pd.Series(np.ones(len(frame))))
    for unit in np.flatnonzero(frame["A1"] == 0):
        mass = [
            slope * weight[unit] / weight.sum() * (1 - first) / 0.5 * late
            for slope, (first, late, _) in zip(slopes, plans.values(), strict=True)
        ]
        lead = max(range(len(mass)), key=lambda c: abs(mass[c]))
        net = sds[lead] * abs(sum(mass)) + sum(
            abs(m) * scale * abs(p[unit] - predicted[lead][unit])
            for m, p in zip(mass, predicted, strict=True)
        )
        total += min(net, sum(sd * abs(m) for sd, m in zip(sds, mass, strict=True)))
    return total


def binary_sds(result: Any, plans: dict[str, Any]) -> list[float]:
    values = [result[mean(name)].psi for name in plans]
    return [float(np.sqrt(p * (1 - p))) for p in values]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("other", ["even", "narrow"])
def test_a_shared_history_counts_once(route: str, other: str) -> None:
    """The reported contrast and one the user forms.  ``narrow`` predicts differently there."""
    plans = {name: PLANS[name] for name in ("wide", other)}
    frame = panel()
    result = fitted(frame, plans, route, reference=other)
    sds = binary_sds(result, plans)
    expected = net_by_hand(result, frame, plans, (1.0, -1.0), sds)
    apart = sum(result[mean(name)].unseen.shift for name in plans)
    assert 0.0 < expected < 0.9 * apart
    reported = result[f"ate_regimen[wide vs {other}]"]
    assert reported.unseen.shift == pytest.approx(expected, rel=1e-8)
    own = result.contrast(lambda p: p[0] - p[1], [mean("wide"), mean(other)])
    assert own.unseen.shift == pytest.approx(expected, rel=1e-5)


def test_the_observation_weights_enter_the_shared_part() -> None:
    plans = {name: PLANS[name] for name in ("wide", "narrow")}
    frame = panel().assign(weight=np.linspace(0.2, 1.8, 800))
    result = fitted(frame, plans, reference="narrow")
    expected = net_by_hand(result, frame, plans, (1.0, -1.0), binary_sds(result, plans))
    assert result["ate_regimen[wide vs narrow]"].unseen.shift == pytest.approx(expected, rel=1e-8)


def test_the_difference_of_the_predictions_counts() -> None:
    """Without it the shift would be the difference of the two shares alone."""
    plans = {"wide": PLANS["wide"], "narrow": PLANS["narrow"]}
    result = fitted(panel(), plans, reference="narrow")
    shares = [record(result, name).share for name in plans]
    sds = binary_sds(result, plans)
    alone = max(sds) * abs(shares[0] - shares[1])
    assert result["ate_regimen[wide vs narrow]"].unseen.shift > 1.05 * alone


def test_a_label_at_the_last_visit_is_read_at_its_level() -> None:
    plans = {"wide": PLANS["wide"], "label": (0.7, 1.0, 1.0)}
    frame = panel()
    result = fitted(frame, plans, reference="label")
    expected = net_by_hand(result, frame, plans, (1.0, -1.0), binary_sds(result, plans))
    assert result["ate_regimen[wide vs label]"].unseen.shift == pytest.approx(expected, rel=1e-8)


def test_a_continuous_outcome_reads_its_own_unit() -> None:
    plans = {"wide": PLANS["wide"], "narrow": PLANS["narrow"]}
    shifts = []
    for scale in (1.0, 250.0):
        result = fitted(panel(scale), plans, reference="narrow", outcome_learner=LinearRegression())
        shifts.append(result["ate_regimen[wide vs narrow]"].unseen.shift)
        apart = sum(result[mean(name)].unseen.shift for name in plans)
        assert 0.0 < shifts[-1] < 0.9 * apart
    assert shifts[1] == pytest.approx(250.0 * shifts[0], rel=1e-6)


def test_three_means_and_a_ratio_read_their_slopes() -> None:
    frame = panel()
    result = fitted(frame, PLANS, reference="narrow")
    sds = binary_sds(result, PLANS)
    names = [mean(name) for name in PLANS]
    three = result.contrast(lambda p: p[0] - 0.7 * p[1] - 0.3 * p[2], names)
    expected = net_by_hand(result, frame, PLANS, (1.0, -0.7, -0.3), sds)
    assert three.unseen.shift == pytest.approx(expected, rel=1e-5)
    two = {name: PLANS[name] for name in ("wide", "narrow")}
    slopes = (1 / result[names[0]].psi, -1 / result[names[2]].psi)
    ratio = result.ratio(names[0], names[2])
    by_hand = net_by_hand(result, frame, two, slopes, [sds[0], sds[2]])
    assert ratio.unseen.shift == pytest.approx(by_hand, rel=1e-8)


def test_two_equal_policies_have_no_shift() -> None:
    """Rounding must not decide: the contrast is zero, and so is its standard error."""
    for scale in (0.0, 250.0):
        learner = LinearRegression() if scale else logistic()
        plans = {"wide": PLANS["wide"], "same": PLANS["wide"]}
        frame = panel(scale).assign(weight=np.linspace(0.5, 1.5, 800))
        result = fitted(frame, plans, reference="same", outcome_learner=learner)
        contrast = result["ate_regimen[wide vs same]"]
        assert contrast.unseen.shift == 0.0
        assert contrast.inference != UNSEEN


def test_a_weighted_mean_keeps_the_sum() -> None:
    """It predicts its own value in the empty history, so two policies have two errors.

    A late start has no effect here, and the policies differ in who keeps the treatment.  The
    contrast of the weighted means is wrong by half that difference.
    """
    frame = table({(0, 0): 400, (1, 0): 200, (1, 1): 200}, seed=4).assign(half=0.5)
    frame["Y"] = (np.random.default_rng(8).random(800) < 0.2 + 0.5 * frame["A2"]).astype(int)
    regimens = {"keep": plan("keep", 0.5, 0.3, 0.9), "stop": plan("stop", 0.5, 0.3, 0.1)}
    known = {node: {0: "half", 1: "half"} for node in ("A1", "A2")}
    result = quiet(
        lambda: SequentialIPW(regimens, reference="stop", simultaneous=False).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            treatment_probabilities=known,
        )
    )
    contrast = result["ate_regimen[keep vs stop]"]
    apart = sum(result[mean(name)].unseen.shift for name in regimens)
    assert contrast.unseen.shift == pytest.approx(apart, rel=1e-10)
    assert contrast.inference == UNSEEN


def test_an_infinite_shift_is_not_read_as_shared() -> None:
    item = LastVisitErrors(np.array([1]), np.array([0.1]), np.array([0.3]), 0.4)
    shifts = np.array([0.04, 0.04, np.inf])
    held = UnseenShifts(("a", "b", "c"), shifts, (item, item, None), ((None, 2),) * 2 + (None,))
    assert UnseenShift(held, np.array([1.0, -1.0, 0.0])).shift == 0.0
    assert UnseenShift(held, np.array([1.0, -1.0, 1.0])).shift == np.inf


def test_rounding_left_by_two_equal_means_is_no_shift() -> None:
    item = LastVisitErrors(np.array([1]), np.array([0.1]), np.array([0.3]), 0.4)
    stored = np.full(2, np.nextafter(0.1 * 0.4, 1.0))
    held = UnseenShifts(("a", "b"), stored, (item, item), ((None, 2),) * 2)
    assert UnseenShift(held, np.array([1.0, -1.0])).shift == 0.0


def test_an_earlier_visit_keeps_the_sum() -> None:
    """Three visits: the error at visit 2 is one of two targets, and the one at visit 3 of one."""
    frame = late_start(1500)
    regimens = {"one": late_plan(0.3, "one", 0.5), "two": late_plan(0.3, "two", 0.7)}
    options = LEARNERS | {"n_folds": 1, "reference": "two", "horizons": [2, 3]}
    result = quiet(lambda: LTMLE(regimens, **options).fit(frame, **LATE_COLUMNS))

    def level(name: str, horizon: int) -> Any:
        return result[f"risk_regimen[{name} @ t={horizon}]"]

    sds = [float(np.sqrt(level(n, 3).psi * (1 - level(n, 3).psi))) for n in ("one", "two")]
    early = [record(result, name).nodes[1].share for name in ("one", "two")]
    late = [record(result, name).share - e for name, e in zip(("one", "two"), early, strict=True)]
    assert min(early) > 0.0 < min(late)
    floor = sds[0] * early[0] + sds[1] * early[1]
    shift = result["ate_regimen[one vs two @ t=3]"].unseen.shift
    # Visit 3 unit by unit.  A unit without treatment at visit 2 has the chance of its path under
    # the policy, over the fitted one, times the late start of .3.
    waiting = ((frame["A2"] == 0) & (frame["C2"] == 1) & (frame["Y2"] == 0)).to_numpy()
    fits = [
        next(f for f in result.fits.values() if (f.regimen.label, f.horizon) == (name, 3))
        for name in ("one", "two")
    ]
    treated = frame["A1"].to_numpy()[waiting] == 1
    paths = np.array([np.where(treated, p * 0.2, (1 - p) * 0.7) for p in (0.5, 0.7)])
    chance = np.array([f.cumulative_unbounded[waiting, 1] for f in fits])
    mass = 0.3 * paths / chance / len(frame)
    assert mass.sum(axis=1) == pytest.approx(late, rel=1e-9)
    predicted = np.array([f.steps[2].targeted_by_arm[waiting, 1] for f in fits])
    lead = np.argmax(mass, axis=0)
    net = np.array(sds)[lead] * np.abs(mass[0] - mass[1])
    net += mass.min(axis=0) * np.abs(predicted[0] - predicted[1])
    assert shift == pytest.approx(floor + np.minimum(net, sds @ mass).sum(), rel=1e-9)
    # At horizon 2 the same visit is the last one.
    second = result["ate_regimen[one vs two @ t=2]"].unseen.shift
    assert second < 0.6 * (level("one", 2).unseen.shift + level("two", 2).unseen.shift)
    # Two horizons have two outcomes.
    across = result.contrast(
        lambda p: p[0] - p[1], ["risk_regimen[one @ t=3]", "risk_regimen[two @ t=2]"]
    )
    apart = level("one", 3).unseen.shift + level("two", 2).unseen.shift
    assert across.unseen.shift == pytest.approx(apart, rel=1e-5)


def test_a_pooled_level_keeps_the_sum() -> None:
    """The projection averages two horizons, so its level has no last visit of its own."""
    frame = group_law()
    frame["Y2"] = frame["Y1"]  # no event at visit 2, and the targeted curve falls there
    options = LEARNERS | {"n_folds": 1, "horizons": [1, 2], "isotonic": True, "reference": "two"}
    options["outcome_learner"] = Constant(0.02)
    regimens = {name: plan(name, *PLANS[key]) for name, key in (("one", "wide"), ("two", "even"))}
    result = quiet(lambda: LTMLE(regimens, **options).fit(frame, **GROUP_COLUMNS))
    names = [f"risk_regimen[{name} @ t=2]" for name in ("one", "two")]
    assert result[names[0]].psi == result["risk_regimen[one @ t=1]"].psi
    apart = sum(result[name].unseen.shift for name in names)
    assert apart > 0.0
    contrast = result["ate_regimen[one vs two @ t=2]"]
    assert contrast.unseen.shift == pytest.approx(apart, rel=1e-10)


def test_two_causes_keep_the_sum() -> None:
    frame = late_start(1500)
    side = np.random.default_rng(3).random(len(frame)) < 0.5
    for t in (1, 2, 3):
        y = frame[f"Y{t}"]
        frame[f"D{t}"], frame[f"R{t}"] = (
            y.where(side | y.isna(), 0.0),
            y.where(~side | y.isna(), 0.0),
        )
    columns = LATE_COLUMNS | {
        "outcome": {"death": ["D1", "D2", "D3"], "relapse": ["R1", "R2", "R3"]}
    }
    regimens = {"one": late_plan(0.3, "one", 0.5), "two": late_plan(0.3, "two", 0.7)}
    options = LEARNERS | {"n_folds": 1, "reference": "two", "horizons": [2]}
    result = quiet(lambda: LTMLE(regimens, **options).fit(frame, **columns))
    pair = [f"cif_regimen[one, {cause} @ t=2]" for cause in ("death", "relapse")]
    apart = sum(result[name].unseen.shift for name in pair)
    across = result.contrast(lambda p: p[0] - p[1], pair)
    assert across.unseen.shift == pytest.approx(apart, rel=1e-5)
    same = result["ate_regimen[one vs two, death @ t=2]"].unseen.shift
    assert same < 0.6 * (
        result[pair[0]].unseen.shift + result["cif_regimen[two, death @ t=2]"].unseen.shift
    )


def errors(rng: Any, means: int, cells: int, equal: bool) -> tuple[Any, Any, list[Any]]:
    """Masses, slopes and predictions of some means over the same cells, some of them unused."""
    centre = rng.random(cells)
    items = []
    for _ in range(means):
        used = np.sort(rng.choice(cells, size=cells if equal else cells - 2, replace=False))
        prediction = centre if equal else np.clip(centre + rng.normal(0, 0.1, cells), 0, 1)
        items.append(
            LastVisitErrors(
                used,
                rng.random(used.size),
                prediction[used],
                0.5 if equal else rng.uniform(0.05, 0.5),
            )
        )
    slopes = np.array([1.0, *(-rng.random(means - 1))])
    shifts = np.array([item.sd * item.mass.sum() for item in items])
    names = tuple(f"m{c}" for c in range(means))
    held = UnseenShifts(names, shifts, tuple(items), ((None, 1),) * means)
    return held, slopes, items


@pytest.mark.parametrize("means", [2, 3, 4])
def test_no_admissible_error_moves_a_contrast_further(means: int) -> None:
    """Each cell has one true value, within one standard deviation of every prediction."""
    rng = np.random.default_rng(means)
    for _ in range(200):
        held, slopes, items = errors(rng, means, 6, equal=False)
        bound = UnseenShift(held, slopes).shift
        worst = 0.0
        for cell in range(6):
            read = [
                (s, i, int(np.flatnonzero(i.index == cell)[0]))
                for s, i in zip(slopes, items, strict=True)
                if cell in i.index
            ]
            low = max((i.prediction[at] - i.sd for _, i, at in read), default=0.0)
            high = min((i.prediction[at] + i.sd for _, i, at in read), default=0.0)
            if low > high:  # no true value is that close to every prediction
                continue
            worst += max(
                (
                    abs(sum(s * i.mass[at] * (i.prediction[at] - q) for s, i, at in read))
                    for q in (low, high)
                ),
                default=0.0,
            )
        assert worst <= bound * (1 + 1e-12)
        assert bound <= float(np.abs(slopes) @ held.shifts) * (1 + 1e-12)


def test_the_bound_is_met_where_the_predictions_agree() -> None:
    held, slopes, items = errors(np.random.default_rng(0), 2, 6, equal=True)
    net = slopes[0] * items[0].mass + slopes[1] * items[1].mass
    assert UnseenShift(held, slopes).shift == pytest.approx(0.5 * np.abs(net).sum(), rel=1e-12)
