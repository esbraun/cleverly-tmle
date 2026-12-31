"""When a share in unseen treatment histories withholds an interval, and what inherits it (X355).

The share itself is tested in ``test_unseen_history_share.py``.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression

import cleverly
from cleverly import ReplicateDesign
from cleverly.exceptions import CapabilityError, PositivityWarning
from cleverly.inference.replicate import linearized_variance
from cleverly.inference.results import _judged_unseen
from cleverly.interventions import Incremental
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    LongitudinalData,
    SequentialIPW,
    SurvivalCTMLE,
    SurvivalDRTMLE,
)

from ._unseen_history_support import (
    GROUP_COLUMNS,
    LATE_COLUMNS,
    UNSEEN,
    Constant,
    Moved,
    Saturated,
    drawn,
    group_law,
    group_plan,
    interaction_model,
    late_plan,
    late_start,
    logistic,
    quiet,
    record,
    share_of,
    table,
)

ITERATED: dict[str, Any] = {"pseudo_learner": LinearRegression()}
HAZARD: dict[str, Any] = {"survival_model": "hazard", "targeting": "iterative"}
MODELS = {"iterated mean": ITERATED, "hazard": HAZARD}


def settings(**extra: Any) -> dict[str, Any]:
    return {
        "outcome_learner": logistic(),
        "treatment_learner": logistic(),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
        **extra,
    }


def late_fit(regimens: Any, frame: pd.DataFrame | None = None, **options: Any) -> Any:
    options.setdefault("censoring_learner", logistic())
    estimator = options.pop("estimator", LTMLE)
    columns = {name: options.pop(name) for name in ("id", "weights") if name in options}
    return quiet(
        lambda: estimator(
            regimens, **settings(**(options if "survival_model" in options else ITERATED | options))
        ).fit(late_start(1000) if frame is None else frame, **LATE_COLUMNS, **columns)
    )


def sd(psi: float) -> float:
    return float(np.sqrt(psi * (1 - psi)))


def possible(estimate: Any) -> float:
    """The possible shift in standard errors."""
    return float(estimate.unseen.shift / np.sqrt(estimate.variance))


# ------------------------------------------------------------------------------ T8a


@pytest.fixture(scope="module", params=MODELS)
def twins(request: Any) -> Any:
    """Two policies that differ only in how rarely they start late."""
    regimens = {
        "rare": late_plan(0.01, "rare"),
        "rarer": late_plan(0.0005, "rarer"),
    }
    return late_fit(regimens, reference="rarer", horizons=[1, 2, 3], **MODELS[request.param])


def level(name: str, horizon: int = 3) -> str:
    return f"risk_regimen[{name} @ t={horizon}]"


def twin_shift(twins: Any, slopes: tuple[float, float], horizon: int = 3) -> float:
    """By hand, what the two means of one horizon can move together.

    An error at an earlier visit is each plan's own.  At the horizon's own visit a unit that is
    untreated has one, which both plans read.  The hazard fit adds that one as well.
    """
    names, lates = ("rare", "rarer"), (0.01, 0.0005)
    sds = [sd(twins[level(name, horizon)].psi) for name in names]
    records = [record(twins, name, horizon) for name in names]
    if twins.fits and next(iter(twins.fits.values())).hazard is not None:
        parts = zip(slopes, sds, records, strict=True)
        return sum(abs(slope) * size * item.share for slope, size, item in parts)
    total = 0.0
    for slope, size, item in zip(slopes, sds, records, strict=True):
        total += abs(slope) * size * (item.nodes[horizon - 2].share if horizon > 1 else 0.0)
    if horizon == 1:
        return total
    frame = late_start(1000)
    off = (frame[f"A{horizon - 1}"] == 0) & frame[f"A{horizon}"].notna()
    steps = [
        next(
            fit.steps
            for fit in twins.fits.values()
            if fit.regimen.label == name and fit.horizon == horizon
        )
        for name in names
    ]
    for unit in np.flatnonzero(off):
        mass = [
            slope * step[horizon - 2].clever[unit] * late / len(frame)
            for slope, step, late in zip(slopes, steps, lates, strict=True)
        ]
        apart = abs(np.subtract(*[step[-1].targeted_by_arm[unit, 1] for step in steps]))
        lead = int(abs(mass[1]) > abs(mass[0]))
        together = sds[lead] * abs(sum(mass)) + abs(mass[1 - lead]) * apart
        total += min(together, sum(size * abs(m) for size, m in zip(sds, mass, strict=True)))
    return total


def test_a_contrast_is_judged_by_its_own_shift(twins: Any) -> None:
    """The means are shown.  Their difference has a far smaller standard error."""
    a, b = twins[level("rare")], twins[level("rarer")]
    assert a.inference == b.inference == "influence_curve"
    shifts = [record(twins, name).share * sd(twins[level(name)].psi) for name in ("rare", "rarer")]
    assert a.unseen.shift == pytest.approx(shifts[0], rel=1e-10)
    difference = twins["ate_regimen[rare vs rarer @ t=3]"]
    expected = twin_shift(twins, (1.0, -1.0))
    assert difference.unseen.shift == pytest.approx(expected, rel=1e-8)
    assert difference.inference == UNSEEN
    with pytest.raises(CapabilityError, match="treatment histories"):
        _ = difference.ci
    assert np.isfinite(difference.plugin_std_error)
    own = twins.contrast(lambda p: p[0] - p[1], [level("rare"), level("rarer")])
    assert own.unseen.shift == pytest.approx(expected, rel=1e-6)
    assert own.inference == UNSEEN


@pytest.mark.parametrize("kind", ["rr", "or"])
@pytest.mark.parametrize("view", ["risk", "survival"])
def test_a_ratio_reads_the_derivatives_of_its_logarithm(twins: Any, kind: str, view: str) -> None:
    slopes = []
    for name in ("rare", "rarer"):
        psi = twins[level(name)].psi
        value = psi if view == "risk" else 1 - psi
        slope = 1 / value if kind == "rr" else 1 / (psi * (1 - psi))
        slopes.append(slope)
    expected = twin_shift(twins, (slopes[0], -slopes[1]))
    ratio = twins.ratio(level("rare"), level("rarer"), kind=kind, view=view)
    assert ratio.unseen.shift == pytest.approx(expected, rel=1e-8)
    assert ratio.inference == UNSEEN


def test_a_nonlinear_contrast_reads_its_gradient(twins: Any) -> None:
    names = [level("rare"), level("rare", 2), level("rarer")]
    psi = [twins[name].psi for name in names]
    found = twins.contrast(lambda p: p[0] ** 2 - 3 * p[1] * p[2], names)
    # The first and the last are means of one horizon, and the second is of another.
    expected = twin_shift(twins, (2 * psi[0], -3 * psi[1]))
    expected += 3 * psi[2] * record(twins, "rare", 2).share * sd(psi[1])
    assert found.unseen.shift == pytest.approx(expected, rel=1e-5)


def test_a_mean_that_cancels_adds_nothing(twins: Any) -> None:
    a, b = level("rare"), level("rarer")
    found = twins.contrast(lambda p: (p[0] + p[1]) - p[0], [a, b])
    assert found.unseen.shift == pytest.approx(twins[b].unseen.shift, rel=1e-5)


def test_a_restricted_mean_adds_its_horizons(twins: Any) -> None:
    """Time lost through t = 3 sums the risks of t = 1 and 2, and a difference both plans."""
    lost = twins.rmtl("rare", 3, versus="rarer")
    expected = sum(twin_shift(twins, (1.0, -1.0), horizon) for horizon in (1, 2))
    assert lost.unseen.shift == pytest.approx(expected, rel=1e-8)
    assert lost.inference == UNSEEN


@pytest.mark.parametrize("variance", ["influence_curve", "policy_weighted"])
def test_a_shown_contrast_can_read_a_withheld_mean(variance: str) -> None:
    """The reported contrast is judged by its own shift, not by the status of its levels.

    The reference policy is so variable that the contrast's standard error hides the shift.
    """
    frame = table({(0, 0): 2000, (1, 0): 985, (1, 1): 15}, seed=2)
    result = quiet(
        lambda: LTMLE(
            {
                "q": DynamicRegimen(
                    "q",
                    (
                        drawn(lambda h: share_of(0.5, h), "a"),
                        drawn(lambda h: share_of(0.03, h), "b"),
                    ),
                ),
                "both": 1,
            },
            reference="both",
            variance=variance,
            **settings(**(ITERATED | {"treatment_learner": DummyClassifier()})),
        ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"])
    )
    mean = result["ey_regimen[q]"]
    contrast = result["ate_regimen[q vs both]"]
    assert mean.inference == UNSEEN
    assert mean.unseen.shift == pytest.approx(contrast.unseen.shift, rel=1e-12)
    assert possible(mean) >= 0.5 > possible(contrast)
    assert contrast.inference != UNSEEN
    # The mean that the contrast records is withheld too, and the contrast's interval still reads it.
    part = contrast.components[0]
    assert (part.inference, part.support.label) == (UNSEEN, mean.support.label)
    with pytest.raises(CapabilityError, match="treatment histories"):
        _ = part.ci
    assert contrast.components[1].inference != UNSEEN
    assert part._record.shared(contrast.components[1]._record)
    assert contrast.interval_scale == "skew_t"
    # A quantity the user forms keeps the rule that a withheld input withholds it.
    own = result.contrast(lambda p: p[0] - p[1], ["ey_regimen[q]", "ey_regimen[both]"])
    assert own.inference == UNSEEN


def model_moves(fit: Any, paths: list[Any]) -> np.ndarray:
    """Per coefficient, the move when the two groups of ``W`` err in opposite directions."""
    eps = 0.005

    def psi(where: Any, size: float) -> np.ndarray:
        return np.array([e.psi for e in fit(Moved(where, size)).estimates.values()])

    base = psi(lambda x: np.zeros(len(x), dtype=bool), 0.0)
    total = np.zeros(len(base))
    for path in paths:
        for group in (0, 1):

            def where(x: Any, path: Any = path, group: int = group) -> np.ndarray:
                return path(x) & (x[:, 0] == group)

            total += np.abs(psi(where, eps) - base) / eps
    return total


@pytest.mark.parametrize("link", ["identity", "logit"])
def test_a_coefficient_reads_each_unit_s_loading(link: str) -> None:
    """The policy starts late only in a tenth of the units, those of one group.

    The product of the two means of the loading and the share is far too small there.
    """
    rng = np.random.default_rng(8)
    n = 3000
    w = (rng.random(n) < 0.1).astype(int)
    a1 = rng.integers(0, 2, n)
    a2 = a1 * rng.integers(0, 2, n)
    y = (rng.random(n) < 0.25 + 0.1 * w).astype(int)
    frame = pd.DataFrame({"W": w, "A1": a1, "A2": a2, "Y": y})

    def plan(label: str, late: float) -> DynamicRegimen:
        return DynamicRegimen(
            label,
            (
                drawn(lambda h: share_of(0.5, h), "first"),
                drawn(
                    lambda h: share_of(
                        np.where(np.asarray(h["A1"]) == 1, 0.5, late * np.asarray(h["W"])), h
                    ),
                    "second",
                ),
            ),
        )

    model = interaction_model({"late": 1.0, "not": 0.0}, link)

    def fit(learner: Any) -> Any:
        return quiet(
            lambda: LTMLE(
                {"late": plan("late", 0.8), "not": plan("not", 0.0)},
                msm=model,
                **settings(**(ITERATED | {"outcome_learner": learner})),
            ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"])
        )

    result = fit(logistic())
    psi = next(f.psi_scaled for f in result.msm_fits[0].fits if f.regimen.label == "late")
    moves = model_moves(fit, [lambda x: (x[:, 1] == 0) & (x[:, 2] == 1)])
    last = result["msm_regimen[z:W]"]
    assert last.unseen.shift == pytest.approx(moves[3] * sd(psi), rel=0.05)
    assert last.unseen.shift > 5 * record_share(result, "late") * sd(psi)
    assert last.inference == UNSEEN
    # The terms of the plan without a late start read no missing history.
    assert result["msm_regimen[one]"].unseen.shift == pytest.approx(0.0, abs=1e-10)
    assert result["msm_regimen[one]"].inference != UNSEEN


def record_share(result: Any, label: str) -> float:
    fit = next(f for f in result.msm_fits[0].fits if f.regimen.label == label)
    return float(fit.unseen_history.share)


def group_tilt_frame(miss: tuple[int, ...], n: int = 1500) -> pd.DataFrame:
    """Three levels at visit 2, ``miss`` among them never seen after ``A1 = 0``."""
    rng = np.random.default_rng(5)
    w = rng.integers(0, 2, n)
    a = (rng.random(n) < 0.3 + 0.3 * w).astype(int)
    p = np.exp(np.c_[np.zeros(n), -0.5 + 0.8 * w * a - 0.6 * w * (1 - a), 0.4 * w - 0.3])
    p[np.ix_(a == 0, miss)] = 0
    p /= p.sum(axis=1, keepdims=True)
    later = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    y = (rng.random(n) < 0.2 + 0.1 * w).astype(int)
    return pd.DataFrame({"W": w, "A1": a, "A2": later, "Y": y})


@pytest.mark.parametrize(("miss", "expected"), [((2,), 0.00351), ((1, 2), 0.150)])
def test_a_tilted_coefficient_adds_the_signed_terms_by_group(
    miss: tuple[int, ...], expected: float
) -> None:
    """The absolute value of each unit's term gives .025 where the coefficient moves by .0035."""
    frame = group_tilt_frame(miss)

    def tilt(label: str, *odds: float) -> DynamicRegimen:
        return DynamicRegimen(
            label, (Incremental(1.0), Incremental({i: float(v) for i, v in enumerate(odds)}))
        )

    plans = {"t": tilt("t", 1, 4, 0.5), "n": tilt("n", 1, 1, 1)}
    model = interaction_model({"t": 1.0, "n": 0.0})

    def fit(learner: Any) -> Any:
        return quiet(
            lambda: IPSI(
                plans,
                msm=model,
                **settings(
                    **(
                        ITERATED
                        | {"outcome_learner": learner, "treatment_learner": DummyClassifier()}
                    )
                ),
            ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"], time_varying=[[], []])
        )

    def path(level: int) -> Any:
        return lambda x: (x[:, 1] == 0) & (x[:, 1 + level] == 1)

    result = fit(Moved(path(2)))
    moves = model_moves(fit, [path(level) for level in miss])
    psi = next(f.psi_scaled for f in result.msm_fits[0].fits if f.regimen.label == "t")
    found = np.array([e.unseen.shift for e in result.estimates.values()]) / sd(psi)
    np.testing.assert_allclose(found, moves, atol=2e-4 + 0.01 * moves.max())
    assert found[3] == pytest.approx(expected, rel=0.02)


def test_a_coefficient_can_move_where_its_means_do_not() -> None:
    """The terms of the two groups cancel in the mean of the tilt and add in the interaction.

    After A1 = 0 nobody has level 2.  The tilt gives it .4, and its factors average 2, so the
    units with A2 = 0 add .4 (1 - 1/2) = .2 per unit of error and those with A2 = 1 add -.2.
    There are 500 of each, 450 of the first with W = 0 and 450 of the second with W = 1.
    """
    frame = table({(0, 0): 500, (0, 1): 500, (1, 0): 100, (1, 1): 100, (1, 2): 800}, seed=0)
    untreated = [np.zeros(450), np.ones(50), np.zeros(50), np.ones(450)]
    treated = np.arange(1000) % 2
    frame["W"] = np.concatenate([*untreated, treated]).astype(int)

    def tilt(label: str, *odds: float) -> DynamicRegimen:
        levels = Incremental({level: float(value) for level, value in enumerate(odds)})
        return DynamicRegimen(label, (Incremental(1.0), levels))

    result = quiet(
        lambda: IPSI(
            {"t": tilt("t", 1, 3, 2), "n": tilt("n", 1, 1, 1)},
            msm=interaction_model({"t": 1.0, "n": 0.0}),
            **settings(**(ITERATED | {"treatment_learner": DummyClassifier()})),
        ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"], time_varying=[[], []])
    )
    fits = {fit.regimen.label: fit for fit in result.msm_fits[0].fits}
    assert fits["t"].unseen_history.share == 0.0
    # Each group is a half of the sample, so its mean moves by (450 - 50) .2 / 1000 = .08.
    interaction = result["msm_regimen[z:W]"]
    assert interaction.unseen.shift == pytest.approx(0.16 * sd(fits["t"].psi_scaled), rel=1e-6)
    assert interaction.inference == UNSEEN


def test_a_tilted_coefficient_keeps_the_bounded_weight_in_its_treatment_term() -> None:
    """After a policy whose weight the bound cuts, a natural course no longer cancels."""
    rng = np.random.default_rng(8)
    n = 3000
    w = np.arange(n) % 2
    a = (rng.random(n) < 0.92).astype(int)
    later = np.where(a == 1, rng.random(n) < 0.5, False).astype(int)
    y = (rng.random(n) < 0.2 + 0.1 * w).astype(int)
    frame = pd.DataFrame({"W": w, "A1": a, "A2": later, "Y": y})
    first = drawn(lambda h: share_of(0.5, h), "first")
    plans = {
        "t": DynamicRegimen("t", (first, Incremental(1.0))),
        "n": DynamicRegimen("n", (first, 0)),
    }

    def fit(learner: Any) -> Any:
        options = {
            "outcome_learner": learner,
            "pseudo_learner": Saturated(),
            "treatment_learner": DummyClassifier(),
        }
        return quiet(
            lambda: IPSI(
                plans,
                msm=interaction_model({"t": 1.0, "n": 0.0}),
                g_bounds=(0.2, 1.0),
                **settings(**(ITERATED | options)),
            ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"], time_varying=[[], []])
        )

    def start(x: np.ndarray) -> np.ndarray:
        if x.shape[1] == 2:  # the plan that treats nobody late keeps one treatment column
            return np.zeros(len(x), dtype=bool)
        return (x[:, 1] == 0) & (x[:, 2] == 1)

    result = fit(Moved(start))
    moves = model_moves(fit, [start])
    psi = next(f.psi_scaled for f in result.msm_fits[0].fits if f.regimen.label == "t")
    found = np.array([e.unseen.shift for e in result.estimates.values()]) / sd(psi)
    assert moves[1] > 0.1
    assert np.all(found >= moves - 1e-6)
    assert found[3] == pytest.approx(moves[3], abs=2e-3)


# ------------------------------------------------------------------------------ T8b


def test_the_band_leaves_a_withheld_estimate_out() -> None:
    result = late_fit(
        {"late": late_plan(), "never": 0}, reference="never", horizons=[1, 2, 3], simultaneous=True
    )
    withheld = {name for name, e in result.estimates.items() if e.inference == UNSEEN}
    assert {level("late", 2), level("late", 3)} <= withheld
    assert level("never") in result.simultaneous.bands
    assert withheld.isdisjoint(result.simultaneous.bands)


def test_an_isotonic_block_averages_the_shifts() -> None:
    """The projection averages the levels of two horizons, so it averages their shifts."""
    frame = group_law()
    frame["Y2"] = frame["Y1"]  # no event at visit 2, and the targeted curve falls there

    def fit(isotonic: bool) -> Any:
        return quiet(
            lambda: LTMLE(
                {"q": group_plan()},
                horizons=[1, 2],
                isotonic=isotonic,
                **settings(**(ITERATED | {"outcome_learner": Constant(0.02)})),
            ).fit(frame, **GROUP_COLUMNS)
        )

    plain, projected = fit(False), fit(True)
    raw = [plain[level("q", h)] for h in (1, 2)]
    assert raw[1].psi < raw[0].psi
    shifts = [record(plain, "q", h).shift for h in (1, 2)]
    assert shifts[0] == 0.0 < shifts[1]
    for horizon in (1, 2):
        estimate = projected[level("q", horizon)]
        assert estimate.psi == pytest.approx((raw[0].psi + raw[1].psi) / 2, rel=1e-10)
        assert estimate.unseen.shift == pytest.approx(sum(shifts) / 2, rel=1e-10)


@pytest.mark.parametrize(("learner", "withheld"), [(DummyClassifier(), True), (logistic(), False)])
def test_the_policy_covariance_is_the_one_read(learner: Any, withheld: bool) -> None:
    """The policy-weighted variance divides by the probability of the level nobody has.

    A learner that puts it near zero makes the standard error far larger than the shift.
    """
    frame = table({(0, 0): 500, (1, 0): 250, (1, 1): 250}, seed=5)
    estimate = two_visits(frame, 0.3, variance="policy_weighted", treatment_learner=learner)[
        "ey_regimen[q]"
    ]
    assert estimate.covariance_rule == "policy_weighted"
    assert (possible(estimate) >= 0.5) is withheld
    assert (estimate.inference == UNSEEN) is withheld


def test_a_truncation_replay_judges_each_bound() -> None:
    from cleverly.longitudinal.estimator import _refit_bound

    result = late_fit({"late": late_plan()}, horizons=[1, 3])
    replay = _refit_bound(result, result.repeats[0], (0.2, 1.0))
    assert replay.estimates[level("late", 3)].inference == UNSEEN
    assert replay.estimates[level("late", 1)].inference != UNSEEN
    # The share reads the weights before their bound, so the replay finds the fit's own.
    found = [fit.unseen_history.share for fit in replay.fits.values()]
    assert found == pytest.approx([fit.unseen_history.share for fit in result.fits.values()])


def test_a_saved_result_keeps_the_record(tmp_path: Any, twins: Any) -> None:
    twins.save(tmp_path / "fit.pkl")
    loaded = cleverly.load(tmp_path / "fit.pkl")
    for name, estimate in twins.estimates.items():
        assert loaded[name].inference == estimate.inference
        assert loaded[name].unseen.shift == estimate.unseen.shift
    names = [level("rare"), level("rarer")]
    assert loaded.contrast(lambda p: p[0] - p[1], names).inference == UNSEEN


def test_few_clusters_do_not_show_the_interval() -> None:
    frame = late_start(1000)
    frame["id"] = np.arange(len(frame)) % 12
    result = late_fit({"late": late_plan()}, frame, horizons=[1, 3], id="id")
    assert result[level("late", 1)].inference == "unmeasured_estimand_plugin"
    last = result[level("late", 3)]
    assert last.inference == UNSEEN
    assert last.design_status == "unmeasured_estimand_plugin"
    assert last.reference_df is None


def test_a_truncated_level_still_reaches_its_contrast() -> None:
    """The level takes the new status, and its contrast the status the level had before it."""
    frame = table({(0, 0): 30, (1, 0): 985, (1, 1): 985})
    plans = {
        "q": DynamicRegimen(
            "q", (drawn(lambda h: share_of(0.9, h), "a"), drawn(lambda h: share_of(0.5, h), "b"))
        ),
        "far": DynamicRegimen(
            "far", (drawn(lambda h: share_of(0.1, h), "a"), drawn(lambda h: share_of(0.0, h), "b"))
        ),
    }
    result = quiet(
        lambda: LTMLE(
            plans,
            reference="far",
            g_bounds=(0.6, 1.0),
            **settings(**(ITERATED | {"treatment_learner": DummyClassifier()})),
        ).fit(frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"])
    )
    mean = result["ey_regimen[q]"]
    assert mean.inference == UNSEEN
    assert mean.design_status == "truncated_cumulative_plugin"
    contrast = result["ate_regimen[q vs far]"]
    before = contrast.design_status if contrast.inference == UNSEEN else contrast.inference
    assert before == "truncated_cumulative_plugin"


@pytest.mark.parametrize(
    ("ratio", "reach", "before"),
    [(0.5, 2.0, "truncated_cumulative_plugin"), (0.5, 0.1, "influence_curve")],
)
def test_a_function_keeps_a_truncation_of_its_own_as_its_earlier_status(
    twins: Any, ratio: float, reach: float, before: str
) -> None:
    """Two means that a bound leaves alone can have a contrast that it does not."""
    levels = [
        replace(item, inference=UNSEEN, design_status="influence_curve")
        for item in twins.estimates.values()
        if item.components is None
    ][:2]
    contrast = replace(
        levels[0], unseen=None, design_status=None, bound_ratio=ratio, omission_reach=reach
    )
    judged = _judged_unseen(contrast, levels, [1.0, -1.0], lambda status: contrast.support)
    assert judged.inference == UNSEEN
    assert judged.design_status == before


def test_a_pooled_level_that_is_withheld_stays_out_of_the_band() -> None:
    """Visit 1 has a share of zero, and is averaged with visit 2, which has not."""
    frame = group_law()
    frame["Y2"] = frame["Y1"]
    result = quiet(
        lambda: LTMLE(
            {"q": group_plan(), "always": 1, "never": 0},
            reference="always",
            horizons=[1, 2],
            isotonic=True,
            **settings(**(ITERATED | {"simultaneous": True, "outcome_learner": Constant(0.02)})),
        ).fit(frame, **GROUP_COLUMNS)
    )
    withheld = {name for name, e in result.estimates.items() if not e.supplies_inference}
    assert "risk_regimen[q @ t=1]" in withheld
    assert record(result, "q", 1).share == 0.0
    assert result.simultaneous is not None
    assert not withheld & set(result.simultaneous.bands)


# ------------------------------------------------------------------------------ T8c


def grouped_fit(route: str, late: float = 0.3, groups: int = 20, **options: Any) -> Any:
    """The late start in ``groups`` groups, with a variance that refits without each of them."""
    frame = late_start(600)
    group = np.arange(len(frame)) % groups
    plans = {"late": late_plan(late), "less": late_plan(0.8 * late, "less")}
    options = {"horizons": [1, 2, 3], **ITERATED} | options
    options["censoring_learner"] = logistic()
    if route == "jackknife":
        frame["id"] = group
        options["cluster_variance"] = "jackknife"
        data = LongitudinalData.from_frame(frame, id="id", **LATE_COLUMNS)
    else:
        names = tuple(f"jk{g}" for g in range(groups))
        for g, name in enumerate(names):
            frame[name] = np.where(group == g, 0.0, groups / (groups - 1))
        frame["wt"] = 1.0
        options["replicate_variance"] = route
        # A scale that the count of the groups alone would not give.
        design = ReplicateDesign(
            columns=names, type="other", scale=0.8, rscales=(1.0,) * groups, degf=groups - 1
        )
        data = LongitudinalData.from_frame(frame, replicates=design, weights="wt", **LATE_COLUMNS)
    return quiet(lambda: LTMLE(plans, **settings(**options)).fit(data))


@pytest.mark.parametrize("route", ["jackknife", "refit"])
def test_a_function_of_a_withheld_mean_reads_the_refits(route: str) -> None:
    """The withheld mean keeps the record of its refits, so its functions have a variance."""
    result = grouped_fit(route, restricted_horizons=[3])
    early, last = level("late", 1), level("late", 3)
    assert result[early].supplies_inference
    assert result[last].inference == UNSEEN
    field = "jackknife" if route == "jackknife" else "replicate"
    assert getattr(result[last], field).covariance is getattr(result[early], field).covariance
    for estimate in (
        result.contrast(lambda p: p[1] - p[0], [early, last]),
        result.ratio(last, early),
        next(e for name, e in result.estimates.items() if name.startswith("rmst_regimen[late")),
    ):
        assert estimate.inference == UNSEEN
        assert np.isfinite(estimate.plugin_std_error)


def test_a_withheld_mean_reads_the_refits_of_a_design_with_unequal_groups() -> None:
    """One group holds nine of ten rows, so the count of the groups alone would show no interval.

    A replicate design does not read that count, and the withheld mean must not either.
    """
    frame = late_start(600)
    n, groups = len(frame), 10
    group = np.where(np.arange(n) < 540, 0, 1 + np.arange(n) % 9)
    names = tuple(f"jk{g}" for g in range(groups))
    for g, name in enumerate(names):
        frame[name] = np.where(group == g, 0.0, groups / (groups - 1))
    frame["wt"] = 1.0
    data = LongitudinalData.from_frame(
        frame,
        replicates=ReplicateDesign(columns=names, type="JK1"),
        weights="wt",
        **LATE_COLUMNS,
    )
    options = {"horizons": [1, 2, 3], "restricted_horizons": [3], **ITERATED}
    options |= {"censoring_learner": logistic(), "replicate_variance": "refit"}
    plans = {"late": late_plan(0.3), "never": 0}
    result = quiet(lambda: LTMLE(plans, **settings(**options)).fit(data))
    early, last = result[level("late", 1)], result[level("late", 3)]
    assert early.inference == "concentrated_psu_plugin"
    assert last.inference == UNSEEN
    assert last.design_status == early.inference
    assert last.replicate.covariance is early.replicate.covariance
    contrast = result.contrast(lambda p: p[1] - p[0], [level("late", 1), level("late", 3)])
    assert contrast.inference == UNSEEN
    assert np.isfinite(contrast.plugin_std_error)


@pytest.mark.parametrize("route", ["jackknife", "refit", "linearized"])
def test_the_rule_reads_the_analytic_variance(route: str, monkeypatch: Any) -> None:
    """The cutoff is set between the two standard errors, for the mean and for a contrast."""
    from cleverly.inference import unseen_history

    late, less = level("late", 3), level("less", 3)

    def difference(result: Any) -> Any:
        return result.contrast(lambda p: p[0] - p[1], [late, less])

    first = grouped_fit(route, late=0.05)
    reported = [first[late], difference(first)]
    if route == "linearized":
        # The other candidate is the curve's variance without the design's scale.
        analytic = [e.variance for e in reported]
        other = [e.replicate.influence_variance for e in reported]
    elif route == "refit":
        analytic = [linearized_variance(e, e.replicate.design) for e in reported]
        other = [e.variance for e in reported]
    else:
        analytic = [e.jackknife.influence_variance for e in reported]
        other = [e.variance for e in reported]
    for position, estimate in enumerate(reported):
        right, wrong = np.sqrt(analytic[position]), np.sqrt(other[position])
        assert abs(right / wrong - 1.0) > 1e-3
        cutoff = 2.0 * estimate.unseen.shift / (right + wrong)
        monkeypatch.setattr(unseen_history, "UNSEEN_HISTORY_BIAS", cutoff)
        again = grouped_fit(route, late=0.05)
        found = again[late] if position == 0 else difference(again)
        assert (found.inference == UNSEEN) == (right < wrong)


def one_cluster_frame() -> pd.DataFrame:
    """Twenty-five clusters, and only cluster 0 has units that start late."""
    frame = table({(0, 0): 500, (1, 0): 250, (1, 1): 250}, seed=5)
    frame["id"] = np.random.default_rng(1).permutation(len(frame)) % 25
    late = frame.index[(frame["id"] == 0) & (frame["A1"] == 0)][:6]
    frame.loc[late, "A2"] = 1
    return frame


def two_visits(frame: pd.DataFrame, late: float = 0.1, **options: Any) -> Any:
    plan = DynamicRegimen(
        "q",
        (
            drawn(lambda h: share_of(0.5, h), "first"),
            drawn(lambda h: share_of(np.where(np.asarray(h["A1"]) == 1, 0.5, late), h), "second"),
        ),
    )
    columns = {name: options.pop(name) for name in ("id",) if name in options}
    return quiet(
        lambda: LTMLE({"q": plan}, **settings(**(ITERATED | options))).fit(
            frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"], **columns
        )
    )


def test_a_jackknife_refit_that_loses_the_history_counts() -> None:
    """A refit's point value stands under the new status, so the variance over the refits does."""
    frame = one_cluster_frame()
    without = two_visits(frame[frame["id"] != 0], id="id")
    assert without["ey_regimen[q]"].inference == UNSEEN
    plain = two_visits(frame, id="id")["ey_regimen[q]"]
    jackknife = two_visits(frame, id="id", cluster_variance="jackknife")["ey_regimen[q]"]
    assert plain.unseen is None or plain.unseen.shift == 0.0
    assert jackknife.inference == plain.inference != UNSEEN
    assert jackknife.ci[1] > jackknife.psi > jackknife.ci[0]
    assert jackknife.variance > plain.variance


def test_a_refit_with_a_constant_node_still_fails() -> None:
    from dataclasses import replace

    from cleverly.inference.cluster_jackknife import refit_withheld

    estimate = two_visits(one_cluster_frame().query("id != 0"))["ey_regimen[q]"]
    assert estimate.inference == UNSEEN
    assert not refit_withheld(estimate)
    assert refit_withheld(replace(estimate, design_status="constant_node_plugin"))
    assert refit_withheld(replace(estimate, design_status="truncated_cumulative_plugin"))


def test_a_bootstrap_draw_may_lose_the_history() -> None:
    frame = table({(0, 0): 500, (1, 0): 250, (1, 1): 250}, seed=5)
    frame.loc[frame.index[frame["A1"] == 0][:1], "A2"] = 1
    result = two_visits(frame, n_bootstrap=20)
    assert result.bootstrap is not None
    assert result.bootstrap.n_failed == 0


# ------------------------------------------------------------------------------- T9


def with_late_share(late: float, **options: Any) -> Any:
    frame = table({(0, 0): 500, (1, 0): 250, (1, 1): 250}, seed=5)
    return two_visits(frame, late, treatment_learner=DummyClassifier(), **options)["ey_regimen[q]"]


def test_the_cutoff_is_half_a_standard_error() -> None:
    """The estimate changes a little with the late share, so the cutoff is bracketed."""
    low, high = 0.0, 0.5
    for _ in range(40):
        middle = (low + high) / 2
        estimate = with_late_share(middle)
        shown = estimate.inference != UNSEEN
        ratio = 0.5 * middle * sd(estimate.psi) / estimate.plugin_std_error
        assert shown is bool(ratio < 0.5)
        low, high = (middle, high) if shown else (low, middle)
    assert high - low < 1e-10


def test_exactly_half_a_standard_error_withholds() -> None:
    from cleverly.inference.unseen_history import UnseenShift, UnseenShifts

    def shift(size: float, gradient: float = 1.0) -> UnseenShift:
        return UnseenShift(UnseenShifts(("a",), np.array([size])), np.array([gradient]))

    assert shift(0.5).withholds(1.0)
    assert not shift(np.nextafter(0.5, 0.0)).withholds(1.0)
    assert shift(0.25, -2.0).withholds(1.0)
    # A shift of zero is never withheld, and any other one is without a standard error.
    assert not shift(0.0).withholds(0.0)
    assert not shift(np.inf, 0.0).withholds(0.0)
    assert shift(1e-9).withholds(0.0)
    assert shift(1e-9).withholds(np.nan)


def test_the_unit_of_the_outcome_does_not_matter() -> None:
    frame = table({(0, 0): 500, (1, 0): 250, (1, 1): 250}, seed=5)
    rng = np.random.default_rng(7)
    frame["Y"] = rng.normal(size=len(frame)) + frame["W"]
    ratios = []
    for scale in (1.0, 100.0):
        fit = two_visits(frame.assign(Y=scale * frame["Y"]), outcome_learner=LinearRegression())
        estimate = fit["ey_regimen[q]"]
        spread = scale * np.std(frame["Y"])
        assert estimate.unseen.shift == pytest.approx(record(fit, "q").share * spread, rel=1e-10)
        ratios.append(possible(estimate))
    assert ratios[0] == pytest.approx(ratios[1], rel=1e-6)


def test_a_clustered_fit_reads_its_clustered_standard_error() -> None:
    frame = table({(0, 0): 500, (1, 0): 250, (1, 1): 250}, seed=5)
    copies = pd.concat([frame.assign(id=np.arange(len(frame)))] * 9, ignore_index=True)
    alone = two_visits(copies)["ey_regimen[q]"]
    clustered = two_visits(copies, id="id")["ey_regimen[q]"]
    once = two_visits(frame)["ey_regimen[q]"]
    assert clustered.unseen.shift == pytest.approx(alone.unseen.shift, rel=1e-12)
    assert possible(alone) == pytest.approx(3 * possible(once), rel=1e-3)
    assert possible(clustered) == pytest.approx(possible(once), rel=2e-3)


def test_an_estimate_at_zero_with_a_missing_history_withholds() -> None:
    """Without an outcome spread nothing says how large the error can be."""
    from cleverly.inference.unseen_history import UnseenShift, UnseenShifts, with_unseen

    estimate = with_late_share(0.0)
    shifts = UnseenShifts(("ey",), np.array([np.inf]))
    judged = with_unseen(
        estimate, UnseenShift(shifts, np.array([1.0])), estimate.variance, lambda s: None
    )
    assert judged.inference == UNSEEN


# ---------------------------------------------------------------------- the warning


def test_the_warning_names_the_largest_history() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LTMLE(
            {"late": late_plan()},
            horizons=[1, 3],
            **settings(**ITERATED, censoring_learner=logistic()),
        ).fit(late_start(), **LATE_COLUMNS)
    found = [w for w in caught if UNSEEN in str(w.message)]
    assert len(found) == 1
    assert issubclass(found[0].category, PositivityWarning)
    assert "A2 = 1 at time 2 after (A1 = 0)" in str(found[0].message)
    assert "Regimen 'late' at horizon 3" in str(found[0].message)
    assert f"{100 * record(result, 'late').share:.3g}% of the error" in str(found[0].message)


@pytest.mark.parametrize("estimator", [SDR, SequentialIPW])
def test_the_support_report_holds_the_running_share(estimator: Any) -> None:
    options: dict[str, Any] = {"estimator": estimator, "horizons": [3]}
    if estimator is SequentialIPW:
        result = quiet(
            lambda: SequentialIPW(
                {"late": late_plan(), "never": 0},
                treatment_learner=logistic(),
                censoring_learner=logistic(),
                horizons=[3],
                simultaneous=False,
            ).fit(late_start(1000), **LATE_COLUMNS)
        )
    else:
        result = late_fit({"late": late_plan(), "never": 0}, **options)
    rows = result.diagnostics.support().to_frame()
    late = rows[rows["regimen"] == "late"]
    np.testing.assert_allclose(
        late["unseen_history_share"], [node.share for node in record(result, "late").nodes]
    )
    assert rows.loc[rows["regimen"] == "never", "unseen_history_share"].isna().all()
    static = late_fit({"never": 0}).diagnostics.support().to_frame()
    assert "unseen_history_share" not in static


@pytest.mark.parametrize("estimator", [SurvivalCTMLE, SurvivalDRTMLE])
def test_a_drift_corrected_or_collaborative_fit_takes_no_known_policy(estimator: Any) -> None:
    """These fits have no share in unseen histories, because they refuse every policy."""
    frame = late_start(300)[["W", "A1", "C1", "Y1", "C2", "Y2"]]
    plan = DynamicRegimen("p", (drawn(lambda h: share_of(0.5, h), "half"),))
    with pytest.raises(CapabilityError):
        estimator({"p": plan, "n": 0}, reference="n", n_folds=1).fit(
            frame, outcome=["Y1", "Y2"], treatment="A1", censoring=["C1", "C2"], baseline=["W"]
        )
