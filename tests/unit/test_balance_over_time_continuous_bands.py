"""The null bands of a continuous-time survival fit's balance over time (X132 plan C 2.3).

The joint and censoring rows read a normal reference whose centre carries the floor in
inverse-probability-of-censoring form. The witnesses hand the forms the **true** propensity and
retention of a simulated law, so no learner enters. Sizing runs at the test's settings (300
replicates of 2,000 units), per row in table order (joint, censoring arm 0, censoring arm 1 at
each target time):

=====================================  ==========================  ===========================
law, floor                             shipped                     mutation
=====================================  ==========================  ===========================
mild censoring, floor 0.15             sd of z 0.93 to 0.98;       centre 0: joint rejection
(floor binds on 1.5% and 2.5% of the   joint rejection at 0.05     0.14 and 0.31
known rows of the joint rows)          0.04 and 0.03
heavy censoring, floor 0.1             joint sd of z 0.99 and 1.00 no reweighted part ``g`` in
                                                                   the variance: sd 1.28 at 0.5
=====================================  ==========================  ===========================
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly.sensitivity import _balance_time_ipcw as ipcw
from cleverly.sensitivity import balance_time as bt
from cleverly.sensitivity import covariate_balance

HORIZONS = (0.5, 1.0)


def _law(n: int, seed: int, slope: float, interaction: float) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    p1 = expit(0.9 * w)
    a = rng.binomial(1, p1)
    event = rng.exponential(1 / (0.5 * np.exp(0.3 * a + 0.5 * w)))

    def rate(arm: Any) -> Any:
        return 0.5 * np.exp(slope * w + interaction * arm * w)

    censor = rng.exponential(1 / rate(a))
    time = np.minimum(event, censor)
    before = np.stack(
        [np.stack([np.exp(-rate(arm) * h) for h in HORIZONS], axis=-1) for arm in (0, 1)]
    )
    return {
        "time": time,
        "event": (event <= censor).astype(float),
        "arm": a,
        "w": w,
        "p1": p1,
        "retention_before": before,
        "retention_at_time": np.exp(-rate(a) * time),
        "retention_at_time_other": np.exp(-rate(1 - a) * time),
    }


def _standardized(law: dict[str, Any], floor: float) -> np.ndarray:
    """``(SMD - centre) / se`` and ``SMD / se`` of every joint and censoring row."""
    common = {
        "time": law["time"],
        "event": law["event"],
        "arm": law["arm"],
        "treatment": "A",
        "arm_labels": ("0", "1"),
        "p1": law["p1"],
        "retention_before": law["retention_before"],
        "retention_at_time": law["retention_at_time"],
        "weight_floor": floor,
        "horizons": HORIZONS,
    }
    rows, _ = bt.continuous_cells(baseline=law["w"][:, None], names=("W",), **common)
    candidates = ipcw._ipcw_candidates(
        rows,
        covariates=[("W", law["w"])],
        retention_at_time_other=law["retention_at_time_other"],
        **common,
    )
    assert [rows[c.key].diagnostic for c in candidates] == ["joint", "censoring", "censoring"] * 2
    return np.array(
        [
            [
                (rows[c.key].smd_weighted - c.form.centre) / c.form.se,
                rows[c.key].smd_weighted / c.form.se,
                c.form.share,
            ]
            for c in candidates
        ]
    )


def _replicates(slope: float, interaction: float, floor: float) -> np.ndarray:
    return np.array(
        [_standardized(_law(2_000, seed, slope, interaction), floor) for seed in range(300)]
    )


def test_the_bands_are_calibrated_where_the_floor_binds_and_the_centre_carries_it() -> None:
    """Mild censoring with the floor binding on a few percent of the known rows."""
    out = _replicates(0.4, 0.2, 0.15)
    z, uncentred, share = out[..., 0], out[..., 1], out[..., 2]
    joint = [0, 3]
    assert np.all(share[:, joint].mean(axis=0) > 0.01)
    assert np.all(share.mean(axis=0) <= ipcw.FLOORED_SHARE_LIMIT)
    assert np.all((z.std(axis=0) > 0.8) & (z.std(axis=0) < 1.15))
    assert np.all(np.abs(z.mean(axis=0)) < 0.2)
    rejection = (np.abs(z) > 1.96).mean(axis=0)
    assert np.all(rejection <= 0.09)
    # Mutation: a centre of zero, as off the floor, misses the floor's term.
    assert (np.abs(uncentred[:, 3]) > 1.96).mean() > 0.2


def test_the_joint_variance_carries_the_centre_s_reweighted_part() -> None:
    """Heavy censoring, where the floored rows' retention is small: without ``g`` the joint
    row's SE at 0.5 falls short (sd of z 1.28); with it the sd is about one."""
    z = _replicates(0.9, 0.3, 0.1)[..., 0]
    for row in (0, 3):
        assert 0.85 < z[:, row].std() < 1.15, row


def test_dropping_the_centre_s_reweighted_part_from_the_variance_fails(monkeypatch: Any) -> None:
    """Mutation control: ``joint_form`` with ``g = 0`` (the plan's variance given the true
    centre) understates the SE on the heavy-censoring law of the test above."""
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(ipcw.joint_form))
    shipped = "g = np.where(known, ((m - m0) * c).sum(axis=1), 0.0)"
    assert source.count(shipped) == 1
    namespace = dict(vars(ipcw))
    exec(source.replace(shipped, "g = np.zeros(n)"), namespace)
    monkeypatch.setattr(ipcw, "joint_form", namespace["joint_form"])
    z = _replicates(0.9, 0.3, 0.1)[..., 0]
    # Shipped: sd 0.99 and 1.00; mutant: 1.28 at the first horizon (1.00 at the second).
    assert z[:, 0].std() > 1.2


@pytest.fixture(scope="module")
def cross_fitted() -> Any:
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard

    rng = np.random.default_rng(3)
    n = 600
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(0.5 * w))
    t = rng.exponential(1 / np.exp(-1.0 + 0.4 * w - 0.5 * a))
    c = rng.exponential(1 / (0.3 * np.exp(0.4 * w)))
    frame = pd.DataFrame({"time": np.minimum(t, c), "event": (t <= c).astype(int), "A": a, "W": w})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousSurvivalTMLE(
            [0.5, 1.0],
            cross_fit=True,
            n_folds=3,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
            random_state=0,
        ).fit(frame, time="time", event="event", treatment="A", baseline=["W"])


def test_the_shipped_fit_bands_only_its_confounding_rows(cross_fitted: Any) -> None:
    """P0-C left both IPCW row kinds descriptive: SEs, no band, no finding, and the note."""
    balance = covariate_balance(cross_fitted)
    banded = {row.diagnostic for row in balance.rows if np.isfinite(row.smd_null_low)}
    assert banded == {"confounding"}
    for kind in ("joint", "censoring"):
        rows = [row for row in balance.rows if row.diagnostic == kind]
        assert rows and all(np.isfinite(row.smd_weighted_se) for row in rows)
        assert not any(row.finding for row in rows)
        assert f"The {kind} rows print their standard error with no band" in (
            balance.band_note or ""
        )


def test_a_cross_fitted_fit_reads_redrawn_and_normal_bands(
    cross_fitted: Any, monkeypatch: Any
) -> None:
    """The gated form the pilot measured, both kinds switched on."""
    monkeypatch.setitem(ipcw._IPCW_FORM, "joint", "gated")
    monkeypatch.setitem(ipcw._IPCW_FORM, "censoring", "gated")
    balance = covariate_balance(cross_fitted)
    assert balance.reference == "randomization_ipcw"
    assert balance.family_size > 0 and balance.draws is not None
    banded = {row.diagnostic for row in balance.rows if np.isfinite(row.smd_null_low)}
    assert banded == {"confounding", "joint", "censoring"}
    for row in balance.rows:
        if np.isfinite(row.smd_null_low):
            assert row.smd_null_low < row.smd_null_high
            assert 0.0 <= row.smd_weighted_p <= 1.0
    assert ipcw.IPCW_INDEPENDENT_CENSORING in (balance.band_note or "")
    text = str(balance.summary("full"))
    assert "inverse-probability-of-censoring form" in text
    # draws=0 prints the differences alone; the seed replays the bands.
    assert covariate_balance(cross_fitted, draws=0).reference is None
    again = covariate_balance(cross_fitted, random_state=balance.seed)
    assert [r.smd_null_low for r in again.rows][:2] == [r.smd_null_low for r in balance.rows][:2]


def test_an_in_sample_fit_prints_no_band() -> None:
    from tests.unit._capability_sweep_support import fit_continuous_survival

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        balance = covariate_balance(fit_continuous_survival())
    assert balance.reference is None
    assert "fitted on the rows it is read on" in (balance.band_note or "")


def test_the_record_keeps_the_other_arm_s_retention_at_each_row_s_time() -> None:
    """At a target time equal to a row's own time, the other arm's stored retention is
    ``retention_before`` at that arm, just before the time."""
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard

    rng = np.random.default_rng(0)
    n = 300
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(w))
    t = rng.exponential(1 / np.exp(-1.5 + 0.5 * w - a))
    c = rng.exponential(1 / (0.3 * np.exp(0.5 * a)), n)
    time = np.minimum(t, c)
    event = (t <= c).astype(int)
    censored = np.sort(time[event == 0])
    targets = [float(censored[len(censored) // 3]), float(censored[2 * len(censored) // 3])]
    frame = pd.DataFrame({"time": time, "event": event, "A": a, "W": w})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ContinuousSurvivalTMLE(
            targets,
            cross_fit=False,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
            random_state=0,
        ).fit(frame, time="time", event="event", treatment="A", baseline=["W"])
    record = result.record
    checked = 0
    for k, target in enumerate(targets):
        for i in np.flatnonzero(time == target):
            other = 1 - int(record.arm[i])
            assert record.retention_at_time_other[i] == pytest.approx(
                record.retention_before[other, i, k], rel=1e-12, abs=1e-15
            )
            assert record.retention_at_time_other[i] != pytest.approx(
                record.retention_at_time[i], rel=1e-6
            )
            checked += 1
    assert checked >= 2


def test_each_row_kind_falls_back_to_its_se_alone(cross_fitted: Any, monkeypatch: Any) -> None:
    """The pilot's fallback empties one kind's bands and keeps the other's."""
    monkeypatch.setitem(ipcw._IPCW_FORM, "joint", "gated")
    monkeypatch.setitem(ipcw._IPCW_FORM, "censoring", "descriptive")
    balance = covariate_balance(cross_fitted)
    banded = {row.diagnostic for row in balance.rows if np.isfinite(row.smd_null_low)}
    assert banded == {"confounding", "joint"}
    censoring = [row for row in balance.rows if row.diagnostic == "censoring"]
    assert censoring and all(np.isfinite(row.smd_weighted_se) for row in censoring)
    assert not any(row.finding for row in censoring)
    assert "The censoring rows print their standard error with no band" in (balance.band_note or "")
