"""Incremental tilts read a support row only inside the range its study measured (X157-F3, F10).

Every incremental study fits tilts whose level factors differ by at most 2 (4 for the
categorical study), and the longitudinal ``RiskRatioTilt`` study fits delta 0.25 alone.  A fit
outside reads ``experimental``, and its reason names the fit's ratio beside the measured one.

The witnesses below each fail under one weakening of the gate: an equality comparison (a ratio
below the limit stops matching), a ratio that forgets ``1 / delta`` or the factor 1 of an
unnamed level, a ratio over the first tilt or node only, and a delta check of the minimum only.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly as cv
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import (
    classify_key,
    option_covered,
    regimen_tilt_measures,
    registered_rows,
    support_for,
)
from cleverly.estimators.mediation import MEDIATION_MEASURED_TILT_RATIO, mediation_support
from cleverly.interventions import Incremental, JointPolicy, RiskRatioTilt
from cleverly.interventions.incremental import tilt_ratio
from cleverly.longitudinal import LTMLE

ROWS = {row.id: row for row in registered_rows()}


def _read(row_id: str, **ranges: Any) -> Any:
    """The classification of a fit with ``row_id``'s key and the given range options."""
    row = ROWS[row_id]
    options = dict(row.key.options)
    for name, value in ranges.items():
        if value is None:
            options.pop(name, None)
        else:
            options[name] = value
    key = replace(row.key, options=tuple(options.items()))
    return classify_key(key, dict(row.stacked_score_learners or {}))


def _matched(row_id: str, **ranges: Any) -> str | None:
    classification = _read(row_id, **ranges)
    return None if classification.row is None else classification.row.id


# ------------------------------------------------------------------ the ratio itself


@pytest.mark.parametrize(
    ("tilt", "levels", "expected"),
    [
        (Incremental(2.0), None, 2.0),
        (Incremental(0.5), None, 2.0),
        (Incremental(0.4), None, 2.5),
        (Incremental(1.0), None, 1.0),
        (Incremental({"mid": 2.0, "low": 0.5}), ("high", "low", "mid"), 4.0),
        (Incremental({"mid": 5.0, "low": 5.0}), ("high", "low", "mid"), 5.0),
        (Incremental({"high": 8.0, "mid": 8.0, "low": 4.0}), ("high", "low", "mid"), 2.0),
    ],
)
def test_the_ratio_is_largest_level_factor_over_smallest(
    tilt: Incremental, levels: tuple[str, ...] | None, expected: float
) -> None:
    assert tilt_ratio(tilt, levels) == pytest.approx(expected)


@dataclass(frozen=True)
class _Regimen:
    plan: tuple[Any, ...]


@dataclass(frozen=True)
class _Panel:
    treatment_levels: tuple[tuple[Any, ...], ...]


def test_a_regimen_reads_its_largest_tilt_node_and_skips_static_nodes() -> None:
    panel = _Panel(((0, 1),) * 3)
    assert regimen_tilt_measures([_Regimen((Incremental(1.0),) * 2 + (Incremental(3.0),))], panel)[
        0
    ] == pytest.approx(3.0)
    assert regimen_tilt_measures([_Regimen((Incremental(2.0), Incremental(2.0), 1))], panel) == (
        pytest.approx(2.0),
        None,
    )
    assert regimen_tilt_measures([_Regimen((1, 0, 1))], panel) == (None, None)


def test_every_risk_ratio_tilt_counts_a_joint_component_included() -> None:
    panel = _Panel(((0, 1),) * 2)
    joint = JointPolicy.__new__(JointPolicy)
    object.__setattr__(joint, "components", {"c": RiskRatioTilt(2.0)})
    measures = regimen_tilt_measures(
        [_Regimen((RiskRatioTilt(0.5), RiskRatioTilt(0.5))), _Regimen((joint, 1))], panel
    )
    assert measures == (None, (0.5, 2.0))


# ------------------------------------------------------------------ the rows


@pytest.mark.parametrize(
    ("row_id", "inside", "outside"),
    [
        ("T23", (2.0, 1.5, 1.0), (2.01, 2.5, 1000.0)),
        ("T15", (2.0, 1.5), (3.0,)),
        ("T31.incremental", (2.0, 1.5), (3.0,)),
        ("T35.in_sample", (4.0, 2.0), (4.01, 5.0)),
        ("G33.cross_fitted", (2.0, 1.5), (2.5, 4.0)),
        ("G34.msm", (2.0,), (3.0,)),
        ("G37.in_sample", (2.0, 1.5), (2.5,)),
        ("G43.complete", (4.0, 1.5), (5.0,)),
        ("G44.law_i", (2.0,), (3.0,)),
        ("G29.g1", (2.0, 1.5), (3.0,)),
        ("G29.g2_g5", (2.0,), (3.0,)),
    ],
)
def test_a_tilt_reads_its_row_only_inside_the_measured_ratio(
    row_id: str, inside: tuple[float, ...], outside: tuple[float, ...]
) -> None:
    for ratio in inside:
        assert _matched(row_id, tilt_ratio=ratio) == row_id, ratio
    for ratio in outside:
        classification = _read(row_id, tilt_ratio=ratio)
        assert classification.row is None, ratio
        assert classification.nearest[0] == row_id
        assert "options" in classification.nearest[1]


def test_a_fit_with_no_tilt_still_reads_a_row_of_several_regimen_kinds() -> None:
    # G29 covers static, rule and tilt regimens: its measured ratio binds tilts only.
    assert _matched("G29.g1", tilt_ratio=None) == "G29.g1"


@pytest.mark.parametrize(
    ("deltas", "inside"),
    [
        ((0.25, 0.25), True),
        ((0.5, 0.5), True),
        ((0.5, 1.0), True),
        ((0.2, 0.2), False),
        ((2.0, 2.0), False),
        ((0.25, 2.0), False),
    ],
)
def test_a_risk_ratio_tilt_reads_its_row_only_inside_the_measured_deltas(
    deltas: tuple[float, float], inside: bool
) -> None:
    assert (_matched("G10.rr_tilt", rr_delta=deltas) == "G10.rr_tilt") is inside


def test_the_range_options_compare_as_ranges_and_others_by_equality() -> None:
    assert option_covered("tilt_ratio", 1.5, 2.0)
    assert not option_covered("tilt_ratio", 2.5, 2.0)
    assert option_covered("rr_delta", (0.5, 1.0), (0.25, 1.0))
    assert not option_covered("rr_delta", (0.25, 2.0), (0.25, 1.0))
    assert not option_covered("ratio", "density", "classifier")


def test_the_reason_names_the_fit_ratio_and_the_measured_one() -> None:
    support = support_for(_read("T23", tilt_ratio=5.0), "influence_curve")
    assert support.label == "experimental"
    assert "factor ratio of 5" in support.reason
    assert "measured ratios up to 2." in support.reason
    assert "tilt_ratio" in plain_support_reason(support.reason)


def test_the_reason_names_the_measured_deltas() -> None:
    support = support_for(_read("G10.rr_tilt", rr_delta=(0.25, 2.0)), "influence_curve")
    assert "deltas run from 0.25 to 2" in support.reason
    assert "from 0.25 to 1." in support.reason


# ------------------------------------------------------------------ mediation


@pytest.mark.parametrize(
    ("ratio", "label"),
    [(1.5, "supported"), (2.0, "supported"), (3.0, "experimental"), (2.5, "experimental")],
)
def test_incremental_mediation_reads_supported_only_inside_the_measured_ratio(
    ratio: float, label: str
) -> None:
    support = mediation_support(
        functional="incremental",
        confounder=True,
        outcome="binary",
        cross_fitted=True,
        arms=2,
        tilt_ratio=ratio,
    )
    assert support.label == label
    if label == "experimental":
        assert "mediation-incremental study measured ratios up to 2" in support.reason


def test_static_mediation_ignores_a_tilt_ratio() -> None:
    assert MEDIATION_MEASURED_TILT_RATIO == 2.0
    support = mediation_support(
        functional="interventional",
        confounder=True,
        outcome="binary",
        cross_fitted=True,
        arms=2,
        tilt_ratio=10.0,
    )
    assert support.label == "supported"


# ------------------------------------------------------------------ the user's route


def _point_frame(n: int = 2_000, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-(0.4 * w[:, 0] - 0.3 * w[:, 1]))))
    y = rng.binomial(1, 1 / (1 + np.exp(-(-0.2 + 0.5 * a + 0.6 * w[:, 0] + 0.2 * w[:, 1]))))
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def _point_supports(*factors: float) -> list[Any]:
    study = cv.CausalStudy(
        _point_frame(),
        design=cv.PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.estimate(
            cv.IncrementalMean([Incremental(1.0), *(Incremental(f) for f in factors)]),
            cross_fit=False,
            outcome_learner=LogisticRegression(C=1e6, max_iter=1000),
            treatment_learner=LogisticRegression(C=1e6, max_iter=1000),
            random_state=0,
        )
    return [estimate.support for estimate in result.estimates.values()]


def test_a_study_fit_inside_the_range_reads_t23() -> None:
    assert {support.row for support in _point_supports(1.5)} == {"T23"}


def test_a_study_fit_at_factor_five_reads_experimental_with_the_range() -> None:
    supports = _point_supports(5.0)
    assert {support.label for support in supports} == {"experimental"}
    assert all("factor ratio of 5" in support.reason for support in supports)


def test_one_wide_tilt_makes_the_whole_fit_experimental() -> None:
    assert {support.label for support in _point_supports(1.5, 3.0)} == {"experimental"}


def _panel(n: int = 1_500, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    cols: dict[str, Any] = {"W": w}
    a_prev = np.zeros(n)
    for t in range(3):
        cols[f"L{t}"] = rng.normal(size=n) + 0.3 * w
        p = 1 / (1 + np.exp(-(0.4 * w + 0.3 * cols[f"L{t}"] + 0.5 * a_prev - 0.2)))
        a_prev = rng.binomial(1, p).astype(float)
        cols[f"A{t}"] = a_prev
    cols["Y"] = 0.5 * w + 0.4 * a_prev + rng.normal(size=n)
    return pd.DataFrame(cols)


def _ipsi_reasons(delta: float) -> list[str]:
    design = cv.LongitudinalTreatment(
        outcome="Y",
        treatment=["A0", "A1", "A2"],
        baseline=["W"],
        time_varying=[["L0"], ["L1"], ["L2"]],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cv.CausalStudy(_panel(), design=design).estimate(
            cv.IncrementalMean([Incremental(1.0), Incremental(delta)]),
            method="ipsi",
            treatment_learner=LogisticRegression(),
            outcome_learner=LinearRegression(),
            pseudo_learner=LinearRegression(),
            q_bounds=(-10.0, 10.0),
            random_state=0,
        )
    return [estimate.support.reason or "" for estimate in result.estimates.values()]


def test_a_longitudinal_study_fit_carries_its_tilt_ratio() -> None:
    assert all("factor ratio of 5" in reason for reason in _ipsi_reasons(5.0))
    assert not any("factor ratio" in reason for reason in _ipsi_reasons(1.5))


@pytest.mark.parametrize(("delta", "row"), [(0.5, "G10.rr_tilt"), (2.0, None)])
def test_a_risk_ratio_tilt_fit_carries_its_deltas_to_the_label(
    delta: float, row: str | None
) -> None:
    # The call site passes rr_delta: a row-only range option would otherwise let delta 2 match.
    panel = _panel().drop(columns=["L2", "A2"])
    panel["Y"] = (panel["Y"] > 0).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            {"natural": RiskRatioTilt(1.0), "rr": RiskRatioTilt(delta)},
            n_folds=1,
            treatment_learner=LogisticRegression(),
            outcome_learner=LogisticRegression(),
            pseudo_learner=LinearRegression(),
        ).fit(
            panel,
            outcome="Y",
            treatment=["A0", "A1"],
            baseline=["W"],
            time_varying=[["L0"], ["L1"]],
        )
    support = result.estimates["ey_regimen[rr]"].support
    assert support.row == row
    if row is None:
        assert "deltas run from 1 to 2" in support.reason
