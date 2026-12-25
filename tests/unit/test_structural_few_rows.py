"""The structural nested mean intervals that few rows, or rows of one outcome value, decide (X327).

An estimate reads a Student t sized by the rows that decide it.  It is withheld where those rows
cannot show its variance: fewer than half an event behind it, or more than 10% of its working
variance in cells whose outcome never varies.  The laws here are the ones the rule was built on,
and the three inputs that it is known to miss are pinned as they behave.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

import cleverly
from cleverly._inference_status import (
    CONSTANT_OUTCOME_REASON,
    FEW_DECIDING_UNITS_STATUS,
    SPARSE_ARM_STATUS,
    SPARSE_ROWS_REASON,
    STATUS_RECORDS,
)
from cleverly._summary import vocabulary
from cleverly._summary._estimates import plain_status_reason
from cleverly.exceptions import CapabilityError
from cleverly.inference import make_estimate, satterthwaite_df
from cleverly.inference.cluster import (
    carrying_rows,
    cleared_sum,
    cluster_reads,
    influence_variance,
)
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, StructuralNestedMeanResult
from cleverly.longitudinal import structural as module
from cleverly.longitudinal._structural_leverage import events_behind, one_value_rows

from ._source_mutation import mutate

N = 2_000
SECOND, MODIFIER = "blip[A2:1:intercept]", "blip[A2:1:A1]"
CONTRAST = "ate_regimen[always vs never]"
LINE = ["A1", "L2", ("A1", "L2")]


# --------------------------------------------------------------------------- whole fits


def _panel(
    outcome: Callable[[np.random.Generator, pd.DataFrame, np.ndarray], np.ndarray],
    *,
    rare: int = 1,
    thin: int = 12,
    n: int = N,
    seed: int = 4,
) -> pd.DataFrame:
    """Two nodes, where ``thin`` rows with A1 = 1 take A2 = ``rare`` and no other does."""
    rng = np.random.default_rng(seed)
    a1 = rng.integers(0, 2, n)
    a2 = rng.integers(0, 2, n)
    exposed = np.flatnonzero(a1 == 1)
    a2[exposed] = 1 - rare
    cell = np.sort(rng.choice(exposed, thin, replace=False))
    a2[cell] = rare
    frame = pd.DataFrame({"W": rng.normal(size=n), "A1": a1, "L2": rng.normal(size=n), "A2": a2})
    return frame.assign(Y=outcome(rng, frame, cell))


def _binary(cell_values: Any, risk: float = 0.3) -> Callable[..., np.ndarray]:
    """A binary outcome of one risk, with the thin cell's outcomes given."""

    def draw(rng: np.random.Generator, frame: pd.DataFrame, cell: np.ndarray) -> np.ndarray:
        y = (rng.random(len(frame)) < risk).astype(float)
        y[cell] = cell_values(frame, cell) if callable(cell_values) else cell_values
        return y

    return draw


def _events(count: int, thin: int = 12) -> np.ndarray:
    return (np.arange(thin) < count).astype(float)


def _fit(frame: pd.DataFrame, features: Any = ("A1",), **settings: Any) -> Any:
    family = settings.pop("family", "binomial")
    columns = {
        key: settings.pop(key) for key in ("weights", "weights_estimated", "id") if key in settings
    }
    dose = settings.pop("dose", False)
    options: dict[str, Any] = {
        "blip_features": {1: [], 2: list(features)},
        "outcome_learner": GLM(family=family),
        "treatment_learner": GLM(family="binomial"),
        "regression_learner": GLM(family="gaussian"),
        "n_folds": 5,
        "random_state": 1,
        "simultaneous": False,
        **settings,
    }
    regimens = options.pop("regimens", {"always": [1, 1], "never": [0, 0]})
    if regimens is not None:
        options.setdefault("reference", "never")
    if dose:
        columns["continuous_treatment"] = ["A2"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return StructuralNestedMean(regimens, **options).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
            family=family,
            **columns,
        )


def _decided(result: StructuralNestedMeanResult, **coefficients: float) -> Any:
    return result.repeats[0].reference_design.decided(coefficients)


@pytest.fixture(scope="module")
def silent() -> StructuralNestedMeanResult:
    """No event among the 12 rows with A1 = A2 = 1."""
    return _fit(_panel(_binary(0.0)))


@pytest.fixture(scope="module")
def shown() -> StructuralNestedMeanResult:
    """Four events among them."""
    return _fit(_panel(_binary(_events(4))))


@pytest.mark.parametrize("value", [0.0, 1.0], ids=["no event", "all events"])
@pytest.mark.parametrize("rare", [0, 1], ids=["reference level", "treated level"])
def test_a_cell_of_one_outcome_value_withholds_the_estimates_that_read_it(
    rare: int, value: float
) -> None:
    result = _fit(_panel(_binary(value), rare=rare))
    thin = [MODIFIER, "blip[A1:1:intercept]" if rare == 0 else CONTRAST]
    for name in thin:
        assert result[name].inference == FEW_DECIDING_UNITS_STATUS, name
        assert result[name].design_status == "influence_curve"
        assert result[name].deciding_df is None and result[name].reference_df is None
        assert result.repeats[0].reference_design.deciding_df({name: 1.0}) > 8, "not the d rule"
    assert result[SECOND].supplies_inference


def test_a_cell_with_events_shows_its_interval_at_the_t_of_its_rows(
    shown: StructuralNestedMeanResult,
) -> None:
    estimate = shown[MODIFIER]
    own = _decided(shown, **{MODIFIER: 1.0})
    assert estimate.supplies_inference and estimate.reference_df is None
    assert estimate.deciding_df == pytest.approx(own.df) and 8 < own.df < 14
    assert estimate.effective_df == pytest.approx(min(own.df, estimate.effective_df))
    assert own.silent == 0.0 and own.events > 3
    assert shown[SECOND].deciding_df is None


def _zero_inflated(rng: np.random.Generator, frame: pd.DataFrame, cell: np.ndarray) -> np.ndarray:
    y = np.where(rng.random(len(frame)) < 0.35, rng.exponential(size=len(frame)), 0.0)
    y[cell] = 0.0
    return y


def _counts(rng: np.random.Generator, frame: pd.DataFrame, cell: np.ndarray) -> np.ndarray:
    y = rng.integers(0, 3, len(frame)).astype(float)
    y[cell] = 0.0
    return y


def _normal(rng: np.random.Generator, frame: pd.DataFrame, cell: np.ndarray) -> np.ndarray:
    return rng.normal(size=len(frame)) + frame["A2"].to_numpy()


#: The outcome, the features of node 2, the family, and whether the modifier shows an interval.
HARD: dict[str, tuple[Any, Any, str, bool]] = {
    "zero-inflated cost, all 0": (_zero_inflated, LINE, "gaussian", False),
    "counts, all 0, additive features": (_counts, ["A1", "L2"], "gaussian", False),
    "binary, separated by L2": (
        _binary(lambda frame, cell: (frame["L2"].to_numpy()[cell] > 0).astype(float)),
        LINE,
        "binomial",
        True,
    ),
    "one event, additive features": (_binary(_events(1)), ["A1", "L2"], "binomial", True),
    "one event, two coefficients": (_binary(_events(1)), LINE, "binomial", False),
    "normal": (_normal, LINE, "gaussian", True),
}


@pytest.mark.parametrize("name", list(HARD))
def test_the_hard_inputs_of_the_rule(name: str) -> None:
    outcome, features, family, shows = HARD[name]
    result = _fit(_panel(outcome), features, family=family, regimens=None)
    own = _decided(result, **{MODIFIER: 1.0})
    assert result[MODIFIER].supplies_inference is shows, own
    if shows:
        assert own.silent < 0.01
    else:
        assert own.silent > 0.5


# ------------------------------------------------------------------------ the known misses


def _dose_frame(seed: int, high: int, spread: float, risk: Callable[..., Any]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    low = np.maximum(rng.uniform(-spread, spread, N - high), 0.0)
    dose = rng.permutation(np.r_[rng.uniform(0.9, 1.1, high), low])
    return pd.DataFrame(
        {
            "W": rng.normal(size=N),
            "A1": rng.integers(0, 2, N),
            "L2": rng.normal(size=N),
            "A2": dose,
            "Y": (rng.random(N) < risk(dose)).astype(float),
        }
    )


DOSE = "blip[A2:dose:intercept]"


def _dose_fit(frame: pd.DataFrame) -> Any:
    return _fit(frame, (), dose=True, regimens=None)


def test_a_group_of_high_doses_needs_an_event() -> None:
    """The other doses are 0 to .1, so no row is silent, and the events alone withhold."""
    frame = _dose_frame(1, 12, 0.1, lambda dose: 0.05 + 0.05 * dose)
    high = frame["A2"].to_numpy() > 0.5
    for events, shows in ((0, False), (1, True)):
        frame.loc[high, "Y"] = _events(events)
        result = _dose_fit(frame)
        own = _decided(result, **{DOSE: 1.0})
        assert own.silent == 0.0
        assert result[DOSE].supplies_inference is shows, own


@pytest.mark.parametrize(
    ("high", "spread", "at_one"), [(12, 0.1, 0.1), (60, 0.02, 0.03)], ids=["12", "60"]
)
def test_miss_common_events_at_low_doses_hide_a_constant_group(
    high: int, spread: float, at_one: float
) -> None:
    """Documented: with a common event elsewhere the interval is shown, and it is too short."""
    frame = _dose_frame(2, high, spread, lambda dose: 0.3 + (at_one - 0.3) * dose)
    frame.loc[frame["A2"] > 0.5, "Y"] = 0.0
    result = _dose_fit(frame)
    assert _decided(result, **{DOSE: 1.0}).events > 0.5
    assert result[DOSE].supplies_inference


def test_miss_a_direction_that_an_empty_and_a_full_cell_read_together() -> None:
    """Documented: neither cell alone reads the direction, so no row is flagged."""
    group = np.repeat([0, 1, 2], [6, 6, 40])
    y = np.r_[np.zeros(6), np.ones(6), np.tile([0.0, 1.0], 20)]
    together = np.column_stack([np.ones(52), group < 2])
    assert not one_value_rows(together, np.ones(52), y).any()
    apart = np.column_stack([np.ones(52), group == 0, group == 1])
    assert np.array_equal(one_value_rows(apart, np.ones(52), y), group < 2)


def test_miss_a_first_node_whose_blipped_down_outcome_never_varies() -> None:
    """Documented: with Y = A2 where A1 = 1, the modifier is withheld and the first blip shown."""
    rng = np.random.default_rng(5)
    a1, a2 = (rng.random(N) < 0.85).astype(int), rng.integers(0, 2, N)
    y = np.where(a1 == 1, a2, rng.random(N) < 0.3).astype(float)
    frame = pd.DataFrame(
        {"W": rng.normal(size=N), "A1": a1, "L2": rng.normal(size=N), "A2": a2, "Y": y}
    )
    result = _fit(frame, regimens=None)
    assert result[MODIFIER].inference == FEW_DECIDING_UNITS_STATUS
    first = result["blip[A1:1:intercept]"]
    assert first.supplies_inference and first.inference == SPARSE_ARM_STATUS


# --------------------------------------------------------------------------- the row flags


def _with_treatment(phi: np.ndarray, coding: np.ndarray) -> np.ndarray:
    return np.hstack([phi, (phi[:, :, None] * coding[:, None, :]).reshape(len(phi), -1)])


def test_the_flags_read_a_reference_level_one_of_three_levels_and_a_dose_of_zero() -> None:
    rng = np.random.default_rng(0)
    y = np.tile([0.0, 1.0], 100)
    ones = np.ones((200, 1))
    levels = np.repeat([0, 1, 2], [12, 94, 94])
    for level in range(3):
        rows = levels == level
        outcome = np.where(rows, 1.0, y)
        coding = np.column_stack([levels == 1, levels == 2]).astype(float)
        assert np.array_equal(
            one_value_rows(_with_treatment(ones, coding), np.ones(200), outcome), rows
        )
    # Without the features alone, a silent reference level is missed.
    outcome = np.where(levels == 0, 1.0, y)
    assert not one_value_rows(coding, np.ones(200), outcome).any()
    # A dose of 0 with a slope for a dose above it: the intercept is read at 0 alone.
    dose = np.where(levels == 0, 0.0, 1.0)[:, None]
    assert np.array_equal(
        one_value_rows(_with_treatment(ones, dose), np.ones(200), outcome), levels == 0
    )
    varied = np.where(levels == 0, 0.0, rng.uniform(0.5, 1.5, 200))[:, None]
    assert not one_value_rows(_with_treatment(ones, varied), np.ones(200), outcome).any()


def test_the_scan_covers_each_value_that_two_rows_share() -> None:
    design = np.eye(3)[np.repeat([0, 1, 2], [2, 1, 20])]
    y = np.r_[0.5, 0.5, 0.7, np.random.default_rng(0).normal(size=20)]
    assert np.flatnonzero(one_value_rows(design, np.ones(23), y)).tolist() == [0, 1]


def test_rows_of_weight_zero_do_not_make_a_cell_vary() -> None:
    design = np.eye(2)[np.repeat([0, 1], [10, 40])]
    y = np.r_[np.zeros(8), np.ones(2), np.tile([0.0, 1.0], 20)]
    weights = np.ones(50)
    assert not one_value_rows(design, weights, y).any()
    weights[8:10] = 0.0
    assert np.flatnonzero(one_value_rows(design, weights, y)).tolist() == list(range(8))


def test_a_silent_cell_of_the_first_node_is_read() -> None:
    """The flags are read at every node and not at the last one alone."""
    rng = np.random.default_rng(3)
    a1 = np.zeros(N, dtype=int)
    a1[rng.choice(N, 12, replace=False)] = 1
    y = np.where(a1 == 1, 0.0, rng.normal(size=N))
    frame = pd.DataFrame(
        {
            "W": rng.normal(size=N),
            "A1": a1,
            "L2": rng.normal(size=N),
            "A2": rng.integers(0, 2, N),
            "Y": y,
        }
    )
    result = _fit(frame, (), regimens=None, family="gaussian")
    design = result.repeats[0].reference_design
    assert np.array_equal(design.silent[:, 0], a1 == 1) and not design.silent[:, 1].any()
    assert result["blip[A1:1:intercept]"].inference == FEW_DECIDING_UNITS_STATUS


def test_a_weighted_fit_reads_the_rows_that_carry_weight() -> None:
    frame = _panel(_binary(_events(2)))
    cell = (frame["A1"] == 1) & (frame["A2"] == 1) & (frame["Y"] == 1)
    light = _fit(frame.assign(w=np.where(cell, 0.0, 1.0)), weights="w")
    assert light[MODIFIER].inference == FEW_DECIDING_UNITS_STATUS
    assert _fit(frame.assign(w=1.0), weights="w")[MODIFIER].supplies_inference


# ---------------------------------------------------------------------------- the two parts


def _record(
    shares: np.ndarray,
    outcome: np.ndarray,
    silent: np.ndarray | None = None,
    *,
    floor: float = 0.0,
    cluster: np.ndarray | None = None,
) -> Any:
    """The record of one node and one estimate ``e`` whose rows hold ``shares``."""
    n = len(shares)
    return module._ReferenceDesign(
        design=np.sqrt(shares)[:, None],
        residuals=np.ones((n, 1)),
        weights=np.ones(n),
        cluster=cluster,
        gram=np.eye(1),
        offsets=(0, 1),
        own=np.zeros((n, 1)),
        loadings={"e": np.array([1.0, 0.0])},
        silent=np.zeros((n, 1), dtype=bool) if silent is None else silent[:, None],
        outcome=np.unique(outcome, return_inverse=True)[1],
        row_floor=floor,
    )


def _estimate(n: int = 60) -> Any:
    curve = np.random.default_rng(0).normal(size=n)
    return make_estimate("e", 0.0, curve, n=n, outcome_family="gaussian", rule_widened=False)


def _reported(record: Any) -> Any:
    decided = {"e": record.decided({"e": 1.0})}
    sized = module._sized(
        {"e": _estimate()}, decided, lambda _: _estimate().support, clustered=False
    )
    return module._labelled(sized, [record])["e"]


@pytest.mark.parametrize("rows", [12, 40, 150, 1_000])
def test_one_event_among_equal_rows_counts_one_whatever_their_number(rows: int) -> None:
    varies, constant = np.r_[1, np.zeros(rows - 1, dtype=int)], np.zeros(rows, dtype=int)
    assert events_behind(np.ones(rows), varies) == pytest.approx(1.0)
    assert events_behind(np.ones(rows), constant) == 0.0
    assert _reported(_record(np.ones(rows), varies)).supplies_inference
    assert _reported(_record(np.ones(rows), constant)).inference == FEW_DECIDING_UNITS_STATUS


def test_the_smallest_count_over_the_values_is_read_and_no_share_gives_no_limit() -> None:
    assert events_behind(np.ones(12), np.r_[np.zeros(11, dtype=int), 1]) == pytest.approx(1.0)
    assert events_behind(np.ones(12), np.r_[np.ones(11, dtype=int), 0]) == pytest.approx(1.0)
    assert events_behind(np.ones(12), np.repeat([0, 1, 2], 4)) == pytest.approx(8.0)
    assert events_behind(np.zeros(3), np.arange(3)) == np.inf


def test_heavy_rows_of_one_value_withhold_and_equal_rows_do_not() -> None:
    """Four events among twenty rows, whose variance two heavy rows with no event carry."""
    outcome = np.r_[np.zeros(16, dtype=int), np.ones(4, dtype=int)]
    heavy = np.r_[20.0, 20.0, 20.0, np.ones(17)]
    assert events_behind(heavy, outcome) < 0.5 < events_behind(np.ones(20), outcome)
    assert _reported(_record(heavy, outcome)).inference == FEW_DECIDING_UNITS_STATUS
    assert _reported(_record(np.ones(20), outcome)).supplies_inference


@pytest.mark.parametrize(
    ("share", "status"),
    [
        (0.005, "influence_curve"),
        (0.05, SPARSE_ARM_STATUS),
        (0.15, FEW_DECIDING_UNITS_STATUS),
    ],
)
def test_the_share_of_the_silent_rows_sets_the_status(share: float, status: str) -> None:
    n = 1_000
    silent = np.arange(n) < 100
    shares = np.where(silent, share / 100, (1.0 - share) / 900)
    record = _record(shares, np.where(silent, 0, np.arange(n) % 2), silent)
    assert record.decided({"e": 1.0}).silent == pytest.approx(share)
    reported = _reported(record)
    assert reported.inference == status
    assert (CONSTANT_OUTCOME_REASON in reported.support.reason) == (status == SPARSE_ARM_STATUS)
    assert SPARSE_ROWS_REASON not in reported.support.reason
    if status == SPARSE_ARM_STATUS:
        assert reported.support.label == "experimental"
        assert plain_status_reason(reported) == vocabulary.CONSTANT_OUTCOME


def test_a_constant_cell_beside_a_varying_one_needs_the_silent_share() -> None:
    """The events of the varying cell are many, so part 1 alone would show the interval."""
    outcome = np.r_[np.zeros(150, dtype=int), np.tile([0, 0, 1], 50)]
    record = _record(np.ones(300), outcome, np.arange(300) < 150)
    own = record.decided({"e": 1.0})
    assert own.events > 0.5 and own.silent == pytest.approx(0.5)
    assert _reported(record).inference == FEW_DECIDING_UNITS_STATUS


def test_a_fit_with_no_residual_at_all_withholds_what_reads_a_node() -> None:
    """Y = A2 with constant nuisances: every residual is exactly 0, and so is each share."""
    n = 1_000
    a1, a2 = np.tile([0, 0, 1, 1], n // 4), np.tile([0, 1, 0, 1], n // 4)
    row = np.arange(n)
    frame = pd.DataFrame({"W": row % 8 // 4, "A1": a1, "L2": row % 5, "A2": a2, "Y": 1.0 * a2})
    result = _fit(
        frame,
        (),
        outcome_learner=DummyRegressor(),
        regression_learner=DummyRegressor(),
        treatment_learner=DummyClassifier(strategy="prior"),
        family="gaussian",
    )
    second = result[SECOND]
    assert second.psi == 1.0 and second.plugin_std_error == 0.0
    assert _decided(result, **{SECOND: 1.0}).silent == 1.0
    assert second.inference == result[CONTRAST].inference == FEW_DECIDING_UNITS_STATUS
    # A combination that is 0 by algebra reads no row, so nothing in it is unseen.
    assert _decided(result, **{SECOND: 0.0}).silent == 0.0


def test_the_silent_share_keeps_the_covariance_between_the_nodes() -> None:
    """Node residuals that correlate at .99 and nearly cancel in the silent rows."""
    n = 400
    silent = np.zeros((n, 2), dtype=bool)
    silent[:200, 1] = True
    base = np.tile([1.0, -1.0], n // 2)
    other = np.tile([1.0, 1.0, -1.0, -1.0], n // 4)
    residuals = np.column_stack([base, 0.99 * base + np.sqrt(1 - 0.99**2) * other])
    record = module._ReferenceDesign(
        design=np.column_stack([np.ones(n), -np.ones(n)]),
        residuals=residuals,
        weights=np.ones(n),
        cluster=None,
        gram=np.eye(2),
        offsets=(0, 1, 2),
        own=np.zeros((n, 1)),
        loadings={"e": np.array([1.0, 1.0, 0.0])},
        silent=silent,
        outcome=np.arange(n) % 2,
        row_floor=0.0,
    )
    # A shown row holds 1 + 1 - 2 (.99) = .02 and a silent one, without node 2, holds 1: the
    # variance would rise, so no share is missing.  Without the covariance the share is 1/4.
    assert record.decided({"e": 1.0}).silent == 0.0


@pytest.mark.parametrize(
    ("count", "read"), [(2.5, "withheld"), (3.5, "t"), (39.4, "t"), (39.6, "")]
)
def test_the_thresholds_of_the_deciding_rows(count: float, read: str) -> None:
    decided = {"e": module._Decided(df=count - 1.0, rows=count, events=9.0, silent=0.0, floor=0.0)}
    estimate = module._sized(
        {"e": _estimate()}, decided, lambda _: _estimate().support, clustered=False
    )["e"]
    assert (estimate.inference == FEW_DECIDING_UNITS_STATUS) == (read == "withheld")
    assert (estimate.deciding_df is not None) == (read == "t")


@pytest.mark.parametrize(
    ("floor", "count", "labelled"),
    [
        (24.0, 23.9, True),
        (24.0, 24.1, False),
        (40.0, 39.4, True),
        (40.0, 39.6, False),
        (0.0, 6, False),
    ],
)
def test_the_label_reads_the_floor_of_the_fit(floor: float, count: float, labelled: bool) -> None:
    decided = module._Decided(df=count - 1, rows=count, events=9.0, silent=0.0, floor=floor)
    note = module._label_note([decided])
    assert (note is not None) == labelled
    if note is not None:
        assert note.startswith(SPARSE_ROWS_REASON) and "rows decide it (floor" in note


def test_the_floor_follows_the_outcome_the_weights_and_the_folds() -> None:
    binary = _panel(_binary(_events(4)))
    normal = _panel(_normal)
    uneven = np.random.default_rng(1).lognormal(0.0, 0.5, N)
    cases = [
        (_fit(binary), 24.0),
        (_fit(binary, n_folds=1), 40.0),
        (_fit(normal, family="gaussian"), 0.0),
        (_fit(normal.assign(w=2.0), family="gaussian", weights="w"), 0.0),
        (_fit(normal.assign(w=uneven), family="gaussian", weights="w"), 24.0),
    ]
    for result, floor in cases:
        assert result.repeats[0].reference_design.row_floor == floor
        labelled = result[MODIFIER].inference == SPARSE_ARM_STATUS
        assert labelled == (floor > 0.0)
        assert not labelled or plain_status_reason(result[MODIFIER]) == vocabulary.SPARSE_ROWS
        assert result[SECOND].inference == "influence_curve"


def test_the_status_texts_name_the_two_cases_of_the_structural_model() -> None:
    withheld = STATUS_RECORDS[FEW_DECIDING_UNITS_STATUS]
    assert "structural nested mean model is withheld in two more cases" in withheld.reason
    assert "a few heavy rows of one value carry the variance" in withheld.reason
    assert "more than a tenth of the working variance" in withheld.reason
    assert "one outcome value" in withheld.plain_reason
    assert "structural nested mean model" in STATUS_RECORDS[SPARSE_ARM_STATUS].reason
    assert "never varies" in CONSTANT_OUTCOME_REASON and "too short" in CONSTANT_OUTCOME_REASON


# --------------------------------------------------------------------- functions of estimates


def _sum(values: np.ndarray) -> float:
    return float(np.sum(values))


def _difference(values: np.ndarray) -> float:
    return float(values[0] - values[1])


@pytest.fixture(scope="module", params=["rows", "clusters"])
def saturated(request: pytest.FixtureRequest) -> StructuralNestedMeanResult:
    """No event at A1 = 1 and A2 = 0: node 2's intercept and modifier split across that cell."""
    frame = _panel(_binary(0.0), rare=0, thin=12)
    if request.param == "clusters":
        frame["id"] = np.arange(N) // 4
        return _fit(frame, id="id")
    return _fit(frame)


def test_a_function_reads_its_own_deciding_rows(saturated: StructuralNestedMeanResult) -> None:
    """The first blip and the modifier each read the silent cell, and their sum does not."""
    first = "blip[A1:1:intercept]"
    assert saturated[first].inference == FEW_DECIDING_UNITS_STATUS
    assert saturated[MODIFIER].inference == FEW_DECIDING_UNITS_STATUS
    # At A1 = 1 the thin cell sets the level at A2 = 0: the blip falls as the first one rises.
    cancels = saturated.contrast(_sum, [first, MODIFIER])
    assert cancels.supplies_inference, cancels.inference
    assert cancels.std_error > 0.0
    adds = saturated.contrast(_difference, [first, MODIFIER])
    assert adds.inference == FEW_DECIDING_UNITS_STATUS
    assert adds.design_status == "influence_curve"


def test_a_thin_function_of_labelled_estimates_keeps_the_label(
    shown: StructuralNestedMeanResult,
) -> None:
    assert shown[MODIFIER].inference == SPARSE_ARM_STATUS
    derived = shown.contrast(_sum, [SECOND, MODIFIER])
    assert derived.inference == SPARSE_ARM_STATUS
    assert derived.deciding_df == pytest.approx(
        _decided(shown, **{SECOND: 1.0, MODIFIER: 1.0}).df, rel=1e-6
    )
    assert SPARSE_ROWS_REASON in derived.support.reason


def test_the_named_contrast_equals_the_derived_one(shown: StructuralNestedMeanResult) -> None:
    levels = ["ey_regimen[always]", "ey_regimen[never]"]
    derived, own = shown.contrast(_difference, levels), shown[CONTRAST]
    assert derived.inference == own.inference
    assert derived.deciding_df == pytest.approx(own.deciding_df, rel=1e-6)
    assert derived.std_error == pytest.approx(own.std_error, rel=1e-9)


@pytest.mark.parametrize(
    "options", [{}, {"id": "id"}, {"repeats": 3}], ids=["rows", "id", "repeats"]
)
def test_a_dense_function_of_labelled_estimates_drops_the_label(options: dict[str, Any]) -> None:
    """The effect at A1 = 1 is the sum of two thin coefficients and one coefficient of 1 - A1."""
    frame = _panel(_binary(0.3), thin=12).assign(id=np.arange(N) // 5)
    stratum = np.random.default_rng(2).choice(N, 20, replace=False)
    frame["W"] = 1
    frame.loc[stratum, "W"] = 0
    frame["A2"] = np.random.default_rng(3).integers(0, 2, N)
    frame.loc[stratum, "A2"] = np.arange(20) % 2
    frame["Y"] = (np.random.default_rng(4).random(N) < 0.3).astype(float)
    frame.loc[stratum, "Y"] = np.arange(20) % 4 // 2
    names = [SECOND, "blip[A2:1:W]"]
    settings: dict[str, Any] = {"regimens": None, **options}
    result = _fit(frame, ["W"], **settings)
    direct = _fit(frame.assign(W=1 - frame["W"]), ["W"], **settings)[SECOND]
    assert [result[name].inference for name in names] == [SPARSE_ARM_STATUS] * 2
    derived = result.contrast(_sum, names)
    assert derived.inference == direct.inference == "influence_curve"
    assert SPARSE_ROWS_REASON not in derived.support.reason
    assert derived.support.label == direct.support.label
    assert derived.ci == pytest.approx(direct.ci, rel=1e-6)
    thin = result.contrast(_difference, names)
    assert thin.inference == SPARSE_ARM_STATUS and SPARSE_ROWS_REASON in thin.support.reason


@pytest.mark.parametrize("events", [2, None], ids=["binary", "skewed"])
def test_ids_of_one_row_each_keep_the_reference_of_a_derived_estimate(events: int | None) -> None:
    """The curve holds fewer degrees of freedom than the rows, and both routes read the smaller."""
    if events is None:
        outcome: Any = lambda rng, frame, cell: rng.exponential(size=N) + frame["A2"]  # noqa: E731
        frame, family = _panel(outcome), "gaussian"
    else:
        frame, family = _panel(_binary(_events(events))), "binomial"
    result = _fit(frame.assign(id=np.arange(N)), id="id", family=family)
    named = result[MODIFIER]
    assert named.effective_df < named.deciding_df - 1.0
    identity = result.contrast(lambda v: float(v[0]), [MODIFIER])
    levels = result.contrast(_difference, ["ey_regimen[always]", "ey_regimen[never]"])
    for derived, own in ((identity, named), (levels, result[CONTRAST])):
        assert derived.reference_df is None and own.reference_df is None
        assert derived.deciding_df == pytest.approx(own.deciding_df, rel=1e-6)
        assert derived.effective_df == pytest.approx(own.effective_df, rel=1e-6)
        assert derived.ci == pytest.approx(own.ci, rel=1e-6)
        assert derived.pvalue == pytest.approx(own.pvalue, rel=1e-6)
        assert derived.wald_test(0.1).pvalue == pytest.approx(own.wald_test(0.1).pvalue, rel=1e-6)


@pytest.mark.parametrize("part", ["events", "silent"])
def test_a_loaded_result_withholds_the_same_function(part: str, tmp_path: Any) -> None:
    if part == "silent":
        result = _fit(_panel(_binary(0.0)))
        name = MODIFIER
    else:
        frame = _dose_frame(1, 12, 0.1, lambda dose: 0.05 + 0.05 * dose)
        frame.loc[frame["A2"] > 0.5, "Y"] = 0.0
        result, name = _dose_fit(frame), DOSE
        assert not result.repeats[0].reference_design.silent.any()
    result.save(tmp_path / "fit")
    loaded = cleverly.load(tmp_path / "fit")
    derived = loaded.contrast(lambda v: 2.0 * float(v[0]), [name])
    assert derived.inference == FEW_DECIDING_UNITS_STATUS
    assert loaded[name].inference == FEW_DECIDING_UNITS_STATUS


def test_a_dense_function_of_labelled_estimates_has_no_label() -> None:
    """Each blip reads the 12 rows with A1 = 1 and A2 = 0, and their sum does not."""
    names = ["blip[A1:1:intercept]", MODIFIER]
    result = _fit(_panel(_binary(_events(4)), rare=0))
    assert [result[name].inference for name in names] == [SPARSE_ARM_STATUS] * 2
    derived = result.contrast(_sum, names)
    assert derived.inference == "influence_curve"
    assert SPARSE_ROWS_REASON not in derived.support.reason
    thin = result.contrast(_difference, names)
    assert thin.support.reason.count(SPARSE_ROWS_REASON) == 1


@pytest.mark.parametrize("n", [2_000, 39])
def test_clusters_of_one_row_read_the_fields_of_the_fit_without_clusters(n: int) -> None:
    """The skew-widened interval stays, and the fit's own Student t binds where it is smaller."""
    frame = _panel(_normal, n=n, thin=8)
    settings: dict[str, Any] = {"family": "gaussian"}
    if n < 40:
        settings.update(features=(), n_folds=1)
    levels = ["ey_regimen[always]", "ey_regimen[never]"]
    results = [_fit(frame, **settings), _fit(frame.assign(id=np.arange(n)), id="id", **settings)]
    for result in results:
        derived, own = result.contrast(_difference, levels), result[CONTRAST]
        assert derived.ci == pytest.approx(own.ci, rel=1e-6)
        for field in ("reference_df", "deciding_df"):
            held, named = getattr(derived, field), getattr(own, field)
            assert (held is None) == (named is None)
            assert named is None or held == pytest.approx(named, rel=1e-6)
    if n > 40:
        assert results[1][CONTRAST].deciding_df is not None
    else:
        alone = results[1]
        df = _decided(alone, **{CONTRAST: 1.0}).df
        assert alone[CONTRAST].reference_df == pytest.approx(min(df, n - 1), rel=1e-6)
        assert df < n - 1


def test_a_withheld_level_enters_a_contrast_at_the_weights_mass() -> None:
    """Under 3 clusters decide one level, and its contrast rests on more."""
    frame = _panel(_normal, n=1_000, thin=40, seed=3)
    rng = np.random.default_rng(3)
    cluster = rng.integers(0, 40, 1_000)
    thin = ((frame["A1"] == 1) & (frame["A2"] == 1)).to_numpy()
    cluster[thin] = rng.choice(3, int(thin.sum()))
    frame = frame.assign(id=cluster, weight=rng.lognormal(0.0, 0.8, 40)[cluster])
    result = _fit(frame, family="gaussian", id="id", weights="weight")
    levels = ["ey_regimen[always]", "ey_regimen[never]"]
    assert result[levels[0]].inference == FEW_DECIDING_UNITS_STATUS
    derived, own = result.contrast(_difference, levels), result[CONTRAST]
    assert own.supplies_inference
    assert derived.std_error == pytest.approx(own.std_error, rel=1e-8)
    assert derived.ci == pytest.approx(own.ci, rel=1e-6)


# --------------------------------------------------------------------------------- repeats


def test_a_repeated_fit_reads_the_fewest_rows_of_its_splits() -> None:
    result = _fit(_panel(_binary(_events(4))), repeats=3)
    counts = [part.reference_design.deciding_df({MODIFIER: 1.0}) for part in result.repeats]
    assert len(set(counts)) == 3
    assert result[MODIFIER].deciding_df == pytest.approx(min(counts))
    assert result[MODIFIER].inference == SPARSE_ARM_STATUS
    derived = result.contrast(_sum, [SECOND, MODIFIER])
    assert derived.inference == SPARSE_ARM_STATUS


def _record_of(**fields: float) -> Any:
    dense = {"df": 90.0, "rows": 91.0, "events": 30.0, "silent": 0.0, "floor": 24.0}
    return module._Decided(**{**dense, **fields})


def test_a_singleton_fit_reads_the_smaller_of_its_two_references() -> None:
    estimate = _estimate()
    for fitted, own in [(20.0, 30.0), (30.0, 20.0)]:
        (sized,) = module._sized(
            {"x": replace(estimate, reference_df=fitted)},
            {"x": _record_of(df=own)},
            lambda status: estimate.support,
            clustered=False,
        ).values()
        assert (sized.reference_df, sized.deciding_df) == (20.0, None)


def test_the_label_reads_the_fewest_rows_and_the_largest_share_of_the_splits() -> None:
    note = module._label_note([_record_of(), _record_of(rows=20.0), _record_of(rows=12.0)])
    assert note is not None and "About 12 rows" in note
    assert CONSTANT_OUTCOME_REASON not in note
    shares = [_record_of(silent=share) for share in (0.0, 0.05, 0.005)]
    assert module._label_note(shares) == CONSTANT_OUTCOME_REASON
    assert module._label_note(shares[::2]) is None
    assert module._label_note([]) is None


@pytest.mark.parametrize("shown_status", ["few_cluster_plugin", "estimated_weight_plugin"])
def test_a_repeated_contrast_keeps_a_status_that_outranks_the_label(shown_status: str) -> None:
    """The splits count different rows, and the contrast has one record."""
    frame = _panel(_binary(_events(4)))
    if shown_status == "few_cluster_plugin":
        settings: dict[str, Any] = {"id": "id"}
        frame["id"] = np.arange(N) % 12
    else:
        settings = {"weights": "weight", "weights_estimated": True}
        frame["weight"] = np.random.default_rng(0).uniform(0.8, 1.2, N)
    result = _fit(frame, repeats=3, **settings)
    derived = result.contrast(_difference, ["ey_regimen[always]", "ey_regimen[never]"])
    own = result[CONTRAST]
    assert derived.inference == own.inference == shown_status
    assert SPARSE_ROWS_REASON in own.support.reason
    assert derived.support.label == own.support.label == "experimental"
    assert derived.support.reason.count(SPARSE_ROWS_REASON) == 1


def test_a_repeated_contrast_that_cancels_a_thin_cell_is_shown() -> None:
    """Every split withholds both blips.  Their sum reads neither the cell nor their status."""
    result = _fit(_panel(_binary(0.0), rare=0), repeats=3)
    names = ["blip[A1:1:intercept]", MODIFIER]
    assert {result[name].inference for name in names} == {FEW_DECIDING_UNITS_STATUS}
    assert result.contrast(_sum, names).inference == "influence_curve"
    assert result.contrast(_difference, names).inference == FEW_DECIDING_UNITS_STATUS


@pytest.mark.parametrize("thinnest", [0, 1, 2])
def test_a_repeated_contrast_reads_the_label_of_every_split(
    thinnest: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _fit(_panel(_binary(_events(4))), repeats=3)
    real = module._ReferenceDesign.decided
    designs = [id(part.reference_design) for part in result.repeats]

    def counted(self: Any, coefficients: Any) -> Any:
        rows = 7.0 if designs.index(id(self)) == thinnest else 19.0
        return real(self, coefficients)._replace(rows=rows)

    monkeypatch.setattr(module._ReferenceDesign, "decided", counted)
    derived = result.contrast(_sum, [SECOND, MODIFIER])
    assert "About 7 rows decide it" in derived.support.reason


def test_one_withheld_split_withholds_the_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    real = module._ReferenceDesign.decided
    seen: list[int] = []

    def one_split(self: Any, coefficients: Any) -> Any:
        if id(self) not in seen:
            seen.append(id(self))
        own = real(self, coefficients)
        return own._replace(events=0.0) if seen.index(id(self)) == 1 else own

    frame = _panel(_binary(_events(4)))
    assert _fit(frame, repeats=3)[MODIFIER].supplies_inference
    monkeypatch.setattr(module._ReferenceDesign, "decided", one_split)
    result = _fit(frame, repeats=3)
    assert result[MODIFIER].inference == FEW_DECIDING_UNITS_STATUS
    assert [part.estimates[MODIFIER].supplies_inference for part in result.repeats] == [
        True,
        False,
        True,
    ]


# ------------------------------------------------------------------------ bands and operations


@pytest.mark.parametrize("repeats", [1, 3])
def test_a_thin_fit_has_no_normal_band_and_a_t_band(repeats: int) -> None:
    frame = _panel(_normal)
    options: dict[str, Any] = {
        "family": "gaussian",
        "simultaneous": True,
        "n_multiplier": 500,
        "repeats": repeats,
    }
    assert _fit(frame, **options).simultaneous is None
    result = _fit(frame, band_reference="t", **options)
    assert result.simultaneous is not None
    assert result[CONTRAST].deciding_df is not None


def test_the_operations_of_a_withheld_estimate(silent: StructuralNestedMeanResult) -> None:
    with pytest.raises(CapabilityError, match=FEW_DECIDING_UNITS_STATUS):
        silent.check_model()
    text = str(silent.summary())
    assert MODIFIER in text
    (warning,) = [
        item.message for item in silent.fit_warnings if FEW_DECIDING_UNITS_STATUS in item.message
    ]
    assert MODIFIER in warning


def test_a_withheld_estimate_draws_as_a_point(silent: StructuralNestedMeanResult) -> None:
    pyplot = pytest.importorskip("matplotlib.pyplot")
    from cleverly.plotting import forest

    figure = forest(silent)
    texts = [text.get_text() for axes in figure.axes for text in axes.texts]
    assert f"{silent[MODIFIER].psi:.4f} (no interval)" in texts
    pyplot.close(figure)


def test_the_model_check_refuses_a_further_split_that_withholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The report shows the contrast, and the third split does not."""
    rng = np.random.default_rng(6)
    frame = _panel(_binary(0.0)).assign(
        A2=rng.integers(0, 2, N), Y=(rng.random(N) < 0.4).astype(float)
    )
    result = _fit(frame)
    assert np.isfinite(result.check_model(n_splits=3).pvalue)
    real, calls = module.StructuralNestedMeanResult._refit, []

    def refit(self: Any, folds: Any) -> Any:
        calls.append(folds)
        with monkeypatch.context() as patch:
            if len(calls) == 2:
                patch.setattr(module._Decided, "withheld", property(lambda own: True))
            return real(self, folds)

    monkeypatch.setattr(module.StructuralNestedMeanResult, "_refit", refit)
    with pytest.raises(
        CapabilityError, match=f"split 3 the contrast .*{FEW_DECIDING_UNITS_STATUS}"
    ):
        result.check_model(n_splits=3)
    assert result[CONTRAST].supplies_inference


# -------------------------------------------------------------------------------- rounding


def test_the_carrying_rows_are_relative_to_the_largest_term() -> None:
    curve = np.array([1.0, -2.0, 1e-9, 1e-16, 0.0])
    expected = [True, True, True, False, False]
    for scale in (1.0, 1e-200, 1e200):
        assert carrying_rows(scale * curve).tolist() == expected
    assert not carrying_rows(np.zeros(4)).any()
    assert carrying_rows(np.array([np.nan, 1.0, 0.0])).tolist() == [True, True, False]


@pytest.mark.parametrize("year", [False, True], ids=["binary modifier", "calendar year"])
def test_the_order_of_the_rows_does_not_move_the_degrees_of_freedom(year: bool) -> None:
    """The nuisances are fitted once, and the solve reads the same rows in four orders."""
    rng = np.random.default_rng(3)
    n = 1_500
    m = rng.integers(0, 2, n).astype(float)
    x = 2020.0 + rng.normal(size=n)
    a = rng.normal(size=n)
    phi = np.column_stack([np.ones(n), m, x, m * x] if year else [np.ones(n), m])
    y = rng.standard_t(4, size=n)
    read = []
    for order in (np.arange(n), *(np.random.default_rng(k).permutation(n) for k in range(3))):
        design = (a[:, None] * phi)[order]
        stage = module._Stage(y=y[order], z=[design], y_res=[y[order]], z_res={(1, 1): design})
        curve = module._solve(stage, np.ones(n), correct=True).reported_curve
        read.append(satterthwaite_df(curve[:, 0], rows=carrying_rows(curve[:, 0])))
        assert np.count_nonzero(carrying_rows(curve[:, 0])) == np.count_nonzero(m == 0)
    assert np.allclose(read, read[0], rtol=1e-6)


@pytest.mark.parametrize("gap", [1e-3, 1e-8, 1e-9, 1e-10])
def test_the_contrast_of_two_close_doses_is_the_multiple_of_the_dose_blip(gap: float) -> None:
    """Every row's terms nearly cancel, and what is left is the whole curve."""
    frame = _dose_frame(3, 12, 1.0, lambda dose: 0.3 + 0.1 * dose)
    regimens = {"high": [1, 0.5 + gap], "low": [1, 0.5]}
    result = _fit(frame, (), dose=True, regimens=regimens, reference="low")
    size = (0.5 + gap) - 0.5
    named = result["ate_regimen[high vs low]"]
    levels = ["ey_regimen[high]", "ey_regimen[low]"]
    derived = result.contrast(_difference, levels, gradient=lambda v: np.array([1.0, -1.0]))
    for estimate in (named, derived):
        assert estimate.psi == pytest.approx(size * result[DOSE].psi, rel=1e-4)
        assert estimate.std_error == pytest.approx(size * result[DOSE].std_error, rel=1e-4)


def test_a_curve_that_is_rounding_noise_in_every_row_is_cleared() -> None:
    size = np.array([1.0, 2.0, 1.0])
    assert cleared_sum(np.array([1e-16, -3e-16, 0.0]), size).tolist() == [0.0, 0.0, 0.0]
    assert cleared_sum(np.array([1e-10, -3e-10, 1e-17]), size).tolist() == [1e-10, -3e-10, 0.0]
    columns = cleared_sum(np.array([[1.0, 1e-10], [1e-10, 2e-10]]), np.ones((2, 2)))
    assert columns.tolist() == [[1.0, 1e-10], [0.0, 2e-10]]


def test_a_contrast_of_blips_has_exact_zeros_where_they_cancel() -> None:
    """The blip at A1 = 1 is the sum of two coefficients, and no row with A1 = 0 sets it."""
    result = _fit(_panel(_normal, thin=200), family="gaussian")
    derived = result.contrast(_sum, [SECOND, MODIFIER])
    idle = result.data.treatment[:, 0] == 0
    assert np.array_equal(derived.influence_curve == 0.0, idle)


def _year_solution() -> tuple[Any, np.ndarray, np.ndarray]:
    """One node saturated in a binary treatment and a modifier, with a year among the features.

    The propensity and the outcome mean are the cell's own, so the reference mean reads no
    treated row, a treated level reads no untreated row, and a blip at m = 1 no row with m = 0.
    """
    rng = np.random.default_rng(5)
    m = np.repeat([0.0, 1.0], 400)
    a = np.tile([0.0, 0.0, 1.0, 1.0], 200)
    year = np.where(m == 1.0, 2024.0, 2020.0)
    phi = np.column_stack([np.ones(800), year])
    noise = rng.standard_t(4, size=(200, 4))
    y = np.zeros(800)
    for column, cell in enumerate((m + 2 * a == code) for code in range(4)):
        y[cell] = noise[:, column] - noise[:, column].mean()
    y += a
    centred = y - 0.5
    design = a[:, None] * phi
    stage = module._Stage(
        y=y, z=[design], y_res=[centred], z_res={(1, 1): (a - 0.5)[:, None] * phi}
    )
    return module._solve(stage, np.ones(800)), phi, a


def test_the_levels_have_exact_zeros_where_their_terms_cancel() -> None:
    solution, phi, a = _year_solution()
    assert np.array_equal(solution.mu0_curve == 0.0, a == 1.0)
    treated = module._RegimenInputs(phi=[phi], coding=[np.ones(1)])
    level = module._level_curve(solution, treated, solution.psi_curve, solution.mu0_curve)[1]
    assert np.array_equal(level == 0.0, a == 0.0)


def test_a_regimen_contrast_has_exact_zeros_where_its_levels_cancel() -> None:
    """The two regimens differ in the second dose at A1 = 1, which no row with A1 = 0 sets."""
    late = {"always": [1, 1], "early": [1, 0]}
    result = _fit(_panel(_normal, thin=200), family="gaussian", regimens=late, reference="early")
    idle = result.data.treatment[:, 0] == 0
    named = result["ate_regimen[always vs early]"]
    derived = result.contrast(_difference, ["ey_regimen[always]", "ey_regimen[early]"])
    for curve in (named.influence_curve, derived.influence_curve):
        assert np.array_equal(curve == 0.0, idle)


@pytest.mark.parametrize("site", ["interval", "clusters"])
def test_a_count_of_the_rows_does_not_read_rounding_noise(site: str) -> None:
    rng = np.random.default_rng(6)
    exact = np.where(np.arange(60) < 12, rng.gamma(2.0, size=60), 0.0)
    noise = np.where(np.arange(60) < 12, exact, 1e-17)
    if site == "interval":
        limits = [
            make_estimate("x", 0.0, curve, n=60, curve_t_reference=True, rule_widened=False).ci
            for curve in (exact, noise)
        ]
        assert limits[1] == pytest.approx(limits[0], rel=1e-12)
        return
    cluster, mass = np.repeat(np.arange(20), 3), (np.arange(60) < 30).astype(float)
    for curve in (exact, noise):
        assert cluster_reads(curve, cluster, mass)[1].sum() == 10
    spread = [influence_variance(curve, cluster, centring=mass) for curve in (exact, noise)]
    assert spread[1] == pytest.approx(spread[0], rel=1e-12)


# ---------------------------------------------------------------------- deliberate mutations


def test_each_part_of_the_rule_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    decided = module._Decided
    with monkeypatch.context() as patch:
        patch.setattr(decided, "withheld", property(lambda own: own.silent > 0.10))
        with pytest.raises(AssertionError):
            test_heavy_rows_of_one_value_withhold_and_equal_rows_do_not()
    monkeypatch.setattr(decided, "withheld", property(lambda own: own.events < 0.5))
    with pytest.raises(AssertionError):
        test_a_constant_cell_beside_a_varying_one_needs_the_silent_share()


def test_the_flags_need_the_features_beside_the_treatment(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        module,
        module,
        "_reference_design",
        [
            (
                "one_value_rows(np.hstack([phi, z]), solution.weights, stage.y)",
                "one_value_rows(z, solution.weights, stage.y)",
            )
        ],
    )
    result = _fit(_panel(_binary(0.0), rare=0))
    assert _decided(result, **{MODIFIER: 1.0}).silent == 0.0
