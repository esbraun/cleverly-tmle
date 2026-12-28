"""The declaration of ``clustered-arm-reference`` (X313).

The cells, sizes and bands are the declared ones; each gate and each control fails on a deliberately
broken input; the laws have the truths, the clusters and the treatment they claim; the shipped terms
give back the shipped interval, so a control changes what its name says and nothing else; and the
expected label is recomputed from the fit's propensity.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

from cleverly.estimators import _arm_leverage
from cleverly.exceptions import DataError
from tests.studies import clustered_arm_reference as study
from tests.studies import clustered_arm_reference_properties as properties
from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS, read_rows
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("clustered_arm_reference_design")

SITES = ("site", "siteu", "site24")


def _rng(name: str, replicate: int = 0, attempt: int = 0) -> Any:
    return study.sample_rng(name, replicate, attempt, study.SMOKE_SEED)


def _fits(name: str, count: int) -> list[Any]:
    """The first ``count`` smoke fits that return."""
    cell, out = study.CELLS[name], []
    for replicate in range(4 * count):
        rng = _rng(name, replicate)
        frame = study.draw(cell, rng)
        with np.testing.suppress_warnings() as quiet:
            quiet.filter(UserWarning)
            try:
                result = study.fit(cell, frame, int(rng.integers(2**31)))
            except study.CleverlyError:
                continue
        if all(result[estimate].supplies_inference for estimate in cell.estimates):
            out.append(result)
        if len(out) == count:
            return out
    raise AssertionError(name)


@pytest.fixture(scope="module")
def fits() -> dict[str, list[Any]]:
    return {name: _fits(name, 3 if name == "drtmle14" else 8) for name in study.CELLS}


# ---- the declaration -----------------------------------------------------------------------------


def test_the_bands_and_floors_are_the_declared_ones() -> None:
    assert (study.COVERAGE_LOW, study.COVERAGE_HIGH) == (0.935, 0.98)
    assert study.SE_RATIO_BAND == (0.93, 1.07)
    assert (study.JUMP_LIMIT, study.LOST_LIMIT, study.NOMINAL) == (1.3, 0.015, 0.95)
    assert (study.BELOW, study.ABOVE) == ((0.0, 2.0), (2.0, 3.0))
    assert study.JUMP_BINS == ((1.7, 2.0), (2.0, 2.3))
    assert (study.ROW_FLOOR, study.ATT_FLOOR, study.IN_SAMPLE_FLOOR) == (20.0, 24.0, 160.0)
    assert study.COUNT_FLOOR == 2.0
    assert study.PRIMARY_REPLICATES == 2_000
    assert tuple(name for name in study.CELLS if name != "drtmle14") == study.PRIMARY_CELLS


def test_the_laws_are_the_declared_ones() -> None:
    def law(name: str) -> tuple[Any, ...]:
        cell = study.CELLS[name]
        return (
            cell.clusters,
            cell.rows,
            cell.treatment,
            cell.slope,
            cell.shared,
            cell.shared_by_arm,
            cell.size_spread,
            cell.weight_spread,
            cell.fit,
        )

    within = (14, (10, 50), "row", 0.6, 0.6, 0.8, 0.0, 0.0)
    assert {name: law(name) for name in study.CELLS} == {
        "site": (80, (25, 25), "cluster", 1.4, 0.4, 0.0, 0.0, 0.0, "stacked"),
        "siteu": (80, (25, 25), "cluster", 1.4, 0.8, 0.0, 0.8, 0.0, "stacked"),
        "site24": (24, (30, 30), "cluster", 0.7, 0.4, 0.0, 0.0, 0.0, "stacked"),
        "within14": (*within, "stacked"),
        "insample14": (*within, "in_sample"),
        "fold15": (15, (30, 30), *within[2:], "fold_evaluated"),
        "thin": (150, (12, 12), "thin", 0.0, 0.4, 0.0, 0.0, 0.0, "stacked"),
        "weights": (60, (20, 20), "row", 0.6, 0.4, 0.0, 0.0, 0.7, "stacked"),
        "drtmle14": (*within, "declared"),
    }
    assert (study.THIN_HIGH, study.THIN_SHARES, study.LEAST_ROWS) == (40, (0.7, 0.03), 5)
    no_att = {name for name, cell in study.CELLS.items() if "att" not in cell.estimates}
    assert no_att == {"fold15", "drtmle14"}


def test_the_shared_driver_can_read_the_module() -> None:
    """The names the driver's parser reads, and a configuration that leaves the record its keys."""
    assert (study.STUDY.replicates, study.STUDY.n) == (study.PRIMARY_REPLICATES, study.PRIMARY_N)
    assert not RECORD_CONFIGURATION_KEYS & set(study.CONFIGURATION)


def test_the_roles_follow_the_gates() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(roles) == set(study.PROPERTY_CELLS[study.FAMILY])
    positive = {
        study.property_cell(cell.name, estimate)
        for cell in study.CELLS.values()
        if cell.gated
        for estimate in cell.estimates
    }
    controls = {
        study.property_cell(name, estimate, reading)
        for reading, cells in study.CONTROLS.items()
        for name, estimates in cells.items()
        for estimate in estimates
    }
    assert {name for name, role in roles.items() if role == "positive"} == positive
    assert {name for name, role in roles.items() if role == "control"} == controls
    assert (len(positive), len(controls)) == (31, 12 + 8 + 3 + 1 + 5 + 2)
    reported = {
        study.property_cell(name, estimate, reading)
        for reading, cells in study.REPORTED_READINGS.items()
        for name, estimates in cells.items()
        for estimate in estimates
    }
    assert not reported & (positive | controls) and reported <= set(roles)
    assert set(study.FAILS) == set(study.CONTROLS)


def test_a_smoke_and_the_pilot_never_draw_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(3)
    assert len(whole) == len(set(whole)) == sum(cell.kept for cell in study.CELLS.values())
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    assert len({cell.code for cell in study.CELLS.values()}) == len(study.CELLS)
    seeds = (study.SEED, study.RESAMPLING_SEED, study.PROPERTY_SEED, study.SMOKE_SEED)
    assert (*seeds, study.PILOT_SEED) == tuple(range(2026122461, 2026122466))


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


# ---- the laws ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(study.CELLS))
def test_each_law_has_its_clusters_and_its_treatment(name: str) -> None:
    cell = study.CELLS[name]
    totals = []
    for replicate in range(40):
        frame = study.draw(cell, _rng(name, replicate))
        sizes = frame["id"].value_counts(sort=False)
        assert len(sizes) == cell.clusters
        if cell.size_spread:
            assert sizes.min() >= study.LEAST_ROWS and sizes.max() > 2 * cell.rows[0]
        else:
            assert sizes.min() >= cell.rows[0] and sizes.max() <= cell.rows[1]
        totals.append(len(frame))
        assert (frame.groupby("id")["A"].nunique().max() == 1) == cell.by_cluster
        assert ("weight" in frame) == bool(cell.weight_spread)
        if "weight" in frame:
            assert frame.groupby("id")["weight"].nunique().max() == 1
        if cell.treatment == "thin":
            assert frame.groupby("id")["V"].first().sum() == study.THIN_HIGH
    # A lognormal size is rounded and floored at five, which adds about 1% of rows.
    assert np.mean(totals) == pytest.approx(cell.n, rel=0.08)


@pytest.mark.parametrize("name", ["site", "siteu", "within14", "thin"])
def test_the_truths_are_the_laws_own(name: str) -> None:
    """Against a draw of the potential outcomes' probabilities, one row a cluster."""
    cell, rng = study.CELLS[name], _rng(name, 99)
    size = 1_000_000
    x, w = rng.normal(size=size), rng.normal(size=size)
    shared, extra = cell.shared * rng.normal(size=size), cell.shared_by_arm * rng.normal(size=size)
    reach = 0.0 if name == "thin" else 0.6
    one = expit(0.3 + reach * x + 0.5 * w + shared + extra)
    zero = expit(-0.3 + reach * x + 0.5 * w + shared)
    treated = {
        "site": expit(1.4 * x),
        "siteu": expit(1.4 * x),
        "within14": expit(0.6 * w + 0.3 * x),
        "thin": np.ones(size),
    }[name]
    truths = study.truths(name)
    assert truths["ey1"] == pytest.approx(one.mean(), abs=1e-3)
    assert truths["ey0"] == pytest.approx(zero.mean(), abs=1e-3)
    assert truths["ate"] == pytest.approx((one - zero).mean(), abs=1e-3)
    assert truths["att"] == pytest.approx(np.average(one - zero, weights=treated), abs=1e-3)


# ---- the readings --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(study.CELLS))
def test_the_terms_give_back_the_shipped_interval(name: str, fits: dict[str, list[Any]]) -> None:
    for result in fits[name]:
        for estimate in study.CELLS[name].estimates:
            shipped = result[estimate]
            term = study.terms(shipped, np.asarray(result.data.cluster))
            variance, df = term.reading(study.SHIPPED)
            assert shipped.effective_df == pytest.approx(df, rel=1e-9)
            half = study.critical(df) * math.sqrt(variance)
            np.testing.assert_allclose(shipped.ci, (shipped.psi - half, shipped.psi + half))


def test_each_control_changes_what_it_names() -> None:
    term = study.Terms(
        base=2.0,
        multiplier=1.5,
        whole=1.8,
        former=3.0,
        reference=78.0,
        label=31.0,
        matched=9.0,
        deciding=7.0,
        fewest=3.0,
        former_df=1.0,
    )
    assert term.reading("shipped") == (3.0, 7.0)
    assert term.reading("former") == (6.0, 1.0)
    assert term.reading("plain") == (2.0, 30.0)
    assert term.reading("whole") == (3.6, 7.0)
    assert term.reading("reference") == (3.0, 30.0)
    assert term.reading("matched") == (3.0, 9.0)
    assert term.reading("arms") == (3.0, 3.0)
    assert term.reading("half") == (3.0, 3.5)
    low = dataclasses.replace(term, deciding=1.2)
    assert low.reading("half")[1] == 1.0


@pytest.mark.parametrize("name", SITES)
def test_the_former_rule_is_the_replaced_one(name: str, fits: dict[str, list[Any]]) -> None:
    """Each arm's ``(1 + B) / (1 - 2A + B)`` at its residual share, held at 3 with one degree of
    freedom where a cluster holds half of the arm."""
    held = 0
    for result in fits[name]:
        for estimate in study.ESTIMATES:
            shipped = result[estimate]
            arms = shipped.leverage.arms
            factors, below = [], False
            for arm in arms:
                a = float(arm.clusters.mass @ arm.clusters.share)
                b = float(arm.clusters.mass @ arm.clusters.mass)
                concentrated = 1.0 - 2.0 * a + b < 0.5
                below |= concentrated
                factors.append(3.0 if concentrated else (1.0 + b) / (1.0 - 2.0 * a + b))
            parts = np.array([arm.gradient**2 * arm.residual for arm in arms])
            expected = 1.0 + float(parts @ (np.array(factors) - 1.0)) / parts.sum()
            term = study.terms(shipped, np.asarray(result.data.cluster))
            assert term.former == pytest.approx(expected, rel=1e-9)
            if below:
                held += 1
                assert term.former_df == 1.0
    assert held > 0


@pytest.mark.parametrize("name", list(study.CELLS))
def test_the_expected_label_is_the_shipped_one(name: str, fits: dict[str, list[Any]]) -> None:
    for result in fits[name]:
        for estimate in study.CELLS[name].estimates:
            row_floor, count_floor, count = study.expected_label(result, estimate)
            labelled, _ = study.shipped_label(result[estimate])
            assert labelled == (row_floor or count_floor), estimate
            assert count_floor == result[estimate].leverage.concentrated
            assert count >= 1.0


def test_the_label_gate_sees_a_moved_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """A library whose row floor moved, and one that lost the count floor, disagree with it."""

    def wrong() -> int:
        return sum(
            study.shipped_label(result[name])[0] != any(study.expected_label(result, name)[:2])
            for result in _fits("site24", 12)
            for name in study.ESTIMATES
        )

    assert wrong() == 0
    with monkeypatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 200.0)
        assert wrong() > 0
    with monkeypatch.context() as patch:
        patch.setattr(_arm_leverage, "CONCENTRATED_LEVERAGE_NOTE", "{count}{floor}")
        assert wrong() > 0


# ---- one kept fit --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["siteu", "site24", "fold15"])
def test_a_key_writes_exactly_the_cells_it_names(name: str) -> None:
    key = next(key for key in properties.payloads(2) if key[:2] == (name, 1))
    rows = properties._fit(key, None)
    assert [f"{study.FAMILY}/{row['cell']}" for row in rows] == properties._cells_of(key)
    assert all(set(properties.COLUMNS) == set(row) for row in rows)
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(properties._fit(key, None)))


def test_a_lost_attempt_is_counted_and_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    cell, real, calls = study.CELLS["within14"], study.fit, []

    class Withheld(dict):  # type: ignore[type-arg]
        def __missing__(self, name: str) -> Any:
            return type("Estimate", (), {"supplies_inference": False})()

    def failing(cell: study.Cell, frame: pd.DataFrame, random_state: int) -> Any:
        calls.append(random_state)
        if len(calls) == 1:
            raise DataError("the information matrix is singular")
        if len(calls) == 2:
            raise DataError("another reason")
        return Withheld() if len(calls) == 3 else real(cell, frame, random_state)

    monkeypatch.setattr(study, "fit", failing)
    kept = study.kept_fit(cell, lambda attempt: _rng("within14", 5, attempt))
    assert kept.attempts == 4 and len(set(calls)) == 4
    assert kept.lost == {"separation": 1, "unclassified": 1, "withheld": 1}


# ---- the gates -----------------------------------------------------------------------------------

SIZE = 4_000
#: The coverage and the SE ratio of a synthetic control, which fail its gates on the declared side.
BROKEN = {
    "former": (0.99, 1.15),
    "plain": (0.90, 0.85),
    "whole": (0.97, 1.12),
    "reference": (0.92, 1.0),
    "matched": (0.92, 1.0),
    "arms": (0.99, 1.0),
    "half": (0.99, 1.0),
}


#: The sizing pilot's coverage and SE ratio of every gated estimate, on 20,000 fits a cell.
PILOT = {
    ("site", "ate"): (0.9623, 0.988),
    ("site", "att"): (0.9459, 0.976),
    ("site", "ey1"): (0.9538, 0.980),
    ("site", "ey0"): (0.9532, 0.981),
    ("siteu", "ate"): (0.9649, 0.975),
    ("siteu", "att"): (0.9451, 0.965),
    ("siteu", "ey1"): (0.9624, 0.971),
    ("siteu", "ey0"): (0.9603, 0.967),
    ("site24", "ate"): (0.9686, 1.041),
    ("site24", "att"): (0.9512, 1.028),
    ("site24", "ey1"): (0.9621, 1.022),
    ("site24", "ey0"): (0.9607, 1.018),
    ("within14", "ate"): (0.9464, 0.984),
    ("within14", "att"): (0.9524, 1.003),
    ("within14", "ey1"): (0.9490, 0.999),
    ("within14", "ey0"): (0.9542, 1.012),
    ("insample14", "ate"): (0.9517, 1.005),
    ("insample14", "att"): (0.9538, 1.008),
    ("insample14", "ey1"): (0.9527, 1.013),
    ("insample14", "ey0"): (0.9485, 1.002),
    ("fold15", "ate"): (0.9515, 1.007),
    ("fold15", "ey1"): (0.9477, 1.001),
    ("fold15", "ey0"): (0.9473, 1.002),
    ("thin", "ate"): (0.9545, 1.022),
    ("thin", "att"): (0.9508, 1.007),
    ("thin", "ey1"): (0.9536, 1.023),
    ("thin", "ey0"): (0.9512, 0.994),
    ("weights", "ate"): (0.9590, 1.007),
    ("weights", "att"): (0.9615, 1.023),
    ("weights", "ey1"): (0.9557, 1.009),
    ("weights", "ey0"): (0.9588, 1.014),
}


def _normal(size: int) -> np.ndarray:
    """Errors on a grid of normal quantiles, in an order that no count shares."""
    grid = stats.norm.ppf((np.arange(size) + 0.5) / size)
    return np.asarray(np.random.default_rng(0).permutation(grid))


def _synthetic() -> pd.DataFrame:
    """Rows on which every gate passes and every control fails: half the fits on each side of the
    count floor, one lost attempt in 200, and a label on each fit below the floor."""
    error, count = _normal(SIZE), np.where(np.arange(SIZE) % 2 == 0, 1.85, 2.15)
    parts = []
    for spec in properties.declared_cells():
        _, _, reading = study.split_name(spec.cell)
        coverage, ratio = (0.96, 1.0) if reading == study.SHIPPED else BROKEN[reading]
        below = count < study.COUNT_FLOOR
        step = 1.8 if reading == "former" else 1.15
        frame = pd.DataFrame(
            {
                "property": study.FAMILY,
                "cell": spec.cell,
                "role": spec.role,
                "replicate": np.arange(SIZE),
                "estimate": 0.1 * error,
                "std_error": 0.1 * ratio,
                "covered": (np.abs(error) <= stats.norm.ppf(0.5 + coverage / 2)).astype(int),
                "widening": np.where(below, step, 1.0),
                "count": count,
            }
        )
        if reading == study.SHIPPED:
            frame["labelled"] = frame["count_floor"] = below.astype(float)
            frame["row_floor"] = 0.0
            frame["fit_attempts"] = 1.0 + (np.arange(SIZE) % 200 == 0)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    return _synthetic()


@pytest.fixture(autouse=True)
def few_bootstraps(monkeypatch: pytest.MonkeyPatch) -> None:
    margins = dataclasses.replace(study.STUDY.margins, bootstrap_replicates=400)
    monkeypatch.setattr(study, "STUDY", dataclasses.replace(study.STUDY, margins=margins))


def _failed(rows: pd.DataFrame) -> set[tuple[str, str]]:
    table = study.gate_table(rows)
    red = table.loc[~table["passed"]]
    return set(zip(red["gate"], red["cell"], strict=True))


def test_every_declared_gate_is_read(synthetic: pd.DataFrame) -> None:
    table = study.gate_table(synthetic)
    assert table["passed"].all(), table.loc[~table["passed"]]
    gates = table.groupby("cell")["gate"].agg(set)
    shared = {"coverage_low", "coverage_high", "se_ratio", "label", "lost"}
    for spec in properties.declared_cells():
        cell, _, reading = study.split_name(spec.cell)
        if spec.role == "diagnostic":
            assert spec.cell not in gates.index
        elif reading == study.SHIPPED:
            own = {"below", "above", "jump", "unlabelled"} if cell.by_cluster else set()
            assert gates[spec.cell] == shared | own
        else:
            named = {gate.replace("_ratio_low", "_ratio").replace("_ratio_high", "_ratio")
                     for gate in study.FAILS[reading]}  # fmt: skip
            assert gates[spec.cell] == named


@pytest.mark.parametrize(
    ("gate", "column", "change"),
    [
        ("coverage_low", "covered", lambda g: g["covered"] * (np.arange(SIZE) % 33 != 0)),
        ("coverage_high", "covered", lambda g: np.ones(SIZE, dtype=int)),
        ("se_ratio", "std_error", lambda g: g["std_error"] * 1.08),
        ("se_ratio", "std_error", lambda g: g["std_error"] * 0.92),
        ("below", "covered", lambda g: g["covered"] * ~((g["count"] < 2) & (g.index % 14 == 0))),
        ("above", "covered", lambda g: g["covered"] * ~((g["count"] > 2) & (g.index % 14 == 1))),
        ("jump", "widening", lambda g: np.where(g["count"] < 2, 1.4, 1.0)),
        ("label", "labelled", lambda g: np.where(g["replicate"] == 7, 1 - g["labelled"], g["labelled"])),
        ("unlabelled", "row_floor", lambda g: g["count_floor"]),
        ("lost", "fit_attempts", lambda g: 1.0 + (np.arange(SIZE) % 50 == 0)),
    ],
)  # fmt: skip
def test_each_gate_fails_on_its_own_defect(
    synthetic: pd.DataFrame, gate: str, column: str, change: Any
) -> None:
    rows = synthetic.copy()
    name = study.property_cell("site", "ate")
    own = rows["cell"] == name
    group = rows.loc[own].reset_index(drop=True)
    rows[column] = rows[column].astype(float)
    rows.loc[own, column] = np.asarray(change(group), dtype=float)
    assert (gate, name) in _failed(rows)


def test_a_lost_attempt_is_a_miss_of_every_estimate(synthetic: pd.DataFrame) -> None:
    rows = synthetic.copy()
    own = rows["cell"] == study.property_cell("site", "ate")
    rows.loc[own, "fit_attempts"] = 1.0 + (np.arange(SIZE) % 20 == 0)
    before, after = (
        study.gate_table(frame).set_index(["gate", "cell"]) for frame in (synthetic, rows)
    )
    key = ("coverage_low", study.property_cell("site", "att"))
    assert after.loc[key, "value"] == pytest.approx(before.loc[key, "value"] * 1.005 / 1.05)
    assert not after.loc[key, "passed"]
    # The upper gate reads the kept fits, where a loss hides no over-coverage.
    key = ("coverage_high", study.property_cell("site", "att"))
    assert (
        after.loc[key, "value"]
        == before.loc[key, "value"]
        > before.loc[("coverage_low", key[1]), "value"]
    )


def test_the_upper_coverage_gate_reads_the_kept_fits(synthetic: pd.DataFrame) -> None:
    """A coverage between the bars of the two denominators: a loss of 1.4% would pass a rule that is
    too wide, and would let the control that must be too wide look right."""
    rows = synthetic.copy()
    positive, control = (
        study.property_cell("site", "ate", name) for name in (study.SHIPPED, "arms")
    )
    first = rows["cell"] == positive
    rows.loc[first, "fit_attempts"] = 1.0 + (np.arange(SIZE) % 71 == 0)
    # 0.978 of the kept fits: the 99% interval ends at 0.983 over them and at 0.971 over the attempts.
    for name in (positive, control):
        rows.loc[rows["cell"] == name, "covered"] = (np.arange(SIZE) >= round(0.022 * SIZE)).astype(
            int
        )
    table = study.gate_table(rows).set_index(["gate", "cell"])
    assert not table.loc[("coverage_high", positive), "passed"]
    assert table.loc[("coverage_high", control), "passed"]
    attempts = int(rows.loc[first, "fit_attempts"].sum())
    _, over_attempts = study._coverage(round(0.978 * SIZE), attempts)
    assert over_attempts.high < study.COVERAGE_HIGH


@pytest.mark.parametrize("reading", list(study.CONTROLS))
def test_a_control_that_passes_its_gate_is_red(synthetic: pd.DataFrame, reading: str) -> None:
    """A control with the shipped readings, or one that fails on the other side, is no evidence."""
    cell = next(iter(study.CONTROLS[reading]))
    estimate = study.CONTROLS[reading][cell][0]
    name = study.property_cell(cell, estimate, reading)
    own = synthetic["cell"] == name
    shipped = synthetic["cell"] == study.property_cell(cell, estimate)
    columns = ["covered", "std_error", "widening"]
    rows = synthetic.copy()
    rows.loc[own, columns] = synthetic.loc[shipped, columns].to_numpy()
    reds = {gate for gate, red in _failed(rows) if red == name}
    assert reds == set(study.gate_table(rows).query("cell == @name")["gate"])
    # The other side: a coverage that is short where the control must over-cover, and the reverse.
    low = any(fail.endswith("_low") for fail in study.FAILS[reading])
    error = (synthetic.loc[own, "estimate"] / 0.1).to_numpy()
    limit = stats.norm.ppf(0.995 if low else 0.95)
    rows.loc[own, "covered"] = (np.abs(error) <= limit).astype(int)
    rows.loc[own, "std_error"] = 0.12 if low else 0.08
    rows.loc[own, "widening"] = np.where(synthetic.loc[own, "count"] < 2, 0.5, 1.0)
    assert {gate for gate, red in _failed(rows) if red == name} == reds


def test_the_declared_sizes_decide_every_gate() -> None:
    """The sizing rule of the declaration: with the pilot's own error, the misses of the coverage and
    SE-ratio gates sum to at most 0.10. The declared sizes keep it, and a tenth of them does not."""
    lead = stats.norm.ppf(0.995)

    def misses(scale: float) -> float:
        total = 0.0
        for (name, estimate), (coverage, ratio) in PILOT.items():
            size = scale * study.CELLS[name].kept
            # The SD of the log ratio times the root of the fits: at most 1.00 on the ATT and 0.85
            # on the others in the pilot.
            log_sd = 1.0 if estimate == "att" else 0.85
            for value, bounds, sd in (
                (
                    coverage,
                    (study.COVERAGE_LOW, study.COVERAGE_HIGH),
                    math.sqrt(coverage * (1 - coverage)),
                ),
                (math.log(ratio), np.log(study.SE_RATIO_BAND), log_sd),
            ):
                noise = sd * math.hypot(size**-0.5, 20_000**-0.5)
                room = min(value - bounds[0], bounds[1] - value) - lead * sd * size**-0.5
                total += stats.norm.sf(room / noise)
        return total

    assert misses(1.0) <= 0.10 < misses(0.1)
    gated = (cell for cell in study.CELLS.values() if cell.gated)
    assert set(PILOT) == {(cell.name, estimate) for cell in gated for estimate in cell.estimates}


def test_the_summary_reads_the_gates(synthetic: pd.DataFrame) -> None:
    rows = synthetic.assign(n=1, requested_replicates=SIZE, failed_replicates=0, rejected=1)
    rows["truth"] = 0.0
    rows["covered"] = rows["covered"].astype(int)
    broken = study.property_cell("weights", "ey0")
    rows.loc[rows["cell"] == broken, "std_error"] *= 1.2
    summary = properties.summarize_properties(rows).set_index("cell")["passed"]
    assert [name for name, passed in summary.items() if not passed] == [broken]


def test_the_tables_cover_every_cell(synthetic: pd.DataFrame) -> None:
    rows = synthetic.copy()
    for column in properties.SHIPPED_COLUMNS + properties.ATTEMPT_COLUMNS:
        if column not in rows:
            rows[column] = np.where(rows["cell"].str.endswith(study.SHIPPED), 0.0, np.nan)
    attempts = study.attempt_table(rows)
    assert list(attempts["cell"]) == list(study.CELLS)
    assert set(attempts["attempts"]) == {SIZE + SIZE // 200}
    references = study.reference_table(rows)
    assert len(references) == sum(len(cell.estimates) for cell in study.CELLS.values())
    counts = study.count_table(rows)
    site = counts.query("cell == 'site24' and estimate == 'att' and reading == 'shipped'")
    assert list(site["fits"]) == [0, SIZE // 2, SIZE // 2, SIZE // 2, 0, 0, 0]
    assert set(counts.query("reading == 'plain'")["cell"]) == set(SITES)


# ---- the committed run ---------------------------------------------------------------------------


def _committed(columns: tuple[str, ...]) -> pd.DataFrame:
    return read_rows(study.STUDY.artifact("property-replicates.parquet"), columns=list(columns))


def test_every_committed_truth_is_the_laws_own() -> None:
    rows = _committed(("cell", "truth"))
    published = rows.groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == set(study.PROPERTY_CELLS[study.FAMILY])
    for name, row in published.iterrows():
        cell, estimate, _ = study.split_name(str(name))
        assert row["min"] == row["max"] == study.truths(cell.name)[estimate], name


def test_the_committed_run_kept_the_declared_fits() -> None:
    counts = _committed(("cell", "replicate")).groupby("cell")["replicate"].agg(["size", "nunique"])
    for name, row in counts.iterrows():
        assert row["size"] == row["nunique"] == study.split_name(str(name))[0].kept, name


# Each table reads its own columns: all of them at once pass the memory a test may use.
@pytest.mark.parametrize(
    ("table", "file", "columns"),
    [
        (
            study.attempt_table,
            study.ATTEMPTS_FILE,
            ("fit_attempts", *(f"lost_{reason}" for reason in study.LOST)),
        ),
        (
            study.count_table,
            study.COUNTS_FILE,
            ("estimate", "std_error", "covered", "widening", "count"),
        ),
        (
            study.reference_table,
            study.REFERENCES_FILE,
            (
                *("multiplier", "matched_df", "deciding_df", "outer_df", "count"),
                *("labelled", "outranked", "row_floor", "count_floor"),
            ),
        ),
    ],
    ids=["attempts", "counts", "references"],
)
def test_a_committed_table_recomputes_from_the_committed_rows(table, file, columns) -> None:
    rows = _committed(("cell", *columns))
    committed = pd.read_csv(study.STUDY.artifact(file))
    pd.testing.assert_frame_equal(table(rows), committed, check_dtype=False)


def test_the_one_red_gate_is_the_declared_one() -> None:
    """The declared diagnosis of the red: the shortfall sits where one cluster holds nearly the whole
    reference arm, and the ATE and the arm means pass on the same fits."""
    gates = pd.read_csv(study.STUDY.artifact(study.GATES_FILE))
    red = gates.loc[~gates["passed"]]
    assert list(zip(red["gate"], red["cell"], strict=True)) == [("below", "site24__att__shipped")]
    counts = pd.read_csv(study.STUDY.artifact(study.COUNTS_FILE))
    att = counts.loc[
        (counts["cell"] == "site24")
        & (counts["estimate"] == "att")
        & (counts["reading"] == "shipped")
    ].set_index(["count_low", "count_high"])
    assert att.loc[(0.0, 1.3), "ci_upper"] < study.COVERAGE_LOW <= att.loc[(1.3, 2.0), "ci_lower"]
