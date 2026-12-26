"""The declaration of ``snmm-few-rows`` (X327).

The cells, sizes, bands and seeds are the declared ones; the size gives the gates the power the study
needs; each gate fails on a deliberately broken input; the laws have the truths and the thin rows they
claim; and the two control readings change what they say they change.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import sqrtm
from scipy.stats import binom, norm

from cleverly.exceptions import CleverlyError
from cleverly.longitudinal import structural
from cleverly.utils.quantiles import beta_quantile
from tests.canonical import property_differential
from tests.studies import snmm_few_rows as study
from tests.studies import snmm_few_rows_properties as properties
from tests.studies import snmm_near_floor as near
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.unit.test_snmm_near_floor_design import _pass_probability, _ratio_probability
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("snmm_few_rows_design")

EARLY, LATE = ("first", "modifier"), ("modifier", "contrast")


def _rng(name: str, replicate: int = 0, attempt: int = 0) -> np.random.Generator:
    return study.sample_rng(name, replicate, attempt, study.SMOKE_SEED)


def test_the_cells_sizes_bands_and_seeds_are_the_declared_ones() -> None:
    assert {name: (cell.kept, cell.estimates) for name, cell in study.CELLS.items()} == {
        "rare0": (30_000, EARLY),
        "rare1": (30_000, LATE),
        "r04b": (30_000, EARLY),
        "binary0": (60_000, EARLY),
        "binary1": (60_000, LATE),
        "weighted34": (30_000, EARLY),
        "weighted12": (20_000, EARLY),
        "silent0": (10_000, EARLY),
        "silent1": (10_000, LATE),
        "silent40": (10_000, LATE),
        "silent_continuous": (10_000, ("modifier", "feature")),
        "silent_dose": (10_000, ("dose",)),
        "saturated": (10_000, ("contrast",)),
        "weighted_binary": (10_000, EARLY),
        "weighted_events": (10_000, LATE),
        "skewed": (10_000, EARLY),
    }
    calibrated = ["rare0", "rare1", "r04b", "binary0", "binary1", "weighted34"]
    lower = ["weighted12", "silent0", "silent1", "silent40", "silent_dose"]
    bands = {name: cell.band for name, cell in study.CELLS.items() if cell.band}
    assert bands == dict.fromkeys(calibrated, (0.94, 0.97)) | dict.fromkeys(lower, (0.94, 1.0))
    assert [name for name, cell in study.CELLS.items() if cell.calibrated] == [
        *calibrated,
        "weighted12",
    ]
    assert {name: cell.decided for name, cell in study.CELLS.items() if cell.decided} == {
        "silent0": EARLY,
        "silent1": LATE,
        "silent40": LATE,
        "silent_continuous": ("modifier",),
        "silent_dose": ("dose",),
    }
    assert {name: dict(cell.controls) for name, cell in study.CELLS.items() if cell.controls} == {
        "rare0": {study.UNCORRECTED: EARLY},
        "rare1": {study.UNCORRECTED: LATE},
        "r04b": {study.UNCORRECTED: EARLY},
        "weighted12": {study.FORMER: ("first",)},
        "silent0": {study.FORMER: EARLY},
        "silent1": {study.FORMER: LATE},
        "silent40": {study.FORMER: LATE},
        "silent_dose": {study.FORMER: ("dose",)},
    }
    assert (study.SE_RATIO_BAND, study.NOMINAL) == ((0.93, 1.07), 0.95)
    assert (study.UNCLASSIFIED_LIMIT, study.PRIMARY_REPLICATES) == (0.01, 2_000)
    assert list(study.PRIMARY_CELLS) == calibrated
    seeds = (study.SEED, study.RESAMPLING_SEED, study.PROPERTY_SEED, study.SMOKE_SEED)
    assert (*seeds, study.PILOT_SEED) == tuple(range(2026122531, 2026122536))


def test_the_roles_follow_the_gates() -> None:
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(roles) == set(study.PROPERTY_CELLS[study.FAMILY])
    positive = {
        study.property_cell(cell.name, estimate)
        for cell in study.CELLS.values()
        for estimate in (cell.estimates if cell.band else cell.decided)
    }
    controls = {
        study.property_cell(cell.name, estimate, reading)
        for cell in study.CELLS.values()
        for reading, estimates in cell.controls.items()
        for estimate in estimates
    }
    assert {name for name, role in roles.items() if role == "positive"} == positive
    assert {name for name, role in roles.items() if role == "control"} == controls
    assert (len(positive), len(controls)) == (22, 14)


def test_a_smoke_and_the_pilot_never_draw_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(3)
    assert len(whole) == len(set(whole)) == 350_000
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    assert len({cell.code for cell in study.CELLS.values()}) == len(study.CELLS)
    roots = {study.PROPERTY_SEED, study.SMOKE_SEED, study.PILOT_SEED, study.SEED}
    others = {near.PROPERTY_SEED, near.SMOKE_SEED, near.SEED, near.RESAMPLING_SEED}
    assert len(roots | others | {study.RESAMPLING_SEED}) == 9


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


# ---- the laws ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(study.CELLS))
def test_each_law_has_its_thin_rows(name: str) -> None:
    law = study.LAWS[name]
    for replicate in range(10):
        frame = study.draw_law(name, _rng(name, replicate))
        assert len(frame) == study.N and ("weight" in frame) == (law.log_weight_sd > 0)
        thin = study.thin_rows(name, frame)
        if law.outcome == "near":
            assert thin.sum() >= near.LEAST_ROWS
        else:
            assert thin.sum() == law.thin
        if law.family == "binomial":
            assert set(frame["Y"]) <= {0.0, 1.0}
        if law.outcome == "dose":
            assert frame.loc[thin, "A2"].between(0.9, 1.1).all()
            assert frame.loc[~thin, "A2"].between(0.0, study.LOW_DOSE).all()
        elif law.thin:
            exposed = frame["A1"] == 1
            assert set(frame.loc[exposed & ~thin, "A2"]) == {1 - law.level}
            assert abs(frame.loc[~exposed, "A2"].mean() - 0.5) < 0.1


def _table(name: str) -> pd.DataFrame:
    """The mean outcome of a two-node law in every cell of W, A1 and A2, from a large draw."""
    law = study.LAWS[name]
    frame = pd.concat([study.draw_law(name, _rng(name, r)) for r in range(200)])
    assert law.outcome in ("binary", "normal", "exponential")
    return frame.groupby(["W", "A1", "A2"])["Y"].agg(["mean", "std", "size"]).reset_index()


@pytest.mark.parametrize("name", ["binary0", "weighted34", "skewed", "silent1"])
def test_the_outcome_has_the_means_that_the_truths_read(name: str) -> None:
    law = study.LAWS[name]
    table = _table(name)
    w, a, b = (table[key].to_numpy(float) for key in ("W", "A1", "A2"))
    if law.outcome == "binary":
        mean = study.risk(law, w, a, b)
    else:
        mean = 2 * w + 2 * a + (0.5 + 0.7 * a) * b  # L2 has mean W + A1
    error = table["std"] / np.sqrt(table["size"])
    assert (np.abs(table["mean"] - mean) < 4.5 * error).all()


def test_the_truths_are_the_laws_own() -> None:
    """The blips by differencing the mean outcome over the treatments."""
    for name, law in study.LAWS.items():
        truths = study.truths(name)
        assert set(truths) >= set(study.CELLS[name].estimates)
        if law.outcome in ("binary", "normal", "exponential", "near"):

            def mean(a: int, b: int, law: study.Law = law) -> float:
                if law.outcome == "binary":
                    return float(study.risk(law, 0.0, a, b))
                return 2 * a + (0.5 + 0.7 * a) * b

            assert truths["first"] == pytest.approx(mean(1, 0) - mean(0, 0))
            interaction = mean(1, 1) - mean(1, 0) - mean(0, 1) + mean(0, 0)
            assert truths["modifier"] == pytest.approx(interaction)
            assert truths["contrast"] == pytest.approx(mean(1, 1) - mean(0, 0))
    assert study.truths("silent_dose") == {"dose": 0.05}
    assert study.truths("saturated") == {"contrast": pytest.approx(0.01)}
    assert study.truths("silent_continuous") == {"modifier": 0.0, "feature": 0.0}


def test_the_risks_stay_inside_the_ranges_the_study_states() -> None:
    w, a, b = near._states().T
    ranges = {
        name: study.risk(law, w, a, b)
        for name, law in study.LAWS.items()
        if law.outcome == "binary"
    }
    ends = {name: (round(r.min(), 3), round(r.max(), 3)) for name, r in ranges.items()}
    assert ends["binary0"] == ends["binary1"] == ends["weighted_binary"] == (0.3, 0.75)
    assert ends["silent0"] == ends["silent1"] == (0.05, 0.14)
    assert ends["silent40"] == (0.02, 0.065) and ends["weighted_events"] == (0.1, 0.235)


# ---- one kept fit --------------------------------------------------------------------------------


def _first_fit(name: str, replicate: int = 0) -> tuple[pd.DataFrame, Any, dict[Any, np.ndarray]]:
    """The sample, the fit and its residual designs."""
    cell = study.CELLS[name]
    for attempt in range(20):
        rng = _rng(name, replicate, attempt)
        frame = study.draw_law(name, rng)
        try:
            with np.testing.suppress_warnings() as quiet, study.residual_designs() as z_res:
                quiet.filter(UserWarning)
                return frame, study.fit(cell, frame, int(rng.integers(2**31))), z_res
        except CleverlyError as error:
            assert near.refusal_kind(error) != "unclassified"
    raise AssertionError(name)


def test_the_uncorrected_control_drops_the_deciding_rows() -> None:
    """With them a wider t would hide the missing correction."""
    frame, result, _ = _first_fit("rare0")
    name = study.ESTIMATES["first"]
    assert result[name].deciding_df is not None
    control = near.uncorrected(result, name, frame)
    assert control.deciding_df is None and control.std_error < 0.96 * result[name].std_error
    assert np.diff(control.ci) < 0.95 * np.diff(result[name].ci)


def test_the_former_residuals_are_the_principal_root_of_one_minus_the_pull() -> None:
    """A residual at the later node alone moves the earlier one, by the entry above the diagonal."""
    pull = np.array([[[0.1, 0.1], [0.0, 0.2]]])
    corrected = study.former_residuals(pull, np.array([[0.0, 1.0]]))[0]
    assert corrected == pytest.approx(np.linalg.inv(sqrtm(np.eye(2) - pull[0]))[:, 1])
    assert corrected[0] == pytest.approx(0.064, abs=0.001)


@pytest.mark.parametrize("name", ["silent0", "weighted12"])
def test_the_former_curve_reads_the_pull_between_the_nodes(name: str) -> None:
    """The root of each row's explicit matrix, on the fit's own residual designs."""
    frame, result, z_res = _first_fit(name)
    record = result.repeats[0].reference_design
    label, n = study.ESTIMATES["first"], study.N
    inverse = np.linalg.inv(record.gram)
    parts, own = record._curve_parts({label: 1.0})
    curve = np.empty(n)
    for i in range(n):
        derivative = np.zeros((2, 3))
        derivative[0] = np.r_[z_res[1, 1][i], z_res[1, 2][i]]
        derivative[1, 1:] = z_res[2, 2][i]
        score = np.zeros((2, 3))
        score[0, :1], score[1, 1:] = z_res[1, 1][i], z_res[2, 2][i]
        pull = record.weights[i] * derivative @ inverse @ score.T / n
        root = np.linalg.inv(np.real(sqrtm(np.eye(2) - pull)))
        curve[i] = parts[i] @ np.r_[root @ own[i, :2], own[i, 2:]]
    former = study.former_curve(result, label, z_res)
    assert former == pytest.approx(curve, abs=1e-9 * np.abs(curve).max())
    diagonal = study.pulls(record, z_res)
    diagonal[:, 0, 1] = 0.0
    corrected = np.column_stack([study.former_residuals(diagonal, own[:, :2]), own[:, 2:]])
    assert np.abs(np.sum(parts * corrected, axis=1) - former).max() > 1e-6 * np.abs(former).max()
    before = study.former(result, label, frame, z_res)
    assert before.deciding_df is None and np.isfinite(before.plugin_interval).all()


def test_the_former_curve_is_right_at_equal_weights_and_short_at_unequal_ones() -> None:
    """At equal weights the earlier root gives the shipped standard error to under 1%. Under weights
    of log SD 1 it is short on average, which is the defect the control shows."""
    ratios: dict[str, list[float]] = {"binary0": [], "weighted12": []}
    for name, held in ratios.items():
        for replicate in range(1 if name == "binary0" else 12):
            frame, result, z_res = _first_fit(name, replicate)
            estimate = result[study.ESTIMATES["first"]]
            curve = study.former_curve(result, study.ESTIMATES["first"], z_res)
            former = near.rebuilt(estimate, curve, frame)
            held.append(former.plugin_std_error / estimate.plugin_std_error)
    assert ratios["binary0"] == pytest.approx([1.0], abs=0.01)
    assert np.mean(ratios["weighted12"]) < 0.995


def test_a_kept_fit_counts_the_decisions_on_every_returned_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refused, withheld and shown attempts in turn; the former interval reads the first returned."""
    cell = study.CELLS["silent0"]
    real, frames = study.draw_law, []

    def outcomes(name: str, rng: np.random.Generator) -> pd.DataFrame:
        frame = real(name, rng)
        thin = study.thin_rows(name, frame)
        events = 0 if len(frames) == 1 else 3
        frame.loc[thin, "Y"] = (np.arange(thin.sum()) < events).astype(float)
        frames.append(frame)
        return frame

    fit, calls = study.fit, []

    def refusing(cell: study.Cell, frame: pd.DataFrame, state: int) -> Any:
        calls.append(state)
        if len(calls) == 1:
            raise CleverlyError("the information matrix is singular")
        return fit(cell, frame, state)

    monkeypatch.setattr(study, "draw_law", outcomes)
    monkeypatch.setattr(study, "fit", refusing)
    kept = study.kept_fit(cell, lambda attempt: _rng("silent0", 5, attempt))
    assert (kept.attempts, kept.returned, kept.constant) == (3, 2, 1)
    assert (kept.lost["separation"], kept.lost["withheld"]) == (1, 1)
    assert sum(kept.lost.values()) == 2
    for short in EARLY:
        assert kept.decisions[short, "withheld"] == 1
        assert kept.decisions[short, "mismatched"] == 0
        assert kept.decisions[short, "shown_covers"] in (0, 1)
        first, shown = kept.readings[short, study.FORMER], kept.readings[short, study.SHIPPED]
        assert first["estimate"] != shown["estimate"] and math.isnan(first["deciding"])
        assert shown["deciding"] < 40


def test_a_fit_that_refuses_every_constant_sample_fails_the_gate_of_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decision gate alone would pass: nothing is left to decide."""
    cell, fit = study.CELLS["silent_continuous"], study.fit

    def refusing(cell: study.Cell, frame: pd.DataFrame, state: int) -> Any:
        if len(set(frame["Y"].to_numpy()[study.thin_rows(cell.name, frame)])) == 1:
            raise CleverlyError("the information matrix is singular")
        return fit(cell, frame, state)

    gates = {}
    for name, used in (("shipped", fit), ("refusing", refusing)):
        monkeypatch.setattr(study, "fit", used)
        rows = [
            row
            for replicate in range(12)
            for row in properties._fit((cell.name, replicate, 12, study.SMOKE_SEED), None)
        ]
        table = study.gate_table(pd.DataFrame(rows))
        gates[name] = dict(zip(table["gate"], table["passed"], strict=True))
    assert gates["shipped"] == {"decision": True, "cases": True, "refusals": True}
    assert gates["refusing"] == {"decision": True, "cases": False, "refusals": True}
    assert sum(row["constant_refused"] for row in rows) > 0


def test_an_estimate_shown_beside_a_withheld_one_keeps_its_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first attempt shows the modifier alone: its interval counts, and the fit is not kept."""
    cell, fit = study.CELLS["silent0"], study.fit
    frames: list[pd.DataFrame] = []

    def half(cell: study.Cell, frame: pd.DataFrame, state: int) -> Any:
        frame = frame.assign(Y=np.random.default_rng(state).permutation(frame["Y"].to_numpy()))
        thin = study.thin_rows(cell.name, frame)
        frame.loc[thin, "Y"] = (np.arange(thin.sum()) < 4).astype(float)
        result = fit(cell, frame, state)
        frames.append(frame)
        if len(frames) > 1:
            return result
        hidden = dataclasses.replace(
            result["blip[A1:1:intercept]"], inference="few_deciding_units_plugin", deciding_df=None
        )
        return dataclasses.replace(
            result, estimates={**result.estimates, "blip[A1:1:intercept]": hidden}
        )

    monkeypatch.setattr(study, "fit", half)
    monkeypatch.setattr(study, "truths", lambda name: {"first": 0.24, "modifier": -0.24})
    kept = study.kept_fit(cell, lambda attempt: _rng("silent0", 5, attempt))
    assert kept.returned == 2 and kept.lost["withheld"] == 1
    assert kept.decisions["first", "withheld"] == 1 and kept.decisions["modifier", "withheld"] == 0
    assert kept.decisions["modifier", "shown_covers"] == 2
    assert kept.decisions["first", "shown_covers"] == 1


def test_a_key_writes_exactly_the_cells_it_names() -> None:
    for name in ("silent_dose", "rare0", "silent_continuous", "saturated"):
        key = next(key for key in properties.payloads(2) if key[:2] == (name, 1))
        rows = properties._fit(key, None)
        assert [f"{study.FAMILY}/{row['cell']}" for row in rows] == properties._cells_of(key)
        assert all(set(properties.COLUMNS) == set(row) for row in rows)
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(properties._fit(key, None)))


# ---- the gates -----------------------------------------------------------------------------------


def _calibrated(
    cell: study.Cell, *, scale: float = 1.0, control: float = 0.9, size: int | None = None
) -> pd.DataFrame:
    """Rows of every reading of one cell: normal errors, a unit SE times ``scale``."""
    rng = np.random.default_rng(12)
    size = size or cell.kept
    error = {estimate: rng.normal(size=size) for estimate in cell.estimates}
    frames = []
    for estimate, reading in study.readings_of(cell):
        factor = scale if reading == study.SHIPPED else control
        frames.append(
            pd.DataFrame(
                {
                    "cell": study.property_cell(cell.name, estimate, reading),
                    "replicate": np.arange(size),
                    "estimate": error[estimate],
                    "std_error": factor,
                    "covered": (np.abs(error[estimate]) <= 1.959964 * factor).astype(int),
                    "deciding": 7.0,
                    "returned": 2,
                    "constant": 1,
                    "constant_refused": 1,
                    "shown_covers": 1,
                    "withheld": 1,
                    "mismatched": 0,
                    "labelled": 1,
                    "fit_attempts": 2,
                    **{f"lost_{reason}": 0 for reason in study.LOST},
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _verdicts(rows: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> dict[str, set[bool]]:
    # The bootstrap at the declared 10,000 draws takes a minute a cell; its band is wide of these.
    for module in (study, near):
        margins = dataclasses.replace(module.STUDY.margins, bootstrap_replicates=200)
        monkeypatch.setattr(module, "STUDY", dataclasses.replace(module.STUDY, margins=margins))
    table = study.gate_table(rows)
    return {gate: set(group["passed"]) for gate, group in table.groupby("gate")}


def test_every_gate_passes_on_calibrated_rows_and_fails_on_its_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rare, silent = study.CELLS["rare0"], study.CELLS["silent0"]
    good = {"coverage": {True}, "se_ratio": {True}, "refusals": {True}, "control": {True}}
    assert _verdicts(_calibrated(rare), monkeypatch) == good
    short = _verdicts(_calibrated(rare, scale=0.92), monkeypatch)
    assert short["coverage"] == short["se_ratio"] == {False}
    wide = _verdicts(_calibrated(rare, scale=1.2), monkeypatch)
    assert wide["coverage"] == wide["se_ratio"] == {False}
    # A control that is calibrated, or that is read on too few fits.
    assert _verdicts(_calibrated(rare, control=1.0), monkeypatch)["control"] == {False}
    assert _verdicts(_calibrated(rare, control=0.96, size=200), monkeypatch)["control"] == {False}
    rows = _calibrated(rare)
    rows["lost_unclassified"] = 1
    assert _verdicts(rows, monkeypatch)["refusals"] == {False}

    good = {
        "coverage": {True},
        "decision": {True},
        "cases": {True},
        "refusals": {True},
        "control": {True},
    }
    assert _verdicts(_calibrated(silent, scale=1.3), monkeypatch) == good
    assert _verdicts(_calibrated(silent, scale=0.95), monkeypatch)["coverage"] == {False}
    # One wrong decision in 20,000 returned attempts.
    rows = _calibrated(silent, scale=1.3)
    rows.loc[rows["replicate"] == 7, "mismatched"] = 1
    assert _verdicts(rows, monkeypatch)["decision"] == {False}
    # No constant sample returned, or no varying one.
    for constant in (0, 2):
        rows = _calibrated(silent, scale=1.3).assign(constant=constant)
        verdict = _verdicts(rows, monkeypatch)
        assert verdict["decision"] == {True} and verdict["cases"] == {False}


def test_a_reported_cell_states_no_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _verdicts(_calibrated(study.CELLS["saturated"]), monkeypatch) == {}
    cost = _verdicts(_calibrated(study.CELLS["silent_continuous"], scale=0.5), monkeypatch)
    assert cost == {"decision": {True}, "cases": {True}, "refusals": {True}}


def test_the_synthetic_rows_read_through_every_table() -> None:
    rows = property_differential.synthetic_rows(properties)
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == set(study.PROPERTY_CELLS[study.FAMILY])
    assert summary.loc[summary["role"] == "diagnostic", "passed"].all()
    attempts, decisions = study.attempt_table(rows), study.decision_table(rows)
    assert list(attempts["cell"]) == list(study.CELLS)
    assert (attempts["share_kept"] == 0.5).all()
    assert len(decisions) == sum(len(cell.estimates) for cell in study.CELLS.values())


def test_the_tables_count_what_the_kept_fits_leave_out() -> None:
    cells = [_calibrated(cell, size=50) for cell in study.CELLS.values()]
    rows = pd.concat(cells, ignore_index=True).assign(lost_withheld=1)
    attempts = study.attempt_table(rows).set_index("cell")
    assert (attempts["share_kept"] == 0.5).all() and (attempts["share_withheld"] == 0.5).all()
    decisions = study.decision_table(rows).set_index(["cell", "estimate"])
    assert (decisions["share_withheld"] == 0.5).all() and (decisions["returned"] == 100).all()
    assert decisions.loc[("silent0", "first"), "share_mismatched"] == 0.0
    # One of the two returned attempts shows the estimate, and one of two constant samples refuses.
    assert (decisions["share_shown_covers"] == 1.0).all()
    assert (decisions["share_constant_refused"] == 0.5).all()
    assert math.isnan(decisions.loc[("saturated", "contrast"), "share_mismatched"])
    assert math.isnan(decisions.loc[("silent_continuous", "feature"), "share_mismatched"])


def test_the_primary_rows_have_the_schema_and_the_declared_estimands() -> None:
    rows = pd.DataFrame(study.primary_rows("binary1", 0))
    assert set(REPLICATE_COLUMNS) <= set(rows)
    assert list(rows["estimand"]) == [study.ESTIMATES[name] for name in LATE]
    frame, truths = study.draw_from_seed("binary1", study.N, 5)
    assert len(frame) == study.N and set(truths) == set(rows["estimand"])
    with pytest.raises(ValueError, match="declared at n"):
        study.draw_from_seed("binary1", 500, 5)


def test_the_decision_gate_sees_each_part_of_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the events, a constant group of high doses shows its interval."""
    cell = study.CELLS["silent_dose"]
    rows = []
    for shown in (False, True):
        if shown:
            silent = property(lambda own: own.silent > structural._WITHHELD_SHARE)
            monkeypatch.setattr(structural._Decided, "withheld", silent)
        for replicate in range(12):
            kept = study.kept_fit(
                cell, lambda attempt, r=replicate: _rng("silent_dose", r, attempt)
            )
            rows.append((shown, kept.decisions["dose", "mismatched"], kept.constant))
    table = pd.DataFrame(rows, columns=["broken", "mismatched", "constant"]).groupby("broken").sum()
    assert table.loc[False, "mismatched"] == 0 < table.loc[False, "constant"]
    assert table.loc[True, "mismatched"] == table.loc[True, "constant"] > 0


# ---- the sizes -----------------------------------------------------------------------------------

#: The coverage and the root-mean-square SE ratio of every shipped estimate with a coverage gate, in
#: the pilot of 10,000 kept fits a cell at :data:`tests.studies.snmm_few_rows.PILOT_SEED`.
PILOT: dict[tuple[str, str], tuple[float, float]] = {
    ("rare0", "first"): (0.9571, 1.0024),
    ("rare0", "modifier"): (0.9570, 1.0009),
    ("rare1", "contrast"): (0.9577, 1.0017),
    ("rare1", "modifier"): (0.9566, 0.9975),
    ("r04b", "first"): (0.9592, 0.9985),
    ("r04b", "modifier"): (0.9593, 0.9969),
    ("binary0", "first"): (0.9481, 1.0091),
    ("binary0", "modifier"): (0.9481, 1.0093),
    ("binary1", "contrast"): (0.9519, 1.0125),
    ("binary1", "modifier"): (0.9488, 1.0075),
    ("weighted34", "first"): (0.9571, 0.9912),
    ("weighted34", "modifier"): (0.9550, 0.9900),
    ("weighted12", "first"): (0.9780, 0.9948),
    ("weighted12", "modifier"): (0.9758, 0.9887),
    ("silent0", "first"): (0.9983, math.nan),
    ("silent0", "modifier"): (0.9981, math.nan),
    ("silent1", "contrast"): (0.9967, math.nan),
    ("silent1", "modifier"): (0.9968, math.nan),
    ("silent40", "contrast"): (0.9966, math.nan),
    ("silent40", "modifier"): (0.9965, math.nan),
    ("silent_dose", "dose"): (0.9981, math.nan),
}

#: The coverage of every control in the same pilot.
PILOT_CONTROLS: dict[tuple[str, str], float] = {
    ("rare0", "first"): 0.9335,
    ("rare0", "modifier"): 0.9323,
    ("rare1", "contrast"): 0.9316,
    ("rare1", "modifier"): 0.9303,
    ("r04b", "first"): 0.9330,
    ("r04b", "modifier"): 0.9319,
    ("weighted12", "first"): 0.9386,
    ("silent0", "first"): 0.6561,
    ("silent0", "modifier"): 0.6594,
    ("silent1", "contrast"): 0.8206,
    ("silent1", "modifier"): 0.8207,
    ("silent40", "contrast"): 0.9167,
    ("silent40", "modifier"): 0.9167,
    ("silent_dose", "dose"): 0.7103,
}
PILOT_KEPT = 10_000


def _averaged(probability: Callable[[float], float], centre: float, error: float) -> float:
    """``probability`` over a normal error of the pilot's reading, by quantiles."""
    points = norm.ppf((np.arange(40) + 0.5) / 40.0) * error + centre
    return float(np.mean([probability(float(point)) for point in points]))


def test_the_sizes_give_the_gates_a_joint_miss_of_at_most_a_tenth() -> None:
    """The misses are summed, so no independence between the gates is assumed.

    The decision gate needs no power, because the two kinds of samples lie far from its cuts. In the
    pilot a constant thin cell put at least 82% of the working variance in silent rows, against a cut
    of 10%. For the dose, whose rows are never silent, it had at most 0.02 events behind it, against a
    cut of a half. Every sample whose thin rows vary had no silent row and at least 0.75 events.
    The refusal gate has none either: the pilot had no refusal without a name, against 1% allowed. The
    bias gate of the primary phase is far from its margin, because every estimate here is unbiased.
    """
    gated = {(cell.name, e) for cell in study.CELLS.values() if cell.band for e in cell.estimates}
    controls = {
        (cell.name, e) for cell in study.CELLS.values() for es in cell.controls.values() for e in es
    }
    assert set(PILOT) == gated and set(PILOT_CONTROLS) == controls
    misses = []
    for (name, _), (coverage, ratio) in PILOT.items():
        cell = study.CELLS[name]
        assert cell.band is not None
        low, high = cell.band
        error = math.sqrt(coverage * (1.0 - coverage) / PILOT_KEPT)
        misses.append(
            1.0
            - _averaged(
                lambda value, kept=cell.kept, low=low, high=high: _pass_probability(
                    min(value, 1.0 - 1e-6), kept, low, high
                ),
                coverage,
                error,
            )
        )
        if cell.calibrated:
            misses.append(
                1.0
                - _averaged(
                    lambda value, kept=cell.kept: _ratio_probability(value, kept),
                    ratio,
                    0.8 / math.sqrt(PILOT_KEPT),
                )
            )
    for (name, _), coverage in PILOT_CONTROLS.items():
        kept = study.CELLS[name].kept
        error = math.sqrt(coverage * (1.0 - coverage) / PILOT_KEPT)
        misses.append(
            1.0
            - _averaged(
                lambda value, kept=kept: _pass_probability(value, kept, 0.0, study.NOMINAL),
                coverage,
                error,
            )
        )
    # The least share of constant samples, on ``silent40``, at one estimate's returned attempts.
    returned = study.CELLS["silent40"].kept
    misses.append(float(binom.cdf(int(study.LEAST_CASES * returned), returned, 0.076)))
    # The shared coverage floor of the primary phase, at the pilot's lowest coverage.
    size = study.PRIMARY_REPLICATES
    hits = np.arange(size + 1)
    lower = beta_quantile(0.005, hits[1:], size - hits[1:] + 1)
    least = hits[1:][lower >= study.STUDY.margins.coverage_floor][0]
    misses.append(12 * float(binom.cdf(least - 1, size, 0.945)))
    assert sum(misses) <= 0.10, sum(misses)


# ---- the committed run ---------------------------------------------------------------------------


def _committed(columns: tuple[str, ...]) -> pd.DataFrame:
    return read_rows(study.STUDY.artifact("property-replicates.parquet"), columns=list(columns))


def test_every_committed_truth_is_the_laws_own() -> None:
    published = _committed(("cell", "truth")).groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == set(study.PROPERTY_CELLS[study.FAMILY])
    for name, row in published.iterrows():
        cell, estimate, _ = study.split_name(str(name))
        assert row["min"] == row["max"] == study.truths(cell.name)[estimate], name


def test_the_committed_run_kept_the_declared_fits_and_its_tables_recompute() -> None:
    rows = _committed(("cell", "replicate", "covered", *properties.SIDE_COLUMNS))
    counts = rows.groupby("cell")["replicate"].agg(["size", "nunique"])
    for name, row in counts.iterrows():
        cell, _, _ = study.split_name(str(name))
        assert row["size"] == row["nunique"] == cell.kept, name
    for table, file in (
        (study.attempt_table(rows), study.ATTEMPTS_FILE),
        (study.decision_table(rows), study.DECISIONS_FILE),
    ):
        committed = pd.read_csv(study.STUDY.artifact(file))
        pd.testing.assert_frame_equal(table, committed, check_dtype=False)
