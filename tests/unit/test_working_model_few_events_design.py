"""The declaration of ``working-model-few-events`` (X343).

The cells, limits and seeds are the declared ones; each gate fails on a deliberately broken input; the laws have the
truths and the deciding rows they claim; and the control is the shipped fit without the rule.
"""

from __future__ import annotations

import dataclasses
import functools
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.exceptions import CleverlyError
from cleverly.inference import _projection_leverage as leverage
from cleverly.utils.quantiles import beta_quantile
from tests.canonical import property_differential
from tests.canonical.working_model_few_events import regenerate
from tests.studies import projection_thin_cells as thin
from tests.studies import projection_thin_cells_law as thin_laws
from tests.studies import working_model_few_events as study
from tests.studies import working_model_few_events_law as laws
from tests.studies import working_model_few_events_properties as properties
from tests.studies.evidence import descriptions, replication
from tests.studies.evidence.manifest import read_row_columns
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("working_model_few_events_design")

GATED = [name for name, cell in study.CELLS.items() if cell.silent_limit is not None]
LOSSES = {"loss_confounded": 0.01, "loss_terms": 0.12, "loss_nodes": 0.10}


def _rng(name: str, replicate: int = 0, attempt: int = 0) -> Any:
    return study.sample_rng(name, replicate, attempt, study.SMOKE_SEED)


def _fit(name: str, replicate: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    law = study.CELLS[name].law
    frame = laws.draw(law, _rng(name, replicate))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return frame, laws.estimates(law, laws.fit(law, frame))


def test_the_limits_and_samples_are_the_declared_ones() -> None:
    netted = {"survival_dose", "survival_late", "hazard_dose", "hazard_causes", "score_spread"}
    for name in GATED:
        cell = study.CELLS[name]
        limit = 0.45 if name == "survival_early" else 0.85 if name in netted else 0.98
        assert cell.silent_limit == limit, name
        early, few = name == "survival_early", name in ("survival_early", "hazard_causes")
        assert (cell.silent_sample, cell.varies_sample) == (
            500 if early else 1_500,
            3_000 if few else 8_000,
        )
        assert cell.coverage != few
        assert cell.replicates >= (study.SAMPLE if cell.coverage else cell.varies_sample)
    assert {n: c.loss_limit for n, c in study.CELLS.items() if c.loss_limit is not None} == LOSSES
    assert all(study.CELLS[name].replicates == study.LOSS_SAMPLE for name in LOSSES)
    reported = set(study.CELLS) - set(GATED) - set(LOSSES)
    assert reported == {"average", "cost_12", "hazard_60_low"}
    assert (study.COVERAGE_FLOOR, study.NOMINAL, study.LEVEL) == (0.94, 0.95, 0.99)
    assert (study.VARIES_LIMIT, study.CLASS_FLOOR) == (0.01, 0.05)
    # The two larger cells are the laws and the gates of the thin-cell study with more thin rows.
    for name, own, count in (
        ("hazard_140", "rows_hazard", 140),
        ("competing_200", "rows_competing", 200),
    ):
        larger, first = study.THIN_CELLS[name], thin.CELLS[own]
        assert larger.law == dataclasses.replace(first.law, thin=count)
        assert (larger.gated, larger.widths, larger.kind) == (first.gated, first.widths, first.kind)


#: What the pilot counted in each cell with a decision gate, on half of its replicates: the replicates, the silent
#: fits and the withheld ones among them, the varying and the either-way fits, and the covering intervals under the rule
#: and before it. No varying fit and no intercept was withheld.
PILOT = {
    "ltmle_group": (5000, 2797, 2797, 5000, 0, 4895, 4619),
    "ltmle_dose": (5000, 2027, 2027, 5000, 0, 4986, 4143),
    "ltmle_large_dose": (5000, 1704, 1704, 5000, 0, 4947, 4553),
    "sdr_dose": (5000, 2015, 2015, 5000, 0, 4962, 4139),
    "ipsi_dose": (8000, 2285, 2285, 5399, 2601, 7976, 6453),
    "survival_dose": (5000, 2996, 2971, 4975, 0, 4965, 4415),
    "survival_late": (5000, 6465, 6138, 4673, 0, 4938, 4542),
    "survival_early": (2250, 522, 398, 2126, 0, 2199, 2103),
    "hazard_dose": (5000, 3122, 3082, 4960, 0, 4965, 4447),
    "hazard_causes": (2250, 2589, 2521, 2182, 0, 2179, 2161),
    "blip_group": (5000, 2001, 2001, 5000, 0, 4981, 4603),
    "point_group": (5000, 2000, 2000, 5000, 0, 4987, 4114),
    "point_dose": (5000, 1371, 1371, 5000, 0, 4980, 4024),
    "projection_group": (5000, 4736, 4736, 5000, 0, 4967, 4526),
    "continuous_dose": (5000, 2966, 2966, 5000, 0, 4986, 3974),
    "score_slope": (5000, 24591, 24591, 5000, 0, 4997, 4070),
    "score_spread": (5000, 24848, 24847, 4999, 0, 4994, 4246),
    "dose_spread": (8000, 1061, 1061, 8000, 0, 7911, 7152),
    "clustered_dose": (5000, 1743, 1743, 5000, 0, 4989, 3967),
    "weighted_dose": (5000, 1282, 1282, 5000, 0, 4891, 4109),
}
#: The withheld fits among the 2,000 pilot fits of each loss cell.
PILOT_LOSSES = {
    ("loss_confounded", "d"): 0,
    ("loss_confounded", "V"): 0,
    ("loss_terms", "d"): 103,
    ("loss_terms", "B1"): 162,
    ("loss_nodes", "d"): 1,
    ("loss_nodes", "V"): 89,
}


#: The two larger hazard cells in the pilot: the covered fits, and the SE ratio with the standard error of
#: its bootstrap.
PILOT_THIN = {
    ("hazard_140", "V"): (18995, 1.0047, 0.0052),
    ("hazard_140", "a_V"): (19064, 1.0042, 0.0051),
    ("competing_200", "V_1"): (9529, 1.0056, 0.0071),
    ("competing_200", "a_V_1"): (9497, 0.9895, 0.0072),
    ("competing_200", "V_2"): (9532, 1.0060, 0.0075),
    ("competing_200", "a_V_2"): (9519, 1.0026, 0.0074),
}
#: Their kept fits there, and the attempts that the library withheld beside them.
PILOT_THIN_FITS = {"hazard_140": (20_000, 12), "competing_200": (10_000, 6)}


@functools.cache
def _miss(hits: int, fits: int, size: int, low: float, high: float) -> float:
    """The chance that ``size`` new fits miss a gate on a share, averaged over the pilot's error."""
    counts = np.arange(size + 1)
    lower = np.r_[0.0, beta_quantile(0.005, counts[1:], size - counts[1:] + 1)]
    upper = np.r_[beta_quantile(0.995, counts[:-1] + 1, size - counts[:-1]), 1.0]
    held = counts[(lower >= low) & (upper <= high)]
    law = stats.betabinom(size, hits + 0.5, fits - hits + 0.5)
    return float(1.0 - (law.cdf(held[-1]) - law.cdf(held[0] - 1)))


def _rule_misses(name: str) -> float:
    """The predicted misses of the decision, coverage and control gates of a cell."""
    cell = study.CELLS[name]
    kept, silent, withheld, varying, _, covered, before = PILOT[name]
    assert cell.silent_limit is not None
    miss = _miss(withheld, silent, cell.silent_sample, cell.silent_limit, 1.0)
    miss += _miss(0, varying, cell.varies_sample, 0.0, study.VARIES_LIMIT)
    if cell.bystander is not None:
        miss += _miss(0, kept, cell.replicates, 0.0, study.VARIES_LIMIT)
    if cell.coverage:
        miss += _miss(covered, kept, study.SAMPLE, study.COVERAGE_FLOOR, 1.0)
        miss += _miss(before, kept, study.SAMPLE, 0.0, study.NOMINAL)
    return miss


def test_the_pilot_predicts_that_each_cell_passes_and_that_all_pass_together() -> None:
    assert set(PILOT) == set(GATED) and {name for name, _ in PILOT_LOSSES} == set(LOSSES)
    misses = [_rule_misses(name) for name in GATED]
    for name, target in PILOT_LOSSES:
        assert target in study.CELLS[name].targets
        size = study.LOSS_SAMPLE
        misses.append(_miss(PILOT_LOSSES[name, target], size, size, 0.0, LOSSES[name]))
    assert max(misses) < 0.05 and sum(misses) < 0.02
    # The first law of the blip cell, whose old intervals covered 4,777 of 5,000, had no control.
    assert _miss(4_777, 5_000, study.SAMPLE, 0.0, study.NOMINAL) > 0.99


def _thin_misses(name: str) -> float:
    """The predicted misses of the coverage, SE and withheld gates of a larger hazard cell."""
    cell, z = study.THIN_CELLS[name], stats.norm.ppf(0.995)
    fits, gone = PILOT_THIN_FITS[name]
    lost = gone / fits
    noise = np.sqrt(lost * (1.0 / fits + 1.0 / cell.kept))
    total = float(stats.norm.sf(thin.WITHHELD_LIMIT, lost, noise))
    for target in cell.gated:
        covered, ratio, pilot = PILOT_THIN[name, target]
        total += _miss(covered, fits, cell.kept, *cell.band(target))
        run = pilot * np.sqrt(fits / cell.kept)
        low, high = thin.SE_RATIO_BAND
        law = stats.norm(ratio, np.hypot(pilot, run))
        total += float(law.cdf(low + z * run) + law.sf(high - z * run))
    return total


def test_the_pilot_predicts_that_both_larger_hazard_cells_pass() -> None:
    """Their sizes are the smallest of 60,000, 100,000 and 160,000 that reach .95 a cell."""
    gated = {(name, target) for name, cell in study.THIN_CELLS.items() for target in cell.gated}
    assert set(PILOT_THIN) == gated
    assert set(study.THIN_KEPT.values()) == {60_000}
    assert sum(_thin_misses(name) for name in study.THIN_CELLS) < 0.01


def test_the_run_fills_each_decision_sample() -> None:
    """Six standard errors of both the pilot and the run, with a class counted as a Poisson number."""
    for name, (kept, silent, _, varying, either, *_) in PILOT.items():
        cell = study.CELLS[name]
        ratio = cell.replicates / kept
        for found, size in ((silent, cell.silent_sample), (varying, cell.varies_sample)):
            assert ratio * found - 6.0 * np.sqrt(found * ratio * (1.0 + ratio)) > size, name
        assert min(silent, varying) > 2 * study.CLASS_FLOOR * (silent + varying + either), name


def test_a_smoke_and_the_pilot_never_draw_a_declared_sample() -> None:
    whole, smoke = properties.payloads(), properties.payloads(2)
    sizes = [cell.replicates for cell in study.CELLS.values()]
    sizes += [cell.kept for cell in study.THIN_CELLS.values()]
    assert len(whole) == len(set(whole)) == sum(sizes)
    assert {key[3] for key in whole} == {study.PROPERTY_SEED}
    assert {key[3] for key in smoke} == {study.SMOKE_SEED}
    codes = [study._code_of(name) for name in (*study.CELLS, *study.THIN_CELLS)]
    assert len(set(codes)) == len(codes)
    roots = (study.SEED, study.RESAMPLING_SEED, study.PROPERTY_SEED, study.SMOKE_SEED)
    assert (*roots, study.PILOT_SEED) == tuple(range(2026122841, 2026122846))


def test_the_shards_cover_the_run_and_merge_to_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parts = [study.shard_keys(5, (index, 2)) for index in (1, 2)]
    assert sorted(parts[0] + parts[1]) == sorted(study.shard_keys(5))
    chosen = [key for key in properties.payloads(3) if key[0] in ("point_dose", "score_slope")]
    monkeypatch.setattr(properties, "payloads", lambda budget=None: chosen)
    merged = tmp_path / "merged"
    held = []
    for index in (1, 2):
        with replication.checkpoints(tmp_path / str(index)):
            regenerate.RUN._property_shard((index, 2), 1)
        own = properties.shard_checkpoints((index, 2))
        held += own
        for path in own:
            (merged / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_path / str(index) / path, merged / path)
    assert len(held) == len(set(held)) == len(chosen) == 6
    assert set(held) == set(properties.shard_checkpoints(None))

    def rows(root: Path) -> pd.DataFrame:
        with (
            replication.checkpoints(root),
            replication.recording(study.STUDY.implementation, witness=properties.PROPERTY_WITNESS),
        ):
            return properties._rows(chosen, 1)

    capsys.readouterr()
    joined = rows(merged)
    assert "/properties: reusing 6 checkpointed replicates" in capsys.readouterr().out
    pd.testing.assert_frame_equal(joined, rows(tmp_path / "whole"))


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required == set(study.STUDY.modules)


# ---- the laws ------------------------------------------------------------------------------------


def _pseudo_outcomes(law: laws.Law, frame: pd.DataFrame) -> list[tuple[float, np.ndarray]]:
    """The regimen's or arm's value in the working model, and each row's weighted outcome under it."""
    if "A" in frame:
        a, y = frame["A"].to_numpy(), frame["Y"].to_numpy()
        return [(arm, y * (a == arm) / 0.5) for arm in (0.0, 1.0)]
    a1, a2 = frame["A1"].to_numpy(), frame["A2"].to_numpy()
    if law.family == "causes":
        # The difference between the two causes.
        node = [(frame[f"R{t}"] - frame[f"D{t}"]).fillna(0.0).to_numpy() for t in (1, 2)]
        y = node[0] + node[1]
    elif law.family in ("survival", "hazard"):
        y = frame["Y1"].to_numpy() + frame["Y2"].fillna(0.0).to_numpy()
    else:
        y = frame["Y"].to_numpy()
    if law.family == "blip":
        return [(arm, y * (a2 == arm) / 0.5) for arm in (0.0, 1.0)]

    def ratio(a: np.ndarray, on: float) -> np.ndarray:
        # A row whose event came first has no second treatment and takes no factor for it.
        share = on if law.family != "ipsi" else (2.0 / 3.0 if on else 1.0 / 3.0)
        return np.where(np.isnan(a), 1.0, np.where(a == 1.0, share, 1.0 - share) / 0.5)

    return [(on, y * ratio(a1, on) * ratio(a2, on)) for on in (0.0, 1.0)]


@pytest.mark.parametrize(
    "name",
    [
        "ltmle_group", "sdr_dose", "ipsi_dose", "survival_dose", "survival_early", "hazard_causes",
        "blip_group", "point_group", "clustered_dose", "projection_group", "score_slope", "score_spread", "dose_spread",
    ],
)  # fmt: skip
def test_the_truth_is_the_projection_of_inverse_probability_means(name: str) -> None:
    """Weighted outcomes regressed on the working model: no fit, and no formula of the law."""
    cell = study.CELLS[name]
    law, contrast = cell.law, cell.law.family in ("blip", "projection", "score")
    found = []
    for index in range(1_500):
        frame = laws.draw(law, _rng(name, index))
        one, v = np.ones(law.n), frame["V"].to_numpy()
        parts = _pseudo_outcomes(law, frame)
        if contrast:
            design, y = np.column_stack([one, v]), parts[1][1] - parts[0][1]
        else:
            design = np.vstack([np.column_stack([one, d * one, v]) for d, _ in parts])
            y = np.concatenate([value for _, value in parts])
        found.append(np.linalg.lstsq(design, y, rcond=None)[0][-1])
    truth = laws.truths(law)[cell.targets[0]]
    error = np.std(found, ddof=1) / np.sqrt(len(found))
    # The truth is far from 0 by this error, so a wrong sign or a missing term shows.
    assert abs(np.mean(found) - truth) < 4.0 * error < 0.6 * abs(truth)


def test_the_four_visit_law_is_the_one_of_the_thin_cell_study_without_a_shift() -> None:
    own = laws.truths(laws.Law("visits", 2_000, 60))
    other = thin_laws.truths(thin_laws.Law("hazard", 60, cross_fit=False))
    assert list(own.values()) == pytest.approx(list(other.values()), abs=1e-9)


@pytest.mark.parametrize("name", GATED)
def test_each_gated_law_draws_both_classes_and_finds_them_in_the_sample(name: str) -> None:
    law = study.CELLS[name].law
    seen: dict[str, pd.DataFrame] = {}
    for replicate in range(400):
        frame = laws.draw(law, _rng(name, replicate))
        # The thin rows come first, and the two regimens split them equally.
        assert (frame["V"].to_numpy() >= 0.9).sum() == law.thin
        seen.setdefault(laws.classify(law, frame), frame)
        if {laws.SILENT, laws.VARIES} <= set(seen):
            break
    sets = laws.deciding_rows(law, seen[laws.SILENT])
    assert all(rows.any() and rows.sum() <= law.thin for rows, _ in sets)
    # One other outcome in each set makes the sample vary.
    frame = seen[laws.SILENT].copy()
    for rows, outcome in sets:
        held = np.flatnonzero(rows)
        frame.loc[held[0], outcome] = 1.0 - min(float(frame.loc[held[-1], outcome]), 1.0)
    assert laws.classify(law, frame) != laws.SILENT


def test_a_confounded_sample_without_a_thin_group_keeps_its_intervals() -> None:
    _, found = _fit("loss_confounded")
    assert all(found[target].supplies_inference for target in ("d", "V"))


# ---- the readings --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ltmle_dose", "survival_late", "hazard_causes", "score_slope"])
def test_the_control_is_the_shipped_fit_without_the_rule(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cell = study.CELLS[name]
    (target,) = cell.targets
    silent = next(
        r for r in range(60) if laws.classify(cell.law, laws.draw(cell.law, _rng(name, r))) == "silent"
    )  # fmt: skip
    _, shipped = _fit(name, silent)
    assert not shipped[target].supplies_inference
    monkeypatch.setattr(leverage, "WITHHELD_SHARE", np.inf)
    _, plain = _fit(name, silent)
    assert plain[target].supplies_inference
    std_error, low, high = reported_inference(plain[target])
    read = study.before(shipped[target])
    assert read is not None and read["estimate"] == plain[target].psi == shipped[target].psi
    assert (read["std_error"], read["low"], read["high"]) == pytest.approx(
        (std_error, low, high), rel=1e-12
    )


@pytest.mark.parametrize("name", ["ltmle_group", "cost_12", "clustered_dose", "loss_nodes"])
def test_a_fit_that_the_rule_keeps_is_read_as_it_is_shown(name: str) -> None:
    """The skew-widened limits of a cost and the reference of a clustered fit included."""
    read = 0
    for replicate in range(4):
        for estimate in _fit(name, replicate)[1].values():
            before = study.before(estimate)
            if before is None or not estimate.supplies_inference:
                continue
            read += 1
            shown = (*reported_inference(estimate), estimate.pvalue)
            assert tuple(before[key] for key in ("std_error", "low", "high", "pvalue")) == shown
    assert read > 4


@pytest.mark.parametrize("name", ["ltmle_dose", "loss_terms", "average", "hazard_140"])
def test_a_key_writes_exactly_the_cells_it_names(name: str) -> None:
    key = (name, 1, 2, study.SMOKE_SEED)
    rows = properties._fit(key, None)
    assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
    assert all(set(properties.COLUMNS) == set(row) for row in rows)
    pd.testing.assert_frame_equal(pd.DataFrame(rows), pd.DataFrame(properties._fit(key, None)))


@pytest.mark.parametrize("first", ["rule", "shown"])
def test_the_attempts_of_a_replicate_are_counted_by_what_they_lost(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """A refusal, an interval the library withheld before, two that the rule withholds, then one shown.

    The intercept is withheld where the target had no interval before, which no gate may count.
    """
    kinds = iter(["refused", "before", "rule", "rule", "shown"])
    aside = iter(["rule", first, "rule", "shown"])
    cases = iter([laws.VARIES, laws.SILENT, laws.VARIES, laws.VARIES])

    def fit(law: Any, frame: pd.DataFrame) -> str:
        kind = next(kinds)
        if kind == "refused":
            raise CleverlyError("a message no entry names")
        return kind

    def estimates(law: Any, kind: str) -> dict[str, Any]:
        return {
            name: SimpleNamespace(kind=own, supplies_inference=own == "shown")
            for name, own in (("one", next(aside)), ("V", kind))
        }

    monkeypatch.setattr(laws, "fit", fit)
    monkeypatch.setattr(laws, "estimates", estimates)
    monkeypatch.setattr(laws, "classify", lambda law, frame: next(cases))
    monkeypatch.setattr(
        study,
        "before",
        lambda estimate: None if estimate.kind == "before" else {"kind": estimate.kind},
    )
    cell = study.CELLS["point_group"]
    item = study.replicate_of(cell, lambda attempt: _rng(cell.name, 0, attempt))["V"]
    assert (item.attempts, item.case) == (5, laws.VARIES)
    assert item.bystander_today is (first == "rule")
    assert (item.today, item.withheld_today, item.kept) == (
        {"kind": "rule"},
        True,
        {"kind": "shown"},
    )
    assert item.withheld == {laws.SILENT: 1, laws.EITHER: 0, laws.VARIES: 1}
    lost = {reason: count for reason, count in item.lost.items() if count}
    assert lost == {"unclassified": 1, "withheld_before": 1}

    def broken(*_: object) -> object:
        raise ZeroDivisionError

    monkeypatch.setattr(laws, "fit", broken)
    with pytest.raises(ZeroDivisionError):  # a defect is not a refusal
        study.replicate_of(cell, lambda attempt: _rng(cell.name, 0, attempt))


# ---- the gates -----------------------------------------------------------------------------------


def _rows(
    *,
    silent: float = 1.0,
    varies: float = 0.0,
    bystander: float = 0.0,
    kept: float = 0.96,
    today: float = 0.90,
    loss: float = 0.0,
    events: float = 0.4,
) -> pd.DataFrame:
    """Rows of every cell that pass every gate, or that fail the one whose share is set.

    ``silent`` and ``varies`` are the withheld shares of the two classes, ``events`` the silent fits for each
    replicate, ``kept`` and ``today`` the coverages, and ``loss`` the share withheld in a loss cell.
    """
    frames = []
    for cell in study.CELLS.values():
        size = cell.replicates
        place = np.random.default_rng(5).permutation(size) / size
        for target, reading in cell.pairs:
            share = kept if reading == study.KEPT else today
            frame = pd.DataFrame(
                dict.fromkeys(properties.SIDE_COLUMNS, 0)
                | {
                    "property": study.FAMILY,
                    "cell": study.property_cell(cell.name, target, reading),
                    "replicate": np.arange(size),
                    "covered": (place < share).astype(int),
                    "fit_attempts": 1,
                    "case": study.CLASSES.index(laws.VARIES),
                }
            )
            if reading == study.TODAY:
                frame["withheld"] = (place < loss).astype(int)
            else:
                frame["withheld_silent"] = (place < events * silent).astype(int)
                leaked = (place >= 1.0 - events * (1.0 - silent)) & (silent < 1.0)
                frame.loc[leaked, "case"] = study.CLASSES.index(laws.SILENT)
                frame["withheld_varies"] = (place < varies).astype(int)
                frame["bystander_today"] = (place < bystander).astype(int)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _failed(monkeypatch: pytest.MonkeyPatch, **defect: float) -> set[str]:
    with monkeypatch.context() as patch:
        patch.setattr(study, "THIN_CELLS", {})
        table = study.gate_table(_rows(**defect))
    return set(table.loc[~table["passed"].astype(bool), "gate"])


def test_every_gate_passes_on_the_declared_behaviour_and_fails_on_its_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _failed(monkeypatch) == set()
    for gate, defect in {
        "silent": {"silent": 0.9},
        "varies": {"varies": 0.02},
        "bystander": {"bystander": 0.03},
        "coverage": {"kept": 0.94},
        "control": {"today": 0.95},
        "loss": {"loss": 0.14},
    }.items():
        assert _failed(monkeypatch, **defect) == {gate}
    # With few silent fits a sample is not filled, and an empty one decides nothing.
    assert _failed(monkeypatch, events=0.02) == {"silent", "classes"}
    assert _failed(monkeypatch, events=0.0) == {"silent", "classes"}


def test_a_gate_whose_sample_is_not_full_does_not_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """One covered fit of 10,000 is lost, so each limit is as good as before."""
    monkeypatch.setattr(study, "THIN_CELLS", {})
    rows = _rows()
    table = study.gate_table(rows[rows["replicate"] != 17])
    table = table[table["cell"].str.contains("point_group|loss_terms")].set_index("gate")["passed"]
    assert not table.loc[["coverage", "control", "loss", "bystander"]].astype(bool).any()


@pytest.mark.parametrize("name", list(study.THIN_CELLS))
def test_a_larger_hazard_cell_passes_its_gates_only_with_every_fit(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calibrated rows of every reading, at the declared size and with one fit left out."""
    cell = study.THIN_CELLS[name]
    monkeypatch.setattr(study, "CELLS", {})
    monkeypatch.setattr(study, "THIN_CELLS", {name: cell})
    draws = np.random.default_rng(0).normal(size=cell.kept)
    frames = [
        pd.DataFrame(
            dict.fromkeys(properties.COLUMNS, 0)
            | {
                "property": study.THIN_FAMILY,
                "cell": study.property_cell(name, *pair),
                "replicate": np.arange(cell.kept),
                "estimate": draws,
                "std_error": 1.0,
                "width": 1.0,
                "covered": (np.abs(draws) < 1.99).astype(int),
                "fit_attempts": 1,
            }
        )
        for pair in cell.pairs
    ]
    rows = pd.concat(frames, ignore_index=True)
    table = study.gate_table(rows)
    assert {"coverage", "se_ratio", "width", "withheld"} == set(table["gate"])
    assert table["passed"].astype(bool).all()
    short = study.gate_table(rows[rows["replicate"] != 17])
    assert not short["passed"].astype(bool).any()


def test_a_decision_gate_reads_the_withheld_fits_of_a_replicate_before_its_kept_one() -> None:
    rows = pd.DataFrame(
        {
            "withheld_silent": [0, 2, 0, 1],
            "case": [study.CLASSES.index(c) for c in ("silent", "varies", "varies", "silent")],
        }
    )
    found = study.decisions(rows, laws.SILENT)
    assert found.tolist() == [0, 1, 1, 1, 0]


def test_the_tables_name_every_declared_gate_and_reading_once() -> None:
    rows = property_differential.synthetic_rows(properties)
    table = study.gate_table(rows)
    assert not table.duplicated(["gate", "cell"]).any()
    summary = properties.summarize_properties(rows)
    declared = {name for cells in study.PROPERTY_CELLS.values() for name in cells}
    assert set(summary["cell"]) == declared
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(table["cell"]) >= {name for name, role in roles.items() if role != "diagnostic"}
    assert summary.loc[summary["role"] == "diagnostic", "passed"].all()
    targets = [(cell.name, target) for cell in study.CELLS.values() for target in cell.targets]
    decided = study.decision_table(rows)
    assert list(zip(decided["cell"], decided["target"], strict=True)) == targets
    assert list(study.attempt_table(rows)["cell"]) == list(study.THIN_CELLS)


def test_the_primary_rows_have_the_schema_and_the_declared_estimands() -> None:
    rows = pd.DataFrame(study.primary_rows("hazard_140", 0))
    assert set(REPLICATE_COLUMNS) <= set(rows)
    assert list(rows["estimand"]) == ["V", "a_V"]
    with pytest.raises(ValueError, match="declared at n"):
        study.draw_from_seed("hazard_140", 500, 5)


def test_the_published_descriptions_state_the_declared_gates() -> None:
    for name in study.PROPERTY_CELLS[study.FAMILY]:
        cell, target, reading = study.cell_of(name)
        _, required = descriptions.STUDY_CELLS[study.STUDY.slug, study.FAMILY, name]
        role = cell.role(target, reading)
        assert required.startswith("control: ") == (role == "control"), name
        assert required.startswith("none.") == (role == "diagnostic"), name
        if role != "positive":
            continue
        assert ("coverage at least 0.94" in required) == cell.coverage, name
        assert ("intercepts" in required) == (cell.bystander is not None), name
        if cell.silent_limit is not None:
            assert f"at least {cell.silent_limit:.0%} withheld" in required, name
        if cell.loss_limit is not None:
            assert f"at most {cell.loss_limit:.0%} of the intervals" in required, name
    for name in study.PROPERTY_CELLS[study.THIN_FAMILY]:
        cell, target, reading = study.cell_of(name)
        _, required = descriptions.STUDY_CELLS[study.STUDY.slug, study.THIN_FAMILY, name]
        assert ("SE ratio" in required) == (reading == thin.SHIPPED and target in cell.gated), name
        assert ("wider" in required) == (reading == thin.SHIPPED and target in cell.widths), name


def _committed(columns: tuple[str, ...]) -> pd.DataFrame:
    return read_row_columns(study.STUDY.artifact("property-replicates.parquet"), columns)


def test_every_committed_truth_is_the_laws_own() -> None:
    published = _committed(("cell", "truth")).groupby("cell")["truth"].agg(["min", "max"])
    assert set(published.index) == {
        name for cells in study.PROPERTY_CELLS.values() for name in cells
    }
    for name, row in published.iterrows():
        cell, target, _ = study.cell_of(str(name))
        own = cell.name in study.CELLS
        truth = laws.truths(cell.law)[target] if own else thin.truth_of(cell, target)
        assert row["min"] == row["max"], name
        assert row["min"] == pytest.approx(truth, abs=1e-10), name


def test_the_committed_run_kept_the_declared_fits_and_its_tables_recompute() -> None:
    rows = pd.read_parquet(study.STUDY.artifact("property-replicates.parquet"))
    counts = rows.groupby("cell")["replicate"].agg(["size", "nunique"])
    for name, row in counts.iterrows():
        cell, _, _ = study.cell_of(str(name))
        size = cell.replicates if cell.name in study.CELLS else cell.kept
        assert row["size"] == row["nunique"] == size, name
    for build, file in (
        (study.attempt_table, study.ATTEMPTS_FILE),
        (study.decision_table, study.DECISIONS_FILE),
    ):
        committed = pd.read_csv(study.STUDY.artifact(file))
        pd.testing.assert_frame_equal(build(rows), committed, check_dtype=False)


def test_truncation_precedes_the_few_event_gate(monkeypatch):
    from dataclasses import replace

    cell = study.CELLS["loss_confounded"]
    _, estimates = _fit(cell.name)
    public = next(iter(estimates.values()))
    assert study.before(public) is not None
    truncated = replace(public, inference="truncated_cumulative_plugin")
    few = replace(public, inference="few_deciding_units_plugin")
    assert study.before(few) is not None
    assert study.before(truncated) is None
    attempts = iter((truncated, replace(few, inference=truncated.inference), few, public))
    monkeypatch.setattr(laws, "fit", lambda law, frame: next(attempts))
    monkeypatch.setattr(laws, "estimates", lambda law, fit: dict.fromkeys(cell.targets, fit))
    result = study.replicate_of(cell, lambda k: _rng(cell.name, 0, k))
    for item in result.values():
        assert item.lost["withheld_before"] == 2
        assert item.withheld_today and item.attempts == 4 and item.kept
    assert "loss" in _failed(monkeypatch, loss=0.02)
