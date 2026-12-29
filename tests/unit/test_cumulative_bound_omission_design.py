"""The design of ``cumulative-bound-omission``: its truths, its interval and its gates.

Each gate is shown a cell that passes and one that fails for the reason the gate names.  The study
itself is not run here.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import binom, norm

from cleverly.exceptions import DataError
from cleverly.longitudinal import sequential as sequential_module
from cleverly.utils.quantiles import beta_quantile
from tests.canonical import property_smoke
from tests.studies import _cumulative_bound_omission_law as law
from tests.studies import canonical_cumulative_bound_omission as declared
from tests.studies import cumulative_bound_omission as study
from tests.studies import cumulative_bound_omission_pilot as pilot
from tests.studies import cumulative_bound_omission_properties as properties
from tests.studies.evidence.manifest import read_row_columns
from tests.studies.evidence.registry import ROOT
from tests.unit.test_study_provenance import _required_from

ONE_OF_EACH = {cell.law: cell for cell in study.CELLS.values() if cell.law in law.LAWS}


@pytest.mark.parametrize("name", [name for name in law.LAWS if name != "random"])
def test_the_truths_are_the_inverse_probability_means(name: str) -> None:
    """With the probabilities counted within each history, the weighted mean finds the truth."""
    parameters = ONE_OF_EACH[name].parameters
    frame = law.draw(name, 400_000, np.random.default_rng(17), **parameters)
    truth = law.truths(name, **parameters)
    history = frame.fillna(-1.0)
    baseline = law.roles(name)["baseline"]
    if name == "square":
        # Bins of the two normal covariates are fine enough: the outcome is smooth in them.
        for column in baseline:
            history[column] = pd.qcut(history[column], 40, labels=False)
    if name == "region":
        history["W"] = (history["W"] < law.REGION_SHARE).astype(int)
    outcome = frame["Y2"] if name == "hazard" else frame["Y"]
    for label, a in (("never", 0), ("always", 1)):
        did = (history["A1"] == a).to_numpy()
        weight = did / did_share(history, baseline, did)
        if "A2" in history:
            open_ = (history["Y1"] == 0).to_numpy() if name == "hazard" else np.ones(len(did), bool)
            second = (history["A2"] == a).to_numpy() | ~open_
            keys = [*baseline, "A1", *(key for key in ("L2", "Y1") if key in history)]
            share = did_share(history, keys, second)
            weight = weight * np.where(second, 1.0 / np.where(share > 0.0, share, 1.0), 0.0)
        # The ratio form, so that the few bins with no follower cost little.
        mean = float(np.sum(weight * outcome) / np.sum(weight))
        spread = float(np.sqrt(np.sum((weight * (outcome - mean)) ** 2)) / np.sum(weight))
        assert abs(mean - truth[label]) < 4.0 * spread + (0.004 if name == "square" else 0.0), label


def test_the_truth_of_the_random_plan_is_its_weighted_mean() -> None:
    frame = law.draw("random", 400_000, np.random.default_rng(17))
    took, kept = frame["A1"].to_numpy(), (frame["C1"] == 1).to_numpy()
    density = np.where(took == 1, law.RANDOM_PLAN, 1.0 - law.RANDOM_PLAN)
    weight = kept * density / did_share(frame, ["A1"], kept)
    weight = weight / np.where(took == 1, took.mean(), 1.0 - took.mean())
    mean = float(np.sum(weight * frame["Y"].fillna(0.0)) / np.sum(weight))
    assert np.mean(kept[took == 1]) == pytest.approx(law.RANDOM_RETAINED[1], abs=0.01)
    assert mean == pytest.approx(law.truths("random")["random"], abs=0.02)


def did_share(frame: pd.DataFrame, keys: list[str], did: np.ndarray) -> np.ndarray:
    """The share of ``did`` within each cell of ``keys``."""
    grouped = pd.Series(did.astype(float)).groupby([frame[key].to_numpy() for key in keys])
    return grouped.transform("mean").to_numpy()


@pytest.mark.parametrize(
    ("gained", "lost", "draws", "difference"),
    [(9, 2, 125, -0.02), (11, 5, 300, 0.05), (0, 3, 100, 0.01), (4, 0, 50, -0.03)],
)
def test_the_paired_score_reads_the_restricted_maximum(
    gained: int, lost: int, draws: int, difference: float
) -> None:
    """The closed form agrees with a numerical maximum of the multinomial likelihood."""

    def negative(q: float) -> float:
        first, both = q + difference, draws - gained - lost
        if min(first, q, 1.0 - first - q) <= 0.0:
            return 1e9
        rest = both * math.log(1.0 - first - q)
        return -(gained * math.log(first) + lost * math.log(q) + rest)

    low = max(0.0, -difference) + 1e-12
    bounds = (low, (1.0 - difference) / 2.0 - 1e-12)
    q = minimize_scalar(negative, bounds=bounds, method="bounded", options={"xatol": 1e-13}).x
    variance = draws * (2.0 * q + difference * (1.0 - difference))
    want = (gained - lost - draws * difference) / math.sqrt(variance)
    assert study._score(difference, gained, lost, draws) == pytest.approx(want, abs=1e-6)


def test_the_paired_interval_inverts_the_score() -> None:
    low, high = study.paired_interval(9, 2, 125)
    assert study._score(low, 9, 2, 125) == pytest.approx(2.5758, abs=1e-3)
    assert study._score(high, 9, 2, 125) == pytest.approx(-2.5758, abs=1e-3)
    assert study.paired_interval(0, 0, 0) == (-1.0, 1.0)


def _rows(cell: str, draws: int = 4_000, **given: Any) -> pd.DataFrame:
    """Rows of ``cell`` whose bounded and open arms cover as declared, on shared draws."""
    covered = given.pop("covered", 0.95)
    open_covered = given.pop("open", 0.95)
    u = (np.arange(draws) + 0.5) / draws
    shared = {
        "cell": cell,
        "replicate": np.arange(draws),
        "psi": 0.0,
        "se": 1.0,
        "truth": 0.0,
        "zero": 0,
        "ratio": given.get("ratio", 1.0),
        "reach": given.get("reach", 1.0),
        "level_ratio": 1.0,
        "seconds": 0.0,
        "withheld": (u * 7919.0 % 1.0 < given.get("withheld", 0.0)).astype(int),
        "clipped": given.get("clipped", 0.0),
    }
    if "reach" not in given and 0.0 < given.get("withheld", 0.0) < 1.0:
        # Some draws are shown and some are not, and the two numbers say which.
        low = np.minimum(shared["ratio"], 0.9)
        shared["ratio"] = np.where(shared["withheld"] == 1, low, shared["ratio"])
        shared["reach"] = np.where(shared["withheld"] == 1, 1.0, 0.3)
    bounded = pd.DataFrame({**shared, "arm": "bounded", "covered": (u < covered).astype(int)})
    opened = pd.DataFrame({**shared, "arm": "open", "covered": (u < open_covered).astype(int)})
    return pd.concat([bounded, opened], ignore_index=True)


def _verdicts(cell: str, **given: Any) -> dict[str, str]:
    table = study.gate_table(_rows(cell, **given))
    return dict(zip(table["gate"], table["verdict"], strict=True))


GOOD: dict[str, dict[str, Any]] = {
    "c1": {"covered": 0.8, "withheld": 1.0, "ratio": 0.5, "clipped": 0.02},
    "z1": {"covered": 0.8, "withheld": 1.0, "ratio": 0.0, "clipped": 0.02},
    "k1": {"clipped": 0.7},
    "e1": {"withheld": 0.5},
    "a1_8k_never": {"withheld": 1.0, "ratio": 0.5},
    "d1": {"covered": 0.8, "withheld": 1.0, "ratio": 0.5},
    "k4": {"covered": 0.935, "open": 0.935, "ratio": 0.9, "reach": 0.3},
    "b1": {"covered": 0.92, "withheld": 0.6, "ratio": 0.8},
    "s1": {"covered": 0.1, "withheld": 1.0, "ratio": 0.5, "clipped": 0.02},
}


@pytest.mark.parametrize("cell", list(GOOD))
def test_every_gate_passes_on_a_cell_that_behaves(cell: str) -> None:
    verdicts = _verdicts(cell, **GOOD[cell])
    assert verdicts and set(verdicts.values()) == {"pass"}


@pytest.mark.parametrize(
    ("cell", "change", "gate"),
    [
        ("c1", {"open": 0.92}, "reference"),
        ("c1", {"covered": 0.90}, "control"),
        ("c1", {"withheld": 0.95}, "withheld"),
        ("c1", {"ratio": 1.0}, "withheld"),
        ("c1", {"clipped": 0.06}, "old_line"),
        ("z1", {"withheld": 0.05}, "withheld"),
        ("k1", {"withheld": 0.1}, "kept"),
        ("k1", {"clipped": 0.01}, "old_line"),
        ("k1", {"covered": 0.92}, "shown"),
        ("k1", {"covered": 0.932, "open": 0.95}, "shown"),
        ("e1", {"withheld": 0.95}, "selection"),
        ("a1_8k_never", {"ratio": 1.0}, "withheld"),
        ("a1_8k_never", {"withheld": 0.8}, "withheld"),
        ("d1", {"withheld": 0.9}, "derived"),
        ("d1", {"ratio": 1.0}, "derived"),
        ("d1", {"covered": 0.95}, "derived_control"),
        ("d1", {"open": 0.8}, "derived_control"),
        ("k4", {"open": 0.90}, "reference"),
        ("k4", {"covered": 0.90, "open": 0.90}, "shown"),
        ("k4", {"covered": 0.915}, "shown"),
        ("k4", {"covered": 0.90, "open": 0.90}, "added"),
        ("k4", {"withheld": 0.1}, "kept"),
        ("b1", {"covered": 0.90}, "price"),
        ("b1", {"withheld": 0.95}, "selection"),
        ("s1", {"reach": 0.01}, "decision"),
        ("k4", {"reach": 1.0}, "decision"),
        ("b1", {"reach": 0.01}, "decision"),
        ("d1", {"reach": 0.01}, "decision"),
        ("d1", {"reach": 0.01}, "derived"),
        ("d1", {"reach": math.inf}, "decision"),
        ("k4", {"reach": math.nan}, "decision"),
        ("k4", {"reach": -1.0}, "decision"),
        ("k4", {"ratio": math.nan}, "decision"),
        ("k4", {"reach": math.nan}, "added"),
    ],
)
def test_each_gate_turns_red_for_the_reason_it_names(
    cell: str, change: dict[str, Any], gate: str
) -> None:
    assert _verdicts(cell, **{**GOOD[cell], **change})[gate] == "red"


def test_the_added_gate_reads_only_the_draws_that_the_ratio_would_withhold() -> None:
    """Added draws that miss often are hidden among all shown draws, and their own gate sees them."""
    rows = _rows("k4", covered=0.95, open=0.95, reach=0.3)
    late = rows["replicate"] >= 3_600
    rows.loc[late, "ratio"] = 0.9
    table = study.gate_table(rows).set_index("gate")
    assert table.loc["shown", "verdict"] == "pass" and table.loc["added", "verdict"] == "red"
    assert table.loc["added", "draws"] == 400


def test_the_zero_cell_turns_red_when_a_zero_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """``z1`` withholds because of its raw 0s: a rule that skips those rows shows the draws."""
    cell = study.CELLS["z1"]

    def withheld() -> list[int]:
        return [
            study.key_records(cell, i, "design", study.draw(cell, i, "design"), ("bounded",))[0][
                "withheld"
            ]
            for i in range(6)
        ]

    assert withheld() == [1] * 6
    shipped = sequential_module.omitted_curve

    def finite(steps: Any, raw: Any, bounded: Any, factor: Any) -> Any:
        curve = shipped(steps, np.where(raw == 0.0, bounded, raw), bounded, factor)
        return np.zeros(len(raw)) if curve is None else curve

    monkeypatch.setattr(sequential_module, "omitted_curve", finite)
    assert sum(withheld()) <= 3


def test_the_pilot_never_declares_a_cell_whose_gate_reads_a_wrong_share() -> None:
    assert pilot.decisions(_rows("c1", **GOOD["c1"]))["decision"].tolist() == ["declare"]
    for cell, change, want in (
        ("c1", {"withheld": 0.5}, "design review"),
        ("c1", {"covered": 0.95}, "design review"),
        ("c1", {"open": 0.93}, "more rows"),
        ("c1", {"open": 0.93, "withheld": 0.5}, "more rows, design review"),
        ("k1", {"withheld": 0.5}, "design review"),
        ("k1", {"covered": 0.90}, "reopen the plan"),
        ("e1", {"withheld": 0.99}, "design review"),
        ("k4", {}, "declare"),
        ("k4", {"open": 0.91, "covered": 0.91}, "more rows"),
        ("k4", {"covered": 0.89}, "reopen the plan"),
        ("b1", {}, "declare"),
        ("b1", {"covered": 0.89}, "reopen the plan"),
        ("b1", {"withheld": 0.99}, "design review"),
        # Every other gate passes, so the decision gate alone sends these back.
        ("s1", {"reach": 0.01}, "design review"),
        ("d1", {"reach": 0.01}, "design review"),
        ("k4", {"reach": math.nan}, "design review"),
        ("k4", {"reach": -1.0}, "design review"),
    ):
        rows = _rows(cell, **{**GOOD[cell], **change})
        assert pilot.decisions(rows)["decision"].tolist() == [want], (cell, change)


def test_a_contrast_takes_the_status_of_a_level_with_a_low_ratio() -> None:
    """``c4`` can be withheld by a level alone, and ``decision`` allows that only there."""
    rows = _rows("c4", covered=0.8, withheld=1.0, ratio=0.97)
    assert study.gate_table(rows).set_index("gate").loc["decision", "verdict"] == "red"
    rows["level_ratio"] = 0.9
    assert study.gate_table(rows).set_index("gate").loc["decision", "verdict"] == "pass"


def _covers(draws: int, coverage: float, floor: float = study.COVERAGE_FLOOR) -> float:
    """The probability that the lower limit of a coverage reaches the floor."""
    low, high = 0, draws
    while low < high:
        middle = (low + high) // 2
        passed = study.exact_interval(middle, draws)[0] >= floor
        low, high = (low, middle) if passed else (middle + 1, high)
    return float(binom.sf(low - 1, draws, coverage))


def _loses_little(draws: int, loss: float, discordant: float) -> float:
    """The probability that the paired limit stays above the line, from 2,000 simulated studies."""
    rng = np.random.default_rng(340)
    gained, lost = (discordant - loss) / 2.0, (discordant + loss) / 2.0
    counts = rng.multinomial(draws, [gained, lost, 1.0 - discordant], size=2_000)
    # The score decreases in the difference, so the limit clears the line where it exceeds z.
    z = float(norm.ppf(0.5 + study.LEVEL / 2.0))
    passed = [study._score(-study.SHOWN_LOSS, int(g), int(n), draws) >= z for g, n, _ in counts]
    return float(np.mean(passed))


#: The true coverage of each open fit.  ``c1``, ``c3``, ``c4``, ``c6``, ``k1`` to ``k3`` and ``e1``
#: come from 100,000 or more simulated draws of the cell counts, on which these fits depend
#: alone.  ``c2`` is taken as ``c1``, and the others come from 1,000 to 20,000 fits.
OPEN = {"c1": 0.946, "c2": 0.946, "c3": 0.946, "c4": 0.947, "c5": 0.945, "c6": 0.946, "z1": 0.95}
OPEN |= {"k1": 0.950, "k2": 0.947, "k3": 0.950, "e1": 0.948, "e2": 0.952}
OPEN |= {"s1": 0.975, "p1": 0.946, "k4": 0.936}
#: The clipped fit's coverage, which its control reads.
CLIPPED = {"c1": 0.57, "c2": 0.60, "c3": 0.57, "c4": 0.832, "c5": 0.39, "c6": 0.594, "z1": 0.85}
CLIPPED |= {"d1": 0.795, "s1": 0.043, "p1": 0.467}
#: The share shown, the coverage of the shown intervals, and what they lose to the open fit.
SHOWN = {"k1": (0.990, 0.947, 0.003), "k2": (0.986, 0.944, 0.003), "k3": (0.996, 0.947, 0.003)}
SHOWN |= {"e1": (0.412, 0.9373, 0.008), "e2": (0.80, 0.942, 0.009), "k4": (1.0, 0.936, 0.0)}
#: The share of the draws that a gate at the lower line reads, and their coverage: 52,000 fits of
#: ``b1`` and 9,000 of ``k4``.
PRICED = {
    ("b1", "price"): (0.376, 0.9153),
    ("b1", "added"): (0.351, 0.9143),
    ("k4", "added"): (0.19, 0.95),
}


def _misses(draws: int, coverage: float) -> float:
    """The probability that the upper limit of a clipped fit's coverage stays under the ceiling."""
    hits = np.arange(draws + 1)
    high = beta_quantile(0.5 + study.LEVEL / 2.0, hits + 1, np.maximum(draws - hits, 1))
    last = int(np.flatnonzero(high < study.CONTROL_CEILING)[-1])
    return float(binom.cdf(last, draws, coverage))


def _in_the_band(draws: int, share: float) -> float:
    """The probability that the share shown of an edge cell stays in its range."""
    low, high = (math.ceil(edge * draws) for edge in study.EDGE_BAND)
    return float(binom.cdf(high, draws, share) - binom.cdf(low - 1, draws, share))


def test_the_study_passes_with_probability_at_least_nine_tenths_when_its_claim_holds() -> None:
    """Every coverage, control and share gate at once, at the coverages above.

    The withheld shares of the clipped, automatic and derived cells were 1 on every draw tried.
    The paired limits of the controls lie far beyond their line, a loss of .03.  The discordant
    share of the shown pairs is .02, the larger value of the probes of ``e1`` and ``e2``.
    """
    probability = 1.0
    for name, open_covers in OPEN.items():
        cell = study.CELLS[name]
        probability *= _covers(cell.replicates, open_covers, cell.floor)
    for name, clipped_covers in CLIPPED.items():
        assert clipped_covers < OPEN.get(name, 0.93) - 0.08
        probability *= _misses(study.CELLS[name].replicates, clipped_covers)
    for name, (share, covered, loss) in SHOWN.items():
        cell = study.CELLS[name]
        draws = round(share * cell.replicates)
        probability *= _covers(draws, covered, cell.floor)
        probability *= _loses_little(draws, loss, 0.02)
        if cell.role == "kept":
            need = math.ceil(study.KEPT_FLOOR * cell.replicates)
            probability *= float(binom.sf(need - 1, cell.replicates, share))
        else:
            assert _in_the_band(cell.replicates, share) > 0.999
    for (name, gate), (share, covered) in PRICED.items():
        cell = study.CELLS[name]
        probability *= _covers(round(share * cell.replicates), covered, study.PRICE_FLOOR)
        if gate == "price":
            assert _in_the_band(cell.replicates, share) > 0.999
    assert set(OPEN) == {
        cell.name for cell in study.CELLS.values() if cell.role in ("clipped", "kept", "edge")
    }
    assert probability >= 0.90


def test_a_pilot_block_belongs_to_one_design(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Another size or stream reads no old block, and a fit that raises is recorded."""
    monkeypatch.setattr(pilot, "DRAWS", {**pilot.DRAWS, "reported": 2})
    cell = study.CELLS["r1"]
    first, failures = pilot.fit(tmp_path, ["r1"], 1)
    assert failures.empty and set(first["n"]) == {cell.n}
    again, _ = pilot.fit(tmp_path, ["r1"], 1)
    pd.testing.assert_frame_equal(first, again)
    other, _ = pilot.fit(tmp_path, ["r1"], 1, "another stream")
    assert not np.isin(other["psi"], first["psi"]).any()
    monkeypatch.setattr(study, "CELLS", {**study.CELLS, "r1": replace(cell, n=1_000)})
    (tmp_path / "blocks").mkdir(exist_ok=True)
    assert not pilot._path("r1", 0, 2, pilot.STREAM, tmp_path).exists()


def test_a_draw_whose_fit_raises_is_recorded_and_sends_its_cell_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shipped = study.key_records

    def failing(cell: Any, index: int, *rest: Any) -> Any:
        if index == 0:
            raise ValueError("no fit")
        return shipped(cell, index, *rest)

    monkeypatch.setattr(study, "key_records", failing)
    (tmp_path / "blocks").mkdir()
    pilot._block("r1", 0, 2, "design", tmp_path)
    path = pilot._path("r1", 0, 2, "design", tmp_path)
    failures = pd.DataFrame(json.loads(path.with_suffix(".failures.json").read_text()))
    rows = pd.read_parquet(path)
    assert set(rows["replicate"]) == {1} and failures["error"].tolist() == ["ValueError: no fit"]
    assert pilot.decisions(rows, failures)["decision"].tolist() == ["design review"]
    # Also when no draw is left.
    assert pilot.decisions(pd.DataFrame(), failures)["decision"].tolist() == ["design review"]


def test_the_added_gate_of_the_price_cell_reads_its_own_draws() -> None:
    """Draws with a high ratio that all cover lift the shown coverage over the line."""
    rows = _rows("b1", 30_000, withheld=0.63, ratio=0.8, covered=1.0)
    shown = np.flatnonzero((rows["withheld"] == 0) & (rows["arm"] == "bounded"))
    high = shown[: len(shown) // 10]
    rows.loc[high, "ratio"] = 1.0
    rest = shown[len(high) :]
    rows.loc[rest[: round(0.101 * len(rest))], "covered"] = 0
    table = study.gate_table(rows).set_index("gate")
    assert table.loc["price", "verdict"] == "pass" and table.loc["added", "verdict"] == "red"
    assert pilot.decisions(rows)["decision"].tolist() == ["reopen the plan"]


@pytest.mark.parametrize("cell", ["k4", "b1"])
def test_the_pilot_does_not_declare_a_cell_with_no_added_draw(cell: str) -> None:
    rows = _rows(cell, **{**GOOD[cell], "ratio": 1.0})
    assert pilot.decisions(rows)["decision"].tolist() == ["design review"]


def test_the_committed_pilot_gives_every_gate_room() -> None:
    """At the pilot's own readings the gates near their lines pass together.

    Every draw of the clipped and automatic cells was withheld.  The gates of ``d1`` and
    ``old_line`` read numbers far from their lines, and the table does not hold them.
    """
    table = pd.read_csv(Path(pilot.__file__).with_suffix(".csv"))
    assert set(table["stream"]) == {pilot.STREAM}
    read = table.set_index(["cell", "part"])
    assert set(table["cell"]) == set(study.CELLS)
    probability = 1.0
    for name, cell in study.CELLS.items():
        whole = read.loc[(name, "all")]
        assert whole["draws"] == pilot.draws(cell)
        shown = 1.0 - whole["withheld"]
        if cell.role in ("clipped", "kept", "edge"):
            probability *= _covers(cell.replicates, whole["open_coverage"], cell.floor)
        if cell.role == "clipped":
            probability *= _misses(cell.replicates, whole["bounded_coverage"])
        if cell.role in ("clipped", "auto", "derived"):
            assert shown == 0.0 or cell.role == "derived"
        if cell.role in ("kept", "edge"):
            part = read.loc[(name, "shown")]
            draws = round(shown * cell.replicates)
            loss = part["open_coverage"] - part["bounded_coverage"]
            probability *= _covers(draws, part["bounded_coverage"], cell.floor)
            probability *= _loses_little(draws, loss, 0.02)
        if cell.role == "kept":
            need = math.ceil(study.KEPT_FLOOR * cell.replicates)
            probability *= float(binom.sf(need - 1, cell.replicates, shown))
        if cell.role in ("edge", "price"):
            assert _in_the_band(cell.replicates, shown) > 0.999
        parts = {"price": ("shown", "added")}.get(cell.role, ())
        for part in ("added",) if name == "k4" else parts:
            chosen = read.loc[(name, part)]
            draws = round(chosen["draws"] / whole["draws"] * cell.replicates)
            probability *= _covers(draws, chosen["bounded_coverage"], study.PRICE_FLOOR)
    assert probability >= 0.90


# ---- the declaration ----------------------------------------------------------------------------


def test_the_record_lists_every_module_the_run_imports() -> None:
    record = declared.STUDY
    required = _required_from(record.runner_module, record.properties_module)
    assert required <= set(record.modules), sorted(required - set(record.modules))


def test_the_run_fits_every_declared_draw_once_whatever_the_shards() -> None:
    whole = properties.payloads()
    assert len(whole) == len(set(whole)) == sum(cell.replicates for cell in study.CELLS.values())
    for total in (1, 2, 5):
        parts = [properties.shard_payloads((i, total)) for i in range(1, total + 1)]
        assert sorted(key for part in parts for key in part) == sorted(whole)
        assert {key[0] for key in parts[-1]} == set(study.CELLS)
    with pytest.raises(ValueError, match="shard"):
        properties.shard_payloads((0, 2))


def test_the_run_the_smoke_and_the_pilot_draw_apart() -> None:
    """The three streams give one key three draws, and a smoke reads no declared stream."""
    assert {key[3] for key in properties.payloads()} == {declared.STREAM}
    assert {key[3] for key in properties.payloads(budget=2)} == {declared.SMOKE_STREAM}
    streams = (declared.STREAM, declared.SMOKE_STREAM, pilot.STREAM)
    assert len({study._seeds(stream, "k1", 0) for stream in streams}) == 3


def test_a_key_writes_both_arms_and_the_gates_read_them_back() -> None:
    key = next(key for key in properties.payloads(budget=1) if key[0] == "c4")
    frame = properties._draw(key)
    rows = properties._fit_key(key, frame)
    assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
    want = pd.DataFrame(study.key_records(study.CELLS["c4"], 0, declared.SMOKE_STREAM, frame))
    got = properties.fit_records(pd.DataFrame(rows))
    assert set(got.columns) == set(want.columns)
    columns = [column for column in want.columns if column != "seconds"]
    pd.testing.assert_frame_equal(got[columns], want[columns], check_dtype=False)


def _property_rows(records: pd.DataFrame) -> pd.DataFrame:
    """Rows of the gates as the property phase writes them."""
    given = {column: 0.0 for column in properties.RECORD_COLUMNS if column not in records}
    out = records.assign(**given)
    names = [declared.cell_name(*pair) for pair in zip(out["cell"], out["arm"], strict=True)]
    out = out.rename(columns={"psi": "estimate", "se": "std_error"})
    out = out.rename(columns={column: f"record_{column}" for column in properties.RECORD_COLUMNS})
    out["cell"] = names
    draws = out["replicate"].nunique()
    return out.assign(
        property=declared.FAMILY,
        role=[properties._role(name) for name in names],
        n=1_000,
        requested_replicates=draws,
        failed_replicates=0,
        rejected=1 - out["covered"],
        # The coverage is given, and the summary needs estimates that vary.
        estimate=np.random.default_rng(0).normal(size=len(out)),
    )


@pytest.mark.parametrize(
    ("cell", "change", "red"),
    [
        ("c1", {}, set()),
        ("c1", {"open": 0.92}, {"c1__open"}),
        ("c1", {"covered": 0.90}, {"c1__bounded"}),
        ("k4", {"covered": 0.90, "open": 0.90}, {"k4__open", "k4__bounded"}),
        ("b1", {"open": 0.5}, set()),
        ("b1", {"withheld": 0.95}, {"b1__bounded"}),
        # The gate ``decision`` alone is red.
        ("s1", {"reach": 0.01}, {"s1__bounded"}),
    ],
)
def test_a_red_gate_turns_its_own_property_cell_red(
    cell: str, change: dict[str, float], red: set[str]
) -> None:
    summary = properties.summarize_properties(
        _property_rows(_rows(cell, **{**GOOD[cell], **change}))
    )
    assert set(summary["cell"]) == {f"{cell}__bounded", f"{cell}__open"}
    assert set(summary.loc[~summary["passed"].astype(bool), "cell"]) == red


def test_the_added_gate_alone_turns_its_property_cell_red() -> None:
    rows = _rows("k4", covered=0.95, open=0.95, reach=0.3)
    rows.loc[rows["replicate"] >= 3_600, "ratio"] = 0.9
    gates = study.gate_table(rows)
    assert gates.loc[gates["verdict"] == "red", "gate"].tolist() == ["added"]
    assert properties.cell_verdicts(_property_rows(rows)) == {
        "k4__open": True,
        "k4__bounded": False,
    }


@pytest.mark.parametrize("lost", [None, 7])
def test_one_lost_draw_turns_both_arms_of_its_cell_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost: int | None
) -> None:
    """The driver's own property step on 1,000 given draws, with every fit kept or one lost."""
    rows = _rows("c4", 1_000, covered=0.8, open=0.97, withheld=1.0, ratio=0.5)
    rows["psi"] = np.random.default_rng(0).normal(size=len(rows))
    given = dict.fromkeys(("low", "high"), 0.0)
    records = rows.assign(n=4_000, status="given", **given).to_dict("records")

    def key_records(cell: Any, index: int, *rest: Any) -> list[dict[str, Any]]:
        if index == lost:
            raise DataError("no fit")
        return [records[index], records[index + 1_000]]

    monkeypatch.setattr(study, "key_records", key_records)

    def generate(*, n_jobs: int, budget: int | None = None) -> pd.DataFrame:
        return properties._fit([("c4", i, 1_000, "design") for i in range(1_000)], n_jobs)

    monkeypatch.setattr(properties, "generate_property_rows", generate)
    summary, files = property_smoke.run(
        properties, declared.STUDY, generate=generate, output=tmp_path
    )
    passed = dict(zip(summary["cell"], summary["passed"].astype(bool), strict=True))
    assert passed == dict.fromkeys(("c4__bounded", "c4__open"), lost is None)
    assert bool(files) == (lost is not None)
    assert set(pd.read_csv(tmp_path / "gates.csv")["verdict"]) == {"pass"}


def test_a_draw_is_that_of_its_key() -> None:
    cell = study.CELLS["k2"]
    got = properties._draw(("k2", 3, cell.replicates, declared.STREAM))
    pd.testing.assert_frame_equal(got, study.draw(cell, 3, declared.STREAM))
    for index, stream in ((0, declared.STREAM), (3, declared.SMOKE_STREAM), (3, pilot.STREAM)):
        assert not got.equals(study.draw(cell, index, stream))


def test_every_gate_belongs_to_a_positive_property_cell() -> None:
    """A gate on a diagnostic cell would be read by no accounting."""
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert set(roles) == set(declared.PROPERTY_CELLS[declared.FAMILY])
    for name in study.CELLS:
        gates = {gate["gate"] for gate in study.cell_gates(study.CELLS[name], _rows(name))}
        assert (roles[f"{name}__open"] == "positive") == ("reference" in gates)
        assert (roles[f"{name}__bounded"] == "positive") == bool(gates - {"reference"})


def test_the_primary_row_is_the_open_fit_of_a_cell_that_loses_nothing() -> None:
    frame, truth = declared.draw_scenario(declared.PRIMARY_SCENARIO, 2_000, 0)
    (row,) = declared.primary_rows(frame, truth, declared.PRIMARY_SCENARIO, 0, 7)
    assert row["truth"] == study.truth(study.CELLS["k1"]) and row["n"] == 2_000
    assert abs(row["estimate"] - row["truth"]) < 5.0 * row["std_error"]
    assert row["ci_lower"] < row["estimate"] < row["ci_upper"]


def test_every_committed_truth_is_its_law_s_own() -> None:
    """Each committed row holds the exact value of its cell's estimate, and every cell has rows."""
    rows = read_row_columns(
        declared.STUDY.artifact("property-replicates.parquet"), ("cell", "truth", "replicate")
    )
    found = rows.groupby(rows["cell"].astype(str))["truth"].agg(["min", "max", "size"])
    assert set(found.index) == set(declared.PROPERTY_CELLS[declared.FAMILY])
    for name, row in found.iterrows():
        cell = study.CELLS[str(name).rsplit("__", 1)[0]]
        assert row["size"] == cell.replicates
        assert row["min"] == pytest.approx(study.truth(cell), rel=1e-12, abs=0.0)
        assert row["max"] == pytest.approx(study.truth(cell), rel=1e-12, abs=0.0)


def test_the_page_states_the_committed_coverage_of_the_shown_intervals() -> None:
    """The table of shown intervals is typed, and no other test reads the draws it is about."""
    page = (ROOT / declared.STUDY.document).read_text(encoding="utf-8")
    found = re.findall(
        r"^\| `(\w+)`(, small reach only)? \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| "
        r"([\d.]+) \| ([\d.]+) \|$",
        page,
        re.MULTILINE,
    )
    want = [(name, "shown") for name in ("k1", "k2", "k3", "e1", "e2", "k4", "b1")]
    want += [("k4", "added"), ("b1", "added")]
    assert sorted((row[0], "added" if row[1] else "shown") for row in found) == sorted(want)
    read = pd.read_csv(declared.STUDY.artifact(declared.READINGS_ARTIFACT))
    read = read.set_index(["cell", "part"])
    for name, small, draws, share, covered, low, line, opened in found:
        row, cell = read.loc[(name, "added" if small else "shown")], study.CELLS[name]
        assert int(draws.replace(",", "")) == row["draws"]
        assert share == f"{row['draws'] / cell.replicates:.3f}"
        assert (covered, opened) == (
            f"{row['bounded_coverage']:.4f}",
            f"{row['open_coverage']:.4f}",
        )
        hits = round(row["bounded_coverage"] * row["draws"])
        assert low == f"{study.exact_interval(hits, int(row['draws']))[0]:.4f}"
        assert float(line) == (study.PRICE_FLOOR if cell.role == "price" else cell.floor)
