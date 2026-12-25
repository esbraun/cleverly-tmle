"""The design of ``cumulative-bound-omission``: its truths, its interval and its gates.

Each gate is shown a cell that passes and one that fails for the reason the gate names.  The study
itself is not run here.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import binom, norm

from cleverly.longitudinal import sequential as sequential_module
from tests.studies import _cumulative_bound_omission_law as law
from tests.studies import cumulative_bound_omission as study
from tests.studies import cumulative_bound_omission_pilot as pilot

ONE_OF_EACH = {cell.law: cell for cell in study.CELLS.values() if cell.law in law.LAWS}


@pytest.mark.parametrize("name", law.LAWS)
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
        if name != "region":
            open_ = (history["Y1"] == 0).to_numpy() if name == "hazard" else np.ones(len(did), bool)
            second = (history["A2"] == a).to_numpy() | ~open_
            keys = [*baseline, "A1", "L2", *(["Y1"] if name == "hazard" else [])]
            share = did_share(history, keys, second)
            weight = weight * np.where(second, 1.0 / np.where(share > 0.0, share, 1.0), 0.0)
        # The ratio form, so that the few bins with no follower cost little.
        mean = float(np.sum(weight * outcome) / np.sum(weight))
        spread = float(np.sqrt(np.sum((weight * (outcome - mean)) ** 2)) / np.sum(weight))
        assert abs(mean - truth[label]) < 4.0 * spread + (0.004 if name == "square" else 0.0), label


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
        "level_ratio": 1.0,
        "seconds": 0.0,
        "withheld": (u * 7919.0 % 1.0 < given.get("withheld", 0.0)).astype(int),
        "clipped": given.get("clipped", 0.0),
    }
    bounded = pd.DataFrame({**shared, "arm": "bounded", "covered": (u < covered).astype(int)})
    opened = pd.DataFrame({**shared, "arm": "open", "covered": (u < open_covered).astype(int)})
    return pd.concat([bounded, opened], ignore_index=True)


def _verdicts(cell: str, **given: Any) -> dict[str, str]:
    table = study.gate_table(_rows(cell, **given))
    return dict(zip(table["gate"], table["verdict"], strict=True))


GOOD: dict[str, dict[str, Any]] = {
    "c1": {"covered": 0.8, "withheld": 1.0, "clipped": 0.02},
    "z1": {"covered": 0.8, "withheld": 1.0, "clipped": 0.02},
    "k1": {"clipped": 0.7},
    "e1": {"withheld": 0.5},
    "a1_8k_never": {"withheld": 1.0, "ratio": 0.5},
    "d1": {"covered": 0.8, "withheld": 1.0},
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
        ("d1", {"covered": 0.95}, "derived_control"),
    ],
)
def test_each_gate_turns_red_for_the_reason_it_names(
    cell: str, change: dict[str, Any], gate: str
) -> None:
    assert _verdicts(cell, **{**GOOD[cell], **change})[gate] == "red"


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
        ("c1", {"open": 0.94}, "more rows"),
        ("k1", {"withheld": 0.5}, "design review"),
        ("k1", {"covered": 0.90}, "reopen the plan"),
        ("e1", {"withheld": 0.99}, "design review"),
    ):
        rows = _rows(cell, **{**GOOD[cell], **change})
        assert pilot.decisions(rows)["decision"].tolist() == [want], (cell, change)


def _covers(draws: int, coverage: float) -> float:
    """The probability that the lower limit of a coverage reaches the floor."""
    low, high = 0, draws
    while low < high:
        middle = (low + high) // 2
        passed = study.exact_interval(middle, draws)[0] >= study.COVERAGE_FLOOR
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


def test_the_study_passes_with_probability_at_least_nine_tenths_when_its_claim_holds() -> None:
    """Every coverage gate at once, with each reference at the floor that the pilot asks for.

    The shares and the controls sit far from their lines and take no probability.  In the edge
    cells .41 and .54 of the draws are shown, the shown intervals cover .94, and they lose .005
    to the open fit with .013 discordant pairs, as 1,128 shown probe draws did.
    """
    shown = {"k1": 0.91, "k2": 1.0, "k3": 0.95, "e1": 0.41, "e2": 0.54}
    probability = 1.0
    for cell in study.CELLS.values():
        if cell.role in ("clipped", "kept", "edge"):
            probability *= _covers(cell.replicates, pilot.REFERENCE_FLOOR)
        if cell.role in ("kept", "edge"):
            draws = round(shown[cell.name] * cell.replicates)
            probability *= _covers(draws, 0.94) * _loses_little(draws, 0.005, 0.013)
    assert probability >= 0.90
