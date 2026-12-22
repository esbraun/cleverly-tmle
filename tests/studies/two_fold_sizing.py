r"""The chances the two-fold study's declaration states (:mod:`tests.studies.two_fold`).

``python -m tests.studies.two_fold_sizing --output FILE [--simulations S] [--jobs J]``

Each cell's whole reading (both looks, every gate at two and five folds, the clause, the
calibration, the withheld share and the fold ordering) is simulated by drawing its samples from
the pilot's draws of that cell: 300 draws a cell, and 1,000 for the cells on law S, which the pilot
did not run.  ``tests/canonical/two_fold/pilot/readings.parquet`` holds them.  None is a gated draw.

A **scenario** changes the pilot's draws before they are drawn from (:func:`population`).
``right`` is a method that is right at every fold count: ten-fold errors with mean 0 and an SE
ratio of 1, no shift, and a true excess that the scenario names.  ``pilot`` keeps the pilot's own
values.  Resampling 300 draws cannot show tails rarer than about 1 in 300, so the blow-up gate's
chance rests on its exact test, not on this simulation.

The bootstrap's resamples are replaced by draws from their normal limit
(:func:`~tests.studies.two_fold.gaussian`); the design test checks both samplers against each other.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import two_fold as study
from tests.studies import two_fold_laws as laws

ARTIFACTS = Path(__file__).resolve().parents[1] / "canonical" / "two_fold"
PILOT = ARTIFACTS / "pilot" / "readings.parquet"
#: The true excesses of the ``right`` scenarios.
TARGETS = (0.0, 0.01, 0.02, 0.04, 0.08)
#: The least chance that every gated cell and every control returns what a right method should.
FAMILY_FLOOR = 0.90
SIZING_SEED = 2026122205
RESAMPLES = 8_000


@functools.cache
def _pilot_rows() -> pd.DataFrame:
    return pd.read_parquet(PILOT)


@functools.cache
def pilot(cell: str) -> study.Draws:
    """The pilot's draws of ``cell``."""
    rows = _pilot_rows()
    return study.from_rows(rows[rows["cell"] == cell], list(laws.truths(laws.CELLS[cell])))


def population(draws: study.Draws, excess: float | None) -> study.Draws:
    """The pilot's draws moved to a scenario; ``excess=None`` keeps them.

    Every error is recentred at its fold count's mean.  Each estimand's standard errors are
    rescaled so that the ten-fold SE ratio is 1, then the two-fold and five-fold errors are
    rescaled so that their excess is ``excess`` on these draws.  Each interval keeps its own
    critical value.
    """
    if excess is None:
        return draws
    psi: dict[int, np.ndarray] = {}
    se: dict[int, np.ndarray] = {}
    covered: dict[int, np.ndarray] = {}
    base = draws.psi[10] - draws.truth
    spread = np.nanstd(base, axis=(0, 1))
    scale = spread / np.nanmean(draws.se[10], axis=(0, 1))
    variance = None
    for folds in (10, 5, 2):
        error = draws.psi[folds] - draws.truth
        error = np.where(np.isfinite(draws.se[folds]), error, np.nan)
        wide = draws.se[folds] * scale
        z = error / wide
        error = error - np.nanmean(z, axis=(0, 1)) / np.nanmean(1.0 / wide, axis=(0, 1))
        z = error / wide
        second = np.nanmean(np.nanmean(z**2, axis=1), axis=0)
        found = second - np.nanmean(np.nanmean(z, axis=1), axis=0) ** 2
        if variance is None:
            variance = found
        else:
            error = error * np.sqrt(variance * (1.0 + excess) / found)
        psi[folds] = draws.truth + error
        se[folds] = wide
        covered[folds] = np.where(np.isfinite(wide), np.abs(error / wide) <= 1.959964, np.nan)
    return study.Draws(draws.truth, psi, se, covered)


def calibrated(draws: study.Draws) -> study.Draws:
    """The pilot's draws with a calibrated interval at every fold count.

    At each fold count the standard errors are rescaled to an SE ratio of 1, and an interval covers
    when ``|z|`` is at most its own 95% quantile, so coverage is 0.95.  Only the calibration
    readings of a ``right`` scenario read it: a gate's scenario fixes the variance of ``z``, which
    a heavy-tailed standard error moves apart from the SE ratio.
    """
    se: dict[int, np.ndarray] = {}
    covered: dict[int, np.ndarray] = {}
    for folds, psi in draws.psi.items():
        error = np.where(np.isfinite(draws.se[folds]), psi - draws.truth, np.nan)
        ratio = np.nanstd(error, axis=(0, 1)) / np.nanmean(draws.se[folds], axis=(0, 1))
        se[folds] = draws.se[folds] * ratio
        size = np.abs(error / se[folds])
        inside = size <= np.nanquantile(size, 0.95, axis=(0, 1))
        covered[folds] = np.where(np.isfinite(size), inside, np.nan)
    return study.Draws(draws.truth, draws.psi, se, covered)


def _recount(draws: study.Draws, counts: np.ndarray) -> study.Draws:
    return study.Draws(draws.truth, draws.psi, draws.se, draws.covered, counts)


def simulate_cell(
    cell: str,
    source: study.Draws,
    looks: tuple[int, int],
    seed: list[int],
    *,
    stop_two_folds: bool = False,
    intervals: study.Draws | None = None,
) -> tuple[study.CellState, int, int]:
    """One simulated run of a cell: its state, its two-fold draws and its ten- and five-fold draws.

    ``intervals`` replaces ``source`` for the calibration readings (:func:`calibrated`).

    ``stop_two_folds`` applies the run order's rule for an estimator already on ``k_defect``: two
    folds stop at the first look, and ten and five folds go on until five folds has a verdict.
    """
    rng = np.random.default_rng(seed)
    atoms = len(source.psi[10])
    options: dict[str, Any] = {"sampler": study.gaussian, "resamples": RESAMPLES}
    first_counts = rng.multinomial(looks[0], np.full(atoms, 1.0 / atoms))
    drawn = _recount(source, first_counts)
    look = study.read_look(drawn, study.LEVELS[0], [*seed, 1], **options)
    last = drawn
    two_fold_draws = looks[0]
    if not study.settled(look, folds=(5,) if stop_two_folds else (2, 5)):
        more = rng.multinomial(looks[1] - looks[0], np.full(atoms, 1.0 / atoms))
        last = _recount(source, first_counts + more)
        if stop_two_folds:
            last = last.without(2)
        else:
            two_fold_draws = looks[1]
        look = study.keep_first(look, study.read_look(last, study.LEVELS[1], [*seed, 2], **options))
    readings: list[study.Calibration] = []
    declared = cell in study.CONSERVATIVE
    folds_at: dict[int, study.Draws] = {10: last, 5: last, 2: last if 2 in last.psi else drawn}
    read_at = {
        k: d if intervals is None else _recount(intervals, d.counts) for k, d in folds_at.items()
    }
    ten = [
        study.calibration_reading(i, conservative=declared)
        for i in study.calibration(read_at[10], 10, [*seed, 3], **options)
    ]
    readings += ten
    for folds in (5, 2):
        found = study.calibration(read_at[folds], folds, [*seed, 3], **options)
        readings += [
            study.calibration_reading(i, conservative=declared, ten_folds=t)
            for i, t in zip(found, ten, strict=True)
        ]
    state = study.CellState(
        look.gates,
        look.clause,
        frozenset(k for k, d in folds_at.items() if study.withheld(d, k)[1]),
        study.worst(readings),
        study.ordering_rejects(last, [*seed, 4], **options),
    )
    return state, two_fold_draws, last.size


def _simulate_estimator(task: tuple[str, int, int, dict[str, tuple[int, int]]]) -> dict[str, Any]:
    """One estimator in one scenario: outcomes, cell passes and draws used."""
    estimator, index, simulations, looks = task
    excess = None if index == len(TARGETS) else TARGETS[index]
    sources = {
        cell: population(pilot(cell), excess) for cell in (f"{estimator}:cs", f"{estimator}:ad")
    }
    intervals = {cell: None if excess is None else calibrated(pilot(cell)) for cell in sources}
    lines: Counter[str] = Counter()
    fives: Counter[str] = Counter()
    tallies: dict[str, Counter[str]] = {cell: Counter() for cell in sources}
    used: dict[str, list[int]] = {cell: [0, 0] for cell in sources}
    family = 0
    for simulation in range(simulations):
        states = []
        stop = False
        for position, (cell, source) in enumerate(sources.items()):
            key = [SIZING_SEED, laws.ESTIMATORS.index(estimator), index, simulation, position]
            state, two, ten = simulate_cell(
                cell, source, looks[cell], key, stop_two_folds=stop, intervals=intervals[cell]
            )
            states.append(state)
            tally = tallies[cell]
            for (gate, folds), verdict in state.gates.items():
                tally[f"{gate} k{folds} {verdict}"] += 1
            tally[f"calibration {state.calibration}"] += 1
            tally["reversed"] += state.reversed_folds
            clean = all(v == "pass" for k in (2, 5) for v in state.verdicts(k).values())
            tally["gates pass"] += clean
            tally["cell passes"] += clean and state.calibration == "calibrated"
            used[cell][0] += two
            used[cell][1] += ten
            stop = study.outcome(states).two_folds == "k_defect"
        found = study.outcome(states)
        lines[found.two_folds] += 1
        fives[found.five_folds] += 1
        family += (
            found.two_folds == "no_k_defect"
            and found.calibration == "calibrated"
            and (found.extends == "at_least_2")
        )
    return {
        "estimator": estimator,
        "scenario": "pilot" if excess is None else f"right, excess {excess:g}",
        "lines": {k: v / simulations for k, v in sorted(lines.items())},
        "five_folds": {k: v / simulations for k, v in sorted(fives.items())},
        "right": family / simulations,
        "cells": {
            cell: {
                **{k: v / simulations for k, v in sorted(tallies[cell].items())},
                "mean draws at two folds": used[cell][0] / simulations,
                "mean draws at ten and five folds": used[cell][1] / simulations,
            }
            for cell in sources
        },
    }


def _control_chance(task: tuple[str, int]) -> tuple[str, float]:
    """The chance that a control returns its declared verdict."""
    name, simulations = task
    control = study.CONTROLS[name]
    source = pilot(control.cell)
    pool = study.deviation_pool(source)
    index = list(study.CONTROLS).index(name)
    hits = 0
    for simulation in range(simulations):
        key = [SIZING_SEED, 99, index, simulation]
        rng = np.random.default_rng(key)
        rows = rng.integers(len(source.psi[10]), size=control.draws)
        parts = [
            {k: v[rows] for k, v in part.items()}
            for part in (source.psi, source.se, source.covered)
        ]
        if control.cell == "sdr:present":
            drawn = study.Draws(source.truth, *parts).without(5)
        else:
            # The two ten-fold splits are exchangeable, and 300 draws leave them unequal.
            order = np.arange(2) ^ rng.integers(2, size=(len(rows), 1))
            pair = [{10: np.take_along_axis(part[10], order[..., None], axis=1)} for part in parts]
            drawn = study.pseudo_splits(control, study.Draws(source.truth, *pair), pool, rng)
        found = study.read_control(control, drawn, key, sampler=study.gaussian, resamples=RESAMPLES)
        hits += all(v == control.expected for v in found.values())
    return name, hits / simulations


def size(
    simulations: int, jobs: int, looks: dict[str, tuple[int, int]] | None = None
) -> dict[str, Any]:
    """Every chance the declaration states."""
    looks = study.LOOKS if looks is None else looks
    tasks = [(e, i, simulations, looks) for i in range(len(TARGETS) + 1) for e in laws.ESTIMATORS]
    with ProcessPoolExecutor(jobs) as pool:
        found = list(pool.map(_simulate_estimator, tasks))
        chances = dict(
            pool.map(_control_chance, [(n, max(simulations // 4, 20)) for n in study.CONTROLS])
        )
    controls = math.prod(chances.values())
    family = {}
    for scenario in dict.fromkeys(f["scenario"] for f in found):
        estimators = math.prod(f["right"] for f in found if f["scenario"] == scenario)
        family[scenario] = {"estimators": estimators, "with_controls": estimators * controls}
    return {
        "simulations": simulations,
        "looks": {k: list(v) for k, v in looks.items()},
        "family": family,
        "controls": chances,
        "estimators": found,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "sizing.json")
    parser.add_argument("--simulations", type=int, default=1_000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.output.write_text(json.dumps(size(args.simulations, args.jobs), indent=1) + "\n")


if __name__ == "__main__":
    main()
