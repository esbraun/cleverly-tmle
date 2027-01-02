"""The sizing pilot of ``thin-node-supplement`` (X353): ``python -m`` this module, ``--output D``.

It fits each cell on a stream of its own, keeps the rows in ``D`` and writes the counts that the
design test reads to ``thin_node_supplement_pilot.csv`` beside this file.  The gates' chance to pass
at the declared size is :func:`pass_probability`, and the primary row's is
:func:`primary_probability`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binom

from tests.studies import thin_node_supplement as study

STREAM: Final = "x353-pilot"
DRAWS: Final = 2_000
TABLE: Final = Path(__file__).with_suffix(".csv")
BLOCK: Final = 25


def _block(name: str, start: int, stop: int) -> tuple[list[dict[str, Any]], list[str]]:
    cell, rows, lost = study.CELLS[name], [], []
    for index in range(start, stop):
        frame = study.draw(cell, np.random.default_rng(study.seed_of(STREAM, name, index)))
        try:
            records = study.key_records(cell, frame)
        except Exception as error:
            lost.append(f"{name} {index} {type(error).__name__}: {error}"[:160])
            continue
        rows += [{**record, "replicate": index} for record in records]
    return rows, lost


def fit(names: list[str], draws: int = DRAWS, n_jobs: int = 4) -> tuple[pd.DataFrame, list[str]]:
    """The records of ``draws`` samples of each cell, and the fits that raised."""
    blocks = [(name, i, min(i + BLOCK, draws)) for name in names for i in range(0, draws, BLOCK)]
    found = Parallel(n_jobs=n_jobs)(delayed(_block)(*block) for block in blocks)
    return (
        pd.DataFrame([row for rows, _ in found for row in rows]),
        [text for _, lost in found for text in lost],
    )


def table(rows: pd.DataFrame, draws: int = DRAWS) -> pd.DataFrame:
    """One line for each cell and arm at the cell's horizon: the counts that the gates read."""
    out = []
    for name in (name for name in study.CELLS if name in set(rows["cell"])):
        cell = study.CELLS[name]
        own = rows.loc[(rows["cell"] == name) & (rows["horizon"] == cell.horizon)]
        rule = own.loc[own["arm"] == "rule"].set_index("replicate")
        for arm in cell.arms(cell.horizon):
            frame = own.loc[own["arm"] == arm].set_index("replicate")
            measured = study._arm(rows, cell, arm)
            flagged = measured.loc[measured["flagged"] == 1]
            other = rule["covered"].reindex(flagged.index)
            error = (measured["estimate"] - measured["truth"]).to_numpy()
            std_error = measured["std_error"].to_numpy()
            ratio, upper = study.width_upper(error, std_error)
            # The primary row is read on the scale of the risk.
            level = measured["risk"].to_numpy()
            risk = level - study.truth(cell, cell.horizon)
            risk_ratio, risk_upper = study.width_upper(risk, std_error * level * (1.0 - level))
            out.append(
                {
                    "cell": name,
                    "horizon": cell.horizon,
                    "arm": arm,
                    "stream": STREAM,
                    "draws": draws,
                    "lost": draws - len(frame),
                    "shown": int(frame["withheld"].eq(0).sum()),
                    "constant": int(measured["withheld"].sum()),
                    "covered": int(measured["covered"].sum()),
                    "flagged": len(flagged),
                    "flagged_covered": int(flagged["covered"].sum()),
                    "gained": int(((other == 1) & (flagged["covered"] == 0)).sum()),
                    "forgone": int(((other == 0) & (flagged["covered"] == 1)).sum()),
                    "supported": int(frame["supported"].sum()),
                    "withheld_unseen": int(frame["unseen_status"].sum()),
                    "status_moved": int(frame["status_moved"].sum()),
                    "bias_sd": round(float(error.mean() / error.std(ddof=1)), 4),
                    "se_ratio": round(ratio, 4),
                    # The upper end is the ratio times exp(z s / sqrt(draws)).
                    "se_ratio_spread": round(
                        float(np.log(upper / ratio) * np.sqrt(len(measured)) / 2.5758293), 4
                    ),
                    "se_largest": round(float(std_error.max() / std_error.mean()), 4),
                    "risk_bias_sd": round(float(risk.mean() / risk.std(ddof=1)), 4),
                    "risk_se_ratio": round(risk_ratio, 4),
                    "risk_se_ratio_spread": round(
                        float(np.log(risk_upper / risk_ratio) * np.sqrt(len(measured)) / 2.5758293),
                        4,
                    ),
                }
            )
    return pd.DataFrame(out)


def _drawn(
    rng: np.random.Generator, hits: Any, trials: Any, draws: Any, studies: int
) -> np.ndarray:
    """Counts of ``studies`` studies, whose share is drawn from its posterior given the pilot."""
    return np.asarray(rng.binomial(draws, rng.beta(hits + 0.5, trials - hits + 0.5, studies)))


def pass_probability(
    line: dict[str, pd.Series],
    cell: study.Cell,
    *,
    failure_bound: float,
    studies: int = 50_000,
    seed: int = 353,
) -> dict[str, float]:
    """The chance of each gate, and of all, at the declared draws and the pilot's own readings.

    A simulated study draws its lost fits first, then its flagged samples among the fits that are
    left, then the rule's coverage of them, and last each other arm's coverage among the samples
    that the rule covers and among those that it misses.  So the arms are paired as in the study, and
    a lost fit counts against every gate, as :func:`tests.studies.thin_node_supplement.read_gate`
    has it.  Each share is drawn first from its posterior given the pilot, so the pilot's own error
    is in the chance.

    The ``status`` gate has no chance of its own: the rule and its reading agree on every draw or
    the package has a defect.  The key is there when the pilot moved none.
    """
    rng = np.random.default_rng(seed)
    rule, n = line["rule"], cell.replicates
    lost = _drawn(rng, rule["lost"], rule["draws"], n, studies)
    fitted = rule["draws"] - rule["lost"]
    flagged = _drawn(rng, rule["flagged"], fitted, n - lost, studies)
    covered = _drawn(rng, rule["flagged_covered"], rule["flagged"], flagged, studies)
    counted = flagged + lost
    tail = (1.0 - study.LEVEL) / 2.0
    passed = {"lost fits": lost <= failure_bound * n}
    for gate, arm in study.gates_of(cell):
        own, key = line[arm], f"{gate} {arm}"
        gained = _drawn(rng, own["gained"], rule["flagged_covered"], covered, studies)
        missed = rule["flagged"] - rule["flagged_covered"]
        forgone = _drawn(rng, own["forgone"], missed, flagged - covered, studies)
        if gate == "coverage":
            # The lower end reaches the line when this tail is at most its level.
            passed[key] = binom.sf(covered - 1, counted, study.COVERAGE_FLOOR) <= tail
        elif gate == "control":
            hits = covered - gained + forgone + lost
            passed[key] = binom.cdf(hits, counted, study.CONTROL_CEILING) < tail
        elif gate == "gain":
            worse = forgone + lost
            passed[key] = binom.sf(gained - 1, gained + worse, 0.5) < study.GAIN_LEVEL
        elif gate == "width":
            # A lost fit is read with the largest standard error of the study.
            spread = own["se_ratio_spread"]
            measured = own["shown"] + own.get("constant", 0)
            kept = (n - lost) * measured / fitted
            centre = np.log(own["se_ratio"]) + rng.normal(0, spread / np.sqrt(measured), studies)
            read = centre + rng.normal(0, 1, studies) * spread / np.sqrt(kept)
            read += np.log1p(lost / kept * (own["se_largest"] - 1.0))
            passed[key] = read + 2.5758293 * spread / np.sqrt(kept) < np.log(study.WIDTH_CEILING)
        elif own["status_moved"] == 0:
            passed[key] = np.ones(studies, dtype=bool)
        else:
            passed[key] = np.zeros(studies, dtype=bool)
    out = {key: float(np.mean(value)) for key, value in passed.items()}
    out["all"] = float(np.logical_and.reduce(list(passed.values())).mean())
    return out


def primary_probability(
    line: pd.Series,
    draws: int,
    margins: Any,
    failure_bound: float,
    *,
    studies: int = 50_000,
    seed: int = 354,
) -> float:
    """The chance that the primary row passes: its lost fits and its three truth tests.

    The row is on the scale of the risk.  A constant level keeps its spread and misses.
    Other refusals count against the failure bound.
    """
    rng = np.random.default_rng(seed)
    measured = line["shown"] + line.get("constant", 0)
    gone = line["draws"] - measured
    lost = _drawn(rng, gone, line["draws"], draws, studies)
    covered = _drawn(rng, line["covered"], measured, draws - lost, studies)
    tail = (1.0 - study.LEVEL) / 2.0
    ok = lost <= failure_bound * draws
    ok &= binom.sf(covered - 1, draws, margins.coverage_floor) <= tail
    pilot, run = 1.0 / np.sqrt(measured), 1.0 / np.sqrt(draws)
    bias = line["risk_bias_sd"] + rng.normal(0, 1, studies) * np.hypot(pilot, run)
    ok &= np.abs(bias) + 2.5758293 * run < margins.standardized_bias
    spread = line["risk_se_ratio_spread"]
    ratio = np.log(line["risk_se_ratio"]) + rng.normal(0, spread, studies) * np.hypot(pilot, run)
    low, high = np.log(margins.se_ratio_sanity)
    room = 2.5758293 * spread * run
    ok &= (ratio - room > low) & (ratio + room < high)
    return float(ok.mean())


def lines(pilot: pd.DataFrame, name: str) -> dict[str, pd.Series]:
    """The pilot's lines of one cell by arm."""
    return {str(row["arm"]): row for _, row in pilot.loc[pilot["cell"] == name].iterrows()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--cells", nargs="*", default=list(study.CELLS))
    given = parser.parse_args()
    given.output.mkdir(parents=True, exist_ok=True)
    for name in given.cells:
        path = given.output / f"{name}.parquet"
        if path.exists():
            continue
        rows, lost = fit([name], given.draws, given.jobs)
        (given.output / f"{name}.lost.txt").write_text("\n".join(lost), encoding="utf-8")
        rows.to_parquet(path)
        print(name, len(lost), "lost", flush=True)
    rows = pd.concat([pd.read_parquet(given.output / f"{name}.parquet") for name in given.cells])
    pilot = table(rows, given.draws)
    pilot.to_csv(TABLE, index=False, lineterminator="\n")
    print(pilot.to_string())
    gated = [name for name in given.cells if study.CELLS[name].role == "gated"]
    chances = {
        n: pass_probability(lines(pilot, n), study.CELLS[n], failure_bound=0.01) for n in gated
    }
    for name, chance in chances.items():
        print(name, {key: round(value, 3) for key, value in chance.items()})
    print("study", round(float(np.prod([chance["all"] for chance in chances.values()])), 3))


if __name__ == "__main__":
    main()
