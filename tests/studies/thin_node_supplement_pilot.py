"""The sizing pilot of ``thin-node-supplement`` (X353): ``python -m`` this module, ``--output D``.

It fits each cell on a stream of its own, keeps the rows in ``D`` and writes the counts that the
design test reads to ``thin_node_supplement_pilot.csv`` beside this file.  The gates' chance to pass
at the declared size is :func:`pass_probability`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tests.studies import thin_node_supplement as study

STREAM: Final = "x353-pilot"
DRAWS: Final = 1_000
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
            shown = frame.loc[frame["withheld"] == 0]
            flagged = shown.loc[shown["flagged"] == 1]
            other = rule["covered"].reindex(flagged.index)
            error = (shown["estimate"] - shown["truth"]).to_numpy()
            ratio, upper = study.width_upper(error, shown["std_error"].to_numpy())
            out.append(
                {
                    "cell": name,
                    "horizon": cell.horizon,
                    "arm": arm,
                    "stream": STREAM,
                    "draws": draws,
                    "lost": draws - len(frame),
                    "shown": len(shown),
                    "covered": int(shown["covered"].sum()),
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
                        float(np.log(upper / ratio) * np.sqrt(len(shown)) / 2.5758293), 4
                    ),
                }
            )
    return pd.DataFrame(out)


def pass_probability(
    line: dict[str, pd.Series], cell: study.Cell, *, studies: int = 2_000, seed: int = 353
) -> dict[str, float]:
    """The chance of each gate, and of all, at the declared draws and the pilot's own readings.

    A simulated study draws its shown and flagged samples, and their coverage in every arm, from the
    shares of the pilot.  Its shares are drawn first from their posterior given the pilot, so the
    pilot's own error is in the chance.
    """
    rng = np.random.default_rng(seed)
    rule = line["rule"]
    passed: dict[str, np.ndarray] = {}
    share = rng.beta(rule["flagged"] + 0.5, rule["draws"] - rule["flagged"] + 0.5, studies)
    flagged = rng.binomial(cell.replicates, share)

    def covering(arm: str) -> np.ndarray:
        hits, trials = line[arm]["flagged_covered"], line[arm]["flagged"]
        return rng.binomial(flagged, rng.beta(hits + 0.5, trials - hits + 0.5, studies))

    for gate, arm in study.gates_of(cell):
        own, key = line[arm], f"{gate} {arm}"
        if gate == "coverage":
            ends = [
                study.exact_interval(k, n)[0] for k, n in zip(covering(arm), flagged, strict=True)
            ]
            passed[key] = np.array(ends) >= study.COVERAGE_FLOOR
        elif gate == "control":
            ends = [
                study.exact_interval(k, n)[1] for k, n in zip(covering(arm), flagged, strict=True)
            ]
            passed[key] = np.array(ends) < study.CONTROL_CEILING
        elif gate == "gain":
            alpha = (own["gained"] + 0.5, own["forgone"] + 0.5)
            rest = own["flagged"] - own["gained"] - own["forgone"] + 0.5
            shares = rng.dirichlet((*alpha, rest), studies)
            found = [rng.multinomial(n, p) for n, p in zip(flagged, shares, strict=True)]
            passed[key] = np.array([study.gain_lower(int(g), int(w), 1) > 0 for g, w, _ in found])
        elif gate == "width":
            spread = own["se_ratio_spread"]
            centre = np.log(own["se_ratio"]) + rng.normal(
                0, spread / np.sqrt(own["shown"]), studies
            )
            shown = cell.replicates * own["shown"] / own["draws"]
            read = centre + rng.normal(0, spread / np.sqrt(shown), studies)
            passed[key] = read + 2.5758293 * spread / np.sqrt(shown) < np.log(study.WIDTH_CEILING)
    out = {key: float(value.mean()) for key, value in passed.items()}
    out["all"] = float(np.logical_and.reduce(list(passed.values())).mean()) if passed else 1.0
    return out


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
    chances = {n: pass_probability(lines(pilot, n), study.CELLS[n]) for n in given.cells}
    for name, chance in chances.items():
        print(name, {key: round(value, 3) for key, value in chance.items()})
    print("study", round(float(np.prod([chance["all"] for chance in chances.values()])), 3))


if __name__ == "__main__":
    main()
