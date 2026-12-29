"""Reads ``few-cluster-point-estimands`` again on code that is later than its run (X313).

The committed run predates X319 and X336, which widen the interval of a working-model or projection
coefficient and withhold it where fewer than three clusters decide the coefficient, and X332, which
adds the covariance between folds to a learned rule's variance. The study counts a withheld interval
as a miss. So this script asks whether each cell at a count from the package's entry up still passes.

``refit`` fits one configuration of one key on the committed seeds of the property stream. ``read``
judges each cell from its refitted draws and writes ``reading.csv``:

- A cell with all 8,000 draws passes when the study's own summary passes its positive.
- A cell with fewer draws passes when its committed lower coverage bound, less the 99% Jeffreys
  upper end of the withheld share, is at least the study's floor of 0.90. A wider interval gets no
  credit for the coverage it adds.
- In both, the SE ratio's upper end stays at or below the study's ceiling where the record met it,
  and the IID control's paired ratio stays below the first clause's limit where the record did. The
  second reading counts only on a law that licenses the clause for the estimate, as in the study.

``tasks`` prints one ``refit`` line for each coefficient fit from the package's entry up. A fit whose
cell fails is refitted with more draws, up to 8,000::

    python -m tests.diagnostics.x313_later_code.run tasks
    python -m tests.diagnostics.x313_later_code.run refit DIR FIT LAW OPTION CLUSTERS DRAWS
    python -m tests.diagnostics.x313_later_code.run read DIR
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cleverly._inference_status import POINT_ESTIMAND_FLOORS
from cleverly.utils.quantiles import beta_quantile
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_point_estimands as study
from tests.studies import few_cluster_point_estimands_pilot as pilot
from tests.studies import few_cluster_point_estimands_properties as properties

HERE = Path(__file__).resolve().parent
OPTIONS = ("msm_identity", "msm_log", "msm_logit", "projection_difference", "projection_log_ratio")
DRAWS = 8_000
CLAUSE_ONE = 0.80
POSITIVE = f"__{floor.REFERENCE_ARM}"
CONTROL = f"__{properties.CONTROL_ARM}"
Z99 = stats.norm.ppf(0.995)


def tasks() -> list[tuple[str, str, str, int]]:
    """Each coefficient fit with a cell at a count from the package's entry up."""
    found = set()
    for cell in study.declared_cells().itertuples():
        family = study.PACKAGE_FAMILIES[study.family_of(str(cell.fit))]
        entry = POINT_ESTIMAND_FLOORS.get((family, str(cell.kind)), 40)
        if cell.option in OPTIONS and cell.clusters >= entry:
            found.add((str(cell.fit), str(cell.law), str(cell.option), int(cell.clusters)))
    return sorted(found, key=lambda t: (t[3], *t[:3]))


def refit(folder: Path, fit: str, law: str, option: str, clusters: int, draws: int) -> None:
    """The first ``draws`` committed replicates of one fit, as the study writes them."""
    warnings.filterwarnings("ignore")
    every = study.CONFIGURATIONS
    study.CONFIGURATIONS = {fit: every[fit]}  # type: ignore[misc]
    name = f"{fit}__{law}__{option}__{clusters}"
    rows = study.key_rows(
        (law, option, clusters), stream="property", replicates=draws, checkpoint=folder / name
    )
    if rows.attrs["lost"]:
        raise SystemExit(f"{name}: {len(rows.attrs['lost'])} fits were lost; read them by hand")
    rows.attrs = {}
    rows.to_parquet(folder / f"{name}.{draws}.parquet")


def _estimand(key: str) -> str:
    """The estimate's name in ``fit-option-estimand__law__jN``."""
    return key.split("-", 2)[2].rsplit("__", 2)[0]


def _licensed() -> set[tuple[str, str, str]]:
    """Each ``(family, law, estimand)`` whose IID control the first clause gates."""
    table = pd.read_csv(
        study.STUDY.artifacts / pilot.CLAUSE_ONE, keep_default_na=False, na_values=[""]
    )
    found = pilot.clause_one_licensing(table)
    return {(family, law, name) for (family, _), pairs in found.items() for law, name in pairs}


def _read_fit(
    path: Path, committed: pd.DataFrame, licensed: set[tuple[str, str, str]]
) -> list[dict[str, object]]:
    fit, law = path.name.split("__")[:2]
    draws = int(path.name.split(".")[-2])
    rows = pd.read_parquet(path)
    rows = rows[rows["cell"].str.endswith((POSITIVE, CONTROL))].assign(requested_replicates=draws)
    summary = properties.summarize_properties(rows).set_index("cell")
    out: list[dict[str, object]] = []
    for cell in summary.index[summary.index.str.endswith(POSITIVE)]:
        key = cell.removesuffix(POSITIVE)
        was, was_control = committed.loc[cell], committed.loc[key + CONTROL]
        now, now_control = summary.loc[cell], summary.loc[key + CONTROL]
        shown = rows[(rows["cell"] == cell) & (rows["withheld"] == 0)]["std_error"]
        withheld = draws - len(shown)
        upper = float(beta_quantile(0.995, withheld + 0.5, draws - withheld + 0.5))
        change = now["mean_std_error"] / was["mean_std_error"]
        error = shown.std() / np.sqrt(draws) / was["mean_std_error"]
        ceiling = was_control["paired_positive_se_ratio_ci_upper"]
        width = min(
            now_control["paired_positive_se_ratio_ci_upper"], ceiling * (change + Z99 * error)
        )
        covers = (
            bool(now["passed"])
            if draws == DRAWS
            else was["all_draw_ci_lower"] - upper >= floor.G1_FLOOR
        )
        narrow = width <= floor.CLAUSE_TWO_CEILING or ceiling > floor.CLAUSE_TWO_CEILING
        before, after = (c["paired_se_ratio_ci_upper"] for c in (was_control, now_control))
        gated = (study.family_of(fit), law, _estimand(key)) in licensed
        out.append(
            {
                "cell": key,
                "clusters": int(now["clusters"]),
                "draws": draws,
                "withheld": withheld / draws,
                "withheld_upper": upper,
                "coverage": now["all_draw_coverage"],
                "committed_coverage": was["all_draw_coverage"],
                "se_change": change,
                "se_ratio_upper": width,
                "control_ratio_upper": after,
                "committed_control_ratio_upper": before,
                "control_gated": gated,
                "stands": bool(covers and narrow and not (gated and before < CLAUSE_ONE <= after)),
            }
        )
    return out


def read(folder: Path) -> pd.DataFrame:
    """One row per cell, from the most draws that ``folder`` holds of its fit."""
    committed = pd.read_csv(study.STUDY.artifacts / "properties.csv").set_index("cell")
    most: dict[str, Path] = {}
    for path in folder.glob("*.parquet"):
        name, draws = path.name.removesuffix(".parquet").rsplit(".", 1)
        if name not in most or int(draws) > int(most[name].name.split(".")[-2]):
            most[name] = path
    licensed = _licensed()
    rows = [row for name in sorted(most) for row in _read_fit(most[name], committed, licensed)]
    table = pd.DataFrame(rows)
    return table.sort_values("cell", ignore_index=True)


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "tasks":
        for task in tasks():
            print(*task)
    elif command == "refit":
        refit(Path(rest[0]), rest[1], rest[2], rest[3], int(rest[4]), int(rest[5]))
    else:
        reading = read(Path(rest[0]))
        reading.round(4).to_csv(HERE / "reading.csv", index=False, lineterminator="\n")
        print(len(reading), "cells;", int((~reading["stands"]).sum()), "do not stand")
