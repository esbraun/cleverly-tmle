"""Reads ``few-cluster-point-estimands`` again on code that is later than its run (X313).

The committed run predates six changes:

- X319 and X336 correct the interval of a working-model or projection coefficient for the clusters
  that decide it, and withhold it where fewer than three do. The study counts that as a miss.
- X333 iterates the log-ratio projection to a tighter solution, which moves a few estimates.
- X332 adds the covariance between folds to a learned rule's variance.
- X337 lets targeting's outcome limit follow the observed outcomes. It moves some ``DRTMLE`` fits, and
  a ``TMLE`` fit by about 0.0001 standard errors on average.
- X343 withholds the interval of a coefficient where the rows that decide it show one outcome value.

The script screens each cell at a count from the package's entry up for a reason to believe that its
recorded pass is false on the later code. This is the bar of ``tests/canonical/recorded-before.md``.
It does not replace the study's gates.

``refit`` fits one configuration of one key on the committed seeds of the property stream. ``read``
judges each cell from its refitted draws and writes ``reading.csv``:

- With all 8,000 draws, a cell stands when the study's own summary passes its positive, and the
  control's own SE-ratio upper end is at or below the study's ceiling.
- With fewer draws, the paired change is added to the record, as method benchmarking asks of a
  probe. The committed lower coverage bound, less the net share of paired draws that lose their hit,
  must be at least the study's floor of 0.90, or the refitted draws' own lower bound must be. A
  withheld interval is a miss on both sides. ``estimates_moved`` counts the paired draws with another
  estimate. The bias is read again only at 8,000 draws.
- X343 came last and changes no estimate or standard error, so it is read apart. ``DIR/after``
  holds the first draws of each coefficient fit on the code with it. The share of them that loses
  its hit comes off the bound that the cell stands on.
- With fewer draws, the SE ratio's committed upper end is scaled by the change of the mean standard
  error and of the spread of the estimates. It must stay at or below the ceiling where the record met
  it, or the refitted draws' own upper end must.
- The IID control's paired ratio stays below the first clause's limit where the record did. This
  counts only on a law that licenses the clause for the estimate, as in the study.

``tasks`` prints one ``refit`` line for each of these fits from the package's entry up. ``read`` stops
when a fit, a cell or a draw is missing, and exits with an error when a cell does not stand. A fit
whose cell fails is refitted with more draws, up to 8,000. Start an empty ``DIR`` for each version of
the code, because ``refit`` resumes from the blocks it finds there. ``DIR/before`` may hold refits of
the same draws by the code before X337, which then replace the 100 audit draws in the pairing::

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
from joblib import Parallel, delayed
from scipy import stats

from cleverly._inference_status import CLUSTER_INTERVAL_FLOORS, POINT_ESTIMAND_FLOORS
from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_point_estimands as study
from tests.studies import few_cluster_point_estimands_pilot as pilot
from tests.studies import few_cluster_point_estimands_properties as properties

HERE = Path(__file__).resolve().parent
OPTIONS = ("msm_identity", "msm_log", "msm_logit", "projection_difference", "projection_log_ratio")
LEARNED = ("learned_rule_mean", "learned_rule_contrast_static", "learned_rule_contrast_natural")
DRTMLE = "drtmle_known"
DRAWS = 8_000
CLAUSE_ONE = 0.80
POSITIVE = f"__{floor.REFERENCE_ARM}"
CONTROL = f"__{properties.CONTROL_ARM}"
Z99 = stats.norm.ppf(0.995)


def _judged() -> dict[str, tuple[str, str, str, int]]:
    """Each coefficient, learned-rule or ``DRTMLE`` cell from the package's entry up, with its fit."""
    found = {}
    for cell in study.declared_cells().itertuples():
        fit, law, option, clusters = (
            str(cell.fit),
            str(cell.law),
            str(cell.option),
            int(cell.clusters),
        )
        family = study.PACKAGE_FAMILIES[study.family_of(fit)]
        entry = (
            CLUSTER_INTERVAL_FLOORS[family]
            if cell.kind == "ate"
            else POINT_ESTIMAND_FLOORS.get((family, str(cell.kind)), 40)
        )
        moved = option in OPTIONS or cell.kind in LEARNED or fit == DRTMLE
        if moved and clusters >= entry:
            name = study.cell_name(
                fit, option, str(cell.estimand), law, clusters, floor.REFERENCE_ARM
            )
            found[name] = (fit, law, option, clusters)
    return found


def tasks() -> list[tuple[str, str, str, int]]:
    """The fits of the cells to judge."""
    return sorted(set(_judged().values()), key=lambda t: (t[3], *t[:3]))


def refit(folder: Path, fit: str, law: str, option: str, clusters: int, draws: int) -> None:
    """The first ``draws`` committed replicates of one fit, as the study writes them."""
    if draws % study.ROW_CHUNK:  # a resumed key reads its checkpoint in whole blocks
        raise SystemExit(f"draws must be a multiple of {study.ROW_CHUNK}")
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


def _name(path: Path) -> str:
    return path.name.removesuffix(".parquet").rsplit(".", 1)[0]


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


def _covers(rows: pd.DataFrame) -> pd.Series:
    half = stats.t.ppf(0.975, rows["reference_df"]) * rows["std_error"]
    return (rows["estimate"] - rows["truth"]).abs() <= half


def _before(path: Path, key: str) -> pd.DataFrame:
    """The cell's rows on the earlier code: ``before/`` beside the refits, else the audit block."""
    earlier = path.parent / "before" / path.name
    if earlier.exists():
        rows = pd.read_parquet(earlier, filters=[("cell", "==", key + POSITIVE)])
    else:
        rows = pd.read_parquet(
            study.STUDY.artifacts / "property-audit-rows.parquet",
            filters=[("estimate_cell", "==", key)],
        )
    return rows.set_index("replicate")


def _paired(rows: pd.DataFrame, earlier: pd.DataFrame) -> tuple[dict[str, int], float, float]:
    """The refitted positive rows of a cell against the same draws on the earlier code: the counts,
    the upper 99% end of the ratio of the mean standard errors, and the ratio of the spreads of the
    estimates. A withheld interval is a miss on both sides."""
    now = rows.set_index("replicate").loc[earlier.index]
    was_shown, shown = earlier["trigger"].fillna("") == "", now["withheld"] == 0
    both = shown & was_shown
    was_hit, hit = _covers(earlier) & was_shown, _covers(now) & shown
    moved = ~np.isclose(now["estimate"], earlier["estimate"], rtol=1e-6, atol=1e-6)
    new, old = now["std_error"][both], earlier["std_error"][both]
    ratio = new.mean() / old.mean()
    upper = ratio + Z99 * (new - ratio * old).std() / np.sqrt(both.sum()) / old.mean()
    counts = {
        "paired": len(earlier),
        "estimates_moved": int(moved.sum()),
        "hits_lost": int((was_hit & ~hit).sum()),
        "hits_gained": int((~was_hit & hit).sum()),
    }
    spread = now["estimate"][both].std() / earlier["estimate"][both].std()
    return counts, float(upper), float(spread)


def _withheld_after(path: Path, rows: pd.DataFrame) -> tuple[int, int]:
    """The draws of ``DIR/after`` that hold this cell, and how many of them lose their hit there."""
    files = list((path.parent / "after").glob(f"{_name(path)}.*.parquet"))
    if len(files) != 1:
        raise SystemExit(f"{path.name}: {len(files)} files in after/")
    cell = rows["cell"].iloc[0]
    after = pd.read_parquet(files[0], filters=[("cell", "==", cell)]).set_index("replicate")
    earlier = rows.set_index("replicate").loc[after.index]
    hit = _covers(earlier) & (earlier["withheld"] == 0)
    return len(after), int((hit & ~(_covers(after) & (after["withheld"] == 0))).sum())


def _checked(rows: pd.DataFrame, draws: int, cells: set[str], audit: pd.DataFrame) -> None:
    """Refuse a file without each expected cell on each of the first ``draws`` committed draws."""
    held = rows.groupby("cell")["replicate"].agg(["size", "nunique", "min", "max"])
    wanted = cells | {cell.removesuffix(POSITIVE) + CONTROL for cell in cells}
    if missing := wanted - set(held.index):
        raise SystemExit(f"missing cells: {sorted(missing)[:3]}")
    if not (held.loc[sorted(wanted)] == [draws, draws, 0, draws - 1]).all(axis=None):
        raise SystemExit(f"{min(wanted)}: not the first {draws} draws")
    both = rows.assign(estimate_cell=rows["cell"].str.removesuffix(POSITIVE)).merge(
        audit, on=["estimate_cell", "replicate"], suffixes=("", "_audit")
    )
    same = both["n"] == both["n_audit"]
    if both.empty or not same.all() or not np.allclose(both["truth"], both["truth_audit"]):
        raise SystemExit(f"{min(wanted)}: not the committed draws")


def _read_fit(
    path: Path, committed: pd.DataFrame, licensed: set[tuple[str, str, str]]
) -> list[dict[str, object]]:
    fit, law = path.name.split("__")[:2]
    draws = int(path.name.split(".")[-2])
    rows = pd.read_parquet(path)
    rows = rows[rows["cell"].str.endswith((POSITIVE, CONTROL))].assign(requested_replicates=draws)
    judged = _judged()
    here = {cell for cell, task in judged.items() if "__".join(map(str, task)) == _name(path)}
    keys = [cell.removesuffix(POSITIVE) for cell in here]
    _checked(
        rows,
        draws,
        here,
        pd.read_parquet(
            study.STUDY.artifacts / "property-audit-rows.parquet",
            columns=["estimate_cell", "replicate", "n", "truth"],
            filters=[("estimate_cell", "in", keys)],
        ),
    )
    summary = properties.summarize_properties(rows).set_index("cell")
    out: list[dict[str, object]] = []
    for cell in sorted(here):
        key = cell.removesuffix(POSITIVE)
        was, was_control = committed.loc[cell], committed.loc[key + CONTROL]
        now, now_control = summary.loc[cell], summary.loc[key + CONTROL]
        mine = rows[rows["cell"] == cell]
        shown = mine[mine["withheld"] == 0]["std_error"]
        withheld = draws - len(shown)
        change = shown.mean() / was["mean_std_error"]
        error = shown.std() / np.sqrt(draws) / was["mean_std_error"]
        ceiling = was_control["paired_positive_se_ratio_ci_upper"]
        # The record divides by the spread of the shown estimates, which withholding changes.
        spread = mine["estimate"].std() / mine.loc[shown.index, "estimate"].std()
        paired, paired_change, moved_spread = _paired(mine, _before(path, key))
        change_upper = min(change + Z99 * error, paired_change)
        own_width = now_control["paired_positive_se_ratio_ci_upper"]
        scaled_width = ceiling * change_upper * spread / moved_spread
        width = own_width if draws == DRAWS else min(own_width, scaled_width)
        option = judged[cell][2]
        later_draws, later_lost = _withheld_after(path, mine) if option in OPTIONS else (0, 0)
        later_loss = later_lost / max(later_draws, 1)
        if draws == DRAWS:
            covers = bool(now["passed"]) and now["all_draw_ci_lower"] - later_loss >= floor.G1_FLOOR
        else:
            net_loss = max(paired["hits_lost"] - paired["hits_gained"], 0) / paired["paired"]
            lower = max(was["all_draw_ci_lower"] - net_loss, now["all_draw_ci_lower"])
            covers = lower - later_loss >= floor.G1_FLOOR
        narrow = width <= floor.CLAUSE_TWO_CEILING or ceiling > floor.CLAUSE_TWO_CEILING
        before, after = (c["paired_se_ratio_ci_upper"] for c in (was_control, now_control))
        gated = (study.family_of(fit), law, _estimand(key)) in licensed
        out.append(
            {
                "cell": key,
                "clusters": int(now["clusters"]),
                "draws": draws,
                "withheld": withheld / draws,
                "coverage": now["all_draw_coverage"],
                "committed_coverage": was["all_draw_coverage"],
                **paired,
                "x343_draws": later_draws,
                "x343_hits_lost": later_lost,
                "se_change": change,
                "own_se_ratio_upper": own_width,
                "scaled_se_ratio_upper": scaled_width,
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
    judged = _judged()
    wanted = {"__".join(map(str, fit)) for fit in judged.values()}
    if wanted - set(most):
        raise SystemExit(
            f"{len(wanted - set(most))} fits are missing: {sorted(wanted - set(most))[:5]}"
        )
    licensed = _licensed()
    parts = Parallel(n_jobs=-1)(
        delayed(_read_fit)(most[name], committed, licensed) for name in sorted(wanted)
    )
    table = pd.DataFrame([row for part in parts for row in part])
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
        failed = int((~reading["stands"]).sum())
        print(f"{len(reading)} cells, {failed} do not stand")
        raise SystemExit(failed > 0)
