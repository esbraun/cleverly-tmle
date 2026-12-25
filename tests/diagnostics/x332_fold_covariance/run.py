"""What the covariance between folds does to the committed learned-rule studies (X332).

``probe`` refits the first draws of every cell of a study from their declared seeds, at the
shipped code, whose standard error adds the covariance between the folds. ``forecast`` matches
them with the committed rows and reads two things:

- the estimates must be the committed ones, so the two standard errors differ by the term alone;
- ``added``, the mean of ``(new SE / old SE)^2 - 1``. Its draws are resampled over every
  committed row, and the study's own summary then judges the rows with the longer standard error.
  A row counts as covered when it was, or when the longer interval reaches its truth on the
  identity scale.

``forecast.csv`` holds one row per cell. Each cell has 40 refitted draws, except 600 at the S5 laws
of ``learned_rule_ovb_limits``, and 16 a primary and 8 a property cell of the two EP studies. A cell
with ``refitted`` 0 takes the draws of its family: the noise and shrunken controls, and the ``L``
property cells of ``learned_rule_ep_declared``, which take about 15 minutes a fit. A control whose standard error is built from the
others (``correlation_one_control``, ``|se_L - se_K|``) can move either way.

Run::

    python -m tests.diagnostics.x332_fold_covariance.run probe learned_rule_cvtmle 40 PROBES
    python -m tests.diagnostics.x332_fold_covariance.run forecast PROBES
"""

from __future__ import annotations

import collections
import importlib
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tests.studies.evidence.performance import independent_performance_tests

HERE = Path(__file__).resolve().parent
CANONICAL = HERE.parents[1] / "canonical"
Z = 1.959963984540054
SEED = 332
PRIMARY = ["scenario", "estimand"]
PROPERTY = ["property", "cell"]


def _modules(slug: str) -> tuple[Any, Any]:
    return (
        importlib.import_module(f"tests.studies.{slug}"),
        importlib.import_module(f"tests.studies.{slug}_properties"),
    )


def _refit(slug: str, key: Any) -> list[dict[str, Any]]:
    warnings.filterwarnings("ignore")
    _, properties = _modules(slug)
    if slug == "learned_rule_ep_declared":
        return properties._replicate(*key, properties._draw(*key))
    return properties._replication(key, properties._draw(key))


def probe(slug: str, draws: int, folder: Path, *, jobs: int = 4) -> None:
    """Refit the first ``draws`` committed draws of every primary and property cell."""
    study, properties = _modules(slug)
    primary = study.draw_and_fit(
        replicates=draws, n=getattr(study, "PRIMARY_N", 2_000), n_jobs=jobs
    )
    getattr(primary, "rows", primary).to_parquet(folder / f"{slug}-primary.parquet")
    if slug == "learned_rule_cvtmle_boundary":
        return
    declared = slug == "learned_rule_ep_declared"
    keys = properties.payloads() if declared else properties._payloads(study.STUDY, None)
    seen: collections.Counter[tuple[str, ...]] = collections.Counter()
    taken = []
    for key in keys:
        cells = tuple(properties._cells_of(key))
        if declared and cells[0].endswith("__L"):
            continue
        if seen[cells] < draws:
            seen[cells] += 1
            taken.append(key)
    rows = Parallel(n_jobs=jobs)(delayed(_refit)(slug, key) for key in taken)
    pd.DataFrame([row for each in rows for row in each]).to_parquet(
        folder / f"{slug}-properties.parquet"
    )


def _matched(new: pd.DataFrame, old: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    both = new.merge(old, on=[*keys, "replicate"], suffixes=("", "_old"))
    if len(both) != len(new):
        raise RuntimeError(f"{len(new) - len(both)} refitted rows have no committed row")
    both["added"] = np.nan_to_num((both["std_error"] / both["std_error_old"]) ** 2 - 1)
    both["moved"] = (both["estimate"] - both["estimate_old"]).abs()
    return both


def _longer(rows: pd.DataFrame, added: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    rows = rows.copy()
    factor = np.sqrt(1 + rng.choice(added, len(rows)))
    rows["std_error"] = rows["std_error"] * factor
    if "ci_lower" in rows:
        middle = rows["inference_estimate"]
        rows["ci_lower"] = middle - (middle - rows["ci_lower"]) * factor
        rows["ci_upper"] = middle + (rows["ci_upper"] - middle) * factor
    reaches = (rows["estimate"] - rows["truth"]).abs() <= Z * rows["std_error"]
    judged = (rows["covered"].astype(float) > 0) | reaches
    rows["covered"] = np.where(rows["covered"].isna(), rows["covered"], judged)
    rows["covered"] = rows["covered"].astype(float)
    return rows


def _phase(slug: str, phase: str, folder: Path) -> list[dict[str, Any]]:
    path = folder / f"{slug}-{phase}.parquet"
    if not path.exists():
        return []
    study, properties = _modules(slug)
    primary = phase == "primary"
    keys = PRIMARY if primary else PROPERTY
    stored = "replicates.parquet" if primary else "property-replicates.parquet"
    old = pd.read_parquet(CANONICAL / slug / stored)
    both = _matched(pd.read_parquet(path), old, keys)
    added = {key: group["added"].to_numpy() for key, group in both.groupby(keys)}
    family = {key: group["added"].to_numpy() for key, group in both.groupby(keys[0])}
    rng = np.random.default_rng(SEED)
    rows = pd.concat(
        [_longer(g, added.get(key, family[key[0]]), rng) for key, g in old.groupby(keys)]
    ).sort_index()
    rows["covered"] = rows["covered"].astype(old["covered"].dtype)
    table = "performance-tests.csv" if primary else "properties.csv"
    before = pd.read_csv(CANONICAL / slug / table).set_index(keys)
    after = (
        independent_performance_tests(rows, record=study.STUDY, n_jobs=1)
        if primary
        else properties.summarize_properties(rows)
    ).set_index(keys)
    out = []
    for key in before.index:
        mine = both[(both[keys[0]] == key[0]) & (both[keys[1]] == key[1])]
        if np.isnan(before["se_ratio"][key]):
            continue
        out.append(
            {
                "study": slug,
                "phase": phase,
                "group": key[0],
                "cell": key[1],
                "refitted": len(mine),
                "estimate_moved": mine["moved"].max(),
                "added": mine["added"].mean(),
                "se_ratio": before["se_ratio"][key],
                "se_ratio_forecast": after["se_ratio"][key],
                "coverage": before["coverage"][key],
                "coverage_forecast": after["coverage"][key],
                "passed": before["passed"][key],
                "passed_forecast": after["passed"][key],
            }
        )
    return out


def forecast(folder: Path) -> pd.DataFrame:
    """The committed and the forecast reading of every cell of every probed study."""
    slugs = sorted(path.name.removesuffix("-primary.parquet") for path in folder.glob("*-primary*"))
    each = Parallel(n_jobs=4)(
        delayed(_phase)(slug, phase, folder)
        for slug in slugs
        for phase in ("primary", "properties")
    )
    return pd.DataFrame([row for rows in each for row in rows])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "probe":
        probe(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
    else:
        table = forecast(Path(sys.argv[2]))
        table.to_csv(HERE / "forecast.csv", index=False, float_format="%.6g", lineterminator="\n")
        print(
            table[table["passed"].astype(str) != table["passed_forecast"].astype(str)].to_string()
        )
