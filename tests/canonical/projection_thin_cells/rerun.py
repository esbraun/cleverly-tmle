"""Targeted rerun of the four-visit hazard cells of ``projection-thin-cells`` (X343).

The rule of X343 withholds an interval that rows of one outcome value decide. It hides some intervals of
``rows_hazard`` and ``rows_competing``, whose committed run shows them all, so that run is not true of
the code that ships. No other cell loses an interval, and no estimate, standard error or reference moves.
This module fits every primary and property key of :data:`SELECTED` again on its declared seeds and carries
the committed rows of every other cell. The design, the sizes, the gates and the seeds are unchanged.

**Red reading,** declared before the run. The ``withheld`` gate of both cells is expected red: the rule hides about
a tenth of the intervals of ``a_V`` and of the two causes, above the gate's 1%. The study is therefore published under
the ``reporting`` policy, with an owner row for the two cells. Any other new red gate is a finding.

``--shard i/k --output DIR`` fits one part and ``--merge D1 ... Dk --output DIR`` joins them, as the study's
``regenerate`` does. The merge refuses unless

* the committed run is the one of :data:`BASELINE`;
* each fit that the rule does not withhold equals its committed rows (:func:`replay`), and each other one took
  more attempts, all of them withheld;
* the first :data:`WITNESSES` replicates of every carried cell, fitted again, equal their committed rows.

The manifest's ``configuration.targeted_rerun`` names the baseline, the selection and the replay. A critical value
comes from :func:`cleverly.utils.quantiles.beta_quantile` since the committed run, which moves a width and a p-value
by up to 3e-6, so those two columns have their own tolerance.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tests.canonical.primary_shards import PrimaryShards
from tests.canonical.projection_thin_cells.regenerate import refuse_undeclared
from tests.parallel import STUDY_JOBS
from tests.studies import projection_thin_cells as study
from tests.studies import projection_thin_cells_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.manifest import read_rows

HERE: Final[Path] = Path(__file__).resolve().parent
SELECTED: Final[tuple[str, ...]] = ("rows_hazard", "rows_competing")
CARRIED: Final[tuple[str, ...]] = tuple(name for name in study.CELLS if name not in SELECTED)
#: The commit of the committed run, and the sha256 of its manifest.
BASELINE: Final[tuple[str, str]] = (
    "b52684770e05a4dc46463a07e1ce6e5640b2727c",
    "2118a52d7ca15d884ddecdd9a0e223aabf1867d68280740000804f7625b651b4",
)
WITNESSES: Final[int] = 5
#: The largest difference of a replayed number, relative to the larger of 1 and the committed one.
TOLERANCE: Final[float] = 1e-9
QUANTILE_TOLERANCE: Final[float] = 1e-5
FROM_QUANTILE: Final[frozenset[str]] = frozenset({"width", "pvalue", "ci_lower", "ci_upper"})
_ATTEMPTS: Final[tuple[str, ...]] = ("fit_attempts", "lost_withheld")


class ReplayMiss(RuntimeError):
    """A refit that does not reproduce the committed run, which then needs a complete rerun."""


def baseline() -> dict[str, Any]:
    """The committed manifest, refused when it is not the one of :data:`BASELINE`."""
    raw = (HERE / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    found = (
        manifest["generated_with"]["subject"]["cleverly_commit"],
        hashlib.sha256(raw).hexdigest(),
    )
    if found != BASELINE:
        raise SystemExit(f"refused: the committed run is {found}, not the baseline {BASELINE}")
    return dict(manifest)


def _differ(name: str, new: pd.Series, old: pd.Series) -> np.ndarray:
    if not pd.api.types.is_float_dtype(old):
        return (new != old).to_numpy()
    a, b = new.to_numpy(float), old.to_numpy(float)
    limit = QUANTILE_TOLERANCE if name in FROM_QUANTILE else TOLERANCE
    near = np.abs(a - b) <= limit * np.maximum(1.0, np.abs(b))
    return ~(near | (a == b) | (np.isnan(a) & np.isnan(b)))


def replay(new: pd.DataFrame, old: pd.DataFrame, index: list[str]) -> dict[str, int]:
    """Hold refitted rows to the committed ones, and count the rows that the rule moved.

    Property rows carry their attempts, so a moved row is one with more of them, and the added ones must all be
    withheld. Primary rows do not, so there every row that differs counts as moved.

    Raises
    ------
    ReplayMiss
        When the keys differ, or a row differs that the rule did not move.
    """
    new, old = (frame.set_index(index).sort_index() for frame in (new, old))
    if not new.index.equals(old.index) or list(new) != list(old):
        raise ReplayMiss("the refit and the committed run have different keys or columns")
    differs = {name: _differ(name, new[name], old[name]) for name in new}
    wrong = np.logical_or.reduce(list(differs.values()))
    if "fit_attempts" not in new:
        return {"rows": len(new), "moved": int(wrong.sum())}
    more = (new["fit_attempts"] - old["fit_attempts"]).to_numpy()
    lost = (new["lost_withheld"] - old["lost_withheld"]).to_numpy()
    missed = np.where(more > 0, lost != more, wrong)
    if missed.any():
        at = int(np.flatnonzero(missed)[0])
        fields = [name for name, found in differs.items() if found[at]]
        raise ReplayMiss(f"{int(missed.sum())} rows, the first {new.index[at]} in {fields}")
    return {"rows": len(new), "moved": int((more > 0).sum())}


def _fit_set(cells: pd.Series) -> pd.Series:
    return cells.str.split("__", n=1).str[0]


def joined(new: pd.DataFrame, old: pd.DataFrame, names: pd.Series, order: Any) -> pd.DataFrame:
    """The new rows of :data:`SELECTED` and the committed ones of every other set, in the declared order.

    ``names`` is the fit set of each committed row.
    """
    own = _fit_set(new["cell"]) if "cell" in new else new["scenario"]
    parts = [
        new[(own == name).to_numpy()] if name in SELECTED else old[(names == name).to_numpy()]
        for name in order
    ]
    return pd.concat(parts, ignore_index=True)


class Rerun:
    """The study and its property module as the shared driver reads them, on the selected keys."""

    def __init__(self) -> None:
        self.record: dict[str, Any] = {
            "reason": "X343 withholds intervals of these cells that the committed run shows",
            "baseline": {"commit": BASELINE[0], "manifest_sha256": BASELINE[1]},
            "selected": list(SELECTED),
            "carried": list(CARRIED),
            "tolerance": {"quantile_columns": QUANTILE_TOLERANCE, "other_columns": TOLERANCE},
        }
        self.study = SimpleNamespace(
            **vars(study)
            | {
                "shard_keys": functools.partial(study.shard_keys, scenarios=SELECTED),
                "draw_and_fit": self.draw_and_fit,
                "STUDY": dataclasses.replace(study.STUDY, publication_policy="reporting"),
                "CONFIGURATION": {**study.CONFIGURATION, "targeted_rerun": self.record},
            }
        )
        self.properties = SimpleNamespace(
            **vars(properties)
            | {
                "shard_checkpoints": functools.partial(
                    properties.shard_checkpoints, cells=SELECTED
                ),
                "fit_shard": functools.partial(properties.fit_shard, cells=SELECTED),
                "generate_property_artifacts": self.generate_property_artifacts,
            }
        )

    def draw_and_fit(
        self,
        *,
        replicates: int,
        n: int,
        n_jobs: int = STUDY_JOBS,
        shard: tuple[int, int] | None = None,
    ) -> replication.PhaseResult:
        """The selected primary fits; without a shard, joined to the carried rows."""
        result = study.draw_and_fit(
            replicates=replicates, n=n, n_jobs=n_jobs, shard=shard, scenarios=SELECTED
        )
        if shard is not None:
            return result
        if result.failures is not None:
            raise ReplayMiss("a primary fit failed, and none did in the committed run")
        self.record["baseline"]["artifacts_sha256"] = baseline()["sha256"]
        old = read_rows(HERE / "replicates.parquet")
        chosen = old[old["scenario"].isin(SELECTED)]
        index = ["scenario", "replicate", "estimand"]
        self.record["primary_replay"] = replay(result.rows, chosen[list(result.rows)], index)
        rows = joined(result.rows, old, old["scenario"], study.SCENARIOS)
        return replication.PhaseResult(rows=rows)

    def generate_property_artifacts(
        self, *, n_jobs: int = STUDY_JOBS, budget: int | None = None
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Every property row and its tables, after both replays."""
        new = properties._rows(properties.payloads(budget, SELECTED), n_jobs)
        old = read_rows(HERE / "property-replicates.parquet")
        names = _fit_set(old["cell"])
        index = ["cell", "replicate"]
        self.record["replay"] = replay(new, old[names.isin(SELECTED).to_numpy()], index)
        keys = [
            (name, replicate, study.CELLS[name].kept, study.PROPERTY_SEED)
            for name in CARRIED
            for replicate in range(WITNESSES)
        ]
        fits = Parallel(n_jobs)(delayed(properties._fit)(key, None) for key in keys)
        witnesses = pd.DataFrame([row for rows in fits for row in rows])[list(properties.COLUMNS)]
        early = names.isin(CARRIED).to_numpy() & (old["replicate"] < WITNESSES).to_numpy()
        held = replay(witnesses, old[early], index)
        if held["moved"]:
            raise ReplayMiss(f"the rule moved {held['moved']} rows of the carried cells")
        self.record["carried_replay"] = held
        rows = joined(new, old, names, study.CELLS)
        return rows, properties.tables(rows)


def shards() -> PrimaryShards:
    """The sharded run of the selected keys, which publishes the whole study."""
    rerun = Rerun()
    return PrimaryShards(rerun.study, rerun.properties, HERE, refuse_undeclared)  # type: ignore[arg-type]


if __name__ == "__main__":
    baseline()
    shards().main(sys.argv[1:])
