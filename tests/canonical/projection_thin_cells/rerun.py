"""Targeted rerun of the four-visit hazard cells of ``projection-thin-cells`` (X343).

The rule of X343 withholds an interval that rows of one outcome value decide. It hides some intervals of
``rows_hazard`` and ``rows_competing``, whose committed run shows them all, so that run is not true of
the code that ships. This module fits every primary and property key of :data:`SELECTED` again on its declared seeds and
carries the committed rows of every other cell. The design, the sizes, the gates and the seeds are unchanged.

``--shard i/k --output DIR`` fits one part and ``--merge D1 ... Dk --output DIR`` joins them, as the study's
``regenerate`` does. The merge refuses unless

* the committed run is the one of :data:`BASELINE`, and each of its files has the hash that its manifest names;
* each selected fit equals its committed rows, or is one that the rule moved (:func:`replay`);
* each moved primary fit, and the first :data:`REPLAYED` moved property fits of each cell, are fitted again twice. With
  the rule on they equal the rows of the shards, and with the rule off the committed ones, so nothing but the rule moved
  them (:func:`confirmed`). The moved property fits after those are not fitted again. A selected cell in which the rule
  moved nothing is refused;
* no kept sample of a carried cell with a discrete outcome has a set of deciding rows with one outcome value
  (:func:`silent_samples`). The outcomes of the other carried cells are continuous, and the rule reads nothing there;
* the first :data:`WITNESSES` replicates of every carried cell, fitted again, equal their committed rows;
* the joined rows of the carried cells are the committed ones.

``configuration.targeted_rerun`` of the manifest records the baseline, the selection and each check. X327 counts the rows
behind a Student t without curve values of rounding size, which moves an interval of a carried cell by up to 1e-5
(``tests/canonical/recorded-before.md``). The witnesses of the carried cells therefore allow that in the columns that
come from the limits. The selected cells have the plain interval and allow none.

**Red reading,** declared before the run. The ``withheld`` gate of both cells is expected red: the rule hides about
a tenth of the intervals of a coefficient, above the gate's 1%. The shown fits are then the ones with more events, so the
interval can run wide in them. Red gates on that side are possible in ``rows_competing``, and saved draws put the SE ratio of
``a_V_2`` near 1.12 and that of ``a_V_1`` near 1.07, where the band ends. The study is published under the ``reporting``
policy, with an owner row for the two cells. A red gate on the other side, or in any other cell, is a finding and is
diagnosed first.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cleverly.inference import _projection_leverage as leverage
from tests.canonical.primary_shards import PrimaryShards
from tests.canonical.projection_thin_cells.regenerate import refuse_undeclared
from tests.parallel import STUDY_JOBS
from tests.studies import projection_thin_cells as study
from tests.studies import projection_thin_cells_law as laws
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
#: The moved property fits of each selected cell that are fitted again.
REPLAYED: Final[int] = 2_000
#: The carried cells whose outcome is no continuous variable, which the rule can reach.
DISCRETE: Final[tuple[str, ...]] = tuple(
    name
    for name in CARRIED
    if study.CELLS[name].law.binary or study.CELLS[name].law.family == "hazard"
)
#: The replicates of one audited block.
_BLOCK: Final[int] = 2_500
#: The largest difference of a replayed number, relative to the larger of 1 and the committed one.
TOLERANCE: Final[float] = 1e-9
LIMITS_TOLERANCE: Final[float] = 1e-5
FROM_LIMITS: Final[frozenset[str]] = frozenset({"width", "pvalue", "ci_lower", "ci_upper"})


class ReplayMiss(RuntimeError):
    """A refit that does not reproduce the committed run, which then needs a complete rerun."""


def baseline() -> dict[str, Any]:
    """The committed manifest, refused when it or a file it names is not the one of :data:`BASELINE`."""
    raw = (HERE / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    found = (
        manifest["generated_with"]["subject"]["cleverly_commit"],
        hashlib.sha256(raw).hexdigest(),
    )
    if found != BASELINE:
        raise SystemExit(f"refused: the committed run is {found}, not the baseline {BASELINE}")
    changed = [
        name
        for name, digest in manifest["sha256"].items()
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest
    ]
    if changed:
        raise SystemExit(f"refused: {changed} are not the files of the baseline run")
    return dict(manifest)


def digest(rows: pd.DataFrame) -> str:
    """A hash of the rows, their order and their columns."""
    values = pd.util.hash_pandas_object(rows, index=False).to_numpy()
    return hashlib.sha256(",".join(rows).encode() + values.tobytes()).hexdigest()


def _differ(new: pd.Series, old: pd.Series, limit: float) -> np.ndarray:
    if not pd.api.types.is_float_dtype(old):
        return (new != old).to_numpy()
    a, b = new.to_numpy(float), old.to_numpy(float)
    near = np.abs(a - b) <= limit * np.maximum(1.0, np.abs(b))
    return ~(near | (a == b) | (np.isnan(a) & np.isnan(b)))


def replay(
    new: pd.DataFrame,
    old: pd.DataFrame,
    index: list[str],
    *,
    moves: bool,
    limits: float = TOLERANCE,
) -> list[int]:
    """Hold refitted rows to the committed ones, and return the replicates that the rule may have moved.

    With ``moves``, a property row may differ when it took more attempts than the committed one and the added ones were all
    withheld. Primary rows carry no attempts, so any that differs is returned, and :func:`confirmed` decides.

    Parameters
    ----------
    new, old : pandas.DataFrame
        The rows of one fit set.
    index : list of str
        The columns that name a row.
    moves : bool
        Whether the rule may move a row.
    limits : float
        The tolerance of the columns that come from the limits of an interval.

    Raises
    ------
    ReplayMiss
        When the keys differ, or a row differs that may not.
    """
    new, old = (frame.set_index(index).sort_index() for frame in (new, old))
    if not new.index.equals(old.index) or list(new) != list(old):
        raise ReplayMiss("the refit and the committed run have different keys or columns")
    differs = {
        name: _differ(new[name], old[name], limits if name in FROM_LIMITS else TOLERANCE)
        for name in new
    }
    wrong = np.logical_or.reduce(list(differs.values()))
    moved = wrong if moves else np.zeros(len(new), dtype=bool)
    if moves and "fit_attempts" in new:
        more = (new["fit_attempts"] - old["fit_attempts"]).to_numpy()
        moved = (more > 0) & (more == (new["lost_withheld"] - old["lost_withheld"]).to_numpy())
    missed = wrong & ~moved
    if missed.any():
        at = int(np.flatnonzero(missed)[0])
        fields = [name for name, found in differs.items() if found[at]]
        raise ReplayMiss(f"{int(missed.sum())} rows, the first {new.index[at]} in {fields}")
    return sorted(set(new.index.get_level_values("replicate")[moved].tolist()))


def _without_rule(
    fit: Callable[..., list[dict[str, Any]]], *arguments: Any
) -> list[dict[str, Any]]:
    """The rows of one fit on the code that ships, with the cut of the rule out of reach."""
    cut = leverage.WITHHELD_SHARE
    leverage.WITHHELD_SHARE = math.inf
    try:
        return fit(*arguments)
    finally:
        leverage.WITHHELD_SHARE = cut


def _with_rule(fit: Callable[..., list[dict[str, Any]]], *arguments: Any) -> list[dict[str, Any]]:
    return fit(*arguments)


def _acted(name: str, moved: list[int], keys: int) -> None:
    """Refuse a cell in which the rule moved nothing.  A smoke run has too few keys to tell."""
    if not moved and keys >= 1_000:
        raise ReplayMiss(f"the rule moved no fit of {name}, so the shards did not run it")


def confirmed(
    fits: list[tuple[Any, ...]],
    new: pd.DataFrame,
    old: pd.DataFrame,
    index: list[str],
    n_jobs: int,
) -> int:
    """Hold moved fits, fitted again, to both runs, and count them.

    With the rule on they equal ``new``, the rows that the rerun publishes. With it off they equal
    ``old``, the committed ones.
    """
    if not fits:
        return 0
    for call, rows in ((_with_rule, new), (_without_rule, old)):
        found = Parallel(n_jobs)(delayed(call)(*fit) for fit in fits)
        again = pd.DataFrame([row for part in found for row in part])[list(old)]
        own = rows.loc[rows["replicate"].isin(again["replicate"]), list(old)]
        replay(again, own, index, moves=False)
    return len(fits)


def _values_vary(law: laws.Law, frame: pd.DataFrame) -> bool:
    """Whether each set of thin rows that can decide a coefficient has more than one outcome value."""
    thin, arm = frame["V"].to_numpy() == 1.0, frame["A"].to_numpy()
    if law.family != "hazard":
        y = frame["Y"].to_numpy()
        return all(np.ptp(y[thin & (arm == a)]) > 0 for a in (0, 1))
    time, event = frame["time"].to_numpy(), frame["event"].to_numpy() == 1
    # The basis has a group on each side, so the rows outside the thin ones count as well.
    return all(
        np.ptp(1 * (event & (time == visit))[(thin == side) & (arm == a) & (time >= visit)]) > 0
        for side in (True, False)
        for a in (0, 1)
        for visit in range(1, laws.VISITS + 1)
    )


def _audited(name: str, kept: list[tuple[int, int]]) -> int:
    law = study.CELLS[name].law
    return sum(
        not _values_vary(law, laws.draw(law, study.sample_rng(name, replicate, attempts - 1)))
        for replicate, attempts in kept
    )


def silent_samples(old: pd.DataFrame, names: pd.Series, n_jobs: int) -> dict[str, dict[str, int]]:
    """The kept samples of the discrete carried cells, and those with a silent set of deciding rows."""
    out = {}
    for name in DISCRETE:
        own = old.loc[(names == name).to_numpy(), ["replicate", "fit_attempts"]].drop_duplicates()
        kept = list(own.itertuples(index=False, name=None))
        blocks = [kept[at : at + _BLOCK] for at in range(0, len(kept), _BLOCK)]
        found = Parallel(n_jobs)(delayed(_audited)(name, block) for block in blocks)
        out[name] = {"samples": len(kept), "silent": int(sum(found))}
    return out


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
            "tolerance": {"carried_limits": LIMITS_TOLERANCE, "every_other_column": TOLERANCE},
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
        manifest = baseline()
        self.record["baseline"] |= {
            "generated_with": manifest["generated_with"],
            "study_module_sha256": manifest["study_module_sha256"],
            "artifacts_sha256": manifest["sha256"],
        }
        old = read_rows(HERE / "replicates.parquet")
        # The declared run reads every row. A smoke run has fewer replicates.
        old = old[old["replicate"] < replicates].reset_index(drop=True)
        index = ["scenario", "replicate", "estimand"]
        self.record["primary"] = {}
        for name in SELECTED:
            own = old.loc[old["scenario"] == name, list(result.rows)]
            new = result.rows[result.rows["scenario"] == name]
            moved = replay(new, own, index, moves=True)
            _acted(name, moved, new["replicate"].nunique())
            refits = [(study.primary_rows, name, replicate) for replicate in moved]
            self.record["primary"][name] = {
                "keys": new["replicate"].nunique(),
                "moved": len(moved),
                "confirmed": confirmed(refits, new, own, index, n_jobs),
            }
        rows = joined(result.rows, old, old["scenario"], study.SCENARIOS)
        self._carry("primary_rows", rows, rows["scenario"], old, old["scenario"])
        return replication.PhaseResult(rows=rows)

    def _carry(
        self, label: str, rows: pd.DataFrame, own: pd.Series, old: pd.DataFrame, names: pd.Series
    ) -> None:
        """Record the digest of the carried rows, which the join may not change."""
        order = [name for name in study.CELLS if name in CARRIED and (names == name).any()]
        after, before = (
            digest(pd.concat([frame[(at == name).to_numpy()] for name in order])[list(old)])
            for frame, at in ((rows, own), (old, names))
        )
        if after != before:
            raise ReplayMiss(f"the join changed the carried {label}")
        self.record.setdefault("carried_sha256", {})[label] = after

    def generate_property_artifacts(
        self, *, n_jobs: int = STUDY_JOBS, budget: int | None = None
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Every property row and its tables, after both replays."""
        new = properties._rows(properties.payloads(budget, SELECTED), n_jobs)
        old = read_rows(HERE / "property-replicates.parquet")
        names = _fit_set(old["cell"])
        index = ["cell", "replicate"]
        self.record["properties"] = {}
        for name in SELECTED:
            own = old[(names == name).to_numpy()]
            fitted = new[(_fit_set(new["cell"]) == name).to_numpy()]
            moved = replay(fitted, own, index, moves=True)
            _acted(name, moved, fitted["replicate"].nunique())
            refits = [
                (
                    properties._fit,
                    (name, replicate, study.CELLS[name].kept, study.PROPERTY_SEED),
                    None,
                )
                for replicate in moved[:REPLAYED]
            ]
            self.record["properties"][name] = {
                "keys": fitted["replicate"].nunique(),
                "moved": len(moved),
                "confirmed": confirmed(refits, fitted, own, index, n_jobs),
            }
        audit = silent_samples(old, names, n_jobs)
        self.record["silent_samples"] = audit
        if any(found["silent"] for found in audit.values()):
            raise ReplayMiss(f"the rule can reach a carried cell: {audit}")
        keys = [
            (name, replicate, study.CELLS[name].kept, study.PROPERTY_SEED)
            for name in CARRIED
            for replicate in range(WITNESSES)
        ]
        fits = Parallel(n_jobs)(delayed(properties._fit)(key, None) for key in keys)
        witnesses = pd.DataFrame([row for rows in fits for row in rows])[list(properties.COLUMNS)]
        early = names.isin(CARRIED).to_numpy() & (old["replicate"] < WITNESSES).to_numpy()
        replay(witnesses, old[early], index, moves=False, limits=LIMITS_TOLERANCE)
        self.record["witnesses"] = len(keys)
        rows = joined(new, old, names, study.CELLS)
        self._carry("property_rows", rows, _fit_set(rows["cell"]), old, names)
        return rows, properties.tables(rows)


def shards() -> PrimaryShards:
    """The sharded run of the selected keys, which publishes the whole study."""
    rerun = Rerun()
    return PrimaryShards(rerun.study, rerun.properties, HERE, refuse_undeclared)  # type: ignore[arg-type]


if __name__ == "__main__":
    baseline()
    shards().main(sys.argv[1:])
