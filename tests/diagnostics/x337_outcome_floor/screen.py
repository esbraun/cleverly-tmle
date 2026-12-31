"""Which registered studies the targeting floor of the outcome scale moves (X337).

``submodel_alpha="auto"`` replaces the fixed pair of .0005 and .9995. A fit can move in two ways: its floor
lies under the cap, or the fixed pair clipped a prediction after the start. Neither shows in a study's
declaration, so this tool fits the study's own committed draws twice: with the library before the
change (``base``) and with the library after it (``head``). A registered study reruns only for a
reason of ``docs/development/method-benchmarking.md``, "When a study reruns". That a number can move is
none.

Each tree is a checkout, and ``fit`` runs in it with its own ``src`` and its own ``tests``. The keys, the
seeds and the fits are the study's own, captured from its loops
(:func:`~tests.studies.evidence.replication.fit_primary`,
:func:`~tests.studies.evidence.replication.fit_properties` and
:func:`~tests.studies.evidence.replication.fit_property_rows`) without a fit. A key's file holds its rows, its
seconds and, at ``head``, the floors that the fit resolved.

================  ================================================================================
command           what it does
================  ================================================================================
``keys``          names the cells of each study and the keys that a ``fit`` would run; it fits nothing
``fit``           fits the first draws of every cell, or of the cells that ``--cells`` names
``compare``       pairs the two trees and writes ``cells.csv`` and ``studies.csv``
``project``       adds the paired shift to the committed rows and asks the study's own verdict
================  ================================================================================

The order is a screen of :data:`SCREEN_DRAWS` draws a cell, or more in a study of few cells, so that a
study has about :data:`STUDY_DRAWS` in all. A study whose
fits take over :data:`SLOW` seconds, or that is listed as not reached, keeps the least. A clip that acts in one draw of twenty is then missed by a
whole study with probability .006, though by one cell with .77, so a marked cell also marks the cells of
its study that moved at all. Then comes a probe of up to :data:`PROBE_DRAWS` draws
in the cells that ``cells.csv`` marks, then ``project``. A cell that moved by less than
:data:`MATERIAL_SHIFT` of its standard error in every draw is not marked: such a shift can change a
verdict only at its very edge. ``studies.csv`` beside this file lists every study
that ran before the change once with its class:

``named probe``
    A route on which the change is expected to act. Any shift marks its cells.
``section 5.3``
    The derivative C-TMLE, whose property cells changed their setting. It reruns whole and is not probed.
``not reached``
    No fit that was tried resolved a floor, so the screen is expected to find ``no floor``.
``screen``
    Every other study. A material shift marks its cells.

``compare`` gives a study one of seven results, and ends with an error on any of the last three.
``absent.csv`` names every cell that no pair of rows holds: one that no loop writes, that
:data:`CELL_LIMIT` left out, or whose every fit both trees refused. Such a cell has not been screened,
so a study that moves names its absent cells too, and they also end the command with an error.

``no floor``
    No fit resolved a floor and no row moved.
``number``
    Every floor was a number that the study passes, and no row moved.
``same``
    A floor followed the outcome and no row moved.
``moves``
    A row of some cell moved, or one tree refused a fit that the other returned.
``incomplete``
    No row moved, and ``absent.csv`` names a cell of the study.
``defect``
    A fit raised an error that no study records.
``not measured``
    A listed study has no pair of fits.

``project`` gives each verdict of a probed study one of six readings, and only ``stands`` closes it.

``stands``
    The verdict is the same in every resample of the shift. A verdict that compares cells also needs
    ``beside`` to be 0, or a reading by hand of the cells it names.
``near``, ``fails``, ``mends``
    It changes in fewer than half of them, or in half of them or more, from a pass or from a red cell.
``status changed``
    The trees refuse or withhold different draws of the cell, or a text of its rows differs, so its rows
    are read by hand.
``not projected``
    Some cell of the study moved, and the probe cannot carry this one: the study derives it from other
    rows after the fits, the probe did not hold it or holds too few finite draws of it, or it is a verdict
    over several cells one of which was not projected.

Run it from the root of a tree, with that tree first on the path and one thread per process::

    cd <tree> && PYTHONPATH=<tree>:<tree>/src python <head>/tests/diagnostics/x337_outcome_floor/screen.py \\
        fit --arm head --output <dir> --jobs 4
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import re
import subprocess
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import cleverly
from cleverly.validation._failures import recordable
from tests.studies.evidence import band_rerun, replication
from tests.studies.evidence.manifest import read_row_columns, read_rows, row_file_exists
from tests.studies.evidence.registry import StudyRecord, registered

LIST: Final[Path] = Path(__file__).with_name("studies.csv")
#: The classes of :data:`LIST` that change what ``compare`` marks.
NAMED: Final[str] = "named probe"
RERUN: Final[str] = "section 5.3"
UNREACHED: Final[str] = "not reached"
SCREEN_DRAWS: Final[int] = 5
#: The draws that a screened study has in all its cells together, and the most that a cell has.
STUDY_DRAWS: Final[int] = 100
MOST_DRAWS: Final[int] = 25
#: The seconds of a fit above which a study keeps the least draws, whatever its cells.
SLOW: Final[float] = 20.0
PROBE_DRAWS: Final[int] = 300
#: The most cells of one study that a screen reads, spread over the study's order.
CELL_LIMIT: Final[int] = 1500
#: The difference, over the standard error, above which a row moved.
MOVED: Final[float] = 1e-7
#: What sends a cell to the probe: a draw that moved by this much of its standard error, a mean ratio of
#: the standard errors this far from 1, a changed coverage, or a fit that one tree refused. The bias
#: margins of the studies are .15 to .25 SD and their SE-ratio bands .07 wide or more.
MATERIAL_SHIFT: Final[float] = 0.01
MATERIAL_RATIO: Final[float] = 0.005
#: The share of a cell's probe draws that must have a finite estimate in both trees.
FINITE_SHARE: Final[float] = 0.5
#: The CPU-hours of one study's probe, and the fewest draws it may have.
PROBE_HOURS: Final[float] = 2.0
PROBE_LEAST: Final[int] = 100
#: The resamples of the probe's shifts in ``project``.
IMPUTATIONS: Final[int] = 20
#: Columns that a row's comparison never reads.
IDENTITY: Final[tuple[str, ...]] = ("property", "cell", "scenario", "estimand", "replicate", "role")

# ---- the keys of a study -------------------------------------------------------------------------


@dataclass
class Loop:
    """One fitting loop of a study: its keys, how to fit one, and the cells a key writes."""

    phase: str
    label: str
    keys: list[Any]
    fit_one: Callable[[Any, Any], Any]
    rows_at: int | None
    draw: Callable[[Any], Any] | None
    replicate_of: Callable[[Any], int]
    cells_of: Callable[[Any], Sequence[str]]


@dataclass
class Study:
    """The captured loops of a study, and the error that ended the capture, if one did."""

    slug: str
    loops: list[Loop] = field(default_factory=list)
    #: The controls that a study derives from its rows, which no key writes.
    derived: set[str] = field(default_factory=set)
    stopped: str = ""

    def cells(self) -> dict[str, list[tuple[int, int, int]]]:
        """``(replicate, loop, position)`` of the keys of each cell, by replicate."""
        out: dict[str, list[tuple[int, int, int]]] = {}
        for index, loop in enumerate(self.loops):
            for position, key in enumerate(loop.keys):
                replicate = int(loop.replicate_of(key))
                for cell in loop.cells_of(key):
                    out.setdefault(f"{loop.phase}:{cell}", []).append((replicate, index, position))
        return out


class _Captured(Exception):
    """Ends a primary loop once its keys are held."""


def _first(key: Sequence[Any]) -> str:
    return str(key[0])


def _second(key: Sequence[Any]) -> int:
    return int(key[1])


def _primary(record: StudyRecord, study: Study) -> None:
    def recorder(keys: Sequence[Any], fit_one: Any, **options: Any) -> Any:
        cell_of = options.get("cell_of") or _first
        study.loops.append(
            Loop(
                "primary", "primary", list(keys), fit_one, options.get("rows_at", 2),
                options.get("draw"), options.get("replicate_of") or _second,
                # A key that fits several scenarios on one draw names them ``a;b``.
                lambda key: tuple(str(cell_of(key)).split(";")),
            )
        )  # fmt: skip
        raise _Captured

    module = record.runner()
    with (
        band_rerun.swapped("fit_primary", replication.fit_primary, recorder),
        contextlib.suppress(_Captured),
    ):
        module.draw_and_fit(
            replicates=getattr(module, "PRIMARY_REPLICATES", record.replicates),
            n=getattr(module, "PRIMARY_N", record.n),
            n_jobs=1,
        )


def _properties(record: StudyRecord, study: Study, index: band_rerun.Index | None = None) -> None:
    """Hold every property loop. With ``index``, each loop returns the committed rows of its keys."""

    def hold(keys: Sequence[Any], fit_one: Any, options: Mapping[str, Any]) -> list[Any]:
        call = band_rerun.Call(
            str(options.get("label", "properties")), list(keys), [], {"fit_one": fit_one, **options}
        )
        study.derived |= {f"property:{name}" for name in call.controls()}
        study.loops.append(
            Loop(
                "property", call.label, call.keys, fit_one, options.get("rows_at"),
                options.get("draw"), call.replicate_of, lambda key: tuple(sorted(call.written(key))),
            )
        )  # fmt: skip
        if index is None:
            return []
        return [band_rerun.committed_value(call, key, index) for key in call.keys]

    def values(keys: Sequence[Any], fit_one: Any, **options: Any) -> list[Any]:
        return hold(keys, fit_one, options)

    def frame(keys: Sequence[Any], fit_one: Any, **options: Any) -> pd.DataFrame:
        held = hold(keys, fit_one, options)
        collected = replication.RowColumns(
            options["columns"], options.get("sort_by"), options.get("rows_at")
        )
        for position, value in enumerate(held):
            collected.add(position, value)
        return collected.frame() if held else pd.DataFrame(columns=list(options["columns"]))

    module = record.properties()
    with (
        band_rerun.swapped("fit_properties", replication.fit_properties, values),
        band_rerun.swapped("fit_property_rows", replication.fit_property_rows, frame),
        replication.recording(record.implementation),
    ):
        module.generate_property_rows(n_jobs=1)


def capture(record: StudyRecord) -> Study:
    """Every loop of a study, without a fit.

    A property phase first goes on with no rows after each loop. A study that stops on them before its
    last loop is captured again with its committed rows. ``missed`` in ``keys.csv`` names the
    committed cells that no loop writes even so.
    """
    study = Study(record.slug)
    for phase in (_primary, _properties):
        try:
            phase(record, study)
        except (Exception, SystemExit) as error:
            study.stopped += f"{phase.__name__[1:]}: {type(error).__name__}: {error}; "
    path = record.artifacts / "property-replicates.parquet"
    if "properties:" not in study.stopped or not row_file_exists(path) or not missed(record, study):
        return study
    again = Study(record.slug, [loop for loop in study.loops if loop.phase == "primary"])
    try:
        _properties(record, again, band_rerun.committed_index(read_rows(path)))
    except (Exception, SystemExit) as error:
        again.stopped = f"properties: {type(error).__name__}: {error}; "
    return again if len(again.loops) >= len(study.loops) else study


def missed(record: StudyRecord, study: Study) -> list[str]:
    """The committed cells that no loop writes and no loop derives."""
    held = set(study.cells()) | study.derived
    return sorted(committed_cells(record) - held)


def committed_cells(record: StudyRecord) -> set[str]:
    """The cells of the committed rows: each scenario, and each property cell.

    A study with its own property runner commits no ``property-replicates.parquet``. Its cells come
    from ``properties.csv``, so a screen that cannot capture them names them as missed.
    """
    out: set[str] = set()
    path = record.artifacts / "replicates.parquet"
    if row_file_exists(path):
        rows = read_row_columns(path, ["scenario"])
        out |= {f"primary:{name}" for name in rows["scenario"].unique()}
    path = record.artifacts / "property-replicates.parquet"
    if row_file_exists(path):
        rows = read_row_columns(path, ["property", "cell"]).drop_duplicates()
        out |= {f"property:{p}/{c}" for p, c in zip(rows["property"], rows["cell"], strict=True)}
    elif (record.artifacts / "properties.csv").exists():
        rows = pd.read_csv(record.artifacts / "properties.csv", usecols=["property", "cell"])
        out |= {f"property:{p}/{c}" for p, c in zip(rows["property"], rows["cell"], strict=True)}
    return out


def chosen(cells: Sequence[str], limit: int = CELL_LIMIT) -> list[str]:
    """At most ``limit`` cells, at equal steps through the study's order."""
    if len(cells) <= limit:
        return list(cells)
    at = np.linspace(0, len(cells) - 1, limit).round().astype(int)
    return [cells[index] for index in dict.fromkeys(at.tolist())]


def selection(study: Study, draws: int, names: set[str] | None = None) -> list[tuple[int, int]]:
    """``(loop, position)`` of the keys that hold the first ``draws`` draws of each chosen cell."""
    cells = study.cells()
    keep = chosen(list(cells)) if names is None else [name for name in cells if name in names]
    out: dict[tuple[int, int], None] = {}
    for name in keep:
        held = sorted(cells[name])
        first = sorted({replicate for replicate, _, _ in held})[:draws]
        for replicate, loop, position in held:
            if replicate <= first[-1]:
                out[loop, position] = None
    return sorted(out)


# ---- one fit -------------------------------------------------------------------------------------


def screen_draws(study: Study, least: int = SCREEN_DRAWS) -> int:
    """The draws of each cell in a screen: more where the study has few cells and its fits are quick."""
    table = study_list()
    if study.slug in table.index:
        own = table.loc[study.slug]
        if own["class"] == UNREACHED or not own["longest_fit_seconds"] <= SLOW:
            return least
    cells = max(1, len(chosen(list(study.cells()))))
    return max(least, min(MOST_DRAWS, math.ceil(STUDY_DRAWS / cells)))


@contextlib.contextmanager
def floors() -> Iterator[list[tuple[float, float, bool, bool]]]:
    """Record every pair that the library builds: ``(lower, upper, every step, few events)``.

    The library before the change has no such object, and nothing is recorded there.
    """
    seen: list[tuple[float, float, bool, bool]] = []
    kind = getattr(importlib.import_module("cleverly.utils.bounds"), "OutcomeFloor", None)
    if kind is None:
        yield seen
        return
    shipped = kind.__post_init__

    def recorded(self: Any) -> None:
        shipped(self)
        seen.append((self.lower, self.upper, self.every_step, self.few_events))

    kind.__post_init__ = recorded
    try:
        yield seen
    finally:
        kind.__post_init__ = shipped


#: The floors of the ``auto`` rule in a hazard walk clip after every step, as a number does. A number
#: gives a symmetric pair, and so does the rule at its cap, which is the shipped number.
SHIPPED: Final[float] = 0.9995


def floor_summary(seen: Sequence[tuple[float, float, bool, bool]]) -> dict[str, Any]:
    """How many pairs a fit built, the numbers among them, and the widest pair."""
    numbers = sorted(
        {
            float(f"{upper:.9g}")
            for lower, upper, every, _ in seen
            if every and lower == 1.0 - upper and not math.isclose(upper, SHIPPED, abs_tol=1e-12)
        }
    )
    return {
        "floors": len(seen),
        "numbers": numbers,
        "lowest": min((lower for lower, *_ in seen), default=None),
        "highest": max((upper for _, upper, *_ in seen), default=None),
        "few_events": sum(few for *_, few in seen),
    }


def _plain(value: Any) -> Any:
    """A row's value as JSON holds it; whatever is no number, flag or text is left out."""
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, (int, float, str, bool)) or value is None else None


def fit_key(loop: Loop, key: Any) -> dict[str, Any]:
    """The rows of one key, or the error a study records, with the seconds and the floors."""
    drawn = None if loop.draw is None else loop.draw(key)
    out: dict[str, Any] = {"rows": [], "error": ""}
    start = time.perf_counter()
    with floors() as seen, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            value = loop.fit_one(key, drawn)
        except Exception as error:
            recorded = getattr(error, "failure", None)
            if recorded is None and not recordable(error):
                raise
            out["error"] = f"{type(error).__name__}: {error}"[:300]
        else:
            rows = replication._rows_of(value, loop.rows_at)
            out["rows"] = [
                {str(name): _plain(item) for name, item in row.items()}
                for row in rows.to_dict("records")
            ]
    out["seconds"] = time.perf_counter() - start
    return {**out, **floor_summary(seen)}


def _key_path(root: Path, slug: str, loop: int, position: int) -> Path:
    return root / slug / f"{loop}-{position:08d}.json"


#: The captured study of this worker: its keys can hold callables that no pool can send.
_HELD: dict[str, Study] = {}


def _held(slug: str) -> Study:
    if slug not in _HELD:
        _HELD.clear()
        _HELD[slug] = capture(next(record for record in registered() if record.slug == slug))
    return _HELD[slug]


def _fit_block(root: str, slug: str, block: Sequence[tuple[int, int]]) -> None:
    study = _held(slug)
    for index, position in block:
        path = _key_path(Path(root), slug, index, position)
        loop = study.loops[index]
        key = loop.keys[position]
        record = {
            "cells": [f"{loop.phase}:{name}" for name in loop.cells_of(key)],
            "phase": loop.phase,
            "label": loop.label,
            "replicate": int(loop.replicate_of(key)),
        }
        try:
            record |= fit_key(loop, key)
        except Exception as error:
            # A defect is no recorded failure. It stays visible, and the study's other keys go on.
            record |= {"rows": [], "error": f"DEFECT {type(error).__name__}: {error}"[:300]}
        partial = path.with_suffix(".partial")
        partial.write_text(json.dumps(record), encoding="utf-8")
        partial.replace(path)


def _load(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


#: The file of a study's folder that says which tree fitted it and what it was asked to fit.
STAMP: Final[str] = "_study.json"


def _stamp(folder: Path, record: Mapping[str, Any]) -> None:
    """Write a study's stamp, or refuse a folder that another tree, commit or selection wrote."""
    path = folder / STAMP
    if path.exists() and _load(path) != dict(record):
        raise SystemExit(f"refused: {folder} was written by another arm, commit or selection")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _commit() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return head.stdout.strip()


def fit(
    root: Path,
    slugs: Sequence[str],
    *,
    arm: str,
    draws: int | Mapping[str, int],
    n_jobs: int,
    names: Mapping[str, set[str]] | None = None,
) -> None:
    """Fit the chosen keys of each study that ``root`` does not hold yet, one study after another.

    An integer ``draws`` is the least of a screen (:func:`screen_draws`), and a mapping gives a probe's.
    """
    commit = _commit()
    known = {record.slug: record for record in registered()}
    with Parallel(n_jobs=n_jobs, batch_size=1) as pool:
        for slug in slugs:
            start = time.perf_counter()
            study = _held(slug)
            count = screen_draws(study, draws) if isinstance(draws, int) else draws[slug]
            wanted = selection(study, count, None if names is None else names.get(slug, set()))
            todo = [at for at in wanted if not _key_path(root, slug, *at).exists()]
            cells = study.cells()
            screened = chosen(list(cells)) if names is None else sorted(names[slug])
            _stamp(
                root / slug,
                {
                    "arm": arm,
                    "commit": commit,
                    "draws": count,
                    "keys": len(wanted),
                    "cells": len(cells),
                    "screened": len(screened),
                    "capped": sorted(set(cells) - set(screened)) if names is None else [],
                    "missed": missed(known[slug], study),
                    "stopped": study.stopped,
                },
            )
            size = max(1, math.ceil(len(todo) / (8 * n_jobs)))
            blocks = [todo[at : at + size] for at in range(0, len(todo), size)]
            pool(delayed(_fit_block)(str(root), slug, block) for block in blocks)
            spent = time.perf_counter() - start
            print(f"{slug}: {len(todo)} of {len(wanted)} keys, {spent:.0f} s", flush=True)


# ---- the comparison ------------------------------------------------------------------------------


def _cell_name(phase: str, row: Mapping[str, Any]) -> str:
    if phase == "primary":
        return f"primary:{row.get('scenario')}/{row.get('estimand')}"
    return f"property:{row.get('property')}/{row.get('cell')}"


def _number(row: Mapping[str, Any], name: str) -> float:
    value = row.get(name)
    return float(value) if isinstance(value, (int, float)) else math.nan


def _differs(head: Mapping[str, Any], base: Mapping[str, Any]) -> float:
    """The largest difference of a shared numeric column of two rows, over the standard error."""
    scale = _number(base, "std_error")
    if not (math.isfinite(scale) and scale > 0.0):
        scale = max(abs(_number(base, "estimate")), 1e-12) if "estimate" in base else 1.0
    largest = 0.0
    for name in set(head) & set(base) - set(IDENTITY):
        if _timed(name):
            continue
        new, old = head[name], base[name]
        if isinstance(new, str) or isinstance(old, str) or new is None or old is None:
            largest = max(largest, 0.0 if new == old else math.inf)
            continue
        new, old = float(new), float(old)
        if math.isnan(new) or math.isnan(old):
            largest = max(largest, 0.0 if math.isnan(new) and math.isnan(old) else math.inf)
        elif new != old:
            largest = max(largest, abs(new - old) / scale)
    return largest


#: One row per draw and written cell, the input of ``cells.csv`` and of ``project``.
PAIR_COLUMNS: Final[tuple[str, ...]] = (
    "study", "cell", "source", "replicate", "difference", "estimate_base", "estimate_head", "se_base", "se_head",
    "truth_base", "truth_head", "written", "covered_base", "covered_head", "rejected_base", "rejected_head", "error_base", "error_head", "other",
    "floors", "numbers", "lowest", "highest", "few_events", "seconds_base", "seconds_head",
)  # fmt: skip


#: The columns that a pair holds by name.
CORE: Final[frozenset[str]] = frozenset({"estimate", "std_error", "truth", "covered", "rejected"})


def _timed(name: str) -> bool:
    """Whether a column holds the wall clock of a fit, which differs between any two runs."""
    return re.fullmatch(r"(\w+_)?seconds(\[.*\])?", name) is not None


def _others(head: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, list[Any]]:
    """``[base, head]`` of each further column that differs between two rows."""
    out: dict[str, list[Any]] = {}
    for name in sorted((set(head) & set(base)) - set(IDENTITY) - CORE):
        if _timed(name):
            continue
        if isinstance(head[name], str) or isinstance(base[name], str):
            if head[name] != base[name]:
                out[name] = [base[name], head[name]]
            continue
        pair = [_number(base, name), _number(head, name)]
        if pair[0] != pair[1] and not (math.isnan(pair[0]) and math.isnan(pair[1])):
            out[name] = [None if math.isnan(value) else value for value in pair]
    return out


def _stamps(head: Path, base: Path, slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The stamps of both trees, which must be the two arms with the same selection."""
    new, old = _load(head / slug / STAMP), _load(base / slug / STAMP)
    if (new["arm"], old["arm"]) != ("head", "base"):
        raise SystemExit(f"{slug}: the folders hold the arms {new['arm']} and {old['arm']}")
    if (new["draws"], new["keys"]) != (old["draws"], old["keys"]):
        raise SystemExit(f"{slug}: the trees fitted different selections")
    return new, old


def _holds(held: Iterable[str], cell: str) -> bool:
    """Whether ``held`` names ``cell``. A key names a primary cell by its scenario, a row by its estimand too."""
    return any(name == cell or name.startswith(f"{cell}/") for name in held)


def paired(head: Path, base: Path, slug: str) -> pd.DataFrame:
    """Every row of a study in both trees. A tree that lacks a key stops the comparison."""
    new, _ = _stamps(head, base, slug)
    held, other = (
        {path.name for path in (root / slug).glob("*.json") if path.name != STAMP}
        for root in (head, base)
    )
    if held != other or len(held) != new["keys"]:
        raise SystemExit(f"{slug}: a tree lacks some of the {new['keys']} keys")
    out = []
    for name in sorted(held):
        new, old = _load(head / slug / name), _load(base / slug / name)
        if new["cells"] != old["cells"] or new["replicate"] != old["replicate"]:
            raise SystemExit(f"{slug}/{name}: the trees name different keys")
        rows = [
            {_cell_name(item["phase"], row): row for row in item["rows"]} for item in (new, old)
        ]
        # A cell that a key names and neither tree wrote stands in for its row.
        cells = dict.fromkeys((*rows[0], *rows[1]))
        cells |= dict.fromkeys(name for name in new["cells"] if not _holds(cells, name))
        for cell in cells:
            one, two = rows[0].get(cell), rows[1].get(cell)
            gap = 0.0 if one is None and two is None else math.inf
            if one is not None and two is not None:
                gap = _differs(one, two)
            own = {}
            for tree, row in (("head", one or {}), ("base", two or {})):
                for column, source in (
                    ("estimate", "estimate"), ("se", "std_error"),
                    ("truth", "truth"), ("covered", "covered"), ("rejected", "rejected"),
                ):  # fmt: skip
                    own[f"{column}_{tree}"] = _number(row, source)
            out.append(
                {
                    "study": slug, "cell": cell,
                    "source": cell if cell in new["cells"] else "|".join(new["cells"]), "replicate": new["replicate"], "difference": gap, **own,
                    "written": int(one is not None and two is not None),
                    "error_base": old["error"], "error_head": new["error"],
                    "other": json.dumps(_others(one or {}, two or {})),
                    **{name: new.get(name) for name in ("floors", "lowest", "highest", "few_events")},
                    "numbers": " ".join(str(value) for value in new.get("numbers", [])),
                    "seconds_base": old.get("seconds", math.nan),
                    "seconds_head": new.get("seconds", math.nan),
                }
            )  # fmt: skip
    return pd.DataFrame(out, columns=list(PAIR_COLUMNS))


def study_list() -> pd.DataFrame:
    """The list of the registered studies, with the class that decides what the screen asks of each."""
    return pd.read_csv(LIST).set_index("study")


def cell_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per written cell: the draws, those that moved, and the paired shifts.

    ``probe`` marks a cell with a material shift. In a study of the class :data:`NAMED` any shift marks
    it, and the study of :data:`RERUN` is never probed, because it reruns whole.
    """
    out = []
    for (slug, cell), group in pairs.groupby(["study", "cell"], sort=False):
        moved = group["difference"] > MOVED
        scale = float(group["se_base"].median())
        shift = (group["estimate_head"] - group["estimate_base"]) / scale
        out.append(
            {
                "study": slug,
                "cell": cell,
                "source": group["source"].iloc[0],
                "draws": len(group),
                "written": int(group["written"].sum()),
                "moved": int(moved.sum()),
                "largest": float(group["difference"].max()),
                "mean_shift": float(shift.mean()),
                "largest_shift": float(shift.abs().max()),
                "se_ratio": float((group["se_head"] / group["se_base"]).mean()),
                "coverage_change": float((group["covered_head"] - group["covered_base"]).mean()),
                "coverage_changed": int((group["covered_head"] != group["covered_base"]).sum()),
                "refused_head": int((group["error_head"] != "").sum()),
                "refused_base": int((group["error_base"] != "").sum()),
                "under_cap": int((group["lowest"] < 1.0 - SHIPPED).sum()),
                "few_events": int((group["few_events"] > 0).sum()),
                "numbers": " ".join(sorted({x for own in group["numbers"] for x in own.split()})),
                "floors": int(group["floors"].sum()),
                "seconds": float((group["seconds_head"] + group["seconds_base"]).mean()),
            }
        )
    table = pd.DataFrame(out)
    table["probe"] = (table["moved"] > 0) & (
        ~(table["largest_shift"] < MATERIAL_SHIFT)
        # Any other column: an interval, a further flag, a text, or a row that one tree lacks.
        | ~(table["largest"] < MATERIAL_SHIFT)
        | ~((table["se_ratio"] - 1.0).abs() < MATERIAL_RATIO)
        | (table["coverage_changed"] > 0)
        | (table["refused_head"] != table["refused_base"])
    )
    # A rare clip shows in some cells of a study and is missed in others of the same route.
    beside = table.groupby("study")["probe"].transform("any")
    table["probe"] = table["probe"] | (beside & (table["moved"] > 0))
    kind = table["study"].map(study_list()["class"])
    table["probe"] = (table["probe"] | ((table["moved"] > 0) & (kind == NAMED))) & (kind != RERUN)
    return table


def probe_draws(cells: pd.DataFrame) -> int:
    """The draws of one study's probe: :data:`PROBE_DRAWS`, or what :data:`PROBE_HOURS` buys.

    ``cells`` are the study's cells that go to the probe. Cells that one key writes share its fits, so
    the cost counts each source once.
    """
    seconds = float(cells.groupby("source")["seconds"].max().sum())
    bought = PROBE_HOURS * 3600.0 / max(seconds, 1e-9)
    return int(np.clip(bought, PROBE_LEAST, PROBE_DRAWS))


def study_result(cells: pd.DataFrame) -> str:
    """The result of one study's cells: ``no floor``, ``number``, ``same`` or ``moves``."""
    if (cells["moved"] > 0).any():
        return "moves"
    if not (cells["floors"] > 0).any():
        return "no floor"
    with_floor = cells.loc[cells["floors"] > 0]
    return "number" if (with_floor["numbers"] != "").all() else "same"


def absent_cells(
    stamp: Mapping[str, Any], cells: pd.DataFrame, committed: Iterable[str] = ()
) -> dict[str, str]:
    """The cells of a study that no pair of rows holds, with the reason of each.

    ``committed`` names the committed primary cells, by scenario and estimand.
    """
    empty = (cells["written"] == 0) & (cells["moved"] == 0)
    held = set(cells.loc[~empty, "cell"])
    scenarios = [name for name in cells["cell"] if name.startswith("primary:")]
    scenarios = list({name.partition("/")[0] for name in scenarios})
    lost = dict.fromkeys(stamp["capped"], "over the cell limit")
    lost |= dict.fromkeys(stamp["missed"], "no loop writes it")
    lost |= dict.fromkeys(cells.loc[empty, "cell"], "no fit gave a row in either tree")
    lost |= dict.fromkeys(
        (name for name in committed if any(name.startswith(f"{own}/") for own in scenarios)),
        "no fit gave the estimand in either tree",
    )
    return {cell: why for cell, why in lost.items() if not _holds(held, cell)}


def _primary_names(slug: str) -> list[str]:
    """The committed primary cells of a study's subject, by scenario and estimand."""
    record = next((record for record in registered() if record.slug == slug), None)
    if record is None or not row_file_exists(record.artifacts / PHASES[0][1]):
        return []
    return sorted(_committed(record, *PHASES[0])[1].unique())


def base_shift(slug: str, pairs: pd.DataFrame) -> tuple[float, int]:
    """The largest difference of the old tree's estimates from the committed ones, and the rows matched.

    The difference is in standard errors. A study recorded before some other change has one, and its
    ledger row says so. In any other study the base arm did not fit the committed draws. It is infinite
    where only one of the two rows has an estimate, and ``nan`` where no row matched.
    """
    record = next((record for record in registered() if record.slug == slug), None)
    largest, matched = math.nan, 0
    if record is None:
        return largest, matched
    for phase, name in PHASES:
        own = pairs.loc[pairs["cell"].str.startswith(f"{phase}:")]
        if own.empty or not row_file_exists(record.artifacts / name):
            continue
        rows, names = _committed(record, phase, name)
        rows = rows.assign(cell_name=names)[["cell_name", "replicate", "estimate"]]
        # A refused key stands under its scenario, so it is the committed estimands that it lacks.
        lacks = own.loc[(own["written"] == 0) & ~own["cell"].isin(set(names))]
        for cell, replicate in zip(lacks["cell"], lacks["replicate"], strict=True):
            hit = rows["cell_name"].str.startswith(f"{cell}/") & (rows["replicate"] == replicate)
            if hit.any():
                largest, matched = math.inf, matched + int(hit.sum())
        both = own.merge(rows, left_on=["cell", "replicate"], right_on=["cell_name", "replicate"])
        if both.empty:
            continue
        new, old = (both[side].to_numpy(float) for side in ("estimate_base", "estimate"))
        scale = both["se_base"].to_numpy(float)
        size = np.maximum(np.abs(np.nan_to_num(old, nan=0.0, posinf=0.0, neginf=0.0)), 1e-12)
        scale = np.where(np.isfinite(scale) & (scale > 0.0), scale, size)
        same = (new == old) | (np.isnan(new) & np.isnan(old))
        with np.errstate(invalid="ignore"):
            gap = np.where(same, 0.0, np.nan_to_num(np.abs(new - old) / scale, nan=np.inf))
        largest, matched = float(np.fmax(largest, gap.max())), matched + len(both)
    return largest, matched


def compare(
    head: Path, base: Path, output: Path, studies: Sequence[str] | None = None
) -> pd.DataFrame:
    """Write ``pairs.csv.gz``, ``cells.csv``, ``absent.csv`` and ``studies.csv``.

    ``studies.csv`` has a line for every listed study.
    """
    slugs = list(study_list().index) if studies is None else list(studies)
    output.mkdir(parents=True, exist_ok=True)
    frames, lines, gone = [], [], []
    for slug in slugs:
        if not all((root / slug / STAMP).exists() for root in (head, base)):
            lines.append({"study": slug, "result": "not measured"})
            continue
        own = paired(head, base, slug)
        if own.empty:
            lines.append({"study": slug, "result": "not measured"})
            continue
        frames.append(own)
        stamp, cells = _load(head / slug / STAMP), cell_table(own)
        errors = own["error_head"] + " " + own["error_base"]
        defects = int(errors.str.contains("DEFECT").sum())
        absent = absent_cells(stamp, cells, _primary_names(slug))
        gone += [{"study": slug, "cell": cell, "reason": why} for cell, why in absent.items()]
        result = "defect" if defects else study_result(cells)
        if absent and result not in ("defect", "moves"):
            result = "incomplete"
        gap, matched = base_shift(slug, own)
        lines.append(
            {
                "study": slug,
                "result": result,
                "draws": stamp["draws"],
                "cells": len(cells),
                "cells_moved": int((cells["moved"] > 0).sum()),
                "cells_probe": int(cells["probe"].sum()),
                "largest_shift": float(cells["largest_shift"].max()),
                "few_events": float((cells["few_events"] / cells["draws"]).max()),
                "base_shift": gap,
                "base_matched": matched,
                "defects": defects,
                "keyed": stamp["cells"],
                "screened": stamp["screened"],
                "absent": len(absent),
                "stopped": stamp["stopped"],
                "seconds": float(own["seconds_head"].sum() + own["seconds_base"].sum()),
            }
        )
    table = pd.DataFrame(lines)
    pairs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PAIR_COLUMNS)
    pairs.to_csv(output / "pairs.csv.gz", index=False)
    cells = pd.concat([cell_table(own) for own in frames], ignore_index=True) if frames else pairs
    cells.to_csv(output / "cells.csv", index=False)
    columns = ["study", "cell", "reason"]
    pd.DataFrame(gone, columns=columns).to_csv(output / "absent.csv", index=False)
    table.to_csv(output / "studies.csv", index=False)
    return table


# ---- the projection ------------------------------------------------------------------------------


def critical_value(z: np.ndarray, hit: np.ndarray) -> float | None:
    """The value that parts the draws an interval covers from those it misses, or ``None``.

    An interval that is no symmetric multiple of its standard error has no such value.
    """
    inside, outside = z[hit == 1], z[hit == 0]
    if not len(inside) or not len(outside):
        return None
    low, high = float(inside.max()), float(outside.min())
    return (low + high) / 2.0 if low <= high * (1.0 + 1e-9) else None


#: The phases of a study with the file of their rows.
PHASES: Final[tuple[tuple[str, str], ...]] = (
    ("primary", "replicates.parquet"),
    ("property", "property-replicates.parquet"),
)


def _committed(record: StudyRecord, phase: str, name: str) -> tuple[pd.DataFrame, pd.Series]:
    """The committed rows of the subject in one phase, with the cell name of each."""
    rows = read_rows(record.artifacts / name)
    if phase == "primary":
        rows = rows.loc[rows["implementation"] == record.implementation].reset_index(drop=True)
        return rows, "primary:" + rows["scenario"].astype(str) + "/" + rows["estimand"].astype(str)
    return rows, "property:" + rows["property"].astype(str) + "/" + rows["cell"].astype(str)


def _donors(own: np.ndarray, theirs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each value of ``own`` a draw of the probe at the same rank, from a bootstrap of the draws.

    A clip depends on the sample, so the shift can follow the error of the estimate. Matching on the
    rank keeps that relation. A shift drawn at random would add its variance and lose the covariance.
    """
    pool = rng.integers(0, len(theirs), len(theirs))
    pool = pool[np.argsort(theirs[pool], kind="stable")]
    rank = np.empty(len(own))
    rank[np.argsort(own, kind="stable")] = (np.arange(len(own)) + rng.random(len(own))) / len(own)
    return pool[(rank * len(pool)).astype(int)]


def _level(value: Any) -> Any:
    return value


#: Each inference scale with its inverse (:func:`~tests.studies.evidence.schema.truth_on_inference_scale`).
SCALES: Final[Mapping[str, tuple[Callable[[Any], Any], Callable[[Any], Any]]]] = {
    "identity": (_level, _level),
    "log": (np.log, np.exp),
    "negative_log_complement": (lambda value: -np.log1p(-value), lambda value: -np.expm1(-value)),
}


def shifted(
    rows: pd.DataFrame, pairs: pd.DataFrame, names: pd.Series, rng: np.random.Generator
) -> pd.DataFrame:
    """The committed rows with one resample of the probe's paired changes.

    A committed row takes the change of a probe draw whose standardized error has the same rank in its
    cell (:func:`_donors`), each read from its own truth. The standard error changes by its ratio. An
    estimate on the identity scale changes in units of its standard error, and one with another scale by
    its difference on that scale. Every other numeric
    column that differs between the trees changes by its own difference in the same units. A flag
    follows from the shifted values where one critical value parts its draws, and otherwise from the
    donor, where the donor's old flag is the row's.

    Every cell uses the same random numbers. Two cells with the same rows and the same pairs then stay
    equal, which the studies' identity checks ask for.
    """
    out = rows.copy()
    numeric = [name for name in rows if pd.api.types.is_numeric_dtype(rows[name])]
    for column in numeric:
        if column != "replicate":
            out[column] = out[column].astype(float)
    seed = int(rng.integers(2**63))
    positions = names.groupby(names, sort=False).indices
    for cell, group in pairs.groupby("cell", sort=False):
        at = positions.get(str(cell))
        keep = np.isfinite(group["estimate_head"]) & np.isfinite(group["estimate_base"])
        fine = group.loc[keep].sort_values("replicate")
        if at is None or fine.empty:
            continue
        cell_rows = rows.iloc[at]
        scale = (
            str(cell_rows["inference_scale"].iloc[0]) if "inference_scale" in rows else "identity"
        )
        there, back = SCALES[scale]
        psi, se = (cell_rows[name].to_numpy(float) for name in ("estimate", "std_error"))
        truth = cell_rows["truth"].to_numpy(float) if "truth" in rows else np.zeros(len(at))
        base = {name: fine[f"{name}_base"].to_numpy(float) for name in ("estimate", "se")}
        head = {name: fine[f"{name}_head"].to_numpy(float) for name in ("estimate", "se")}
        centre = fine["truth_base"].to_numpy(float)
        centre = np.where(np.isfinite(centre), centre, float(np.median(truth)))

        def error(
            value: np.ndarray, spread: np.ndarray, *, own: np.ndarray, there: Any = there
        ) -> Any:
            wide = np.where(np.isfinite(spread) & (spread > 0.0), spread, np.nan)
            return (there(value) - there(own)) / wide

        def carried(
            old: np.ndarray, pair: np.ndarray, unit: Any, there: Any = there, back: Any = back
        ) -> Any:
            """``old`` after the change of ``pair``, whose rows are the donors' ``(base, head)``."""
            if there is _level:
                return old + np.nan_to_num(pair[:, 1] - pair[:, 0], nan=0.0) * unit
            step = there(pair[:, 1]) - there(pair[:, 0])
            return np.where(np.isfinite(step), back(there(old) + step), old)

        with np.errstate(divide="ignore", invalid="ignore"):
            z = error(psi, se, own=truth)
            donor_z = error(base["estimate"], base["se"], own=centre)
            order, donor_order = (np.nan_to_num(value, nan=0.0) for value in (z, donor_z))
            donor = _donors(order, donor_order, np.random.default_rng(seed))
            ratio = np.where(base["se"] > 0.0, head["se"] / base["se"], 1.0)[donor]
            ratio = np.where(np.isfinite(ratio), ratio, 1.0)
            unit = np.where(base["se"] > 0.0, 1.0 / base["se"], np.nan)[donor] * se
            unit = np.where(np.isfinite(unit), unit, 1.0)
            new = carried(psi, np.column_stack([base["estimate"], head["estimate"]])[donor], unit)
            new_se = se * ratio
            values = {"estimate": new, "std_error": new_se}
            moved_truth = truth
            if "truth" in rows:
                sides = fine[["truth_base", "truth_head"]].to_numpy(float)[donor]
                moved_truth = values["truth"] = carried(truth, sides, unit)
            others = [json.loads(str(text)) for text in fine["other"]]
            for name in sorted({name for own in others for name in own} & set(numeric)):
                pair = np.array([own.get(name, [0.0, 0.0]) for own in others], dtype=float)[donor]
                old = cell_rows[name].to_numpy(float)
                if set(np.unique(old[np.isfinite(old)])) <= {0.0, 1.0}:
                    values[name] = np.where(
                        (pair[:, 0] == old) & (pair[:, 0] != pair[:, 1]), pair[:, 1], old
                    )
                elif name in ("ci_lower", "ci_upper"):
                    values[name] = carried(old, pair, unit)
                else:
                    step = np.nan_to_num(pair[:, 1] - pair[:, 0], nan=0.0)
                    values[name] = old + step * unit
            zero = back(np.zeros(len(at)))
            for flag, null, new_null in (
                ("covered", truth, moved_truth),
                ("rejected", zero, zero),
            ):
                if flag not in rows:
                    continue
                old = cell_rows[flag].to_numpy(float)
                hit = old if flag == "covered" else 1.0 - old
                own = critical_value(np.abs(error(psi, se, own=null)), hit)
                was, now = (
                    fine[f"{flag}_{tree}"].to_numpy(float)[donor] for tree in ("base", "head")
                )
                if own is None:
                    values[flag] = np.where((was == old) & np.isfinite(now), now, old)
                else:
                    inside = (np.abs(error(new, new_se, own=new_null)) <= own).astype(float)
                    values[flag] = inside if flag == "covered" else 1.0 - inside
        for name, value in values.items():
            out.iloc[at, out.columns.get_loc(name)] = value
    return out


def changed_status(pairs: pd.DataFrame) -> set[str]:
    """The cells where one tree refused, or withheld the interval of, a draw that the other did not."""
    lost = pairs["error_head"].fillna("").ne("") != pairs["error_base"].fillna("").ne("")
    for name in ("estimate", "se", "covered", "rejected"):
        lost |= np.isfinite(pairs[f"{name}_head"]) != np.isfinite(pairs[f"{name}_base"])
    lost |= pairs["other"].map(_text_changed)
    return set(pairs.loc[lost, "cell"])


def _text_changed(other: str) -> bool:
    """Whether a text or ``withheld`` differs, or one tree lacks a number, in a pair's further columns."""
    held = json.loads(str(other))
    return "withheld" in held or any(
        value is None or isinstance(value, str) for own in held.values() for value in own
    )


def unprojected(rows: pd.DataFrame, names: pd.Series, pairs: pd.DataFrame) -> set[str]:
    """The probed cells whose pairs cannot carry the change onto the committed rows.

    Such a cell has too few finite pairs, fewer draws than a probe or the study has, or a truth that varies
    by draw and that its rows do not name.
    """
    drawn = rows.groupby(names)["replicate"].nunique()
    varies = rows.groupby(names)["truth"].nunique() > 1 if "truth" in rows else drawn < 0
    out = set()
    for cell, group in pairs.groupby("cell"):
        if cell not in drawn.index:
            continue
        finite = np.isfinite(group["estimate_head"]) & np.isfinite(group["estimate_base"])
        moved = bool((group["difference"] > MOVED).any())
        lost = finite.mean() < FINITE_SHARE and (moved or not group["written"].any())
        few = group["replicate"].nunique() < min(PROBE_LEAST, int(drawn[cell]))
        blind = bool(varies[cell]) and not np.isfinite(group.loc[finite, "truth_base"]).all()
        if lost or few or blind:
            out.add(str(cell))
    return out


def property_verdicts(record: StudyRecord, rows: pd.DataFrame) -> pd.Series:
    """The study's own ``passed`` of each property cell."""
    summary = record.properties().summarize_properties(rows.copy())
    names = "property:" + summary["property"].astype(str) + "/" + summary["cell"].astype(str)
    return pd.Series(summary["passed"].astype(bool).to_numpy(), index=names)


def primary_verdicts(record: StudyRecord, rows: pd.DataFrame) -> pd.Series:
    """The shared truth verdict of each primary cell of the subject."""
    from tests.studies.evidence.performance import independent_performance_tests

    own = rows.loc[rows["implementation"] == record.implementation]
    table = independent_performance_tests(own, record=record, n_jobs=1)
    table = table.loc[table["implementation"] == record.implementation]
    names = "primary:" + table["scenario"].astype(str) + "/" + table["estimand"].astype(str)
    return pd.Series(table["passed"].astype(bool).to_numpy(), index=names)


def project(
    slug: str,
    pairs: pd.DataFrame,
    *,
    still: frozenset[str] = frozenset(),
    imputations: int = IMPUTATIONS,
) -> pd.DataFrame:
    """Each verdict of a study, now and with the probe's shift added to its committed rows.

    Parameters
    ----------
    slug : str
        The study.
    pairs : pandas.DataFrame
        ``pairs.csv.gz`` of its probe.
    still : frozenset of str
        The cells that the screen fitted and that no draw moved, which the probe leaves out.
    imputations : int
        Resamples of the shift.

    Returns
    -------
    pandas.DataFrame
        ``cell``, ``draws`` (of the probe, 0 for a cell that it lacks), ``now`` (its committed verdict,
        computed again), ``kept`` (the share of the resamples that give the same verdict),
        ``beside`` (the other cells of its property that were not projected or changed status, which the
        verdict of a paired check may read) and ``reading``, one of those of the module's text.
    """
    record = next(record for record in registered() if record.slug == slug)
    own = pairs.loc[pairs["study"] == slug]
    if own["error_head"].astype(str).str.contains("DEFECT").any() or (
        own["error_base"].astype(str).str.contains("DEFECT").any()
    ):
        raise SystemExit(f"refused: the probe of {slug} holds a defect")
    out = []
    status = changed_status(own)
    draws = own.groupby("cell")["replicate"].nunique()
    for (phase, name), judge in zip(PHASES, (primary_verdicts, property_verdicts), strict=True):
        path = record.artifacts / name
        part = own.loc[own["cell"].str.startswith(f"{phase}:")]
        if part.empty or not (part["difference"] > MOVED).any() or not row_file_exists(path):
            continue
        rows, names = _committed(record, phase, name)
        unread = (set(names) - set(part["cell"]) - still) | unprojected(rows, names, part)
        now = judge(record, rows)
        same = pd.Series(0.0, index=now.index)
        for index in range(imputations):
            rng = np.random.default_rng([337, index])
            then = judge(record, shifted(rows, part, names, rng)).reindex(now.index)
            same += (then == now).astype(float) / imputations
        # A verdict on several cells, such as a rate, has no rows of its own and reads the shifted ones.
        # It is no better than the cells of its property.
        held, beside = set(names), dict.fromkeys(now.index, 0)
        open_cells = (unread | status) & held
        for cell in now.index:
            family = {
                name for name in held if name.startswith(cell.partition("/")[0] + "/")
            } or held
            beside[cell] = len((family & open_cells) - {cell})
            if cell not in held and beside[cell]:
                unread.add(cell)
        for cell in now.index:
            kept, passed = float(same[cell]), bool(now[cell])
            if cell in status:
                reading = "status changed"
            elif cell in unread and kept > 1.0 - 0.5 / imputations:
                reading = "not projected"
            elif kept > 1.0 - 0.5 / imputations:
                reading = "stands"
            elif kept <= 0.5:
                reading = "fails" if passed else "mends"
            else:
                reading = "near"
            out.append(
                {
                    "study": slug, "cell": cell, "draws": int(draws.get(cell, 0)), "now": passed,
                    "kept": kept, "beside": beside[cell], "reading": reading,
                }
            )  # fmt: skip
    return pd.DataFrame(out, columns=["study", "cell", "draws", "now", "kept", "beside", "reading"])


# ---- the command line ----------------------------------------------------------------------------


def keys_table(slugs: Sequence[str], draws: int) -> pd.DataFrame:
    """The loops, keys and cells of each study, and the committed cells that no loop writes."""
    out = []
    for record in registered():
        if record.slug not in slugs:
            continue
        study = capture(record)
        cells = study.cells()
        lost = missed(record, study)
        out.append(
            {
                "study": record.slug,
                "policy": record.publication_policy,
                "loops": len(study.loops),
                "keys": sum(len(loop.keys) for loop in study.loops),
                "cells": len(cells),
                "selected": len(selection(study, screen_draws(study, draws))),
                "derived": len(study.derived),
                "missed": len(lost),
                "example": next(iter(lost), ""),
                "stopped": study.stopped,
            }
        )
        print(out[-1], flush=True)
    return pd.DataFrame(out)


def _tree_of(module: Any) -> Path:
    return Path(module.__file__).resolve().parents[2]


def _guard(arm: str) -> None:
    """Refuse a run whose library and studies are not those of the working tree."""
    here = Path.cwd().resolve()
    if _tree_of(cleverly) != here or Path(replication.__file__).resolve().parents[3] != here:
        raise SystemExit(
            f"refused: run from the tree's root with it first on PYTHONPATH, not {here}"
        )
    bounds = importlib.import_module("cleverly.utils.bounds")
    if hasattr(bounds, "OutcomeFloor") != (arm == "head"):
        raise SystemExit(f"refused: this tree is not the {arm} of the change")
    unset = band_rerun.thread_findings()
    if unset:
        raise SystemExit(f"refused: set {', '.join(unset)} to 1")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    every = [record.slug for record in registered()]
    for name in ("keys", "fit"):
        command = commands.add_parser(name)
        command.add_argument("--studies", nargs="*", default=every)
        command.add_argument("--shard", default="1/1", help="i/k: every k-th study from the i-th")
        command.add_argument("--draws", type=int, default=SCREEN_DRAWS)
        command.add_argument("--output", type=Path, required=True)
    command.add_argument("--arm", choices=("head", "base"), required=True)
    command.add_argument("--jobs", type=int, default=1)
    command.add_argument("--cells", type=Path, help="a screen's cells.csv: probe its marked cells")
    command = commands.add_parser("compare")
    command.add_argument("head", type=Path)
    command.add_argument("base", type=Path)
    command.add_argument("--studies", nargs="*", help="the studies to expect; default: all")
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("project")
    command.add_argument("pairs", type=Path)
    command.add_argument("--screen", type=Path, help="the screen's cells.csv: names unmoved cells")
    command.add_argument("--output", type=Path, required=True)
    known = parser.parse_args(argv)
    if known.command == "compare":
        table = compare(known.head, known.base, known.output, known.studies)
        print(table.to_string(index=False))
        bad = table["result"].isin(["incomplete", "defect", "not measured"])
        if "absent" in table:
            bad |= table["absent"] > 0
        if bad.any():
            slugs = list(table.loc[bad, "study"])
            raise SystemExit(f"{len(slugs)} studies are defective or not fully measured: {slugs}")
        return
    if known.command == "project":
        pairs = pd.read_csv(known.pairs, dtype={"numbers": str}, keep_default_na=True)
        still: dict[str, frozenset[str]] = {}
        if known.screen is not None:
            cells = pd.read_csv(known.screen)
            groups = cells.loc[(cells["moved"] == 0) & (cells["written"] > 0)].groupby("study")[
                "cell"
            ]
            still = {str(slug): frozenset(own) for slug, own in groups}
        tables = [
            project(str(slug), pairs, still=still.get(str(slug), frozenset()))
            for slug in pairs["study"].unique()
        ]
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(known.output, index=False)
        read = (table["reading"] != "stands") | (table["beside"] > 0)
        print(table.loc[read].to_string(index=False))
        return
    index, total = (int(part) for part in known.shard.split("/"))
    slugs = [slug for slug in every if slug in set(known.studies)][index - 1 :: total]
    if known.command == "keys":
        keys_table(slugs, known.draws).to_csv(known.output, index=False)
        return
    _guard(known.arm)
    names = None
    draws: int | dict[str, int] = known.draws
    if known.cells is not None:
        cells = pd.read_csv(known.cells)
        groups = {str(slug): own for slug, own in cells.loc[cells["probe"]].groupby("study")}
        names = {slug: _loop_cells(own["source"]) for slug, own in groups.items()}
        draws = {slug: probe_draws(own) for slug, own in groups.items()}
        slugs = [slug for slug in slugs if slug in names]
    fit(known.output, slugs, arm=known.arm, draws=draws, n_jobs=known.jobs, names=names)


def _loop_cells(sources: pd.Series) -> set[str]:
    """The names that the loops give the cells of ``cells.csv``."""
    return {name for source in sources.astype(str) for name in source.split("|")}


if __name__ == "__main__":
    main()
