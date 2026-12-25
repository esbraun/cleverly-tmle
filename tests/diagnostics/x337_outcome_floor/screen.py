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

The order is a screen of :data:`SCREEN_DRAWS` draws a cell, then a probe of up to :data:`PROBE_DRAWS` draws
in the cells that ``cells.csv`` marks, then ``project``. A cell that moved by less than
:data:`MATERIAL_SHIFT` of its standard error in every draw is not marked: such a shift can change a
verdict only at its very edge. ``studies.csv`` beside this file lists every registered study once with its class:

``named probe``
    A route on which the change is expected to act. Any shift marks its cells.
``section 5.3``
    The derivative C-TMLE, whose property cells changed their setting. It reruns whole and is not probed.
``not reached``
    No fit that was tried resolved a floor, so the screen is expected to find ``no floor``.
``screen``
    Every other study. A material shift marks its cells.

``compare`` gives a study one of four results.

``no floor``
    No fit resolved a floor and no row moved.
``number``
    Every floor was a number that the study passes, and no row moved.
``same``
    A floor followed the outcome and no row moved.
``moves``
    A row of some cell moved, or one tree refused a fit that the other returned.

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
import sys
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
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
SCREEN_DRAWS: Final[int] = 5
PROBE_DRAWS: Final[int] = 300
#: The most cells of one study that a screen reads, spread over the study's order.
CELL_LIMIT: Final[int] = 400
#: The difference, over the standard error, above which a row moved.
MOVED: Final[float] = 1e-7
#: What sends a cell to the probe: a draw that moved by this much of its standard error, a mean ratio of
#: the standard errors this far from 1, a changed coverage, or a fit that one tree refused. The bias
#: margins of the studies are .15 to .25 SD and their SE-ratio bands .07 wide or more.
MATERIAL_SHIFT: Final[float] = 0.01
MATERIAL_RATIO: Final[float] = 0.005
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
    """The cells of the committed rows: each scenario, and each property cell."""
    out: set[str] = set()
    path = record.artifacts / "replicates.parquet"
    if row_file_exists(path):
        rows = read_row_columns(path, ["scenario"])
        out |= {f"primary:{name}" for name in rows["scenario"].unique()}
    path = record.artifacts / "property-replicates.parquet"
    if row_file_exists(path):
        rows = read_row_columns(path, ["property", "cell"]).drop_duplicates()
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


def fit(
    root: Path,
    slugs: Sequence[str],
    *,
    draws: int | Mapping[str, int],
    n_jobs: int,
    names: Mapping[str, set[str]] | None = None,
) -> None:
    """Fit the chosen keys of each study that ``root`` does not hold yet, one study after another."""
    with Parallel(n_jobs=n_jobs, batch_size=1) as pool:
        for slug in slugs:
            start = time.perf_counter()
            study = _held(slug)
            count = draws if isinstance(draws, int) else draws[slug]
            wanted = selection(study, count, None if names is None else names.get(slug, set()))
            todo = [at for at in wanted if not _key_path(root, slug, *at).exists()]
            (root / slug).mkdir(parents=True, exist_ok=True)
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


def _load(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _differs(head: Mapping[str, Any], base: Mapping[str, Any]) -> float:
    """The largest difference of a shared numeric column of two rows, over the standard error."""
    scale = _number(base, "std_error")
    if not (math.isfinite(scale) and scale > 0.0):
        scale = max(abs(_number(base, "estimate")), 1e-12) if "estimate" in base else 1.0
    largest = 0.0
    for name in set(head) & set(base) - set(IDENTITY):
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
    "covered_base", "covered_head", "rejected_base", "rejected_head", "error_base", "error_head",
    "floors", "numbers", "lowest", "highest", "few_events", "seconds_base", "seconds_head",
)  # fmt: skip


def paired(head: Path, base: Path, slug: str) -> pd.DataFrame:
    """Every row of a study in both trees. A tree that lacks a key stops the comparison."""
    held = {path.name for path in (head / slug).glob("*.json")}
    other = {path.name for path in (base / slug).glob("*.json")}
    if held != other:
        raise SystemExit(f"{slug}: {len(held ^ other)} keys are held in one tree only")
    out = []
    for name in sorted(held):
        new, old = _load(head / slug / name), _load(base / slug / name)
        if new["cells"] != old["cells"] or new["replicate"] != old["replicate"]:
            raise SystemExit(f"{slug}/{name}: the trees name different keys")
        rows = [
            {_cell_name(item["phase"], row): row for row in item["rows"]} for item in (new, old)
        ]
        # A key that one tree lost writes no row, so its cells stand in for the rows.
        cells = dict.fromkeys((*rows[0], *rows[1])) or dict.fromkeys(new["cells"])
        for cell in cells:
            one, two = rows[0].get(cell), rows[1].get(cell)
            gap = 0.0 if one is None and two is None else math.inf
            if one is not None and two is not None:
                gap = _differs(one, two)
            own = {}
            for tree, row in (("head", one or {}), ("base", two or {})):
                for column, source in (
                    ("estimate", "estimate"), ("se", "std_error"),
                    ("covered", "covered"), ("rejected", "rejected"),
                ):  # fmt: skip
                    own[f"{column}_{tree}"] = _number(row, source)
            out.append(
                {
                    "study": slug, "cell": cell,
                    "source": cell if cell in new["cells"] else "|".join(new["cells"]), "replicate": new["replicate"], "difference": gap, **own,
                    "error_base": old["error"], "error_head": new["error"],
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
        | ~((table["se_ratio"] - 1.0).abs() < MATERIAL_RATIO)
        | (table["coverage_changed"] > 0)
        | (table["refused_head"] != table["refused_base"])
    )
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


def compare(head: Path, base: Path, output: Path) -> pd.DataFrame:
    """Write ``pairs.csv.gz``, ``cells.csv`` and ``studies.csv`` for the studies both trees hold."""
    slugs = sorted(path.name for path in head.iterdir() if path.is_dir())
    output.mkdir(parents=True, exist_ok=True)
    pairs = pd.concat([paired(head, base, slug) for slug in slugs], ignore_index=True)
    cells = cell_table(pairs)
    studies = []
    for slug, own in cells.groupby("study", sort=False):
        errors = pairs.loc[pairs["study"] == slug]
        defects = errors["error_head"].str.startswith("DEFECT") | errors[
            "error_base"
        ].str.startswith("DEFECT")
        studies.append(
            {
                "study": slug,
                "result": study_result(own),
                "cells": len(own),
                "cells_moved": int((own["moved"] > 0).sum()),
                "largest_shift": float(own["largest_shift"].max()),
                "defects": int(defects.sum()),
                "seconds": float(errors["seconds_head"].sum() + errors["seconds_base"].sum()),
            }
        )
    table = pd.DataFrame(studies)
    pairs.to_csv(output / "pairs.csv.gz", index=False)
    cells.to_csv(output / "cells.csv", index=False)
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


def _indicator(
    z_old: np.ndarray, z_new: np.ndarray, old: np.ndarray, donor_old: np.ndarray,
    donor_new: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:  # fmt: skip
    """The indicator at the shifted values: by its critical value, or by the donors' own changes."""
    own = critical_value(z_old, old)
    if own is not None:
        return np.where(np.isfinite(z_new), (z_new <= own).astype(float), old)
    out = old.copy()
    for value in (0.0, 1.0):
        pool, at = donor_new[donor_old == value], np.flatnonzero(old == value)
        if len(pool) and len(at):
            out[at] = pool[rng.integers(0, len(pool), len(at))]
    return out


def shifted(
    rows: pd.DataFrame, pairs: pd.DataFrame, names: pd.Series, rng: np.random.Generator
) -> pd.DataFrame:
    """The committed rows with one resample of the probe's paired shifts added.

    Each replicate draws one donor among the probe's draws, the same one for every cell, so cells that
    a verdict pairs move together. A donor gives the shift of the estimate over the base standard error,
    and the ratio of the standard errors. The covering and rejecting flags follow from the
    shifted values.
    """
    out = rows.copy()
    for column in ("estimate", "std_error", "covered", "rejected", "ci_lower", "ci_upper"):
        if column in out:
            out[column] = out[column].astype(float)
    count = int(rows["replicate"].max()) + 1
    uniform = rng.random(count)
    resample = rng.random(PROBE_DRAWS * 4)
    positions = names.groupby(names, sort=False).indices
    for cell, own in pairs.groupby("cell", sort=False):
        at = positions.get(str(cell))
        fine = own.loc[
            np.isfinite(own["estimate_head"]) & np.isfinite(own["estimate_base"])
        ].sort_values("replicate")
        if at is None or fine.empty:
            continue
        # A bootstrap of the draws first, so that the resamples carry the probe's own error.
        pool = (
            (resample[: len(fine)] * len(fine)).astype(int) if len(fine) > 1 else np.zeros(1, int)
        )
        replicate = rows["replicate"].to_numpy(int)[at]
        donor = pool[(uniform[replicate] * len(pool)).astype(int)]
        se_base, se_head = (fine[f"se_{tree}"].to_numpy(float) for tree in ("base", "head"))
        psi = rows["estimate"].to_numpy(float)[at]
        se = rows["std_error"].to_numpy(float)[at]
        move = (fine["estimate_head"] - fine["estimate_base"]).to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.where(se_base > 0.0, move / se_base, np.nan)
            ratio = np.where(se_base > 0.0, se_head / se_base, np.nan)
        ratio = np.where(np.isfinite(ratio), ratio, 1.0)
        step = np.where(np.isfinite(scaled[donor]), scaled[donor] * se, move[donor])
        new, new_se = psi + step, se * ratio[donor]
        with np.errstate(divide="ignore", invalid="ignore"):
            for flag, centre in (("covered", rows["truth"].to_numpy(float)[at]), ("rejected", 0.0)):
                if flag not in rows:
                    continue
                old = rows[flag].to_numpy(float)[at]
                hit = old if flag == "covered" else 1.0 - old
                given = [fine[f"{flag}_{tree}"].to_numpy(float) for tree in ("base", "head")]
                if flag == "rejected":
                    given = [1.0 - value for value in given]
                found = _indicator(
                    np.abs(psi - centre) / se, np.abs(new - centre) / new_se, hit, *given, rng
                )
                out.iloc[at, out.columns.get_loc(flag)] = (
                    found if flag == "covered" else 1.0 - found
                )
        for limit in ("ci_lower", "ci_upper"):
            if limit in rows:
                reach = rows[limit].to_numpy(float)[at] - psi
                out.iloc[at, out.columns.get_loc(limit)] = new + reach * ratio[donor]
        out.iloc[at, out.columns.get_loc("estimate")] = new
        out.iloc[at, out.columns.get_loc("std_error")] = new_se
        if "inference_estimate" in rows:
            moved = rows["inference_estimate"].to_numpy(float)[at] + step
            out.iloc[at, out.columns.get_loc("inference_estimate")] = moved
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


def project(slug: str, pairs: pd.DataFrame, *, imputations: int = IMPUTATIONS) -> pd.DataFrame:
    """Each verdict of a study, now and with the probe's shift added to its committed rows.

    Parameters
    ----------
    slug : str
        The study.
    pairs : pandas.DataFrame
        ``pairs.csv.gz`` of its probe.
    imputations : int
        Resamples of the shift.

    Returns
    -------
    pandas.DataFrame
        ``cell``, ``now`` (its committed verdict, computed again), ``kept`` (the share of the resamples that
        give the same verdict) and ``reading``: ``stands`` when all do, ``fails`` when a pass is
        lost in at least half of them, ``mends`` when a red cell passes in at least half, and
        ``near`` otherwise.
    """
    record = next(record for record in registered() if record.slug == slug)
    own = pairs.loc[pairs["study"] == slug]
    out = []
    for phase, name, judge in (
        ("primary", "replicates.parquet", primary_verdicts),
        ("property", "property-replicates.parquet", property_verdicts),
    ):
        path = record.artifacts / name
        part = own.loc[own["cell"].str.startswith(f"{phase}:")]
        if part.empty or not (part["difference"] > MOVED).any() or not row_file_exists(path):
            continue
        rows = read_rows(path)
        if phase == "primary":
            rows = rows.loc[rows["implementation"] == record.implementation].reset_index(drop=True)
            names = "primary:" + rows["scenario"].astype(str) + "/" + rows["estimand"].astype(str)
        else:
            names = "property:" + rows["property"].astype(str) + "/" + rows["cell"].astype(str)
        now = judge(record, rows)
        same = pd.Series(0.0, index=now.index)
        for index in range(imputations):
            rng = np.random.default_rng([337, index])
            then = judge(record, shifted(rows, part, names, rng)).reindex(now.index)
            same += (then == now).astype(float) / imputations
        for cell in now.index:
            kept, passed = float(same[cell]), bool(now[cell])
            if kept > 1.0 - 0.5 / imputations:
                reading = "stands"
            elif kept <= 0.5:
                reading = "fails" if passed else "mends"
            else:
                reading = "near"
            out.append(
                {"study": slug, "cell": cell, "now": passed, "kept": kept, "reading": reading}
            )
    return pd.DataFrame(out, columns=["study", "cell", "now", "kept", "reading"])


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
                "selected": len(selection(study, draws)),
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
    command.add_argument("--output", type=Path, required=True)
    command = commands.add_parser("project")
    command.add_argument("pairs", type=Path)
    command.add_argument("--output", type=Path, required=True)
    known = parser.parse_args(argv)
    if known.command == "compare":
        print(compare(known.head, known.base, known.output).to_string(index=False))
        return
    if known.command == "project":
        pairs = pd.read_csv(known.pairs, dtype={"numbers": str}, keep_default_na=True)
        tables = [project(str(slug), pairs) for slug in pairs["study"].unique()]
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(known.output, index=False)
        print(table.loc[table["reading"] != "stands"].to_string(index=False))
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
    fit(known.output, slugs, draws=draws, n_jobs=known.jobs, names=names)


def _loop_cells(sources: pd.Series) -> set[str]:
    """The names that the loops give the cells of ``cells.csv``."""
    return {name for source in sources.astype(str) for name in source.split("|")}


if __name__ == "__main__":
    sys.exit(main())
