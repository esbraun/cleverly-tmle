"""The sequential property run of one S-l2 or S-l3 draw key (plan rev 7.3, 5.8; test 18 (d), (e)).

A key runs look by look (:data:`~tests.studies.few_cluster_sequential.LOOKS`). At each look its
open fit configurations fit the look interval's draws (``key_rows``, checkpointed by block), the
interval's moments block is written, every undecided cell of an open configuration is read on
its cumulative moments (:func:`~tests.studies.few_cluster_sequential.decide`), and decided
configurations leave the open set. The look's decisions and the open set are one JSON state file
renamed into place, so a restart between them cannot resume with a stale open set (plan review 7,
m5). The moments record holds one block per look interval (block ``i + 1`` for interval ``i``;
block 0 holds the audit draws, whose rows are kept), every block centred on its cell's first SE
shift, so the fast suite recomputes every look's statistics.

A *deferred* cell (plan 5.8, rev 7.8) lies at or below a count at which the pilot read its key
clearly red, so its verdict cannot move the key's floor. It is read at every look its configuration
reaches and holds no configuration open. When the run is finished, a deferred cell with no verdict
needs a red of its key at its own or a larger count (:func:`undecided`). :func:`run_resolution` runs
the configurations of the cells without one from replicate 0 in a directory of their own.

A *step key* draws a size law on the step latent (:data:`~.few_cluster_longitudinal_designs.STEP_LAWS`)
and gates only the estimates the step pilot licensed for clause 1 (plan 5.2).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import platform
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.studies import clustered_panel_laws as law
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_moments as fm
from tests.studies import few_cluster_sequential as seq

#: The per-key state file (decisions so far, open set, next look).
STATE: Final = "looks-state.json"
#: The published per-look decisions of a key.
LOOKS_FILE: Final = "property-looks.csv"
#: Draws whose arm rows are held at once, a multiple of the runner's checkpoint block.
SLICE: Final = 2 * designs.ROW_CHUNK
#: The columns every row of :data:`LOOKS_FILE` has beside its statistics.
LOOK_COLUMNS: Final[tuple[str, ...]] = (
    "cell",
    "fit",
    "look",
    "decision",
    "licensed",
    "heavy",
    "lost",
    "allowance",
)
#: The columns that name an estimate cell in the gates table.
CELL_NAMES: Final[tuple[str, ...]] = ("fit", "design", "sizes", "clusters", "estimand")
#: The columns of a floor key: the unit that takes a floor entry.
FLOOR_KEY: Final[tuple[str, ...]] = ("family", "design", "kind")
#: Every arm a moments row carries.
ARM_NAMES: Final[tuple[str, ...]] = tuple(arm for arm, _ in designs.ARMS)


def stem_of(fit: str, design: str, estimand: str, sizes: str, clusters: int) -> str:
    """An estimate cell's name without its arm."""
    return designs.cell_name(fit, design, estimand, sizes, clusters, "x").rsplit("__", 1)[0]


@dataclasses.dataclass(frozen=True)
class Gate:
    """What the declaration says of one estimate cell: whether it is in the study at all (the
    pilot removes a design's adverse rule, plan 5.9), whether clause 1 gates, whether the pilot
    read heavy-tailed standard errors, which bars a pass before the final look, and whether the
    cell is deferred: read, but holding no configuration open (plan 5.8)."""

    gated: bool = True
    licensed: bool = True
    heavy: bool = False
    deferred: bool = False


Gates = Callable[[str], Gate]


def stems_by_fit(
    key: tuple[str, str, int], spec: designs.Spec, gates: Gates | None = None
) -> dict[str, list[str]]:
    """Every gated estimate cell of each configuration fitting ``key`` (every declared cell
    without ``gates``)."""
    name, sizes, clusters = key
    design = law.DESIGNS_BY_NAME[name]
    stems = {
        fit: [stem_of(fit, name, e.name, sizes, clusters) for e in spec.estimands(name)]
        for fit in spec.fits_of(design, clusters)
    }
    if gates is None:
        return stems
    return {fit: [cell for cell in cells if gates(cell).gated] for fit, cells in stems.items()}


def excluded(
    key: tuple[str, str, int], spec: designs.Spec, gates: Gates
) -> dict[str, tuple[str, ...]]:
    """Per configuration, the regimens none of whose cells is gated: they leave the fit. A
    regimen with some cells gated and some not is refused, since its fit would report both.

    A step key gates single estimates, so it reads its size law's scaled key instead: its fit holds
    every regimen that one holds (plan 5.2)."""
    name, sizes, clusters = key
    sizes = designs.STEP_LAWS.get(sizes, sizes)
    out = {}
    for fit in spec.fits_of(law.DESIGNS_BY_NAME[name], clusters):
        reads: dict[str, set[bool]] = {}
        for e in spec.estimands(name):
            gated = gates(stem_of(fit, name, e.name, sizes, clusters)).gated
            reads.setdefault(e.regimen, set()).add(gated)
        mixed = [regimen for regimen, values in reads.items() if len(values) > 1]
        if mixed:
            raise ValueError(f"{fit} on {key}: regimens {mixed} are gated in part")
        gone = tuple(sorted(regimen for regimen, values in reads.items() if values == {False}))
        if gone:
            out[fit] = gone
    return out


def holding(stems: Mapping[str, Sequence[str]], gates: Gates) -> dict[str, list[str]]:
    """The cells of :func:`stems_by_fit` that hold their configuration open, by configuration; a
    configuration with none does not run."""
    held = {
        fit: [cell for cell in cells if not gates(cell).deferred] for fit, cells in stems.items()
    }
    return {fit: cells for fit, cells in held.items() if cells}


def stream_of(key: tuple[str, str, int]) -> str:
    """The property stream a key draws on."""
    if key[1] in designs.STEP_LAWS:
        return designs.PROPERTY_STEP_STREAM
    return designs.PROPERTY_STREAM


def gates_digest(key: tuple[str, str, int], spec: designs.Spec, gates: Gates) -> str:
    """The digest of every declared gate of ``key`` and the regimens they leave out of its fits,
    which its stamp carries."""
    cells = {
        cell: dataclasses.astuple(gates(cell))
        for cells in stems_by_fit(key, spec).values()
        for cell in cells
    }
    declared = {"cells": cells, "excluded": excluded(key, spec, gates)}
    return hashlib.sha256(json.dumps(declared, sort_keys=True).encode()).hexdigest()


def stamp_of(
    key: tuple[str, str, int],
    spec: designs.Spec,
    gates: Gates,
    *,
    looks: Sequence[int],
    stream: str,
) -> dict[str, Any]:
    """What a key's draws and decisions depend on beside its seeds: the declaration of its
    cells, the bounds, the looks, the code's commit and the numerical libraries. Every checkpoint
    carries it, and one with another stamp is refused."""
    return {
        "study": spec.slug,
        "key": list(key),
        "stream": stream,
        "looks": list(looks),
        "gates": gates_digest(key, spec, gates),
        "g_bounds": {name: str(value) for name, value in designs.G_BOUNDS.items()},
        "commit": _commit(),
        "versions": {
            "python": platform.python_version(),
            **{name: metadata.version(name) for name in ("numpy", "scipy", "pandas")},
            "scikit-learn": metadata.version("scikit-learn"),
        },
    }


@functools.cache
def _commit() -> str:
    """The checkout's commit, marked when a tracked file differs from it."""

    def git(*args: str) -> str:
        root = Path(__file__).resolve().parents[2]
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    changed = git("status", "--porcelain", "--untracked-files=no", "--", "src", "tests")
    return git("rev-parse", "HEAD") + ("+changes" if changed else "")


def _refuse_other(stamp: dict[str, Any], found: Any, where: Path) -> None:
    if found != stamp:
        other = found if isinstance(found, dict) else {}
        names = [name for name in stamp if other.get(name) != stamp[name]]
        raise ValueError(
            f"{where} was written under another declaration ({', '.join(names)} differ); "
            "finish it there, or use a new output and scratch directory"
        )


def reshift(block: pd.DataFrame, shift: pd.Series) -> pd.DataFrame:
    r"""``block``'s SE powers re-centred on ``shift`` (per cell): with :math:`d = s - c` and
    :math:`d' = s - c_0 = d + \Delta`, :math:`\sum d'^k = \sum_j \binom{k}{j}\Delta^{k-j}\sum d^j`
    (:math:`\sum d^0` is ``np``)."""
    out = block.copy()
    target = out["cell"].map(shift).fillna(out["shift"])
    delta = (out["shift"] - target).to_numpy()
    powers = [out["np"].to_numpy(), *(out[f"pd{k}"].to_numpy() for k in range(1, 5))]
    for k in range(1, 5):
        out[f"pd{k}"] = sum(math.comb(k, j) * delta ** (k - j) * powers[j] for j in range(k + 1))
    out["shift"] = target
    return out


def _record(cell: str, fit: str, look: int, decision: seq.Decision, gate: Gate) -> dict[str, Any]:
    """One row of :data:`LOOKS_FILE`."""
    return {
        "cell": cell,
        "fit": fit,
        "look": look,
        "decision": decision.decision,
        "licensed": gate.licensed,
        "heavy": gate.heavy,
        "lost": decision.lost,
        "allowance": decision.allowance,
        **decision.statistics,
    }


def empty_row() -> dict[str, float]:
    """The moments of a cell with no kept draw."""
    row = dict.fromkeys(fm.moments(_one(), arms=ARM_NAMES, audit=0).columns, 0.0)
    for name in ("emin", "truth_min", "scmin"):
        row[name] = math.inf
    for name in ("emax", "truth_max", "scmax", "sitmax"):
        row[name] = -math.inf
    del row["cell"], row["block"]
    return row


def _one() -> pd.DataFrame:
    frame = pd.DataFrame({"cell": ["c"], "replicate": [0], "truth": [0.0], "estimate": [0.0]})
    for arm in ARM_NAMES:
        for field, value in zip(fm.ARM_FIELDS, (1.0, 0, 1.0, 0.0, 1.0), strict=True):
            frame[f"{field}__{arm}"] = value
    return frame


def _atomic_json(path: Path, value: Any) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value))
    partial.replace(path)


def _write_state(path: Path, state: dict[str, Any]) -> None:
    """The look's decisions and the open set, in one rename (test 18 (d))."""
    _atomic_json(path, state)


def slices(first: int, last: int) -> list[tuple[int, int]]:
    """The draw ranges of one look interval, at most :data:`SLICE` draws each: a key's arm rows
    are held in memory one slice at a time."""
    return [(start, min(start + SLICE, last)) for start in range(first, last, SLICE)]


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial, index=False)
    partial.replace(path)


def _slice_stem(scratch: Path, first: int) -> Path:
    return scratch / f"slice-{first:06d}"


def _slice_done(scratch: Path, first: int) -> bool:
    """Whether a slice's files are all there (a partly restored directory may lack one)."""
    stem = _slice_stem(scratch, first)
    mark = stem.with_suffix(".json")
    if not (mark.exists() and stem.with_suffix(".parquet").exists()):
        return False
    return not json.loads(mark.read_text())["audit"] or (scratch / "audit.parquet").exists()


def _slice(
    key: tuple[str, str, int],
    bounds: tuple[int, int],
    fits: tuple[str, ...],
    *,
    spec: designs.Spec,
    stream: str,
    block: int,
    shift: dict[str, float],
    scratch: Path,
    stamp: dict[str, Any],
    exclude: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    """One slice's moments, lost records and CPU, written under ``scratch`` (the JSON file is
    the completion mark) and read back when they are there already.

    The first look's draws below :data:`~.few_cluster_longitudinal_designs.AUDIT_REPLICATES`
    are block 0, whose rows the audit file keeps; every other draw takes ``block``. The SE
    powers are centred on ``shift`` where a cell has one from an earlier slice."""
    first, last = bounds
    stem = _slice_stem(scratch, first)
    mark = stem.with_suffix(".json")
    own = {"stamp": stamp, "fits": list(fits), "draws": [first, last]}
    if _slice_done(scratch, first):
        found = json.loads(mark.read_text())
        _refuse_other(own, {name: found.get(name) for name in own}, mark)
    else:
        # The row checkpoints carry no mark of their own: the declaration is in their name, so
        # rows drawn under another one are never read back.
        digest = hashlib.sha256(json.dumps(own, sort_keys=True).encode()).hexdigest()[:16]
        chunks = scratch / f"chunks-{first:06d}-{digest}"
        rows = designs.key_rows(
            key, stream=stream, first=first, replicates=last, fits=fits, requested=last,
            checkpoint=chunks, spec=spec, exclude=exclude,
        )  # fmt: skip
        spent = {
            **own,
            "audit": first == 0 and not rows.empty,
            "lost": rows.attrs["lost"],
            "cpu": rows.attrs["cpu"],
        }
        rows.attrs = {}  # pandas copies attrs deeply at every operation
        if rows.empty:
            table = pd.DataFrame(columns=["cell", "block", *empty_row()])
        else:
            table = fm.moments(
                fm.wide(rows, arms=ARM_NAMES), arms=ARM_NAMES, audit=designs.AUDIT_REPLICATES
            )
            table["block"] = table["block"].where(table["block"] == 0, block)
            table = reshift(table, pd.Series(shift, dtype=float))
            if first == 0:
                _write_frame(
                    designs.audit_rows(rows, below=designs.AUDIT_REPLICATES),
                    scratch / "audit.parquet",
                )
        _write_frame(table, stem.with_suffix(".parquet"))
        _atomic_json(mark, spent)
        shutil.rmtree(chunks, ignore_errors=True)
    return {
        **json.loads(mark.read_text()),
        "moments": pd.read_parquet(stem.with_suffix(".parquet")),
    }


def run_key(
    key: tuple[str, str, int],
    *,
    spec: designs.Spec,
    output: Path,
    scratch: Path,
    gates: Gates,
    looks: Sequence[int] = seq.LOOKS,
    stream: str | None = None,
) -> dict[str, Any]:
    """Run one key look by look into ``output`` (decisions, moments, audit rows, lost records,
    CPU, final state) and return the state. The state and the slices (``slice-*``,
    ``audit.parquet``, a few megabytes a key) are checkpointed under ``scratch``, which a runner
    pushes so that another machine can resume the key; the per-draw rows there
    (``chunks-*``) stay local. The directory goes once the key is done. Every checkpoint and the
    finished key carry :func:`stamp_of`; one with another stamp is refused. ``stream`` defaults
    to the key's property stream (:func:`stream_of`)."""
    stream = stream_of(key) if stream is None else stream
    stamp = stamp_of(key, spec, gates, looks=looks, stream=stream)
    if (output / "done").exists():
        return _finished(output, stamp)
    path = scratch / STATE
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    name, sizes, clusters = key
    stems = stems_by_fit(key, spec, gates)
    holds = holding(stems, gates)
    exclude = excluded(key, spec, gates)
    fresh = {
        "stamp": stamp,
        "look": 0,
        "open": list(holds),
        "fits": [],
        "verdicts": {},
        "records": [],
    }
    state: dict[str, Any] = json.loads(path.read_text()) if path.exists() else fresh
    _refuse_other(stamp, state.get("stamp"), path)
    # A state whose finished looks lack a slice (a partly restored directory) starts over:
    # the draws are seeded by replicate, so the key's results are the same.
    finished = slices(0, looks[state["look"] - 1]) if state["look"] else []
    if not all(_slice_done(scratch, first) for first, _ in finished):
        state = fresh
    parts: list[dict[str, Any]] = []
    shift: dict[str, float] = {}

    def extend(index: int, fits: tuple[str, ...]) -> None:
        for bounds in slices(0 if index == 0 else looks[index - 1], looks[index]):
            part = _slice(
                key, bounds, fits, spec=spec, stream=stream, block=index + 1, shift=shift,
                scratch=scratch, stamp=stamp, exclude=exclude,
            )  # fmt: skip
            table = part["moments"]
            for cell, own in zip(table["cell"], table["shift"], strict=True):
                shift.setdefault(cell, float(own))
            parts.append(part)

    for index in range(state["look"]):  # the finished looks' slices, read back
        extend(index, tuple(state["fits"][index]))
    while state["open"] and state["look"] < len(looks):
        index = int(state["look"])
        look = looks[index]
        extend(index, tuple(state["open"]))
        lost: Counter[str] = Counter()
        for part in parts:
            for record in part["lost"]:
                fit, estimand = record["fit"], record["estimand"]
                lost.update(
                    [stem_of(fit, name, estimand, sizes, clusters)] if estimand else stems[fit]
                )
        tables = [part["moments"] for part in parts if not part["moments"].empty]
        rows = fm.combine(tables, blocks=False).set_index("cell").to_dict("index") if tables else {}
        verdicts, records = dict(state["verdicts"]), list(state["records"])
        for fit in state["open"]:
            for cell in stems[fit]:
                kept = round((rows.get(cell) or {"present": 0})["present"])
                if kept + lost[cell] != look:
                    raise RuntimeError(
                        f"{cell}: {kept} kept and {lost[cell]} lost draws at the {look} look"
                    )
                if cell in verdicts:
                    continue
                decision = seq.decide(
                    rows.get(cell) or empty_row(),
                    look=look,
                    lost=lost[cell],
                    licensed=gates(cell).licensed,
                    heavy=gates(cell).heavy,
                    final=index == len(looks) - 1,
                )
                records.append(_record(cell, fit, look, decision, gates(cell)))
                if decision.decision != seq.OPEN:
                    verdicts[cell] = {"decision": decision.decision, "look": look}
        still = [fit for fit in state["open"] if any(c not in verdicts for c in holds[fit])]
        state = {
            "stamp": stamp,
            "look": index + 1,
            "open": still,
            "fits": [*state["fits"], list(state["open"])],
            "verdicts": verdicts,
            "records": records,
        }
        _write_state(path, state)
    _publish(key, output, scratch, state, parts)
    return state


def _finished(directory: Path, stamp: dict[str, Any]) -> dict[str, Any]:
    """A finished key's state, refused under another stamp."""
    state = dict(json.loads((directory / STATE).read_text()))
    _refuse_other(stamp, state.get("stamp"), directory)
    return state


def _looks_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """The rows of :data:`LOOKS_FILE`; a key none of whose configurations runs has none."""
    return pd.DataFrame(records) if records else pd.DataFrame(columns=list(LOOK_COLUMNS))


def _publish(
    key: tuple[str, str, int],
    output: Path,
    scratch: Path,
    state: dict[str, Any],
    parts: Sequence[dict[str, Any]],
) -> None:
    """The key's published files, then its ``done`` mark; the scratch directory goes last."""
    _atomic_json(output / STATE, state)
    _looks_frame(state["records"]).to_csv(output / LOOKS_FILE, index=False)
    tables = [part["moments"] for part in parts if not part["moments"].empty]
    if tables:
        fm.combine(tables).to_parquet(output / "property-moments.parquet", index=False)
    lost = [record for part in parts for record in part["lost"]]
    pd.DataFrame(lost, columns=list(designs.LOST_COLUMNS)).to_csv(
        output / "property-lost.csv", index=False
    )
    name, sizes, clusters = key
    cpu = pd.DataFrame(
        [record for part in parts for record in part["cpu"]],
        columns=["fit", "replicate", "cpu_seconds"],
    )
    spent = cpu.groupby("fit").agg(
        replicates=("replicate", "size"), cpu_seconds=("cpu_seconds", "sum")
    )
    spent.reset_index().assign(design=name, sizes=sizes, clusters=clusters).to_csv(
        output / "key.csv", index=False
    )
    audit = scratch / "audit.parquet"
    if audit.exists():
        shutil.copyfile(audit, output / "property-audit-rows.parquet")
    (output / "done").write_text("done\n")
    shutil.rmtree(scratch, ignore_errors=True)


# --------------------------------------------------------------------------------- the replay


def replay(
    key: tuple[str, str, int],
    moments: pd.DataFrame,
    lost: pd.DataFrame,
    *,
    spec: designs.Spec,
    gates: Gates,
    looks: Sequence[int] = seq.LOOKS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The sequential rule read again off one key's committed record: a row per cell and look
    up to its deciding look, as :data:`LOOKS_FILE` holds them, and each configuration's draws. A
    configuration is read to the look that decides its last cell that is not deferred, where the run
    stopped it, so a deferred cell can end with no deciding look.

    Only the per-look moment blocks, the lost records and the declared gates are read, never the
    stored decisions. The blocks of the first ``i`` looks are blocks 0 to ``i``."""
    name, sizes, clusters = key
    stems = stems_by_fit(key, spec, gates)
    holds = holding(stems, gates)
    whole = lost["estimand"].fillna("") == ""
    records: list[dict[str, Any]] = []
    draws: dict[str, int] = {}
    cumulative = [
        fm.combine([block], blocks=False).set_index("cell").to_dict("index") if len(block) else {}
        for block in (moments.loc[moments["block"] <= i + 1] for i in range(len(looks)))
    ]
    for fit, held in holds.items():
        mine = lost["fit"] == fit
        waiting = list(stems[fit])
        for index, look in enumerate(looks):
            before = mine & (lost["replicate"] < look)
            fits_lost = int((before & whole).sum())
            own = lost.loc[before & ~whole, "estimand"].value_counts()
            missed = {stem_of(fit, name, str(e), sizes, clusters): int(n) for e, n in own.items()}
            still = []
            for cell in waiting:
                decision = seq.decide(
                    cumulative[index].get(cell) or empty_row(),
                    look=look,
                    lost=fits_lost + missed.get(cell, 0),
                    licensed=gates(cell).licensed,
                    heavy=gates(cell).heavy,
                    final=index == len(looks) - 1,
                )
                records.append(_record(cell, fit, look, decision, gates(cell)))
                if decision.decision == seq.OPEN:
                    still.append(cell)
            waiting = still
            draws[fit] = look
            if not set(still) & set(held):
                break
    return _looks_frame(records), draws


def replay_differences(
    key: tuple[str, str, int],
    directory: Path,
    *,
    spec: designs.Spec,
    gates: Gates,
    looks: Sequence[int] = seq.LOOKS,
) -> list[str]:
    """:func:`key_differences` of the files the driver published for one key, and whether its
    audit rows are there."""
    files = key_files(directory)
    out = key_differences(key, files, spec=spec, gates=gates, looks=looks)
    # The audit rows are the first slice's, so a key that lost all of it has none.
    if (files.moments["block"] == 0).any() and not files.audited:
        out.append("the audit rows are missing")
    return out


@dataclasses.dataclass(frozen=True)
class KeyFiles:
    """One key's part of the record: the per-look decisions, lost draws, moments and timing."""

    looks: pd.DataFrame
    lost: pd.DataFrame
    moments: pd.DataFrame
    timing: pd.DataFrame
    audited: bool = True


def key_files(directory: Path) -> KeyFiles:
    """Read the files :func:`run_key` published in ``directory``."""
    path = directory / "property-moments.parquet"
    return KeyFiles(
        looks=pd.read_csv(directory / LOOKS_FILE),
        lost=pd.read_csv(directory / "property-lost.csv", keep_default_na=False),
        moments=pd.read_parquet(path) if path.exists() else pd.DataFrame({"block": []}),
        timing=pd.read_csv(directory / "key.csv"),
        audited=(directory / "property-audit-rows.parquet").exists(),
    )


def key_differences(
    key: tuple[str, str, int],
    files: KeyFiles,
    *,
    spec: designs.Spec,
    gates: Gates,
    looks: Sequence[int] = seq.LOOKS,
) -> list[str]:
    """What one key's record holds that :func:`replay` does not reproduce: every look's
    decision, lost count and statistics, each configuration's draws, and the kept plus lost
    draws of every cell. An empty list is a record whose verdicts are its moments'."""
    stored, lost, moments = files.looks, files.lost, files.moments
    again, draws = replay(key, moments, lost, spec=spec, gates=gates, looks=looks)
    index = ["cell", "look"]
    left, right = stored.set_index(index).sort_index(), again.set_index(index).sort_index()
    if not left.index.equals(right.index):
        gap = left.index.symmetric_difference(right.index)
        return [f"{len(gap)} looks differ, e.g. {list(gap[:3])}"]
    out = []
    for column in ("fit", "decision", "licensed", "heavy", "lost", "allowance"):
        wrong = left.index[(left[column] != right[column]).to_numpy()]
        if len(wrong):
            out.append(f"{column}: {len(wrong)} rows differ, e.g. {list(wrong[:3])}")
    shown = [c for c in right if c.endswith(("_point", "_bound", "_kurtosis"))]
    for column in shown:
        if column not in left:
            out.append(f"{column} is missing")
            continue
        a = pd.to_numeric(left[column]).to_numpy(dtype=float)
        b = right[column].to_numpy(dtype=float)
        wrong = left.index[~np.isclose(a, b, rtol=1e-8, atol=1e-10, equal_nan=True)]
        if len(wrong):
            out.append(f"{column}: {len(wrong)} rows differ, e.g. {list(wrong[:3])}")
    ran = files.timing.set_index("fit")["replicates"].to_dict()
    if ran != draws:
        out.append(f"configurations ran {ran}, the replay needs {draws}")
    # Every cell keeps each draw it did not lose, once: the counts and the two id sums.
    ids = ["present", "rid1", "rid2"]
    kept = moments.groupby("cell")[ids].sum() if len(moments) else pd.DataFrame(columns=ids)
    name, sizes, clusters = key
    lost = lost.assign(whole=lost["estimand"] == "")
    short = []
    for fit, cells in stems_by_fit(key, spec, gates).items():
        mine = lost.loc[lost["fit"] == fit]
        for e in spec.estimands(name):
            cell = stem_of(fit, name, e.name, sizes, clusters)
            if cell not in cells:
                continue
            gone = mine.loc[mine["whole"] | (mine["estimand"] == e.name), "replicate"]
            n = draws.get(fit, 0)  # a configuration of deferred cells alone does not run
            want = np.array(
                [
                    n - len(gone),
                    n * (n - 1) // 2 - int(gone.sum()),
                    (n - 1) * n * (2 * n - 1) // 6 - int((gone**2).sum()),
                ]
            )
            have = kept.loc[cell].to_numpy(dtype=float) if cell in kept.index else np.zeros(3)
            if not np.array_equal(want, np.round(have)):
                short.append(cell)
    if short:
        out.append(f"{len(short)} cells whose kept and lost draws miss the count, e.g. {short[:3]}")
    return out


# --------------------------------------------------------------------------------- the shards


def pilot_costs(timing: pd.DataFrame) -> dict[tuple[str, str, int], float]:
    """Each key's expected CPU seconds, which pack the property shards: per configuration the
    pilot's rate (``cpu_seconds`` over ``replicates``) times its expected draws, the ``share`` of
    the cap that the pilot reading projects."""
    cost = timing["cpu_seconds"] / timing["replicates"] * timing["share"] * seq.LOOKS[-1]
    grouped = cost.groupby([timing["design"], timing["sizes"], timing["clusters"]]).sum()
    return {(str(d), str(s), int(c)): float(v) for (d, s, c), v in grouped.items()}


def _flag(value: Any, where: str) -> bool:
    """A declared flag; a blank or any text but ``True`` and ``False`` is refused."""
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if value in ("True", "False"):
        return bool(value == "True")
    raise ValueError(f"{where}: {value!r} is not a flag")


def declared(
    spec: designs.Spec, keys: Iterable[tuple[str, str, int]] | None = None
) -> pd.DataFrame:
    """Every declared estimate cell of ``keys`` (the study's own by default) with its family, kind
    and regimens."""
    msm = spec.slug == "few-cluster-longitudinal-msm"
    rows = [
        {
            "estimate_cell": stem_of(fit, name, e.name, sizes, clusters),
            "family": spec.family_of(fit),
            "fit": fit,
            "design": name,
            "sizes": sizes,
            "clusters": clusters,
            "estimand": e.name,
            # An MSM coefficient's kind is its fit's link.
            "kind": f"msm_{fit.rsplit('_', 1)[1]}" if msm else e.kind,
            "regimen": e.regimen,
        }
        for fit, name, sizes, clusters, e in designs.declared_cells(spec, keys)
    ]
    return pd.DataFrame(rows)


def step_pairs(table: pd.DataFrame) -> list[tuple[str, str]]:
    """The ``(design, size law)`` pairs of ``table`` on the step latent."""
    step = table.loc[table["sizes"].isin(designs.STEP_LAWS), ["design", "sizes"]]
    return sorted({(str(d), str(s)) for d, s in step.itertuples(index=False)})


def step_keys(spec: designs.Spec, pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str, int]]:
    """Every ladder count's draw key of the step ``pairs``."""
    counts = sorted({clusters for _, _, clusters in designs.keys(spec)})
    return [(design, sizes, clusters) for design, sizes in pairs for clusters in counts]


def property_keys(spec: designs.Spec, table: pd.DataFrame) -> list[tuple[str, str, int]]:
    """Every draw key of the property run: the study's own, then each step key on which the gates
    ``table`` gates an estimate."""
    step = table.loc[table["sizes"].isin(designs.STEP_LAWS)]
    gated = [_flag(value, "gated") for value in step["gated"]]
    have = {(str(r.design), str(r.sizes), int(r.clusters)) for r in step.loc[gated].itertuples()}
    return [*designs.keys(spec), *(k for k in step_keys(spec, step_pairs(table)) if k in have)]


def study_cells(
    spec: designs.Spec, table: pd.DataFrame, keys: Iterable[tuple[str, str, int]] | None = None
) -> pd.DataFrame:
    """Every gated estimate cell of ``keys`` (:func:`property_keys` by default), as
    :func:`declared` names it, with its flags as booleans."""
    chosen = property_keys(spec, table) if keys is None else keys
    out = declared(spec, chosen).merge(
        table, on=list(CELL_NAMES), how="left", validate="one_to_one"
    )
    for flag in (field.name for field in dataclasses.fields(Gate)):
        read = zip(out[flag], out["estimate_cell"], strict=True)
        out[flag] = np.array([_flag(value, cell) for value, cell in read], dtype=bool)
    return out.loc[out["gated"]].reset_index(drop=True)


def gates_of(table: pd.DataFrame, spec: designs.Spec) -> Gates:
    """Every estimate cell's :class:`Gate`, from the declared table (:data:`CELL_NAMES` and one
    column per flag). A declared cell the table lacks or repeats is refused: no default gates or
    exempts it. So is a row that names no declared cell, such as one of a misspelled size law.

    A size law on the step latent is declared by its rows, which must then cover every cell of its
    design at every count. It gates an estimate at every count of a family's ladder and under both
    mechanisms or nowhere, and only with its licence (plan 5.2)."""
    names = list(CELL_NAMES)
    if table.duplicated(names).any():
        raise ValueError("the declared table repeats a cell")
    by_stem = {}
    for row in table.to_dict("records"):
        stem = stem_of(
            row["fit"], row["design"], row["estimand"], row["sizes"], int(row["clusters"])
        )
        by_stem[stem] = Gate(**{f.name: _flag(row[f.name], stem) for f in dataclasses.fields(Gate)})
    if idle := [stem for stem, gate in by_stem.items() if gate.deferred and not gate.gated]:
        raise ValueError(f"{len(idle)} deferred cells are not gated, e.g. {idle[:3]}")
    steps = step_keys(spec, step_pairs(table))
    known = {
        stem_of(fit, name, e.name, sizes, clusters)
        for fit, name, sizes, clusters, e in designs.declared_cells(
            spec, [*designs.keys(spec), *steps]
        )
    }
    if missing := sorted(known - set(by_stem)):
        raise ValueError(f"{len(missing)} cells have no declared gate, e.g. {missing[:3]}")
    if unknown := sorted(set(by_stem) - known):
        raise ValueError(f"{len(unknown)} rows name no declared cell, e.g. {unknown[:3]}")
    joined: dict[tuple[str, ...], set[bool]] = {}
    for fit, name, sizes, clusters, e in designs.declared_cells(spec, steps):
        stem = stem_of(fit, name, e.name, sizes, clusters)
        gate = by_stem[stem]
        if gate.gated and not gate.licensed:
            raise ValueError(f"{stem}: a step cell joins the study only where clause 1 is licensed")
        # On S-l3 a configuration is also one link, which is one kind.
        place = (spec.family_of(fit), fit.rsplit("_", 1)[1] if spec.slug.endswith("msm") else "")
        joined.setdefault((*place, name, sizes, e.name), set()).add(gate.gated)
    if parted := [place for place, values in joined.items() if len(values) > 1]:
        raise ValueError(f"step estimates gated at some counts or mechanisms only: {parted[:3]}")
    return by_stem.__getitem__


# ------------------------------------------------------------------------------ the resolution


def verdicts_of(looks_: pd.DataFrame) -> dict[str, str]:
    """The verdict of every cell that :data:`LOOKS_FILE`'s rows decide."""
    decided = looks_.loc[looks_["decision"] != seq.OPEN]
    return dict(zip(decided["cell"], decided["decision"], strict=True))


def undecided(cells: pd.DataFrame, verdicts: Mapping[str, str]) -> pd.DataFrame:
    """The rows of ``cells`` (:func:`study_cells`) without a verdict, each with its key's red at the
    largest count: ``red_cell`` (the first by name) and ``red_clusters`` (0 when the key has none).

    A red is a cell whose decision is a fail on its gated components, the one the floors count. The
    red of a cell *stands* for another of its key at the same or a smaller count."""
    decision = cells["estimate_cell"].map(verdicts)
    key = list(FLOOR_KEY)
    reds = cells.loc[decision == seq.FAIL].sort_values(
        ["clusters", "estimate_cell"], ascending=[False, True]
    )
    top = reds.drop_duplicates(key)[[*key, "estimate_cell", "clusters"]].rename(
        columns={"estimate_cell": "red_cell", "clusters": "red_clusters"}
    )
    out = cells.loc[decision.isna()].merge(top, on=key, how="left")
    out["red_clusters"] = out["red_clusters"].fillna(0).astype(int)
    return out


def unresolved(cells: pd.DataFrame, verdicts: Mapping[str, str]) -> frozenset[str]:
    """The cells without a verdict for which no red stands: a resolution run must decide them."""
    left = undecided(cells, verdicts)
    return frozenset(left.loc[left["red_clusters"] < left["clusters"], "estimate_cell"])


def left_by_run(cells: pd.DataFrame, looks_: pd.DataFrame) -> frozenset[str]:
    """The cells a finished record's first run left to its resolution, read off the record's looks.
    That run stopped each configuration at the last deciding look of the cells that are not
    deferred, so a verdict of a later look is the resolution's."""
    configuration = ["fit", "design", "sizes", "clusters"]
    decided = cells.rename(columns={"estimate_cell": "cell"}).merge(
        looks_.loc[looks_["decision"] != seq.OPEN, ["cell", "look", "decision"]], on="cell"
    )
    held = decided.loc[~decided["deferred"]]
    stops = held.groupby(configuration)["look"].max().rename("stop").reset_index()
    first = decided.merge(stops, on=configuration)
    return unresolved(cells, verdicts_of(first.loc[first["look"] <= first["stop"]]))


def released_gates(gates: Gates, released: frozenset[str]) -> Gates:
    """``gates`` with the deferral of the ``released`` cells ended: what the finished record was run
    under, its resolution included."""

    def read(cell: str) -> Gate:
        gate = gates(cell)
        return dataclasses.replace(gate, deferred=False) if cell in released else gate

    return read


def resolution_gates(gates: Gates, cells: frozenset[str]) -> Gates:
    """The gates of the run that decides ``cells``: they alone hold a configuration open. Any other
    cell that held one was decided before the look at which the earlier run left ``cells`` open."""

    def read(cell: str) -> Gate:
        gate = gates(cell)
        return dataclasses.replace(gate, deferred=gate.gated and cell not in cells)

    return read


def read_runs(
    run: Path,
    resolution: Path | None,
    read: Callable[[Path, tuple[str, str, int], Gates], Mapping[str, str]],
    *,
    spec: designs.Spec,
    table: pd.DataFrame,
    keys: Sequence[tuple[str, str, int]] | None = None,
) -> tuple[dict[str, str], frozenset[str]]:
    """Every cell's verdict in a finished property run and its ``resolution``, and the cells that
    the resolution is for (:func:`unresolved` of the run). One resolution is enough: it decides
    each of them, and it takes no red from any other cell. The ``rerun`` stage of plan 5.0 is not
    read here: it exists only for a key whose sizing is at the cap, and neither study has one.

    ``read(root, key, gates)`` checks one finished key under the gates it must have run under and
    returns its verdicts.

    Raises
    ------
    RuntimeError
        When a directory lacks a key it must hold, or holds another.
    ValueError
        When a resolution is given and the run left no cell for it.
    """
    gates = gates_of(table, spec)
    chosen = list(keys or property_keys(spec, table))
    verdicts: dict[str, str] = {}

    def collect(root: Path, wanted: Iterable[tuple[str, str, int]], own: Gates) -> None:
        labels = {designs.key_label(key): key for key in wanted}
        found = {path.parent.name for path in root.glob("*/done")}
        if found != set(labels):
            missing, extra = sorted(set(labels) - found), sorted(found - set(labels))
            raise RuntimeError(
                f"{root}: unfinished keys {missing[:5]} ({len(missing)}); unknown {extra[:5]}"
            )
        for _, key in sorted(labels.items()):
            verdicts.update(read(root, key, own))

    collect(Path(run), chosen, gates)
    cells = study_cells(spec, table, chosen)
    left = unresolved(cells, verdicts)
    if resolution is not None:
        if not left:
            raise ValueError(f"{resolution}: the run leaves no cell to resolve")
        collect(Path(resolution), _keys_of(cells, left), resolution_gates(gates, left))
    return verdicts, left


def _keys_of(cells: pd.DataFrame, chosen: frozenset[str]) -> list[tuple[str, str, int]]:
    """The draw keys of the ``chosen`` estimate cells."""
    rows = cells.loc[cells["estimate_cell"].isin(chosen), ["design", "sizes", "clusters"]]
    return sorted({(str(d), str(s), int(c)) for d, s, c in rows.itertuples(index=False)})


def merged(first: KeyFiles, second: KeyFiles) -> KeyFiles:
    """One key's files with every configuration that ``second`` ran taken from ``second``."""
    ran = set(second.timing["fit"])

    def both(one: pd.DataFrame, two: pd.DataFrame, fit: Callable[[pd.DataFrame], Any]) -> Any:
        kept = one.loc[~fit(one).isin(ran)] if len(one) else one
        frames = [frame for frame in (kept, two) if len(frame)]
        return pd.concat(frames, ignore_index=True) if frames else one

    return KeyFiles(
        looks=both(first.looks, second.looks, lambda f: f["fit"]),
        lost=both(first.lost, second.lost, lambda f: f["fit"]),
        moments=both(first.moments, second.moments, lambda f: fit_of(f["cell"])),
        timing=both(first.timing, second.timing, lambda f: f["fit"]),
    )


def fit_of(cells: pd.Series) -> pd.Series:
    """The configuration of each cell name."""
    return cells.str.split("-", n=1).str[0]


def run_shard(
    spec: designs.Spec,
    *,
    shard: int,
    shards: int,
    output: Path,
    scratch: Path,
    timing: pd.DataFrame,
    table: pd.DataFrame,
) -> list[str]:
    """Run every key of one shard; a finished key is skipped, a stopped one resumes."""
    costs = pilot_costs(timing)
    _refuse_changes()
    if set(costs) != set(property_keys(spec, table)):
        raise ValueError("the pilot timing does not cover exactly the study's keys")
    return _run_keys(
        designs.pack(costs, shards)[shard],
        spec=spec, output=output, scratch=scratch, gates=gates_of(table, spec),
    )  # fmt: skip


def _refuse_changes() -> None:
    if _commit().endswith("+changes"):
        raise RuntimeError("the checkout differs from its commit; a property run needs a clean one")


def _run_keys(
    keys: Iterable[tuple[str, str, int]],
    *,
    spec: designs.Spec,
    output: Path,
    scratch: Path,
    gates: Gates,
    looks: Sequence[int] = seq.LOOKS,
) -> list[str]:
    labels = []
    for key in keys:
        label = designs.key_label(key)
        run_key(
            key, spec=spec, output=output / label, scratch=scratch / label, gates=gates, looks=looks
        )
        labels.append(label)
    return labels


def run_resolution(
    spec: designs.Spec,
    *,
    run: Path,
    shard: int,
    shards: int,
    output: Path,
    scratch: Path,
    timing: pd.DataFrame,
    table: pd.DataFrame,
    looks: Sequence[int] = seq.LOOKS,
    keys: Sequence[tuple[str, str, int]] | None = None,
) -> list[str] | None:
    """Run one shard of the resolution of ``run``, the finished property run, into ``output``, a
    directory of its own.

    It fits the configurations of every cell that has neither a verdict nor a standing red
    (:func:`unresolved`) again from replicate 0 on the same stream and looks, until those cells are
    decided. The draws are seeded by replicate, so each verdict is the one a run without deferral
    gives. A run under another commit, library version or gates table is refused. With no cell left
    it runs nothing and returns ``None``."""
    _refuse_changes()

    def read(root: Path, key: tuple[str, str, int], gates: Gates) -> dict[str, str]:
        stamp = stamp_of(key, spec, gates, looks=looks, stream=stream_of(key))
        state = _finished(root / designs.key_label(key), stamp)
        return {cell: verdict["decision"] for cell, verdict in state["verdicts"].items()}

    if Path(output).resolve() == Path(run).resolve():
        raise ValueError("the resolution needs a directory of its own")
    _, left = read_runs(run, None, read, spec=spec, table=table, keys=keys)
    if not left:
        return None
    cells = study_cells(spec, table, keys)
    cells = cells.loc[cells["estimate_cell"].isin(left)]
    names = ["fit", "design", "sizes", "clusters"]
    # The run goes on until the cells are decided, so it is priced at the cap.
    rates = timing.merge(cells[names].drop_duplicates(), on=names).assign(share=1.0)
    if len(rates) != len(cells[names].drop_duplicates()):
        raise ValueError("the pilot timing does not cover the configurations to resolve")
    costs = pilot_costs(rates)
    return _run_keys(
        designs.pack(costs, shards)[shard],
        spec=spec, output=output, scratch=scratch, looks=looks,
        gates=resolution_gates(gates_of(table, spec), left),
    )  # fmt: skip


def main() -> None:
    """Run one shard of the S-l2 or S-l3 property run, or of its resolution (``--resolve``)."""
    import argparse

    from tests.studies import few_cluster_longitudinal_msm as msm

    specs = {"s-l2": designs.S_L2, "s-l3": msm.S_L3}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=sorted(specs))
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True, help="the committed pilot timing")
    parser.add_argument("--gates", type=Path, required=True, help="the declared gates")
    parser.add_argument(
        "--resolve",
        type=Path,
        default=None,
        metavar="RUN",
        help="decide the cells that this finished run leaves without a verdict or a standing red",
    )
    parser.add_argument(
        "--only",
        action="append",
        metavar="DESIGN",
        help="restrict both phases to these designs (repeatable)",
    )
    args = parser.parse_args()
    spec = specs[args.study]
    if args.only:
        unknown = set(args.only).difference(spec.designs)
        if unknown:
            parser.error(f"unknown designs for {args.study}: {sorted(unknown)}")
        spec = dataclasses.replace(spec, designs=tuple(d for d in spec.designs if d in args.only))
    settings: dict[str, Any] = {
        "shard": args.shard,
        "shards": args.shards,
        "output": args.output,
        "scratch": args.scratch,
        "timing": pd.read_csv(args.timing),
        "table": pd.read_csv(args.gates),
    }
    if args.only:
        # Step keys come from the gates table, ordinary keys from the specification.
        for key in ("timing", "table"):
            frame = settings[key]
            settings[key] = frame.loc[frame["design"].isin(spec.designs)]
    if args.resolve:
        resolved = run_resolution(spec, run=args.resolve, **settings)
        if resolved is None:
            print("nothing to resolve: every gated cell has a verdict or a standing red")
            return
        labels = resolved
    else:
        labels = run_shard(spec, **settings)
    print(f"shard {args.shard} of {args.shards}: {len(labels)} keys done")


__all__ = [
    "CELL_NAMES",
    "FLOOR_KEY",
    "LOOKS_FILE",
    "STATE",
    "Gate",
    "KeyFiles",
    "declared",
    "empty_row",
    "excluded",
    "fit_of",
    "gates_digest",
    "gates_of",
    "holding",
    "key_differences",
    "key_files",
    "left_by_run",
    "merged",
    "pilot_costs",
    "property_keys",
    "read_runs",
    "released_gates",
    "replay",
    "replay_differences",
    "reshift",
    "resolution_gates",
    "run_key",
    "run_resolution",
    "run_shard",
    "slices",
    "stamp_of",
    "stem_of",
    "stems_by_fit",
    "step_keys",
    "step_pairs",
    "stream_of",
    "study_cells",
    "undecided",
    "unresolved",
    "verdicts_of",
]


if __name__ == "__main__":
    main()
