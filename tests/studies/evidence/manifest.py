"""What a published artefact set says about where it came from.

The reference side of a comparison is pinned by construction -- a container digest and two
package commits -- so recording it is easy and it was recorded.  The subject side is
whatever was in the working tree, and writing down the literal words "working tree" records
nothing: it cannot distinguish the run that produced these numbers from any later state of
the repository.  What makes the artefacts non-stale is re-execution, which the study's own
tests do; what this file adds is the identification a reader needs to reproduce a run and a
bisecting developer needs to place one.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pandas.api.types import union_categoricals

from tests.studies.evidence.checkout import omitted, refuse_partial
from tests.studies.evidence.registry import ROOT, StudyRecord

UNKNOWN = "unknown"

#: The one line ending a published artefact may contain.
#:
#: These bytes are hashed below and the hash is committed, so they have to be a property of
#: the study rather than of the machine that ran it.  ``pandas.to_csv`` and
#: :meth:`pathlib.Path.write_text` both default to ``os.linesep``, which is CRLF on Windows;
#: git then stores LF in the blob, so the recorded digest verifies on the machine that wrote
#: it and nowhere else.  ``.gitattributes`` pins the checkout side of the same agreement.
#: The uncompressed tables are the ones that can break -- git leaves ``.csv.gz`` alone as
#: binary -- but the archives are written the same way so regenerating on two platforms
#: produces one answer rather than two that differ invisibly.
NEWLINE = "\n"


def hashes(paths: Iterable[Path]) -> dict[str, str]:
    """Digest each published artefact, keyed by the name it has in the study's directory.

    A row file published in parts (:func:`row_parts`) is hashed part by part.
    """
    return {
        part.name: hashlib.sha256(part.read_bytes()).hexdigest()
        for path in paths
        for part in row_parts(path)
    }


def reference_hashes(paths: Iterable[Path]) -> dict[str, str]:
    """Digest each reference source, keyed by its path from the repository root.

    Not :func:`hashes`, and the difference is not cosmetic.  An artefact is *in* the study's
    directory, so its bare name locates it.  A reference source need not be: two studies can
    share one Docker context and one sourced adapter, which is what
    :attr:`~tests.canonical.regenerate.Reference.build_context` and ``runner_root`` exist for.
    Keyed by bare name, those shared files resolve to paths that do not exist under either
    study, and the manifest check reads as a missing file rather than as a shared one.  A
    repository-relative key locates both cases, which is what ``study_module_sha256`` already
    does for the same reason.
    """
    return {
        path.resolve().relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def write_csv(frame: Any, path: Path, **options: Any) -> None:
    """Write one published table with the line ending :data:`NEWLINE` fixes."""
    frame.to_csv(path, index=False, lineterminator=NEWLINE, **options)


#: A row file larger than this is rewritten in the compact form of :func:`write_rows`
#: (GitHub refuses files over 100 MB; ``few-cluster-floor-tmle`` wrote 105 MB plainly).
COMPACT_BYTES = 90_000_000


#: A row file still larger than this in its compact form is published as numbered parts
#: (:func:`row_parts`), each of at most this many bytes.
PART_BYTES = COMPACT_BYTES

#: The size :func:`row_parts` cuts toward, at a cell boundary.
PART_TARGET_BYTES = 75_000_000

#: The columns whose run of equal values a part never splits: one ``(property, cell)``.
PART_KEYS = ("property", "cell")

_PART = re.compile(r"\.part-(\d{3})$")


def part_path(path: Path, number: int) -> Path:
    """The ``number``-th part of the row file ``path``, counted from one."""
    return path.with_name(f"{path.stem}.part-{number:03d}{path.suffix}")


def row_parts(path: Path) -> list[Path]:
    """The files that hold the row file ``path``: itself, else its numbered parts in order.

    A path that is neither comes back alone, so a read of it fails as a missing file.

    Parameters
    ----------
    path : pathlib.Path
        The row file, such as ``property-replicates.parquet``.

    Returns
    -------
    list of pathlib.Path
        ``[path]``, or the parts.
    """
    if path.exists() or not path.parent.is_dir():
        return [path]
    parts = sorted(
        (
            candidate
            for candidate in path.parent.glob(f"{path.stem}.part-*{path.suffix}")
            if _PART.search(candidate.stem)
        ),
        key=lambda candidate: candidate.name,
    )
    return parts or [path]


def row_file_exists(path: Path) -> bool:
    """Whether the row file ``path`` is published, whole or in parts.

    A caller branches on the answer, so a lean checkout that leaves out rows of the same directory
    raises ``RuntimeError`` rather than answer no.
    """
    if row_parts(path)[0].exists():
        return True
    refuse_partial(path.parent)
    return False


def row_file_committed(path: Path) -> bool:
    """Whether the row file ``path`` is on disk or is one that a lean checkout leaves out.

    For a list of studies, which must not shrink in a lean checkout. A study whose rows are left
    out stays listed, and a read of them fails.
    """
    if row_parts(path)[0].exists():
        return True
    names = {name.rsplit("/", 1)[-1] for name in omitted(path.parent)}
    parts = f"{path.stem}.part-*{path.suffix}"
    return path.name in names or any(fnmatch.fnmatchcase(name, parts) for name in names)


def remove_row_file(path: Path) -> None:
    """Delete the row file ``path`` and every part of it."""
    path.unlink(missing_ok=True)
    for part in path.parent.glob(f"{path.stem}.part-*{path.suffix}"):
        if _PART.search(part.stem):
            part.unlink()


def row_schema(path: Path) -> pa.Schema:
    """The Arrow schema of the row file ``path``, whole or in parts."""
    return pq.read_schema(row_parts(path)[0])


def row_count(path: Path) -> int:
    """The rows of the row file ``path``, whole or in parts."""
    return sum(pq.read_metadata(part).num_rows for part in row_parts(path))


#: A frame of more cells than this is written through its CSV text on disk
#: (:func:`write_spooled_rows`), so the text, the frame read back and the table are never in
#: memory whole beside it.
SPOOL_CELLS = 20_000_000

#: About how many bytes of read-back columns one pass over a spooled CSV text holds.
SPOOL_PASS_BYTES = 1 << 30


def write_rows(frame: pd.DataFrame, path: Path, dtype: Mapping[str, Any] | None = None) -> None:
    """Write one published row file as Parquet, as a function of the rows' CSV text.

    The writer reads the CSV text of ``frame`` back with ``float_precision="round_trip"``
    before it writes.  Two frames with one CSV text therefore give one table and one schema,
    whatever their in-memory dtypes.  The file holds no index and no pandas schema metadata,
    and zstd compresses it.  A file above :data:`COMPACT_BYTES` is rewritten in a compact
    form that decodes to the same table.  A compact form above :data:`PART_BYTES` is
    published as numbered compact parts instead, cut between cells (:func:`row_parts`).
    :func:`read_rows` returns the rows, and :func:`csv_text` returns
    their CSV text.  A frame of more than :data:`SPOOL_CELLS` cells goes through
    :func:`spool_rows` and :func:`write_spooled_rows`, which write the same bytes.

    Parameters
    ----------
    frame : pandas.DataFrame
        The rows.
    path : pathlib.Path
        The file to write.
    dtype : mapping of str to type, optional
        The column types the CSV text is read with, such as text for a column that can hold
        only missing values.  The default infers each type.
    """
    if frame.size > SPOOL_CELLS:
        write_spooled_rows(spool_rows(frame, path.parent), path, dtype)
        return
    rows = pd.read_csv(io.BytesIO(csv_text(frame)), float_precision="round_trip", dtype=dtype)
    _write_table(pa.Table.from_pandas(rows, preserve_index=False), path)


def spool_rows(frame: pd.DataFrame, directory: Path) -> Path:
    """Write the CSV text of ``frame`` (:func:`csv_text`) to a new file in ``directory``.

    pandas writes the text in chunks, so it is never in memory whole.  The file is the input
    of :func:`write_spooled_rows`, and a caller may drop ``frame`` in between.

    Parameters
    ----------
    frame : pandas.DataFrame
        The rows.
    directory : pathlib.Path
        Where the file goes, on disk rather than in a memory-backed temporary directory.

    Returns
    -------
    pathlib.Path
        The file.
    """
    handle, name = tempfile.mkstemp(prefix=".rows-", suffix=".csv", dir=directory)
    os.close(handle)
    frame.to_csv(name, index=False, lineterminator=NEWLINE)
    return Path(name)


def write_spooled_rows(spooled: Path, path: Path, dtype: Mapping[str, Any] | None = None) -> None:
    """:func:`write_rows` for the frame whose CSV text :func:`spool_rows` wrote, then delete it.

    The text is read back a few columns per pass (``usecols``).  The parser infers each
    column alone, in row chunks whose length depends on the width of the whole text, so each
    column is the one a read of every column gives.  Each column's Arrow array goes to a file
    beside ``spooled`` and is memory-mapped back, so the table that Parquet takes is held in
    file pages, not in the process's own memory.

    Parameters
    ----------
    spooled : pathlib.Path
        The CSV text, from :func:`spool_rows`.
    path : pathlib.Path
        The file to write.
    dtype : mapping of str to type, optional
        As :func:`write_rows` takes it.
    """
    try:
        names = list(pd.read_csv(spooled, nrows=0).columns)
        # A column read back takes about as many bytes as its text.
        per_pass = max(1, SPOOL_PASS_BYTES * len(names) // max(1, spooled.stat().st_size))
        with tempfile.TemporaryDirectory(prefix=".columns-", dir=spooled.parent) as scratch:
            for start in range(0, len(names), per_pass):
                positions = list(range(start, min(start + per_pass, len(names))))
                part = pd.read_csv(
                    spooled, usecols=positions, float_precision="round_trip", dtype=dtype
                )
                table = pa.Table.from_pandas(part, preserve_index=False)
                del part
                for position in positions:
                    column = table.column(position - start)
                    file = Path(scratch) / f"{position}.arrow"
                    schema = pa.schema([pa.field("value", column.type)])
                    with pa.OSFile(str(file), "wb") as sink, pa.ipc.new_file(sink, schema) as out:
                        for chunk in column.chunks:
                            out.write_batch(pa.record_batch([chunk], schema=schema))
                del table
                pa.default_memory_pool().release_unused()
            _write_table(_mapped_table(Path(scratch), names), path)
    finally:
        spooled.unlink(missing_ok=True)


def _mapped_table(scratch: Path, names: list[str]) -> pa.Table:
    """The table of the column files :func:`write_spooled_rows` wrote to ``scratch``.

    Each file is memory-mapped and its map closed once its column is read; the columns keep
    the mapped pages alive until the table is dropped.  No reader outlives this call, so once
    the caller drops the table nothing holds a file open.  Windows cannot delete a file that
    is still open, and a reader left open made the scratch folder's removal fail (WinError 32).
    """
    columns: list[pa.ChunkedArray] = []
    for position in range(len(names)):
        with pa.memory_map(str(scratch / f"{position}.arrow")) as source:
            columns.append(pa.ipc.open_file(source).read_all().column(0))
    return pa.Table.from_arrays(columns, names=names)


def _write_table(table: pa.Table, path: Path) -> None:
    table = table.replace_schema_metadata(None)
    # A run's file replaces every part an earlier run left, and its parts replace the file.
    remove_row_file(path)
    pq.write_table(table, path, compression="zstd")
    if path.stat().st_size > COMPACT_BYTES:
        # GitHub refuses a file over 100 MB.
        _write_compact(table, path)
    if path.stat().st_size > PART_BYTES:
        compact = path.stat().st_size
        path.unlink()
        _write_parts(table, path, compact)


def _write_compact(table: pa.Table, path: Path) -> None:
    """The compact form of a row file: the same table, its floats byte-stream split, one row
    group, zstd at its highest level."""
    floats = [field.name for field in table.schema if pa.types.is_floating(field.type)]
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=19,
        use_dictionary=[field.name for field in table.schema if field.name not in floats],
        column_encoding=dict.fromkeys(floats, "BYTE_STREAM_SPLIT"),
        row_group_size=max(table.num_rows, 1),
    )


def _cell_starts(table: pa.Table) -> np.ndarray:
    """The rows of ``table`` that begin a run of one :data:`PART_KEYS` value, then its end."""
    rows = table.num_rows
    keys = [name for name in PART_KEYS if name in table.schema.names]
    if not keys or rows < 2:
        return np.arange(rows + 1) if not keys else np.array([0, rows])
    changed = np.zeros(rows - 1, dtype=bool)
    for name in keys:
        column = table.column(name)
        before, after = column.slice(0, rows - 1), column.slice(1)
        differs = pc.fill_null(pc.not_equal(before, after), False)
        nulls = pc.xor(pc.is_null(before), pc.is_null(after))
        changed |= pc.or_(differs, nulls).to_numpy(zero_copy_only=False)
    return np.concatenate([[0], np.flatnonzero(changed) + 1, [rows]])


def _write_parts(table: pa.Table, path: Path, compact: int) -> None:
    """Write ``table`` in compact parts of at most :data:`PART_BYTES`, cut between cells.

    Each part takes the whole cells, in the table's order, that bring it nearest
    :data:`PART_TARGET_BYTES` at the compact file's ``compact`` bytes per row, and fewer when
    its own compact form is too large.  A single cell larger than the limit is refused.
    """
    starts = _cell_starts(table)
    per_row = compact / max(1, table.num_rows)
    start, number = 0, 1
    while start < table.num_rows:
        # The end of the first whole cell from ``start``: the shortest part there is.
        shortest = int(starts[np.searchsorted(starts, start, side="right")])
        target = float(PART_TARGET_BYTES)
        while True:
            wanted = start + max(1, int(target / per_row))
            end = max(shortest, int(starts[np.searchsorted(starts, wanted, side="right") - 1]))
            part = part_path(path, number)
            _write_compact(table.slice(start, end - start), part)
            size = part.stat().st_size
            if size <= PART_BYTES:
                break
            if end == shortest:
                raise ValueError(
                    f"{path.name}: the cell at row {start} takes {size} bytes in compact form, "
                    f"over the part limit of {PART_BYTES}"
                )
            target = 0.9 * target * PART_BYTES / size
        start, number = end, number + 1


def read_rows(path: Path | IO[bytes], columns: list[str] | None = None) -> pd.DataFrame:
    """Read one published row file written by :func:`write_rows`.

    Parameters
    ----------
    path : pathlib.Path or binary file object
        A Parquet row file, or its bytes in a file object.
    columns : list of str, optional
        The columns to read.  The default reads every column.

    Returns
    -------
    pandas.DataFrame
        The rows, with a default index.  A file published in parts (:func:`row_parts`) reads
        as the whole file would.
    """
    if isinstance(path, Path):
        parts = row_parts(path)
        if parts != [path]:
            return _read_parts(parts, columns)
    return read_rows_table(pq.read_table(path, columns=columns))


def read_rows_table(table: pa.Table) -> pd.DataFrame:
    """The frame :func:`read_rows` makes of a row file's Arrow ``table``."""
    for position, field in enumerate(table.schema):
        column = table.column(position)
        if column.num_chunks > 1 and (
            pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
        ):
            # pandas keeps a string column as Arrow chunks, and taking rows across dozens of
            # chunks cost a tenth of a second per cell on a study of millions of rows.
            table = table.set_column(position, field, pa.chunked_array([column.combine_chunks()]))
    frame = table.to_pandas()
    del table
    # Arrow's allocator keeps the freed table for reuse, about the frame's size again on a
    # study of millions of rows, and the evidence tests hold the frame for a whole study.
    pa.default_memory_pool().release_unused()
    return frame


def read_row_columns(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Some columns of a row file, each text column as a ``Categorical`` of sorted categories.

    A check that reads a few columns of a study of tens of millions of rows holds its text
    keys as codes, a byte or two a row where the text took tens.  Grouping by a column gives
    the groups :func:`read_rows` gives, in the same order.

    Parameters
    ----------
    path : pathlib.Path
        The row file, whole or in parts.
    columns : Sequence of str
        The columns to read.

    Returns
    -------
    pandas.DataFrame
        The columns, with a default index.
    """
    names = list(columns)
    schema = row_schema(path)
    texts = [
        name
        for name in names
        if pa.types.is_string(schema.field(name).type)
        or pa.types.is_large_string(schema.field(name).type)
    ]
    frames = [
        pq.read_table(part, columns=names, read_dictionary=texts).to_pandas(split_blocks=True)
        for part in row_parts(path)
    ]
    out: dict[str, pd.Series] = {}
    for name in names:
        pieces = [frame.pop(name) for frame in frames]
        out[name] = (
            pd.Series(union_categoricals(pieces, sort_categories=True))
            if name in texts
            else pd.concat(pieces, ignore_index=True)
        )
        # Each part's column goes as soon as the joined column holds it.
        del pieces
    pa.default_memory_pool().release_unused()
    return pd.DataFrame(out, copy=False)


def _read_parts(parts: list[Path], columns: list[str] | None) -> pd.DataFrame:
    """The rows of a file published in parts, read one column at a time.

    Each column is its parts' chunks joined, converted as a read of the whole file converts
    it, so the process holds the frame and one column's table, not the frame twice.
    """
    names = pq.read_schema(parts[0]).names if columns is None else list(columns)
    out: dict[str, pd.Series] = {}
    for name in names:
        column = pa.concat_tables(pq.read_table(part, columns=[name]) for part in parts)
        out[name] = read_rows_table(column)[name]
        del column
        pa.default_memory_pool().release_unused()
    return pd.DataFrame(out, copy=False)


def csv_text(frame: pd.DataFrame) -> bytes:
    """The canonical CSV text of a row frame, with the line ending :data:`NEWLINE` fixes.

    The seed-repair receipts hash lines of this text, and a row file in Parquet has no lines
    of its own.

    Parameters
    ----------
    frame : pandas.DataFrame
        The rows, such as the result of :func:`read_rows`.

    Returns
    -------
    bytes
        The UTF-8 text :func:`write_csv` writes for the frame.
    """
    return frame.to_csv(index=False, lineterminator=NEWLINE).encode()


def write_lines(path: Path, text: str) -> None:
    """Write one published document with the line ending :data:`NEWLINE` fixes."""
    path.write_text(text, encoding="utf-8", newline=NEWLINE)


def _git(*arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN
    return completed.stdout.strip()


def provenance() -> dict[str, Any]:
    """Version and revision of everything on the subject side of the comparison."""
    import platform

    import joblib
    import numpy
    import pandas
    import scipy
    import sklearn

    import cleverly

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    lock = ROOT / "uv.lock"
    return {
        "cleverly_version": cleverly.__version__,
        "cleverly_commit": commit,
        "cleverly_worktree_clean": status == "" if status != UNKNOWN else None,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "dependency_lock_sha256": (
            hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None
        ),
    }


#: The declared stack of the declared run in progress, which :func:`declared_stack` sets.
_DECLARED_STACK: dict[str, str] | None = None


def stack_differences(
    declared: Mapping[str, str], subject: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Each version of ``declared`` that ``subject`` does not record, keyed by its field.

    ``declared`` is keyed as :func:`provenance` keys its versions (``python``, ``numpy``,
    ``scikit_learn``, ...).  Each difference holds the ``declared`` version and the one the
    run ``ran``.
    """
    return {
        name: {"declared": version, "ran": subject.get(name)}
        for name, version in declared.items()
        if subject.get(name) != version
    }


@contextlib.contextmanager
def declared_stack(stack: Mapping[str, str]) -> Iterator[None]:
    """Record ``stack``, and the run's differences from it, in each manifest written inside.

    The stack is a record, not a gate: a run on another stack writes its manifest, and
    ``generated_with.declared_stack`` names each difference so that a reader can tell the
    run's stack from the study's.
    """
    global _DECLARED_STACK
    previous, _DECLARED_STACK = _DECLARED_STACK, dict(stack)
    try:
        yield
    finally:
        _DECLARED_STACK = previous


#: The shards a merged run joins, which :func:`merged_shards` sets.
_SHARDS: list[dict[str, Any]] | None = None


@contextlib.contextmanager
def merged_shards(shards: Iterable[Mapping[str, Any]]) -> Iterator[None]:
    """Record ``shards`` in each manifest written inside, as ``generated_with.shards``.

    A declared run split across machines (``continuous-time-longitudinal``'s ``--shard`` and
    ``--merge``) fits each shard at the same commit and joins their checkpoints.  Each entry
    names a shard, the commit it ran at and its runtime.  Every other field of the manifest is
    the one an unsharded run writes.
    """
    global _SHARDS
    previous, _SHARDS = _SHARDS, [dict(shard) for shard in shards]
    try:
        yield
    finally:
        _SHARDS = previous


def study_module_hashes(record: StudyRecord) -> dict[str, str]:
    """The study's own modules, so a reader can tell which analysis wrote these numbers.

    Not asserted equal to the working tree by any test.  The equality that matters is that
    re-running the study reproduces the rows, which the study's re-execution tests check
    directly; requiring a hash match instead would only mean the manifest had to be rewritten
    for a comment change.
    """
    return {
        module: hashlib.sha256((ROOT / module).read_bytes()).hexdigest()
        for module in record.modules
    }


#: The ``configuration`` keys that :func:`write_manifest` writes from the record. A caller's
#: ``configuration`` may not name one, because the spread would replace the record's value.
RECORD_CONFIGURATION_KEYS: frozenset[str] = frozenset(
    {
        "replicates",
        "n",
        "scenario_n",
        "seed",
        "resampling_seed",
        "scenario_seed_owners",
        "publication_policy",
        "truth_varies_by_replicate",
        "paired_role",
        "failure_bound",
        "accepted_reference_failure",
        "scenarios",
        "reference_scenarios",
        "margins",
    }
)


def write_manifest(
    path: Path,
    record: StudyRecord,
    artifacts: Iterable[Path],
    *,
    reference_files: Iterable[Path] = (),
    reference_metadata: Mapping[str, Any] | None = None,
    configuration: Mapping[str, Any] | None = None,
    subject_provenance: Mapping[str, Any] | None = None,
    module_hashes: Mapping[str, str] | None = None,
    carried: Mapping[str, Any] | None = None,
) -> None:
    """Write the artefact manifest for one study.

    ``subject_provenance`` and ``module_hashes`` replace the subject's provenance and the study
    module hashes of this checkout.  A reference-only run (X59) passes the committed ones,
    because its subject rows are the committed run's.  ``carried`` holds the committed
    manifest's top-level records of how those rows were made that a reference-only run does
    not remake (a band rerun's ``generation_mode`` and ``composite``), copied unchanged.

    Inside :func:`declared_stack`, a manifest that records this checkout's provenance also
    records ``generated_with.declared_stack``: the study's declared versions and each one the
    run differs from.

    Inside :func:`merged_shards`, it records ``generated_with.shards``: the shards a merged run
    joined, with the commit and runtime of each.

    A record whose comparator is pending (:attr:`StudyRecord.comparator_state`) records no
    reference provenance and an empty ``reference_sha256``, because no reference ran.  Its
    ``comparator`` block names the pending implementation, the reason, the declared reference
    metadata, and the digest of each reference source as declared at this run
    (``declared_sources_sha256``).  No test gates those digests: a comparator fix made while
    the runs are pending changes bytes that never ran.

    A ``configuration`` key in :data:`RECORD_CONFIGURATION_KEYS` raises ``ValueError``: the
    record owns that key, and a second value would replace the record's value unseen.
    """
    refuse_partial(record.artifacts)
    collisions = sorted(RECORD_CONFIGURATION_KEYS & set(configuration or {}))
    if collisions:
        raise ValueError(
            f"{record.slug}: the configuration names {collisions}, which the record owns; "
            "rename the key or set the value on the record"
        )
    pending = record.comparator_state == "pending"
    files = tuple(reference_files)
    subject = (
        {"implementation": record.implementation, **provenance()}
        if subject_provenance is None
        else dict(subject_provenance)
    )
    stack = (
        {}
        if _DECLARED_STACK is None or subject_provenance is not None
        else {
            "declared_stack": {
                "versions": dict(_DECLARED_STACK),
                "differences": stack_differences(_DECLARED_STACK, subject),
            }
        }
    )
    payload: dict[str, Any] = {
        "schema_version": 2,
        "study": record.name,
        "slug": record.slug,
        "generated_with": {
            "subject": subject,
            **stack,
            "reference": (
                None
                if record.reference is None
                else {"implementation": record.reference, **dict(reference_metadata or {})}
            ),
            **({} if _SHARDS is None else {"shards": [dict(shard) for shard in _SHARDS]}),
        },
        "configuration": {
            "replicates": record.replicates,
            "n": record.n,
            **({"scenario_n": dict(record.scenario_n)} if record.scenario_n else {}),
            "seed": record.seed,
            **(
                {"resampling_seed": record.resampling_seed}
                if record.resampling_seed is not None
                else {}
            ),
            **(
                {"scenario_seed_owners": dict(record.scenario_seed_owners)}
                if record.scenario_seed_owners
                else {}
            ),
            "publication_policy": record.publication_policy,
            **({"truth_varies_by_replicate": True} if record.truth_varies_by_replicate else {}),
            **({"paired_role": record.paired_role} if record.paired_role != "gated" else {}),
            **({"failure_bound": dict(record.failure_bound)} if record.failure_bound else {}),
            **(
                {"accepted_reference_failure": record.accepted_reference_failure}
                if record.accepted_reference_failure
                else {}
            ),
            "scenarios": {name: list(names) for name, names in record.scenarios.items()},
            **(
                {
                    "reference_scenarios": {
                        name: list(names) for name, names in record.reference_scenarios.items()
                    }
                }
                if record.reference_scenarios
                else {}
            ),
            **dict(configuration or {}),
            "margins": record.margins.as_json(),
        },
        "study_module_sha256": (
            study_module_hashes(record) if module_hashes is None else dict(module_hashes)
        ),
        "reference_sha256": {} if pending else reference_hashes(files),
        "sha256": hashes(artifacts),
        **dict(carried or {}),
    }
    if pending:
        payload["comparator"] = {
            "status": "pending",
            "implementation": record.pending_reference,
            "reason": record.pending_reason,
            "metadata": dict(reference_metadata or {}),
            "declared_sources_sha256": reference_hashes(files),
        }
    write_lines(path, json.dumps(payload, indent=2) + "\n")


def comparator_findings(
    record: StudyRecord,
    manifest: Mapping[str, Any],
    implementations: Iterable[str],
    paired_rows: int,
) -> list[str]:
    """Every way the manifest and the published rows disagree with the record's comparator state.

    ``implementations`` are the names in ``replicates.parquet``, and ``paired_rows`` is the row
    count of ``equivalence.csv``.  An empty list means they agree.  A pending comparator is an
    asserted state, not a skip: its manifest must say pending, it records no reference
    provenance, and no row of the pending implementation and no paired row is published.  An
    empty paired table would otherwise read as every paired verdict passed.
    """
    found: list[str] = []
    published = set(implementations)
    comparator = manifest.get("comparator")
    reference = manifest["generated_with"].get("reference")
    state = record.comparator_state
    if state != "pending":
        if comparator is not None:
            found.append(
                f"the record's comparator is {state}, but the manifest records one as pending"
            )
        if (reference is None) != (state == "none"):
            found.append(
                f"the record's comparator is {state}, but the manifest's reference is {reference!r}"
            )
        expected = set(record.implementations)
        if published != expected:
            found.append(f"the rows publish {sorted(published)}, not {sorted(expected)}")
        if state == "none" and paired_rows:
            found.append(
                f"no comparator is declared, but {paired_rows} paired row(s) are published"
            )
        return found
    if comparator is None or comparator.get("status") != "pending":
        found.append("the record's comparator is pending, but the manifest does not say so")
        return found
    if comparator.get("implementation") != record.pending_reference:
        found.append(
            f"the manifest's pending comparator is {comparator.get('implementation')!r}, "
            f"not {record.pending_reference!r}"
        )
    if comparator.get("reason") != record.pending_reason:
        found.append("the manifest's pending reason is not the record's")
    if not comparator.get("declared_sources_sha256"):
        found.append("the pending manifest records no declared reference source")
    if reference is not None:
        found.append("a pending comparator has reference provenance, but no reference ran")
    if manifest.get("reference_sha256"):
        found.append("a pending comparator hashes reference sources as run, but none ran")
    if record.pending_reference in published:
        found.append(f"rows of the pending comparator {record.pending_reference} are published")
    if published != {record.implementation}:
        found.append(f"the rows publish {sorted(published)}, not only {record.implementation}")
    if paired_rows:
        found.append(f"{paired_rows} paired row(s) are published while the comparator is pending")
    return found
