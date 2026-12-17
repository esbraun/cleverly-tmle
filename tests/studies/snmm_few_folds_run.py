r"""The driver of the SNMM few-fold study (:mod:`tests.studies.snmm_few_folds`).

Install the locked environment and check it, then run from the repository root with every BLAS
and OpenMP thread variable at 1::

    uv sync --frozen --extra dev --extra study
    python -m tests.studies.snmm_few_folds_run environment
    python -m tests.studies.snmm_few_folds_run pilot --output DIR/pilot-1 --shard 1/4 --jobs N
    python -m tests.studies.snmm_few_folds_run size --inputs DIR/pilot-* --output OUT/pilot \
        --checkpoint DIR/pilot
    python -m tests.studies.snmm_few_folds_run primary --sizing OUT/pilot/sizing.json \
        --output DIR/primary-1 --shard 1/4 --jobs N
    python -m tests.studies.snmm_few_folds_run decide --inputs DIR/primary-* \
        --sizing OUT/pilot/sizing.json --output OUT/primary --checkpoint DIR/primary --jobs N

``environment`` prints the library versions, the ``uv.lock`` hash, the committed code and where
``cleverly`` is imported from: every runner's must equal the brief's.

``--shard i/k`` is optional (``1/1`` by default).  Every generating unit of one ``(law, n)``
draws on the same shard (:func:`~tests.studies.snmm_few_folds.shard_of`), so a shard's draws are
the unsharded run's; ``k`` is at most 12.  ``pilot`` and ``primary`` only draw: every unit runs
in lockstep rounds of :data:`LOCKSTEP_CHUNKS` chunks of
:data:`~tests.studies.snmm_cell_floor.CHUNK_DRAWS` draws until each of its arms' cells holds its
kept fits or the unit reaches its draw cap, checkpointing each chunk as
``chunks/<stream>_<law>_n<n>_<band>_<chunk>.csv.gz`` (written atomically; a present chunk is
never refitted), and writes ``done.json`` last.  A shard's directory is a checkpoint: it goes
to the ``-ckpt`` branch, never to the canonical tree.  A declared ``primary`` reads R and
whether the threshold arms enter from ``sizing.json``, and refuses a plan the pilot returned to
review (``review_before_primary``) unless ``--accept-review NOTE`` records the decision.

``size`` and ``decide`` merge: they check that the inputs hold one run (the same key but the
shard), that their shards are ``1..k`` once each and done, and that the code, the tree, the
library versions, the lock file and the tuning file they run on are the shards'; ``decide``
also checks the shards' R against ``sizing.json``.  They copy every chunk into the checkpoint
and read.  ``size`` writes the pilot's kept fits, ``cells.csv`` (every arm, the repeated
arms' variants included), ``g2.json``, ``folds.csv``, ``refusals.csv``, ``failures.csv`` and
``sizing.json``; when the sizing rule names cells to extend, it draws them on the extension
stream into ``extension/`` (only the named arms of the named units) and sizes again.
``decide`` reads the primary (``cells_first.csv``), tops up the decisive unresolved sized cells
once into ``topup/``, confirms the failing arms' lowest under-covering cells into
``confirm/<arm>/``, and writes ``cells_final.csv``, ``g2.json``, ``folds.csv``,
``refusals.csv``, ``failures.csv`` and ``decision.json`` (G1, G2, the witnesses, the actions,
the conservative cells, the repair credit, the claim scope and the CPU hours).

Layout (``--layout``).  ``slim``, the default, writes the chunks (the extension's, top-up's and
confirmations' included) and ``reps.csv.gz`` under ``--checkpoint`` only, records their SHA-256
in ``sizing.json`` and ``decision.json`` (``checkpoint``), and writes slim kept fits to
``--output/kept/<arm>.csv.gz`` (one file per fitted arm, each well under 100 MB): the keys, the reading and the repeated fits' summaries, the descriptive variances
at 10 significant digits.  ``--output`` then holds only what is committed.  ``full`` writes
everything under ``--output``, the cell-floor study's practice.  Every gzip is written with a
zero timestamp, so its bytes depend only on its rows.

Every stage writes ``run.json`` first.  Its resume key holds the stage, the committed code
(git tree hashes of ``src`` and ``tests/studies``), a hash of the uncommitted state there, the
library versions, the ``uv.lock`` hash, the tuning file's hash, the smoke flag, the scope and,
for a drawing stage, the shard.  The same command on the same directory resumes; a directory
with another key, a declared run on a dirty tree, and a ``cleverly`` imported from outside the
repository's ``src`` are refused, and a declared run refuses a tuning file whose hash is not
:data:`~tests.studies.snmm_few_folds.TUNING_SHA256`.  ``--smoke`` (with ``--kept``, ``--laws``,
``--records``, ``--arms``) marks a run as not declared and lifts the dirty-tree refusal; a smoke
``primary`` takes ``--replicates`` instead of ``--sizing``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import snmm_cell_floor as floor
from tests.studies import snmm_cell_floor_run as floor_run
from tests.studies import snmm_few_folds as study

_Unit = tuple[str, int, str]
_CELL = ["law", "n", "arm", "band"]
_SHARES = ["draws", "failures", "refused", "failure_share", "refusal_share"]
#: Chunks per unit per lockstep round: fixed, so the rounds do not depend on ``--jobs``.
LOCKSTEP_CHUNKS = 2
#: The slim ``kept.csv.gz``: keys, reading, and the repeated fits' summaries; the descriptive
#: variances are written at 10 significant digits.
_SLIM_KEYS = ["stream", "law", "n", "gen_band", "band", "draw", "chunk", "arm", "credited",
              "k_eff"]  # fmt: skip
_SLIM_READING = ["estimate", "std_error", "ci_lower", "ci_upper", "effective_df", "covered",
                 "wald_covered"]  # fmt: skip
_SLIM_SUMMARY = ["splits", "fold_redraws", "learner_redraws", "redrawn_splits", "draw0_estimate",
                 "draw0_std_error", "draw0_ci_lower", "draw0_ci_upper"]  # fmt: skip
_SLIM_ROUNDED = ["median_s2", "mean_estimate", "mean_variance", "between_variance"]


def _init_worker() -> None:
    floor_run._init_worker()


# ---------------------------------------------------------------- run records
def _scope(args: argparse.Namespace) -> tuple[list[str], list[int], list[str] | None]:
    laws = args.laws or list(study.LAWS)
    records = args.records or list(study.RECORDS)
    arms = args.arms or None
    if (args.laws or args.records or args.kept or args.arms) and not args.smoke:
        raise SystemExit("--laws, --records, --arms and --kept are smoke-only")
    return laws, records, arms


def _shard(args: argparse.Namespace) -> tuple[int, int]:
    index, total = (int(part) for part in getattr(args, "shard", "1/1").split("/"))
    groups = len(study.LAWS) * len(study.RECORDS)
    if not 1 <= index <= total <= groups:
        raise SystemExit(f"--shard {args.shard}: need 1 <= i <= k <= {groups}")
    return index, total


def _root() -> Path:
    return Path(floor_run._git("rev-parse", "--show-toplevel")).resolve()


def _environment(tuning: Path | None) -> dict[str, Any]:
    """What a fit's numbers depend on beside the seeds: the committed code, the uncommitted
    state, the library versions, the lock file and the tuning file."""
    lock = _root() / "uv.lock"
    return {"code": {path: floor_run._git("rev-parse", f"HEAD:{path}")
                     for path in ("src", "tests/studies")},
            "tree": floor_run._tree_state(), "libraries": floor_run._libraries(),
            "lock": floor_run._hash(lock) if lock.is_file() else "",
            "tuning": floor_run._hash(tuning)}  # fmt: skip


def _key(stage: str, args: argparse.Namespace, **fields: Any) -> dict[str, Any]:
    laws, records, arms = _scope(args)
    return {"stage": stage, **_environment(args.tuning), "smoke": bool(args.smoke),
            "laws": laws, "records": records, "arms": arms, "kept": args.kept,
            **fields}  # fmt: skip


def _check_imported() -> None:
    """Refuse a ``cleverly`` imported from outside the repository's ``src``: a non-editable
    install would run bytes other than the tree the key hashes."""
    import cleverly

    src = _root() / "src"
    if not Path(cleverly.__file__).resolve().is_relative_to(src):
        raise SystemExit(f"cleverly is imported from {cleverly.__file__}, not from {src}")


def _start(directory: Path, key: dict[str, Any], args: argparse.Namespace) -> None:
    _check_imported()
    if not args.smoke and floor_run._hash(args.tuning) != study.TUNING_SHA256:
        raise SystemExit(f"{args.tuning} is not the declared tuning file")
    floor_run._start(directory, key, args.smoke)


def _same_environment(drawn: dict[str, Any], args: argparse.Namespace) -> None:
    """Refuse to merge shards drawn on other code, libraries, lock file or tuning file."""
    now = _environment(args.tuning)
    differ = [name for name, value in now.items() if drawn.get(name) != value]
    if differ:
        then = {name: drawn.get(name) for name in differ}
        here = {name: now[name] for name in differ}
        raise SystemExit(f"the shards were drawn on another {', '.join(differ)}: {then} != {here}")


def _store(args: argparse.Namespace) -> Path:
    """Where a merging stage keeps its chunks and reps: ``--output`` under the full layout,
    ``--checkpoint`` under the slim one."""
    if args.layout == "full":
        return Path(args.output)
    if args.checkpoint is None:
        raise SystemExit("the slim layout needs --checkpoint")
    if Path(args.checkpoint).resolve() == Path(args.output).resolve():
        raise SystemExit("--checkpoint must not be --output under the slim layout")
    return Path(args.checkpoint)


def _write_gz(frame: pd.DataFrame, path: Path) -> None:
    """Write a gzip CSV atomically, with a zero timestamp so its bytes depend on its rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    frame.to_csv(partial, index=False, float_format="%.17g",
                 compression={"method": "gzip", "mtime": 0})  # fmt: skip
    os.replace(partial, path)


def slim(kept: pd.DataFrame) -> pd.DataFrame:
    """The committed ``kept.csv.gz``: keys, reading and repeated summaries, the descriptive
    variances at 10 significant digits.

    The shipped interval's ends stay exact, so its ``covered`` cannot flip on a recomputation.
    A variant's interval is rebuilt from the rounded summaries, so its ``covered`` can flip
    when the truth lies within about 1e-10 (relative) of an end: about 0.002 expected flips
    over two million reps.
    """
    columns = [c for c in [*_SLIM_KEYS, *_SLIM_READING, *_SLIM_SUMMARY, *_SLIM_ROUNDED]
               if c in kept.columns]  # fmt: skip
    out = kept[columns].copy()
    for name in _SLIM_ROUNDED:
        if name in out:
            out[name] = [f"{v:.10g}" if np.isfinite(v) else "" for v in out[name].astype(float)]
    return out


def write_slim_kept(kept: pd.DataFrame, directory: Path) -> None:
    """The slim kept fits (:func:`slim`), one ``<arm>.csv.gz`` per fitted arm, so that no
    committed file nears the host's 100 MB limit (the primary's kept fits run to about 1.2
    million rows)."""
    directory.mkdir(parents=True, exist_ok=True)
    if not len(kept):
        return
    for arm, group in slim(kept).groupby("arm", sort=True):
        _write_gz(group, directory / f"{arm}.csv.gz")


def _sha256(paths: Sequence[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def checkpoint_record(store: Path, layout: str) -> dict[str, Any]:
    """The SHA-256 of every chunk under ``store`` (names and bytes, in name order) and of each
    ``reps.csv.gz``, as ``sizing.json`` and ``decision.json`` record them."""
    chunks = sorted(store.rglob("chunks/*.csv.gz"))
    reps = sorted(store.rglob("reps.csv.gz"))
    return {"layout": layout, "chunks": len(chunks), "chunks_sha256": _sha256(chunks, store),
            "reps_sha256": {str(p.relative_to(store)): floor_run._hash(p) for p in reps}}  # fmt: skip


def _tuning(args: argparse.Namespace) -> pd.DataFrame:
    return pd.read_csv(args.tuning)


# ---------------------------------------------------------------- draws
def chunk_path(directory: Path, stream: str, unit: _Unit, chunk: int) -> Path:
    law, n, band = unit
    return directory / "chunks" / f"{stream}_{law}_n{n}_{band}_{chunk:05d}.csv.gz"


def run_chunk(
    directory: Path, stream: str, unit: _Unit, chunk: int, c: float, arms: Sequence[str]
) -> Path:
    """Draw and fit one chunk of one generating unit, every named arm on every draw, atomically."""
    law, n, band = unit
    truth = study.LAWS[law].truth
    rows = []
    for draw in range(chunk * floor.CHUNK_DRAWS, (chunk + 1) * floor.CHUNK_DRAWS):
        data, fold_seed = study.draw_data(stream, law, n, band, draw, c)
        try:
            nodes = floor.node_information(law, data)
            k_eff = float(min(nodes.values()))
        except Exception:  # a draw the reading refuses has k_eff 0
            nodes, k_eff = {}, 0.0
        for arm in study.ARMS:
            if arm.name not in arms:
                continue
            start = time.process_time()
            reading = study.fit_arm(law, arm, data, fold_seed)
            rows.append({
                "stream": stream, "law": law, "n": n, "gen_band": band, "c": c,
                "chunk": chunk, "draw": draw, "arm": arm.name, "truth": truth,
                "k_eff": k_eff, **{f"k_eff_node{t}": v for t, v in nodes.items()},
                **{name: reading.get(name, math.nan) for name in study.READING},
                "status": reading["status"], "error": reading["error"],
                "message": reading["message"], "seconds": time.process_time() - start,
            })  # fmt: skip
    path = chunk_path(directory, stream, unit, chunk)
    _write_gz(pd.DataFrame(rows), path)
    return path


def read_chunks(directory: Path) -> pd.DataFrame:
    """Every rep of a directory, with ``covered`` read from the shipped interval.

    A few-fold refusal or a cell-floor refusal means a hook failed, and a realized fold count
    other than the arm's request means the study did not fit what it declares: each stops the
    run.
    """
    paths = sorted((directory / "chunks").glob("*.csv.gz"))
    if not paths:
        return pd.DataFrame()
    text = {"error": str, "message": str, "interval_scale": str}
    rows = pd.concat([pd.read_csv(p, dtype=text) for p in paths], ignore_index=True)
    rows[list(text)] = rows[list(text)].fillna("")
    if rows["status"].isin(["floor", "few_fold"]).any():
        raise SystemExit("a study fit hit the cell floor or the few-fold refusal: a hook failed")
    ok = rows["status"] == "ok"
    requested = rows["arm"].map(lambda a: study.ARM[a].n_folds)
    if (rows.loc[ok, "realized_folds"] != requested[ok]).any():
        raise SystemExit("a fit realized another fold count than its arm requests")
    if ok.any() and (rows.loc[ok, "interval_scale"] == "").any():
        raise SystemExit("an ok rep has no shipped interval")
    rows["covered"] = floor.shipped_covered(rows).astype(int)
    rows["wald_covered"] = floor.wald_covered(rows).astype(int)
    return rows


def _mine(rows: pd.DataFrame, stream: str, bands: dict[str, int]) -> pd.DataFrame:
    return floor_run._mine(rows, stream, bands)


def draw_cells(
    directory: Path,
    stream: str,
    bands: dict[str, int],
    tuning: pd.DataFrame,
    arms_for: dict[_Unit, list[str]],
    jobs: int,
    *,
    credit: bool = True,
    store: Path | None = None,
) -> pd.DataFrame:
    """Draw in rounds until every named cell has its kept fits or its unit its cap.

    The cell-floor study's loop (:func:`tests.studies.snmm_cell_floor_run.draw_cells`) with this
    study's arms and streams.  When a unit's kept fits can be credited to another unit's band
    (``credit`` with several bands), every active unit draws :data:`LOCKSTEP_CHUNKS` chunks per
    round in lockstep and the counts read only the rounds below the current one, so the rounds
    and the kept sets depend only on the seeds.  Otherwise (a top-up, which credits nothing, or a one-band confirmation) a
    cell's kept fits are its first ``R`` own fits in chunk and draw order, whatever else is
    drawn, so each active unit draws ``max(1, jobs // active units)`` chunks per round: a lone
    top-up unit uses every worker, and its kept set does not depend on ``jobs``.  The chunks go
    under ``store`` (``directory`` by default); ``units.csv`` goes to ``directory``.
    """
    store = directory if store is None else store
    directory.mkdir(parents=True, exist_ok=True)
    (store / "chunks").mkdir(parents=True, exist_ok=True)
    settings = tuning.set_index(["law", "n", "band"])
    caps, values, tuned = {}, {}, {}
    for unit in arms_for:
        row = settings.loc[unit]
        if not row["ok"]:
            print(f"untuned unit {unit}: it draws nothing and its cells are short", flush=True)
            continue
        values[unit] = float(row["c"])
        tuned[unit] = (float(row["mass"]), float(row["lower_share"]))
        caps[unit] = math.ceil(floor.draw_cap(bands[unit[2]], *tuned[unit]) / floor.CHUNK_DRAWS)
    lockstep = credit and len(bands) > 1
    drawn = dict.fromkeys(values, 0)
    stopped: set[_Unit] = set()
    round_ = 0
    with ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
        while True:
            rows = _mine(read_chunks(store), stream, bands)
            through = round_ * LOCKSTEP_CHUNKS - 1 if lockstep else None
            kept = (floor.kept_rows(rows, bands, through=through, credit=credit)
                    if len(rows) else rows)  # fmt: skip
            counts = kept.groupby(_CELL).size() if len(kept) else pd.Series(dtype=int)
            active = []
            for unit in values:
                if unit in stopped:
                    continue
                law, n, band = unit
                short = any(
                    counts.get((law, n, arm, band), 0) < bands[band] for arm in arms_for[unit]
                )
                if not short or drawn[unit] >= caps[unit]:
                    stopped.add(unit)
                    continue
                active.append(unit)
            if not active:
                break
            per_round = LOCKSTEP_CHUNKS if lockstep else max(1, jobs // len(active))
            todo = []
            for unit in active:
                chunks = range(drawn[unit], min(drawn[unit] + per_round, caps[unit]))
                todo += [
                    (unit, c) for c in chunks if not chunk_path(store, stream, unit, c).exists()
                ]
                drawn[unit] = chunks.stop
            futures = [
                pool.submit(run_chunk, store, stream, u, c, values[u], arms_for[u]) for u, c in todo
            ]
            for future in futures:
                future.result()
            print(f"{stream} round {round_}: {len(active)} units ({len(todo)} chunks drawn)",
                  flush=True)  # fmt: skip
            round_ += 1
    rows = _mine(read_chunks(store), stream, bands)
    floor_run._write_units(directory, rows, values, tuned, caps)
    return rows


def stage_units(
    bands: dict[str, int],
    laws: Sequence[str],
    records: Sequence[int],
    arms_at: Any,
    only: Sequence[str] | None,
    shard: tuple[int, int] = (1, 1),
) -> dict[_Unit, list[str]]:
    """The generating units of one shard, each with the arms it fits at its record."""
    index, total = shard
    out = {}
    for law, n, band in study.units(laws, records):
        if band not in bands or study.shard_of(law, n, total) != index:
            continue
        arms = [a for a in arms_at(n) if only is None or a in only]
        if arms:
            out[(law, n, band)] = arms
    return out


def _draw_stage(
    stage: str, stream: str, args: argparse.Namespace, replicates: int, **fields: Any
) -> None:
    laws, records, arms = _scope(args)
    shard = _shard(args)
    directory = args.output
    _start(directory, _key(stage, args, shard=list(shard), replicates=replicates, **fields), args)
    bands = {band.name: replicates for band in study.BANDS}
    threshold = bool(fields.get("threshold", True))

    def arms_at(n: int) -> tuple[str, ...]:
        return study.pilot_arms(n) if stage == "pilot" else study.primary_arms(n, threshold)

    named = stage_units(bands, laws, records, arms_at, arms, shard)
    rows = draw_cells(directory, stream, bands, _tuning(args), named, args.jobs)
    (directory / "done.json").write_text(json.dumps(
        {"stage": stage, "shard": list(shard), "units": len(named), "reps": len(rows),
         "cpu_hours": floor_run._cpu_hours(rows), "replicates": replicates,
         "finished": time.time()}, indent=2))  # fmt: skip
    print(f"{stage} shard {shard[0]}/{shard[1]} done: {len(named)} units, {len(rows)} reps")


def pilot(args: argparse.Namespace) -> None:
    _draw_stage("pilot", "pilot", args, args.kept or floor.PILOT_KEPT)


def _sizing_plan(path: Path) -> dict[str, Any]:
    plan: dict[str, Any] = json.loads(path.read_text())
    if plan.get("family_cells") != len(study.family_cells()):
        raise SystemExit(f"{path} was not sized on this study's family")
    return plan


def _plan(args: argparse.Namespace) -> tuple[int, bool, str]:
    """The primary's R, whether it fits the threshold arms, and the review note it runs under."""
    if args.smoke and args.replicates:
        return int(args.replicates), True, ""
    if args.replicates:
        raise SystemExit("a declared primary reads its R from --sizing")
    if args.sizing is None:
        raise SystemExit("primary needs --sizing")
    plan = _sizing_plan(args.sizing)
    if plan["replicates"] is None:
        raise SystemExit(f"the sizing rule is {plan['rule']!r} with no R: the plan returns "
                         "to review")  # fmt: skip
    review = plan.get("review_before_primary", [])
    if review and not args.accept_review:
        raise SystemExit(f"the pilot returned the plan to review: {review}; a decision to run "
                         "anyway is recorded with --accept-review NOTE")  # fmt: skip
    return int(plan["replicates"]), bool(plan["threshold_in_primary"]), args.accept_review or ""


def primary(args: argparse.Namespace) -> None:
    replicates, threshold, note = _plan(args)
    _draw_stage("primary", "primary", args, replicates, threshold=threshold, accepted_review=note)


# ---------------------------------------------------------------- merge
def shard_key(inputs: Sequence[Path], stage: str) -> dict[str, Any]:
    """Check that ``inputs`` hold every shard of one finished drawing run, once each.

    Returns the shards' common key (without the shard).
    """
    keys, shards = [], []
    for directory in inputs:
        record = json.loads((directory / "run.json").read_text())["key"]
        if record["stage"] != stage:
            raise SystemExit(f"{directory} holds a {record['stage']} run, not {stage}")
        if not (directory / "done.json").exists():
            raise SystemExit(f"{directory} is not done")
        shards.append(tuple(record.pop("shard")))
        keys.append(record)
    if any(key != keys[0] for key in keys):
        raise SystemExit("the inputs hold different runs")
    total = shards[0][1]
    if sorted(shards) != [(i, total) for i in range(1, total + 1)]:
        raise SystemExit(f"the inputs hold shards {sorted(shards)}, not 1..{total} once each")
    return keys[0]


def copy_chunks(inputs: Sequence[Path], store: Path) -> None:
    """Copy every shard's chunks into ``store/chunks`` (a present chunk is kept)."""
    (store / "chunks").mkdir(parents=True, exist_ok=True)
    for directory in inputs:
        for path in sorted((directory / "chunks").glob("*.csv.gz")):
            target = store / "chunks" / path.name
            if not target.exists():
                shutil.copy2(path, target)


def _merge(stage: str, drawn_stage: str, args: argparse.Namespace, **fields: Any) -> dict[str, Any]:
    """Check the shards and the environment, start the output and the checkpoint, and copy the
    chunks.  Returns the shards' key."""
    drawn = shard_key(args.inputs, drawn_stage)
    _same_environment(drawn, args)
    store = _store(args)
    key = _key(stage, args, drawn=drawn["code"], replicates=int(drawn["replicates"]),
               layout=args.layout, **fields)  # fmt: skip
    _start(args.output, key, args)
    if store != args.output:
        _start(store, key, args)
    copy_chunks(args.inputs, store)
    return drawn


# ---------------------------------------------------------------- readings
def _failure_shares(rows: pd.DataFrame) -> pd.DataFrame:
    return floor.failure_shares(rows).rename(columns={"gen_band": "band"}).set_index(_CELL)


def committed_shares(directory: Path) -> pd.DataFrame:
    """A committed stage's failure and refusal shares, read from its ``failures.csv`` and
    indexed as :func:`readings` reads them."""
    shares = pd.read_csv(directory / "failures.csv")
    return shares.rename(columns={"gen_band": "band"}).set_index(_CELL)


def reread_kept(directory: Path, arms: Sequence[str] | None = None) -> pd.DataFrame:
    """A committed stage's slim kept fits (``kept/<arm>.csv.gz``), for ``arms`` or every arm.

    :func:`slim` drops ``truth``, a constant of each law, so it is rejoined from
    :data:`~tests.studies.snmm_few_folds.LAWS`.  With :func:`committed_shares` this is what
    :func:`readings` needs to read the committed cells again.
    """
    paths = sorted((directory / "kept").glob("*.csv.gz"))
    if arms is not None:
        paths = [p for p in paths if p.name.removesuffix(".csv.gz") in set(arms)]
    kept = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    truth = {law: study.LAWS[law].truth for law in kept["law"].unique()}
    kept["truth"] = kept["law"].map(truth).astype(float)
    return kept


def readings(
    kept: pd.DataFrame,
    target: int,
    rows: pd.DataFrame,
    *,
    shares: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One reading per cell of every arm and of every repeated arm's variants.

    Each holds the cell-floor reading, its failure and refusal shares (a variant inherits its
    arm's), its paired median width ratio against the same-learner 10-fold arm, a repeated
    arm's redraw reading by kind, its outcome
    (:func:`~tests.studies.snmm_few_folds.gated_status`) and, when it fails, why
    (:func:`~tests.studies.snmm_few_folds.fail_reason`).  The shares come from ``rows``, the
    reps, unless ``shares`` gives them already indexed (:func:`committed_shares`).
    """
    if not len(kept):
        return pd.DataFrame()
    variants = [study.variant_rows(kept, v) for v in study.VARIANTS]
    frames = pd.concat([kept, *[v for v in variants if len(v)]], ignore_index=True)
    if shares is None:
        shares = _failure_shares(rows) if len(rows) else pd.DataFrame()
    out = []
    for (law, n, arm, band), group in frames.groupby(_CELL, sort=True):
        if len(group) < 3:
            continue
        seed = int(study.stream_seed("bootstrap", law, n, f"{band}/{arm}", 0).generate_state(1)[0])
        reading = floor.cell_reading(group, floor.band_named(band), seed=seed)
        base = study.base_arm(arm).name
        key = (law, n, base, band)
        reading.update(
            {name: shares.loc[key, name] if key in shares.index else 0 for name in _SHARES}
        )
        cell = kept.loc[(kept["law"] == law) & (kept["n"] == n) & (kept["band"] == band)]
        reference = study.base_arm(arm).reference
        against = cell.loc[cell["arm"] == reference]
        if arm != reference:
            reading["width_ratio"] = study.width_ratio(
                study.paired(pd.concat([group, against]), arm, reference)
            )
        if arm in study.REPEATED:
            reading.update(study.redraw_reading(group, against))
        if reading["refused"]:
            reading.update(floor.refusal_bounds(reading["covered"], reading["kept"],
                                                int(reading["refused"])))  # fmt: skip
        reading["status"] = study.gated_status(reading, target, arm)
        reading["fail_reason"] = study.fail_reason(reading, target, arm)
        out.append({"law": law, "n": n, "arm": arm, "band": band, "target": target, **reading})
    return pd.DataFrame(out)


def _arms_in(cells: pd.DataFrame) -> list[str]:
    return sorted(cells["arm"].unique()) if len(cells) else []


def gates(
    cells: pd.DataFrame,
    kept: pd.DataFrame,
    laws: Sequence[str],
    records: Sequence[int],
    stage: str,
) -> tuple[dict[str, tuple[int | None, str | None]], dict[str, str], dict[str, dict[str, Any]]]:
    """Every arm's floor and G1 outcome, and every arm's G2 reading at n = 500.

    Each arm's bands expect the cells its role reads in ``stage``
    (:func:`~tests.studies.snmm_few_folds.expected_cells`).  G2 reads ``kept``, the stage's own
    kept fits (never a top-up's).
    """
    floors, g1 = floor_gates(cells, laws, records, stage)
    frame = pd.concat([kept, *(study.variant_rows(kept, v) for v in study.VARIANTS)])
    g2 = {arm: study.g2_reading(frame, arm) if study.G2_RECORD in records else {} for arm in g1}
    return floors, g1, g2


def floor_gates(
    cells: pd.DataFrame, laws: Sequence[str], records: Sequence[int], stage: str
) -> tuple[dict[str, tuple[int | None, str | None]], dict[str, str]]:
    """Every arm's floor and the G1 outcome of every arm with a reference, from the cells
    alone (:func:`gates`)."""
    floors, g1 = {}, {}
    for arm in _arms_in(cells):
        floors[arm] = study.arm_floor(cells, arm, study.expected_cells(arm, laws, records, stage))
    for arm in _arms_in(cells):
        reference = study.base_arm(arm).reference
        if arm != reference and reference in floors:
            g1[arm] = study.g1_outcome(floors[arm], floors[reference])
    return floors, g1


def reread_decision(directory: Path, threshold: bool) -> dict[str, Any]:
    """The gates of a committed primary, read again from its ``cells_final.csv`` and its slim
    kept fits: the floors, G1, G2, the actions, the inconclusive reasons and the repair credit,
    as :func:`decide` wrote them to ``decision.json``.

    G2 reads one fitted arm and its reference at a time, at
    :data:`~tests.studies.snmm_few_folds.G2_RECORD` only, so the read stays small.
    ``threshold`` is the decision's ``threshold_in_primary``.
    """
    laws, records = list(study.LAWS), list(study.RECORDS)
    cells = pd.read_csv(directory / "cells_final.csv")
    floors, g1 = floor_gates(cells, laws, records, "primary")
    g2: dict[str, dict[str, Any]] = {}
    for fitted in sorted({study.base_arm(arm).name for arm in g1}):
        kept = reread_kept(directory, [fitted, study.ARM[fitted].reference])
        kept = kept.loc[kept["n"] == study.G2_RECORD]
        frame = pd.concat([kept, *(study.variant_rows(kept, v) for v in study.VARIANTS)])
        for arm in g1:
            if study.base_arm(arm).name == fitted:
                g2[arm] = study.g2_reading(frame, arm)
    return {
        "floors": floors, "g1": g1, "g2": g2, "actions": study.actions(g1, g2, threshold),
        "inconclusive": study.inconclusive_reasons(g1, floors, g2, cells),
        "repair_credit": study.repair_credit(g1, g2, cells),
    }  # fmt: skip


def _write_readings(
    directory: Path,
    store: Path,
    rows: pd.DataFrame,
    kept: pd.DataFrame,
    cells: pd.DataFrame,
    name: str,
    layout: str,
) -> None:
    """The reps to the checkpoint, the kept fits (slim unless ``full``) and the readings."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_gz(rows, store / "reps.csv.gz")
    if layout == "full":
        _write_gz(kept, directory / "kept.csv.gz")
    else:
        write_slim_kept(kept, directory / "kept")
    cells.to_csv(directory / name, index=False, float_format="%.17g")
    if len(rows):
        floor_run.refusals(rows).to_csv(directory / "refusals.csv", index=False,
                                        float_format="%.17g")  # fmt: skip
        study.fold_accounting(rows).to_csv(directory / "folds.csv", index=False,
                                           float_format="%.17g")  # fmt: skip
        floor.failure_shares(rows).to_csv(directory / "failures.csv", index=False,
                                          float_format="%.17g")  # fmt: skip


def _json(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    return floor_run._json(value)


# ---------------------------------------------------------------- size
def size(args: argparse.Namespace) -> None:
    """Merge the pilot shards, read every cell, size the primary (extending when named), and
    record the pilot's predictions at R (:func:`~tests.studies.snmm_few_folds.pre_primary`)."""
    laws, records, _ = _scope(args)
    directory, store = args.output, _store(args)
    drawn = _merge("size", "pilot", args)
    target = int(drawn["replicates"])
    bands = {band.name: target for band in study.BANDS}
    rows = _mine(read_chunks(store), "pilot", bands)
    kept = floor.kept_rows(rows, bands)
    cells = readings(kept, target, rows)
    _write_readings(directory, store, rows, kept, cells, "cells.csv", args.layout)
    family = len(study.family_cells())
    if not args.smoke and len(study.sized(cells)) < family:
        raise SystemExit(f"the pilot read {len(study.sized(cells))} of {family} sized cells")
    plan = study.sizing(cells)
    all_rows = rows
    if plan["extend"]:
        extended_to = 2 * target if args.smoke else floor.PILOT_EXTENSION
        named = cells.loc[plan["extend"]]
        more_bands = dict.fromkeys(sorted(named["band"].unique()), extended_to - target)
        more = draw_cells(directory / "extension", "pilot_extension", more_bands, _tuning(args),
                          floor_run._named_units(named), args.jobs,
                          store=store / "extension")  # fmt: skip
        extra = floor.kept_rows(more, more_bands) if len(more) else more
        pooled, pooled_rows = floor_run._pool(floor_run._named(named), [kept, extra], [rows, more])
        _write_gz(pooled if args.layout == "full" else slim(pooled),
                  directory / "kept_extended.csv.gz")  # fmt: skip
        cells = floor_run._combine(cells, readings(pooled, extended_to, pooled_rows))
        cells.to_csv(directory / "cells_extended.csv", index=False, float_format="%.17g")
        all_rows = pd.concat([rows, more], ignore_index=True)
        plan = {**study.sizing(cells), "extended": named[_CELL].to_dict("records")}
    floors, g1, g2 = gates(cells, kept, laws, records, "pilot")
    (directory / "g2.json").write_text(json.dumps(g2, indent=2, default=_json))
    replicates = plan["replicates"] or floor.REPLICATE_CAP
    pre = study.pre_primary(cells, g2, replicates, target, float(plan["family_pass"]))
    plan.update(pre)
    if plan["replicates"] is None:
        plan["review_before_primary"] = [*pre["review_before_primary"],
                                         f"the sizing rule is {plan['rule']!r} with no R"]  # fmt: skip
    plan.update({
        "head": floor_run._git("rev-parse", "HEAD"), "smoke": args.smoke,
        "read_cells": len(cells), "cpu_hours": floor_run._cpu_hours(all_rows),
        "pilot_floors": floors, "pilot_g1": g1,
        "primary_cpu_hours": study.cpu_hours(replicates, _tuning(args), {
            n: study.primary_arms(n, pre["threshold_in_primary"]) for n in study.RECORDS}),
        "final_false_pass_at_0.92": floor.gridded_outcomes(
            replicates, floor.FALSE_PASS_COVERAGE)["pass_final"],
        "checkpoint": checkpoint_record(store, args.layout),
    })  # fmt: skip
    (directory / "sizing.json").write_text(json.dumps(plan, indent=2, default=_json))
    print(json.dumps({k: plan[k] for k in ("rule", "replicates", "family_pass",
                                           "family_pass_with_failures", "threshold_in_primary",
                                           "review_before_primary")}, default=_json))  # fmt: skip


# ---------------------------------------------------------------- decide
def top_up(
    directory: Path,
    store: Path,
    unresolved: pd.DataFrame,
    rows: pd.DataFrame,
    kept: pd.DataFrame,
    tuning: pd.DataFrame,
    topup: int,
    jobs: int,
    layout: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Top up the unresolved cells once into ``topup/`` and read each on its pooled fits.

    The cells' units draw on the top-up stream, each fitting its unresolved arms and, for a
    repeated arm, its reference (the conservative reading pairs them), to ``topup`` own kept
    fits; a cell short of ``R + topup`` reads unresolved.  Returns the top-up reps, the pooled
    kept fits and the pooled readings.
    """
    bands = dict.fromkeys(sorted(unresolved["band"].unique()), topup)
    arms_for = floor_run._named_units(unresolved)
    for unit, arms in arms_for.items():
        arms_for[unit] = sorted({*arms, *(study.ARM[a].reference for a in arms
                                          if a in study.REPEATED)})  # fmt: skip
    where = directory / "topup"
    more = draw_cells(where, "topup", bands, tuning, arms_for, jobs, credit=False,
                      store=store / "topup")  # fmt: skip
    extra = floor.kept_rows(more, bands, credit=False) if len(more) else more
    named = {(law, n, arm, band) for (law, n, band), arms in arms_for.items() for arm in arms}
    pooled, pooled_rows = floor_run._pool(named, [kept, extra], [rows, more])
    target = int(unresolved["target"].max()) + topup
    cells = readings(pooled, target, pooled_rows)
    if len(cells):
        cells = cells.loc[[k in floor_run._named(unresolved)
                           for k in zip(cells["law"], cells["n"], cells["arm"], cells["band"],
                                        strict=True)]].copy()  # fmt: skip
        # A top-up stopped at its draw cap is a cost failure, not evidence: it stays unresolved.
        cells["topup_short"] = cells["kept"] < target
        cells.loc[cells["topup_short"], "status"] = study.UNRESOLVED
        cells.loc[cells["topup_short"], "fail_reason"] = ""
    _write_gz(pooled if layout == "full" else slim(pooled), where / "kept_pooled.csv.gz")
    cells.to_csv(where / "cells.csv", index=False, float_format="%.17g")
    return more, pooled, cells


def confirm(
    directory: Path,
    store: Path,
    chosen: pd.DataFrame,
    tuning: pd.DataFrame,
    target: int,
    jobs: int,
    layout: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw each chosen cell again on the confirmation stream into ``confirm/<arm>/``."""
    all_rows, all_cells = [], []
    for _, cell in chosen.iterrows():
        law, n, arm, band = cell["law"], int(cell["n"]), cell["arm"], cell["band"]
        where, kept_at = directory / "confirm" / arm, store / "confirm" / arm
        bands = {band: target}
        rows = draw_cells(where, "confirm", bands, tuning, {(law, n, band): [arm]}, jobs,
                          store=kept_at)  # fmt: skip
        kept = floor.kept_rows(rows, bands)
        cells = readings(kept, target, rows)
        if len(cells):
            cells["confirmation_high"] = [study.confirmation_high(int(c), int(k)) for c, k in
                                          zip(cells["covered"], cells["kept"], strict=True)]  # fmt: skip
            cells["confirmed"] = [study.confirmed(r, target) for r in cells.to_dict("records")]
        _write_readings(where, kept_at, rows, kept, cells, "cells.csv", layout)
        all_rows.append(rows)
        all_cells.append(cells)
    if not all_cells:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True), pd.concat(all_cells, ignore_index=True)


def _declared_replicates(args: argparse.Namespace, drawn: dict[str, Any]) -> None:
    """Refuse a primary whose R or threshold arms are not ``sizing.json``'s (smoke: unchecked
    without ``--sizing``)."""
    if args.sizing is None:
        if not args.smoke:
            raise SystemExit("decide needs --sizing")
        return
    plan = _sizing_plan(args.sizing)
    if plan["replicates"] != int(drawn["replicates"]):
        raise SystemExit(f"the shards drew R = {drawn['replicates']}, {args.sizing} sized "
                         f"{plan['replicates']}")  # fmt: skip
    if bool(plan["threshold_in_primary"]) != bool(drawn.get("threshold", True)):
        raise SystemExit(f"the shards' threshold arms are not {args.sizing}'s")


def decide(args: argparse.Namespace) -> None:
    """Merge the primary shards, read, top up, confirm, and apply the gates."""
    laws, records, _ = _scope(args)
    directory, store = args.output, _store(args)
    drawn = shard_key(args.inputs, "primary")
    _declared_replicates(args, drawn)
    drawn = _merge("decide", "primary", args)
    replicates = int(drawn["replicates"])
    threshold = bool(drawn.get("threshold", True))
    tuning = _tuning(args)
    topup_kept = 2 * args.kept if args.kept else floor.TOPUP_KEPT
    confirm_kept = 2 * args.kept if args.kept else study.CONFIRM_KEPT
    bands = {band.name: replicates for band in study.BANDS}
    rows = _mine(read_chunks(store), "primary", bands)
    kept = floor.kept_rows(rows, bands)
    cells = readings(kept, replicates, rows)
    _write_readings(directory, store, rows, kept, cells, "cells_first.csv", args.layout)
    expected = len(laws) * len(records)
    unresolved = study.decisive_unresolved(cells, expected)
    topup_rows, topped = pd.DataFrame(), pd.DataFrame()
    if len(unresolved):
        topup_rows, _, topped = top_up(directory, store, unresolved, rows, kept, tuning,
                                       topup_kept, args.jobs, args.layout)  # fmt: skip
        cells = floor_run._combine(cells, topped)
    cells.to_csv(directory / "cells_final.csv", index=False, float_format="%.17g")
    floors, g1, g2 = gates(cells, kept, laws, records, "primary")
    (directory / "g2.json").write_text(json.dumps(g2, indent=2, default=_json))
    chosen = study.confirm_cells(cells, g1)
    confirm_rows, confirmations = confirm(directory, store, chosen, tuning, confirm_kept,
                                          args.jobs, args.layout)  # fmt: skip
    unconfirmed = (
        confirmations.loc[~confirmations["confirmed"].astype(bool)]
        if len(confirmations)
        else confirmations
    )
    reasons = study.inconclusive_reasons(g1, floors, g2, cells)
    taken = study.actions(g1, g2, threshold)
    review = list(reasons)
    if "review" in taken.values():
        review.append("a gated arm's G1 is unresolved after its top-up")
    if len(unconfirmed):
        review.append(f"{len(unconfirmed)} failing cell(s) do not confirm below nominal")
    reading = ["law", "n", "arm", "band", "kept", "covered", "coverage", "coverage_low",
               "coverage_high", "width_ratio", "status", "fail_reason"]  # fmt: skip
    confirmed = [*reading, "confirmation_high", "confirmed"]
    conservative = cells.loc[cells["status"] == study.CONSERVATIVE]
    failing = cells.loc[cells["arm"].isin(study.SIZED_ARMS) & (cells["status"] == study.FAIL)]
    decision = {
        "replicates": replicates, "topup_kept": topup_kept, "confirm_kept": confirm_kept,
        "threshold_in_primary": threshold, "accepted_review": drawn.get("accepted_review", ""),
        "floors": floors, "g1": g1, "g2": g2, "actions": taken,
        "inconclusive": reasons, "return_to_review": review,
        "repair_credit": study.repair_credit(g1, g2, cells),
        "claim_scope": study.CLAIM_SCOPE,
        "failing_cells": floor_run._records(failing, reading),
        "conservative_cells": floor_run._records(conservative, reading),
        "topped_up_first": floor_run._records(unresolved, reading),
        "topped_up_final": floor_run._records(topped, reading),
        "confirmed": floor_run._records(confirmations, confirmed),
        "confirm_level": study.CONFIRM_LEVEL,
        "gated_arms": list(study.GATED), "reference_arms": list(study.REFERENCE),
        "head": floor_run._git("rev-parse", "HEAD"), "smoke": args.smoke,
        "cpu_hours": floor_run._cpu_hours(rows, topup_rows, confirm_rows),
        "checkpoint": checkpoint_record(store, args.layout),
    }  # fmt: skip
    (directory / "decision.json").write_text(json.dumps(decision, indent=2, default=_json))
    print(json.dumps({k: decision[k] for k in ("g1", "actions", "return_to_review")},
                     indent=2, default=_json))  # fmt: skip


def environment(args: argparse.Namespace) -> None:
    """Print what a runner's fits depend on, for the brief's check before launch."""
    import cleverly

    _check_imported()
    print(json.dumps({**_environment(args.tuning), "cleverly_file": cleverly.__file__},
                     indent=2))  # fmt: skip


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("environment").add_argument("--tuning", type=Path, default=study.TUNING)
    for name in ("pilot", "size", "primary", "decide"):
        p = sub.add_parser(name)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
        p.add_argument("--smoke", action="store_true")
        p.add_argument("--kept", type=int, default=0)
        p.add_argument("--laws", nargs="*", default=None)
        p.add_argument("--records", nargs="*", type=int, default=None)
        p.add_argument("--arms", nargs="*", default=None)
        p.add_argument("--tuning", type=Path, default=study.TUNING)
        if name in ("pilot", "primary"):
            p.add_argument("--shard", default="1/1")
        if name in ("size", "decide"):
            p.add_argument("--inputs", type=Path, nargs="+", required=True)
            p.add_argument("--layout", choices=("slim", "full"), default="slim")
            p.add_argument("--checkpoint", type=Path, default=None)
        if name in ("primary", "decide"):
            p.add_argument("--sizing", type=Path)
        if name == "primary":
            p.add_argument("--replicates", type=int, default=0)
            p.add_argument("--accept-review", default="")
    args = parser.parse_args(argv)
    for name in floor_run._THREADS:
        os.environ.setdefault(name, "1")
    np.seterr(all="ignore")
    stages = {"pilot": pilot, "size": size, "primary": primary, "decide": decide,
              "environment": environment}  # fmt: skip
    stages[args.stage](args)


if __name__ == "__main__":
    main(sys.argv[1:])
