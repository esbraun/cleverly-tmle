r"""The driver of the SNMM few-fold study (:mod:`tests.studies.snmm_few_folds`).

Run from the repository root with every BLAS and OpenMP thread variable at 1::

    python -m tests.studies.snmm_few_folds_run pilot --output DIR/pilot-1 --shard 1/4 --jobs N
    python -m tests.studies.snmm_few_folds_run size --inputs DIR/pilot-* --output DIR/pilot
    python -m tests.studies.snmm_few_folds_run primary --sizing DIR/pilot/sizing.json \
        --output DIR/primary-1 --shard 1/4 --jobs N
    python -m tests.studies.snmm_few_folds_run decide --inputs DIR/primary-* \
        --sizing DIR/pilot/sizing.json --output DIR/primary --jobs N

``--shard i/k`` is optional (``1/1`` by default).  Every generating unit of one ``(law, n)``
draws on the same shard (:func:`~tests.studies.snmm_few_folds.shard_of`), so a shard's draws are
the unsharded run's; ``k`` is at most 12.  ``pilot`` and ``primary`` only draw: every unit runs
in lockstep rounds of :data:`~tests.studies.snmm_cell_floor.CHUNK_DRAWS` draws until each of its
arms' cells holds its kept fits or the unit reaches its draw cap, checkpointing each chunk as
``chunks/<stream>_<law>_n<n>_<band>_<chunk>.csv.gz`` (written atomically; a present chunk is
never refitted), and writes ``done.json`` last.

``size`` and ``decide`` merge: they check that the inputs hold one run (the same key but the
shard), that their shards are ``1..k`` once each and done, copy every chunk into
``--output/chunks``, and read.  ``size`` writes the pilot's ``reps.csv.gz``, ``kept.csv.gz``,
``cells.csv`` (every arm, the repeated arms' variants included), ``g2.json``, ``folds.csv`` and
``sizing.json``; when the sizing rule names cells to extend, it draws them on the extension
stream into ``extension/`` (only the named arms of the named units) and sizes again.  ``decide``
reads the primary (``cells_first.csv``), tops up the decisive unresolved sized cells once into
``topup/``, confirms the failing arms' lowest cells into ``confirm/<arm>/``, and writes
``cells_final.csv``, ``g2.json``, ``folds.csv``, ``refusals.csv``, ``failures.csv`` and
``decision.json`` (G1, G2, the witnesses, the actions, the conservative cells, the repair credit
and the CPU hours).

Every stage writes ``run.json`` first.  Its resume key holds the stage, the committed code
(git tree hashes of ``src`` and ``tests/studies``), a hash of the uncommitted state there, the
library versions, the tuning file's hash, the smoke flag, the scope and, for a drawing stage, the
shard.  The same command on the same directory resumes; a directory with another key, or a
declared run on a dirty tree, is refused, and a declared run refuses a tuning file whose hash is
not :data:`~tests.studies.snmm_few_folds.TUNING_SHA256`.  ``--smoke`` (with ``--kept``,
``--laws``, ``--records``, ``--arms``) marks a run as not declared and lifts the dirty-tree
refusal; a smoke ``primary`` takes ``--replicates`` instead of ``--sizing``.
"""

from __future__ import annotations

import argparse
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


def _key(stage: str, args: argparse.Namespace, **fields: Any) -> dict[str, Any]:
    laws, records, arms = _scope(args)
    code = {path: floor_run._git("rev-parse", f"HEAD:{path}") for path in ("src", "tests/studies")}
    return {"stage": stage, "code": code, "tree": floor_run._tree_state(),
            "libraries": floor_run._libraries(), "smoke": bool(args.smoke), "laws": laws,
            "records": records, "arms": arms, "kept": args.kept,
            "tuning": floor_run._hash(args.tuning), **fields}  # fmt: skip


def _start(directory: Path, key: dict[str, Any], args: argparse.Namespace) -> None:
    if not args.smoke and floor_run._hash(args.tuning) != study.TUNING_SHA256:
        raise SystemExit(f"{args.tuning} is not the declared tuning file")
    floor_run._start(directory, key, args.smoke)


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
    floor_run._write_atomic(pd.DataFrame(rows), path)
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
) -> pd.DataFrame:
    """Draw in rounds until every named cell has its kept fits or its unit its cap.

    The cell-floor study's loop (:func:`tests.studies.snmm_cell_floor_run.draw_cells`) with this
    study's arms and streams.  When a unit's kept fits can be credited to another unit's band
    (``credit`` with several bands), every active unit draws one chunk per round in lockstep and
    the counts read only the rounds below the current one, so the rounds and the kept sets depend
    only on the seeds.  Otherwise (a top-up, which credits nothing, or a one-band confirmation) a
    cell's kept fits are its first ``R`` own fits in chunk and draw order, whatever else is
    drawn, so each active unit draws ``max(1, jobs // active units)`` chunks per round: a lone
    top-up unit uses every worker, and its kept set does not depend on ``jobs``.  Writes
    ``units.csv``.
    """
    (directory / "chunks").mkdir(parents=True, exist_ok=True)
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
            rows = _mine(read_chunks(directory), stream, bands)
            through = round_ - 1 if lockstep else None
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
            per_round = 1 if lockstep else max(1, jobs // len(active))
            todo = []
            for unit in active:
                chunks = range(drawn[unit], min(drawn[unit] + per_round, caps[unit]))
                todo += [
                    (unit, c) for c in chunks if not chunk_path(directory, stream, unit, c).exists()
                ]
                drawn[unit] = chunks.stop
            futures = [
                pool.submit(run_chunk, directory, stream, u, c, values[u], arms_for[u])
                for u, c in todo
            ]
            for future in futures:
                future.result()
            print(f"{stream} round {round_}: {len(active)} units ({len(todo)} chunks drawn)",
                  flush=True)  # fmt: skip
            round_ += 1
    rows = _mine(read_chunks(directory), stream, bands)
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


def _draw_stage(stage: str, stream: str, args: argparse.Namespace, replicates: int) -> None:
    laws, records, arms = _scope(args)
    shard = _shard(args)
    directory = args.output
    _start(directory, _key(stage, args, shard=list(shard), replicates=replicates), args)
    bands = {band.name: replicates for band in study.BANDS}
    arms_at = study.pilot_arms if stage == "pilot" else study.primary_arms
    named = stage_units(bands, laws, records, arms_at, arms, shard)
    rows = draw_cells(directory, stream, bands, _tuning(args), named, args.jobs)
    (directory / "done.json").write_text(json.dumps(
        {"stage": stage, "shard": list(shard), "units": len(named), "reps": len(rows),
         "cpu_hours": floor_run._cpu_hours(rows), "replicates": replicates,
         "finished": time.time()}, indent=2))  # fmt: skip
    print(f"{stage} shard {shard[0]}/{shard[1]} done: {len(named)} units, {len(rows)} reps")


def pilot(args: argparse.Namespace) -> None:
    _draw_stage("pilot", "pilot", args, args.kept or floor.PILOT_KEPT)


def _replicates(args: argparse.Namespace) -> int:
    if args.smoke and args.replicates:
        return int(args.replicates)
    if args.replicates:
        raise SystemExit("a declared primary reads its R from --sizing")
    if args.sizing is None:
        raise SystemExit("primary needs --sizing")
    plan = json.loads(args.sizing.read_text())
    if plan.get("family_cells") != len(study.family_cells()):
        raise SystemExit(f"{args.sizing} was not sized on this study's family")
    if plan["replicates"] is None:
        raise SystemExit(f"the sizing rule is {plan['rule']!r} with no R: the plan returns "
                         "to review")  # fmt: skip
    return int(plan["replicates"])


def primary(args: argparse.Namespace) -> None:
    _draw_stage("primary", "primary", args, _replicates(args))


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


def copy_chunks(inputs: Sequence[Path], output: Path) -> None:
    """Copy every shard's chunks into ``output/chunks`` (a present chunk is kept)."""
    (output / "chunks").mkdir(parents=True, exist_ok=True)
    for directory in inputs:
        for path in sorted((directory / "chunks").glob("*.csv.gz")):
            target = output / "chunks" / path.name
            if not target.exists():
                shutil.copy2(path, target)


# ---------------------------------------------------------------- readings
def _failure_shares(rows: pd.DataFrame) -> pd.DataFrame:
    return floor.failure_shares(rows).rename(columns={"gen_band": "band"}).set_index(_CELL)


def readings(kept: pd.DataFrame, target: int, rows: pd.DataFrame) -> pd.DataFrame:
    """One reading per cell of every arm and of every repeated arm's variants.

    Each holds the cell-floor reading, its failure and refusal shares (a variant inherits its
    arm's), its paired median width ratio against the same-learner 10-fold arm, the repeated
    arms' redraw reading, and its outcome (:func:`~tests.studies.snmm_few_folds.gated_status`).
    """
    if not len(kept):
        return pd.DataFrame()
    variants = [study.variant_rows(kept, v) for v in study.VARIANTS]
    frames = pd.concat([kept, *[v for v in variants if len(v)]], ignore_index=True)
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
        if arm != reference:
            reading["width_ratio"] = study.width_ratio(
                study.paired(pd.concat([group, cell.loc[cell["arm"] == reference]]), arm, reference)
            )
        reading.update(study.redraw_reading(group))
        if reading["refused"]:
            reading.update(floor.refusal_bounds(reading["covered"], reading["kept"],
                                                int(reading["refused"])))  # fmt: skip
        reading["status"] = study.gated_status(reading, target, arm)
        out.append({"law": law, "n": n, "arm": arm, "band": band, "target": target, **reading})
    return pd.DataFrame(out)


def _arms_in(cells: pd.DataFrame) -> list[str]:
    return sorted(cells["arm"].unique()) if len(cells) else []


def gates(
    cells: pd.DataFrame, kept: pd.DataFrame, laws: Sequence[str], records: Sequence[int]
) -> tuple[dict[str, tuple[int | None, str | None]], dict[str, str], dict[str, dict[str, Any]]]:
    """Every arm's floor and G1 outcome, and every arm's G2 reading at n = 500."""
    floors, g1, g2 = {}, {}, {}
    full = len(laws) * len(records)
    frame = pd.concat([kept, *(study.variant_rows(kept, v) for v in study.VARIANTS)])
    for arm in _arms_in(cells):
        mine = cells.loc[cells["arm"] == arm]
        expected = full if mine["n"].nunique() == len(records) else len(laws)
        floors[arm] = study.arm_floor(cells, arm, expected)
    for arm in _arms_in(cells):
        reference = study.base_arm(arm).reference
        if arm != reference and reference in floors:
            g1[arm] = study.g1_outcome(floors[arm], floors[reference])
            g2[arm] = study.g2_reading(frame, arm) if study.G2_RECORD in records else {}
    return floors, g1, g2


def _write_readings(directory: Path, rows: pd.DataFrame, kept: pd.DataFrame,
                    cells: pd.DataFrame, name: str) -> None:  # fmt: skip
    floor_run._write_atomic(rows, directory / "reps.csv.gz")
    floor_run._write_atomic(kept, directory / "kept.csv.gz")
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
    """Merge the pilot shards, read every cell, size the primary (extending when named)."""
    laws, records, _ = _scope(args)
    directory = args.output
    drawn = shard_key(args.inputs, "pilot")
    _start(directory, _key("size", args, pilot=drawn["code"]), args)
    copy_chunks(args.inputs, directory)
    target = int(drawn["replicates"])
    bands = {band.name: target for band in study.BANDS}
    rows = _mine(read_chunks(directory), "pilot", bands)
    kept = floor.kept_rows(rows, bands)
    cells = readings(kept, target, rows)
    _write_readings(directory, rows, kept, cells, "cells.csv")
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
                          floor_run._named_units(named), args.jobs)  # fmt: skip
        extra = floor.kept_rows(more, more_bands) if len(more) else more
        pooled, pooled_rows = floor_run._pool(floor_run._named(named), [kept, extra], [rows, more])
        floor_run._write_atomic(pooled, directory / "kept_extended.csv.gz")
        cells = floor_run._combine(cells, readings(pooled, extended_to, pooled_rows))
        cells.to_csv(directory / "cells_extended.csv", index=False, float_format="%.17g")
        all_rows = pd.concat([rows, more], ignore_index=True)
        plan = {**study.sizing(cells), "extended": named[_CELL].to_dict("records")}
    floors, g1, g2 = gates(cells, kept, laws, records)
    (directory / "g2.json").write_text(json.dumps(g2, indent=2, default=_json))
    replicates = plan["replicates"] or floor.REPLICATE_CAP
    plan.update({
        "head": floor_run._git("rev-parse", "HEAD"), "smoke": args.smoke,
        "read_cells": len(cells), "cpu_hours": floor_run._cpu_hours(all_rows),
        "pilot_floors": floors, "pilot_g1": g1,
        "primary_cpu_hours": study.cpu_hours(replicates, _tuning(args), {
            n: study.primary_arms(n) for n in study.RECORDS}),
        "final_false_pass_at_0.92": floor.gridded_outcomes(
            replicates, floor.FALSE_PASS_COVERAGE)["pass_final"],
    })  # fmt: skip
    (directory / "sizing.json").write_text(json.dumps(plan, indent=2, default=_json))
    print(json.dumps({k: plan[k] for k in ("rule", "replicates", "family_pass")}, default=_json))


# ---------------------------------------------------------------- decide
def top_up(
    directory: Path,
    unresolved: pd.DataFrame,
    rows: pd.DataFrame,
    kept: pd.DataFrame,
    tuning: pd.DataFrame,
    topup: int,
    jobs: int,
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
    where.mkdir(parents=True, exist_ok=True)
    more = draw_cells(where, "topup", bands, tuning, arms_for, jobs, credit=False)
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
    floor_run._write_atomic(pooled, where / "kept_pooled.csv.gz")
    cells.to_csv(where / "cells.csv", index=False, float_format="%.17g")
    return more, pooled, cells


def confirm(
    directory: Path, chosen: pd.DataFrame, tuning: pd.DataFrame, target: int, jobs: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw each chosen cell again on the confirmation stream into ``confirm/<arm>/``."""
    all_rows, all_cells = [], []
    for _, cell in chosen.iterrows():
        law, n, arm, band = cell["law"], int(cell["n"]), cell["arm"], cell["band"]
        where = directory / "confirm" / arm
        where.mkdir(parents=True, exist_ok=True)
        bands = {band: target}
        rows = draw_cells(where, "confirm", bands, tuning, {(law, n, band): [arm]}, jobs)
        kept = floor.kept_rows(rows, bands)
        cells = readings(kept, target, rows)
        if len(cells):
            cells["confirmation_high"] = [study.confirmation_high(int(c), int(k)) for c, k in
                                          zip(cells["covered"], cells["kept"], strict=True)]  # fmt: skip
            cells["confirmed"] = [study.confirmed(r, target) for r in cells.to_dict("records")]
        _write_readings(where, rows, kept, cells, "cells.csv")
        all_rows.append(rows)
        all_cells.append(cells)
    if not all_cells:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True), pd.concat(all_cells, ignore_index=True)


def decide(args: argparse.Namespace) -> None:
    """Merge the primary shards, read, top up, confirm, and apply the gates."""
    laws, records, _ = _scope(args)
    directory = args.output
    drawn = shard_key(args.inputs, "primary")
    replicates = int(drawn["replicates"])
    _start(directory, _key("decide", args, primary=drawn["code"], replicates=replicates), args)
    copy_chunks(args.inputs, directory)
    tuning = _tuning(args)
    topup_kept = 2 * args.kept if args.kept else floor.TOPUP_KEPT
    confirm_kept = 2 * args.kept if args.kept else study.CONFIRM_KEPT
    bands = {band.name: replicates for band in study.BANDS}
    rows = _mine(read_chunks(directory), "primary", bands)
    kept = floor.kept_rows(rows, bands)
    cells = readings(kept, replicates, rows)
    _write_readings(directory, rows, kept, cells, "cells_first.csv")
    expected = len(laws) * len(records)
    unresolved = study.decisive_unresolved(cells, expected)
    topup_rows, topped = pd.DataFrame(), pd.DataFrame()
    if len(unresolved):
        topup_rows, _, topped = top_up(directory, unresolved, rows, kept, tuning,
                                                topup_kept, args.jobs)  # fmt: skip
        cells = floor_run._combine(cells, topped)
    cells.to_csv(directory / "cells_final.csv", index=False, float_format="%.17g")
    floors, g1, g2 = gates(cells, kept, laws, records)
    (directory / "g2.json").write_text(json.dumps(g2, indent=2, default=_json))
    chosen = study.confirm_cells(cells, g1)
    confirm_rows, confirmations = confirm(directory, chosen, tuning, confirm_kept, args.jobs)
    unconfirmed = (
        confirmations.loc[~confirmations["confirmed"].astype(bool)]
        if len(confirmations)
        else confirmations
    )
    reasons = study.inconclusive_reasons(g1, floors, g2, cells)
    taken = study.actions(g1, g2)
    review = list(reasons)
    if "review" in taken.values():
        review.append("a gated arm's G1 is unresolved after its top-up")
    if len(unconfirmed):
        review.append(f"{len(unconfirmed)} failing cell(s) do not confirm below nominal")
    reading = ["law", "n", "arm", "band", "kept", "covered", "coverage", "coverage_low",
               "coverage_high", "width_ratio", "status"]  # fmt: skip
    confirmed = [*reading, "confirmation_high", "confirmed"]
    conservative = cells.loc[cells["status"] == study.CONSERVATIVE]
    decision = {
        "replicates": replicates, "topup_kept": topup_kept, "confirm_kept": confirm_kept,
        "floors": floors, "g1": g1, "g2": g2, "actions": taken,
        "inconclusive": reasons, "return_to_review": review,
        "repair_credit": study.repair_credit(g1, g2),
        "conservative_cells": floor_run._records(conservative, reading),
        "topped_up_first": floor_run._records(unresolved, reading),
        "topped_up_final": floor_run._records(topped, reading),
        "confirmed": floor_run._records(confirmations, confirmed),
        "confirm_level": study.CONFIRM_LEVEL,
        "gated_arms": list(study.GATED), "reference_arms": list(study.REFERENCE),
        "head": floor_run._git("rev-parse", "HEAD"), "smoke": args.smoke,
        "cpu_hours": floor_run._cpu_hours(rows, topup_rows, confirm_rows),
    }  # fmt: skip
    (directory / "decision.json").write_text(json.dumps(decision, indent=2, default=_json))
    print(json.dumps({k: decision[k] for k in ("g1", "actions", "return_to_review")},
                     indent=2, default=_json))  # fmt: skip


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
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
        if name in ("primary", "decide"):
            p.add_argument("--sizing", type=Path)
        if name == "primary":
            p.add_argument("--replicates", type=int, default=0)
    args = parser.parse_args(argv)
    for name in floor_run._THREADS:
        os.environ.setdefault(name, "1")
    np.seterr(all="ignore")
    {"pilot": pilot, "size": size, "primary": primary, "decide": decide}[args.stage](args)


if __name__ == "__main__":
    main(sys.argv[1:])
