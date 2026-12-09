r"""The driver of the SNMM cell-floor study (:mod:`tests.studies.snmm_cell_floor`).

Run from the repository root with every BLAS and OpenMP thread variable at 1::

    python -m tests.studies.snmm_cell_floor_run tune --output DIR/tune --jobs N
    python -m tests.studies.snmm_cell_floor_run pilot --tuning DIR/tune/tuning.csv \
        --output DIR/pilot --jobs N
    python -m tests.studies.snmm_cell_floor_run primary --tuning DIR/tune/tuning.csv \
        --sizing DIR/pilot/sizing.json --output DIR/primary --jobs N

``tune`` reads ``k_eff`` (no learner) on :data:`~tests.studies.snmm_cell_floor.TUNE_DRAWS`
draws of every grid value of every (law, record) and writes ``tuning.csv``: the tuning value,
in-band mass and lower-half share of every (law, record, band).  ``pilot`` runs the
``[K', 2K')`` cells at K = 5 to :data:`~tests.studies.snmm_cell_floor.PILOT_KEPT` kept fits and
applies the sizing rule.  When the fallback names cells, it draws their units again on the
extension stream, fitting only the named arms, until each named cell holds
:data:`~tests.studies.snmm_cell_floor.PILOT_EXTENSION` kept fits with its pilot fits pooled in,
and sizes again.  It writes ``sizing.json``.  ``primary`` runs the K = 5 family at the sized R
and the boundary band of the floor the rule chooses (running the next candidate's boundary band
when K = 5 fails).  It screens that band at
:data:`~tests.studies.snmm_cell_floor.BOUNDARY_KEPT` kept fits, then confirms the cells that
screen below nominal on the confirmation stream at
:data:`~tests.studies.snmm_cell_floor.BOUNDARY_CONFIRM_KEPT`, one unit at a time, lowest screened
coverage first, until one confirms.  It writes ``decision.json``.

Every stage writes ``run.json`` first, with the ``cleverly`` it imported (path and version).
Its resume key holds the stage, the git HEAD, a hash of the tree's uncommitted state under
``src`` and ``tests/studies``, the hash of the tuning file, the smoke flag and the arguments.
The same command on the same directory resumes: each generating unit's draws are checkpointed
as ``chunks/<stream>_<law>_n<n>_<band>_<chunk>.csv.gz``, written atomically, and a present
chunk is never refitted.  A directory with a different key, or a declared run on a dirty tree,
is refused.  ``--smoke`` (with ``--kept``, ``--laws``, ``--records``) marks a run as not
declared and lifts the dirty-tree refusal.

Outputs of the pilot and primary: ``reps.csv.gz`` (every rep, with its ``k_eff`` per node and
overall, its shipped interval, status and exception type), ``kept.csv.gz`` (the kept fits with
their receiving band), ``cells.csv`` (one reading per cell), ``units.csv`` (each generating
unit's tuned and realized in-band mass and its draw cap), ``refusals.csv`` (counts by cell,
status and exception type), ``failures.json`` and, on the primary, ``confirm/`` (one directory
per confirmed unit, with the same outputs) and ``t_reference.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import snmm_cell_floor as study

_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")  # fmt: skip

_Unit = tuple[str, int, str]


def _init_worker() -> None:
    for name in _THREADS:
        os.environ[name] = "1"
    from threadpoolctl import threadpool_limits

    from cleverly.longitudinal import structural

    # The pools were loaded before the environment was set, so limit them directly.
    threadpool_limits(1)

    structural._ENFORCE_CELL_FLOOR = False


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    partial = path.with_name(path.name + ".partial")
    frame.to_csv(partial, index=False, float_format="%.17g", compression="gzip")
    os.replace(partial, path)


def _tree_state() -> str:
    """A hash of the uncommitted state under ``src`` and ``tests/studies``: empty when clean."""
    status = _git("status", "--porcelain", "--", "src", "tests/studies")
    if not status:
        return ""
    diff = _git("diff", "HEAD", "--", "src", "tests/studies")
    return hashlib.sha256(f"{status}\n{diff}".encode()).hexdigest()


def _key(stage: str, args: argparse.Namespace, **fields: Any) -> dict[str, Any]:
    """The resume key: the stage, HEAD, the tree state, the smoke flag and the arguments."""
    laws, records = _scope(args)
    return {"stage": stage, "head": _git("rev-parse", "HEAD"), "tree": _tree_state(),
            "smoke": bool(args.smoke), "laws": laws, "records": records, "kept": args.kept,
            **fields}  # fmt: skip


def _start(directory: Path, key: dict[str, Any], smoke: bool) -> None:
    """Write or check ``run.json``: a resume needs the same key, a declared run a clean tree."""
    if not smoke and key["tree"]:
        raise SystemExit("a declared run needs a clean tree under src and tests/studies")
    record = directory / "run.json"
    if record.exists():
        saved = json.loads(record.read_text())
        if saved["key"] != key:
            raise SystemExit(f"{directory} holds another run: {saved['key']} != {key}")
        return
    if directory.exists() and any(directory.iterdir()):
        raise SystemExit(f"{directory} is not empty and holds no run.json")
    directory.mkdir(parents=True, exist_ok=True)
    import cleverly

    record.write_text(json.dumps(
        {"key": key, "started": time.time(), "cleverly_file": cleverly.__file__,
         "cleverly_version": cleverly.__version__}, indent=2))  # fmt: skip


def _hash(path: Path | None) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path else ""


# ---------------------------------------------------------------- tune
def tune_unit(law: str, n: int, value: float, draws: int = study.TUNE_DRAWS) -> dict[str, Any]:
    """``k_eff`` of every tuning draw of one grid value, with the seconds per reading."""
    start = time.process_time()
    values = []
    for draw in range(draws):
        rng = np.random.default_rng(study.tune_seed(law, n, value, draw))
        values.append(study.information(law, study.discrete(study.LAWS[law].draw(n, value, rng))))
    seconds = (time.process_time() - start) / draws
    return {"law": law, "n": n, "c": value, "k_eff": values, "seconds": seconds}


def tune(args: argparse.Namespace) -> None:
    directory = args.output
    laws, records = _scope(args)
    _start(directory, _key("tune", args), args.smoke)
    count = args.kept or study.TUNE_DRAWS
    jobs = [
        (law, n, float(v), count) for law in laws for n in records for v in study.LAWS[law].grid(n)
    ]
    draws = directory / "tune_draws.csv.gz"
    if draws.exists():
        frame = pd.read_csv(draws)
    else:
        with ProcessPoolExecutor(args.jobs, initializer=_init_worker) as pool:
            results = list(pool.map(tune_unit, *zip(*jobs, strict=True), chunksize=4))
        frame = pd.DataFrame(
            [{**{k: r[k] for k in ("law", "n", "c", "seconds")}, "draw": i, "k_eff": v}
             for r in results for i, v in enumerate(r["k_eff"])]
        )  # fmt: skip
        _write_atomic(frame, draws)
    rows = []
    for (law, n), group in frame.groupby(["law", "n"], sort=True):
        k_effs = {c: g["k_eff"].to_numpy() for c, g in group.groupby("c", sort=True)}
        for band in study.all_bands():
            rows.append({"law": law, "n": n, "band": band.name, **study.tune_choice(k_effs, band)})
    pd.DataFrame(rows).to_csv(directory / "tuning.csv", index=False, float_format="%.17g")
    print(f"wrote {directory / 'tuning.csv'}")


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
    for draw in range(chunk * study.CHUNK_DRAWS, (chunk + 1) * study.CHUNK_DRAWS):
        data, fold_seed = study.draw_data(stream, law, n, band, draw, c)
        try:
            nodes = study.node_information(law, data)
            k_eff = float(min(nodes.values()))
        except Exception:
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
    _write_atomic(pd.DataFrame(rows), path)
    return path


def _read_chunks(directory: Path) -> pd.DataFrame:
    """Every rep of a directory, with ``covered`` read from the shipped interval."""
    paths = sorted((directory / "chunks").glob("*.csv.gz"))
    if not paths:
        return pd.DataFrame()
    text = {"error": str, "message": str, "interval_scale": str}
    rows = pd.concat([pd.read_csv(p, dtype=text) for p in paths])
    rows[list(text)] = rows[list(text)].fillna("")
    if (rows["status"] == "floor").any():
        raise SystemExit("a study fit hit the floor: the hook did not turn it off")
    ok = rows["status"] == "ok"
    if ok.any() and (rows.loc[ok, "interval_scale"] == "").any():
        raise SystemExit("an ok rep has no shipped interval")
    rows["covered"] = study.shipped_covered(rows).astype(int)
    rows["wald_covered"] = study.wald_covered(rows).astype(int)
    return rows.reset_index(drop=True)


def stage_units(
    bands: dict[str, int], laws: Sequence[str], records: Sequence[int]
) -> dict[_Unit, list[str]]:
    """Every generating unit of a stage in scope, each fitting every arm."""
    arms = [arm.name for arm in study.ARMS]
    return {u: arms for u in study.units(list(bands)) if u[0] in laws and u[1] in records}


def draw_cells(
    directory: Path,
    stream: str,
    bands: dict[str, int],
    tuning: pd.DataFrame,
    arms_for: dict[_Unit, list[str]],
    jobs: int,
) -> pd.DataFrame:
    """Draw in lockstep rounds until every cell has its kept fits or its unit hits its cap.

    ``arms_for`` names the generating units ``(law, n, band)`` and the arms each fits.  A unit is
    active in round ``j`` when some named arm's cell of it is short after rounds below ``j`` and
    its own draws are under its cap (:func:`~tests.studies.snmm_cell_floor.draw_cap` at its tuned
    mass and lower-half share).  The rounds and the kept sets depend only on the seeds, not on
    the scheduling.  Writes ``units.csv``.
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
        caps[unit] = math.ceil(study.draw_cap(bands[unit[2]], *tuned[unit]) / study.CHUNK_DRAWS)
    stopped: set[_Unit] = set()
    round_ = 0
    with ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
        while True:
            rows = _mine(_read_chunks(directory), stream, bands)
            kept = study.kept_rows(rows, bands, through=round_ - 1) if len(rows) else rows
            counts = kept.groupby(["law", "n", "arm", "band"]).size() if len(kept) else pd.Series()
            active = []
            for unit in values:
                if unit in stopped:
                    continue
                law, n, band = unit
                short = any(
                    counts.get((law, n, arm, band), 0) < bands[band] for arm in arms_for[unit]
                )
                if not short or round_ >= caps[unit]:
                    stopped.add(unit)
                    continue
                active.append(unit)
            if not active:
                break
            todo = [u for u in active if not chunk_path(directory, stream, u, round_).exists()]
            futures = [
                pool.submit(run_chunk, directory, stream, u, round_, values[u], arms_for[u])
                for u in todo
            ]
            for future in futures:
                future.result()
            print(f"{stream} round {round_}: {len(active)} units ({len(todo)} drawn)", flush=True)
            round_ += 1
    rows = _mine(_read_chunks(directory), stream, bands)
    _write_units(directory, rows, values, tuned, caps)
    return rows


def _mine(rows: pd.DataFrame, stream: str, bands: dict[str, int]) -> pd.DataFrame:
    if not len(rows):
        return rows
    mine = (rows["stream"] == stream) & rows["gen_band"].isin(list(bands))
    return rows.loc[mine].reset_index(drop=True)


def _write_units(
    directory: Path,
    rows: pd.DataFrame,
    values: dict[_Unit, float],
    tuned: dict[_Unit, tuple[float, float]],
    caps: dict[_Unit, int],
) -> None:
    """Each unit's tuning value, tuned and realized in-band mass and share, cap and draws."""
    out = []
    for unit, c in values.items():
        law, n, band = unit
        record: dict[str, Any] = {"law": law, "n": n, "band": band, "c": c,
                                  "tuned_mass": tuned[unit][0], "tuned_lower_share": tuned[unit][1],
                                  "cap_draws": caps[unit] * study.CHUNK_DRAWS}  # fmt: skip
        if len(rows):
            mine = rows.loc[(rows["law"] == law) & (rows["n"] == n) & (rows["gen_band"] == band)]
            k_eff = mine.drop_duplicates("draw")["k_eff"]
        else:
            k_eff = pd.Series(dtype=float)
        the_band = study.band_named(band)
        inside = k_eff[(k_eff >= the_band.low) & (k_eff < the_band.high)]
        record.update({
            "draws": len(k_eff),
            "realized_mass": float(len(inside) / len(k_eff)) if len(k_eff) else math.nan,
            "realized_lower_share": float(inside.apply(the_band.in_lower_half).mean())
            if len(inside) else math.nan,
        })  # fmt: skip
        out.append(record)
    pd.DataFrame(out).to_csv(directory / "units.csv", index=False, float_format="%.17g")


# ---------------------------------------------------------------- readings
def readings(kept: pd.DataFrame, bands: dict[str, int]) -> pd.DataFrame:
    out = []
    for (law, n, arm, band), group in kept.groupby(["law", "n", "arm", "band"], sort=True):
        if len(group) < 3:
            continue
        seed = int(study.stream_seed("bootstrap", law, n, f"{band}/{arm}", 0).generate_state(1)[0])
        reading = study.cell_reading(group, study.band_named(band), seed=seed)
        reading["passes"] = study.cell_passes(reading, bands[band])
        out.append({"law": law, "n": n, "arm": arm, "band": band, "target": bands[band], **reading})
    return pd.DataFrame(out)


def refusals(rows: pd.DataFrame) -> pd.DataFrame:
    """Counts by cell, status and exception type, over each cell's draws."""
    counts = (
        rows.groupby(["law", "n", "arm", "gen_band", "status", "error"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    draws = rows.groupby(["law", "n", "arm", "gen_band"]).size().rename("draws").reset_index()
    counts = counts.merge(draws, on=["law", "n", "arm", "gen_band"])
    counts["share"] = counts["count"] / counts["draws"]
    return counts


def failures(directory: Path, rows: pd.DataFrame) -> bool:
    """Write ``failures.json`` and return whether every cell is within the failure bound."""
    shares = study.failure_shares(rows)
    shares.to_csv(directory / "failures.csv", index=False, float_format="%.17g")
    gated = shares.loc[shares["gated"].astype(bool)] if len(shares) else shares
    worst = float(gated["share"].max()) if len(gated) else 0.0
    within = worst <= study.FAILURE_BOUND
    (directory / "failures.json").write_text(json.dumps(
        {"statuses": list(study.FAILURE_STATUSES), "worst_share": worst,
         "bound": study.FAILURE_BOUND, "within_bound": within}, indent=2))  # fmt: skip
    return within


def _write_outputs(
    directory: Path, rows: pd.DataFrame, bands: dict[str, int], kept: pd.DataFrame | None = None
) -> pd.DataFrame:
    kept = study.kept_rows(rows, bands) if kept is None else kept
    cells = readings(kept, bands)
    _write_atomic(rows, directory / "reps.csv.gz")
    _write_atomic(kept, directory / "kept.csv.gz")
    cells.to_csv(directory / "cells.csv", index=False, float_format="%.17g")
    if len(rows):
        refusals(rows).to_csv(directory / "refusals.csv", index=False, float_format="%.17g")
    failures(directory, rows)
    return cells


def _scope(args: argparse.Namespace) -> tuple[list[str], list[int]]:
    laws = args.laws or list(study.LAWS)
    records = args.records or list(study.RECORDS)
    if (args.laws or args.records or args.kept) and not args.smoke:
        raise SystemExit("--laws, --records and --kept are smoke-only")
    return laws, records


def _tuning(args: argparse.Namespace) -> pd.DataFrame:
    return pd.read_csv(args.tuning)


def _cpu_hours(*frames: pd.DataFrame) -> float:
    return sum(float(f["seconds"].sum()) for f in frames if len(f)) / 3_600.0


# ---------------------------------------------------------------- pilot
def extend_pilot(
    directory: Path,
    kept: pd.DataFrame,
    extend: pd.DataFrame,
    tuning: pd.DataFrame,
    target: int,
    jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extend the named cells on the extension stream and pool them with their pilot fits.

    Only the named cells' units draw, and each fits only its named arms, until each named cell
    holds ``target - PILOT_KEPT`` extension kept fits; the pooled cell holds ``target``.  Returns
    the extension's reps and the pooled kept fits of the named cells.
    """
    arms_for: dict[_Unit, list[str]] = {}
    for _, cell in extend.iterrows():
        arms_for.setdefault((cell["law"], int(cell["n"]), cell["band"]), []).append(cell["arm"])
    more_kept = target - int(extend["target"].max())
    bands = dict.fromkeys(sorted(extend["band"].unique()), more_kept)
    more = draw_cells(directory / "extension", "pilot_extension", bands, tuning, arms_for, jobs)
    extra = study.kept_rows(more, bands) if len(more) else more
    named = set(zip(extend["law"], extend["n"], extend["arm"], extend["band"], strict=True))

    def pick(frame: pd.DataFrame) -> pd.DataFrame:
        if not len(frame):
            return frame
        keys = zip(frame["law"], frame["n"], frame["arm"], frame["band"], strict=True)
        return frame.loc[[key in named for key in keys]]

    return more, pd.concat([pick(kept), pick(extra)], ignore_index=True)


def pilot(args: argparse.Namespace) -> None:
    directory = args.output
    laws, records = _scope(args)
    key = _key("pilot", args, tuning=_hash(args.tuning))
    _start(directory, key, args.smoke)
    bands = study.stage_bands("pilot")
    if args.kept:
        bands = dict.fromkeys(bands, args.kept)
    tuning = _tuning(args)
    rows = draw_cells(directory, "pilot", bands, tuning, stage_units(bands, laws, records),
                      args.jobs)  # fmt: skip
    kept = study.kept_rows(rows, bands)
    cells = _write_outputs(directory, rows, bands, kept)
    family = len(study.family_cells(study.CANDIDATES[0]))
    if not args.smoke and len(cells) < family:
        raise SystemExit(f"the pilot read {len(cells)} of {family} cells: untuned or empty cells")
    plan = study.sizing(cells)
    all_rows = rows
    if plan["extend"]:
        target = 2 * args.kept if args.kept else study.PILOT_EXTENSION
        extend = cells.loc[plan["extend"]]
        more, pooled = extend_pilot(directory, kept, extend, tuning, target, args.jobs)
        all_rows = pd.concat([rows, more], ignore_index=True)
        pooled_cells = readings(pooled, dict.fromkeys(extend["band"].unique(), target))
        index = ["law", "n", "arm", "band"]
        cells = (pooled_cells.set_index(index).combine_first(cells.set_index(index))
                 .reset_index())  # fmt: skip
        cells.to_csv(directory / "cells_extended.csv", index=False, float_format="%.17g")
        _write_atomic(pooled, directory / "kept_extended.csv.gz")
        plan = {**study.sizing(cells), "extended": extend[index].to_dict("records")}
    within = failures(directory, all_rows)
    plan.update({"family_cells": family, "read_cells": len(cells), "head": key["head"],
                 "cpu_hours": _cpu_hours(all_rows), "failures_within_bound": within,
                 "false_pass_at_0.92": study.false_pass(plan["replicates"] or study.REPLICATE_CAP),
                 "smoke": args.smoke})  # fmt: skip
    (directory / "sizing.json").write_text(json.dumps(plan, indent=2, default=_json))
    print(json.dumps(plan, indent=2, default=_json))


def _json(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    return float(value)


# ---------------------------------------------------------------- primary
def confirm_boundary(
    directory: Path,
    screened: pd.DataFrame,
    tuning: pd.DataFrame,
    target: int,
    jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Confirm the screened-below cells on fresh draws, one unit at a time, until one confirms.

    Units go in order of their lowest screened upper coverage bound; each draws on the
    confirmation stream into ``confirm/<law>_n<n>``, fitting only its screened-below arms, to
    ``target`` kept fits.  Returns the confirmation reps and cell readings.
    """
    order: dict[_Unit, list[str]] = {}
    for _, cell in study.screened_below(screened).iterrows():
        order.setdefault((cell["law"], int(cell["n"]), cell["band"]), []).append(cell["arm"])
    all_rows, all_cells = [], []
    for unit, arms in order.items():
        law, n, band = unit
        where = directory / "confirm" / f"{law}_n{n}"
        bands = {band: target}
        rows = draw_cells(where, "boundary_confirm", bands, tuning, {unit: arms}, jobs)
        cells = _write_outputs(where, rows, bands)
        all_rows.append(rows)
        all_cells.append(cells)
        if study.boundary_holds(cells):
            break
    if not all_cells:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True), pd.concat(all_cells, ignore_index=True)


def _t_reference(kept: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Shipped, Wald and ``t(k_eff - 1)`` coverage per cell (the last two descriptive)."""
    if not len(kept):
        return pd.DataFrame()
    frame = kept.copy()
    frame["t_covered"] = study.t_covered(frame).astype(int)
    out = (frame.groupby(["law", "n", "arm", "band"])
           .agg(kept=("covered", "size"), shipped_coverage=("covered", "mean"),
                wald_coverage=("wald_covered", "mean"), t_keff_coverage=("t_covered", "mean"),
                median_effective_df=("effective_df", "median"), mean_k_eff=("k_eff", "mean"))
           .reset_index())  # fmt: skip
    out.insert(0, "stage", stage)
    return out


def primary(args: argparse.Namespace) -> None:
    directory = args.output
    laws, records = _scope(args)
    if args.replicates:
        replicates = args.replicates
    else:
        replicates = json.loads(args.sizing.read_text())["replicates"]
        if replicates is None:
            raise SystemExit("the sizing found no R up to the cap: the plan returns to review")
    if args.kept:
        replicates = args.kept
    key = _key("primary", args, tuning=_hash(args.tuning), replicates=replicates)
    _start(directory, key, args.smoke)
    tuning = _tuning(args)
    boundary_kept = args.kept or study.BOUNDARY_KEPT
    confirm_kept = 2 * args.kept if args.kept else study.BOUNDARY_CONFIRM_KEPT
    bands = study.stage_bands("primary", study.CANDIDATES[0], replicates)
    bands[study.boundary_band(study.CANDIDATES[0]).name] = boundary_kept
    while True:
        rows = draw_cells(directory, "primary", bands, tuning,
                          stage_units(bands, laws, records), args.jobs)  # fmt: skip
        cells = _write_outputs(directory, rows, bands)
        expected = len(laws) * len(records) * len(study.ARMS)
        passed = {}
        for band in study.family_bands(study.CANDIDATES[0]):
            group = cells.loc[cells["band"] == band.name]
            passed[band.name] = bool(len(group) == expected and group["passes"].all())
        floor = study.chosen_floor(passed)
        if floor is None or study.boundary_band(floor).name in bands:
            break
        bands[study.boundary_band(floor).name] = boundary_kept
    screened = (
        cells.loc[cells["band"] == study.boundary_band(floor).name] if floor else cells.iloc[:0]
    )
    confirm_rows, confirmed = confirm_boundary(directory, screened, tuning, confirm_kept,
                                               args.jobs)  # fmt: skip
    holds = study.boundary_holds(confirmed)
    within = failures(directory, pd.concat([rows, confirm_rows], ignore_index=True))
    kept = pd.read_csv(directory / "kept.csv.gz", dtype={"interval_scale": str})
    read = {study.boundary_band(k).name for k in (study.CANDIDATES[0], floor) if k is not None}
    confirm_kept_rows = [
        pd.read_csv(p, dtype={"interval_scale": str})
        for p in sorted((directory / "confirm").glob("*/kept.csv.gz"))
    ]
    reference = pd.concat([
        _t_reference(kept.loc[kept["band"].isin(sorted(read))], "screen"),
        *(_t_reference(frame, "confirm") for frame in confirm_kept_rows),
    ], ignore_index=True)  # fmt: skip
    reference.to_csv(directory / "t_reference.csv", index=False, float_format="%.17g")
    below = study.screened_below(screened)
    decision = {
        "floor": floor, "passed_bands": passed, "boundary_holds": holds,
        "screened_below": below[["law", "n", "arm", "coverage_high"]].to_dict("records")
        if len(below) else [],
        "confirmed": confirmed[["law", "n", "arm", "kept", "coverage", "coverage_high"]]
        .to_dict("records") if len(confirmed) else [],
        "failures_within_bound": within,
        "return_to_review": study.returns_to_review(floor, holds, within),
        "replicates": replicates, "boundary_kept": boundary_kept, "confirm_kept": confirm_kept,
        "head": key["head"], "smoke": args.smoke, "cpu_hours": _cpu_hours(rows, confirm_rows),
        "conditional_on_fold_check": "kept fits at n_folds = 2 exclude fold-check refusals",
    }  # fmt: skip
    (directory / "decision.json").write_text(json.dumps(decision, indent=2, default=str))
    print(json.dumps(decision, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("tune", "pilot", "primary"):
        p = sub.add_parser(name)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
        p.add_argument("--smoke", action="store_true")
        p.add_argument("--kept", type=int, default=0)
        p.add_argument("--laws", nargs="*", default=None)
        p.add_argument("--records", nargs="*", type=int, default=None)
        if name != "tune":
            p.add_argument("--tuning", type=Path, required=True)
        if name == "primary":
            p.add_argument("--sizing", type=Path)
            p.add_argument("--replicates", type=int, default=0)
    args = parser.parse_args(argv)
    if args.stage == "primary" and not (args.sizing or args.replicates):
        parser.error("primary needs --sizing or --replicates")
    if args.stage == "primary" and args.replicates and not args.smoke:
        parser.error("a declared primary reads its R from --sizing")
    for name in _THREADS:
        os.environ.setdefault(name, "1")
    {"tune": tune, "pilot": pilot, "primary": primary}[args.stage](args)


if __name__ == "__main__":
    main(sys.argv[1:])
