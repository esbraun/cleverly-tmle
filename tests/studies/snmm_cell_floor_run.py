r"""The driver of the X165-F10 cell-floor study (:mod:`tests.studies.snmm_cell_floor`).

Run from the repository root with every BLAS and OpenMP thread variable at 1::

    python -m tests.studies.snmm_cell_floor_run tune --output DIR/tune --jobs N
    python -m tests.studies.snmm_cell_floor_run pilot --tuning DIR/tune/tuning.csv \
        --output DIR/pilot --jobs N
    python -m tests.studies.snmm_cell_floor_run primary --tuning DIR/tune/tuning.csv \
        --sizing DIR/pilot/sizing.json --output DIR/primary --jobs N

``tune`` reads ``k_eff`` (no learner) on :data:`~tests.studies.snmm_cell_floor.TUNE_DRAWS`
draws of every grid value of every (law, record) and writes ``tuning.csv``: the tuning value,
in-band mass and lower-half share of every (law, record, band).  ``pilot`` runs the
``[K', 2K')`` cells at K = 5 to :data:`~tests.studies.snmm_cell_floor.PILOT_KEPT` kept fits,
applies the sizing rule, extends the cells the fallback names on the extension stream, and
writes ``sizing.json``.  ``primary`` runs the K = 5 family at the sized R and the boundary band
of the floor the rule chooses (running the next candidate's boundary band when K = 5 fails),
and writes ``decision.json``.

Every stage writes ``run.json`` first.  Its resume key holds the stage, the git HEAD, the hash of
the tuning file and the arguments.  The same command on the same directory resumes: each
generating unit's draws are checkpointed as ``chunks/<law>_n<n>_<band>_<chunk>.csv.gz``,
written atomically, and a present chunk is never refitted.  A directory with a different key, or
a declared run on a dirty tree, is refused.  ``--smoke`` (with ``--kept``, ``--laws``,
``--records``) marks a run as not declared and lifts the dirty-tree refusal.

Outputs of the pilot and primary: ``reps.csv.gz`` (every rep, with its ``k_eff`` per node and
overall, status and exception type), ``kept.csv.gz`` (the kept fits with their receiving band),
``cells.csv`` (one reading per cell), ``refusals.csv`` (counts by cell, status and exception
type) and, on the primary, ``t_reference.csv``.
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


def _start(directory: Path, key: dict[str, Any], smoke: bool) -> None:
    """Write or check ``run.json``: a resume needs the same key, a declared run a clean tree."""
    if not smoke and _git("status", "--porcelain", "--", "src", "tests/studies"):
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
    record.write_text(json.dumps({"key": key, "started": time.time()}, indent=2))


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
    _start(directory, {"stage": "tune", "head": _git("rev-parse", "HEAD"),
                       "laws": laws, "records": records, "kept": args.kept}, args.smoke)  # fmt: skip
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
    """Draw and fit one chunk of one generating unit, every arm on every draw, atomically."""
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
                "estimate": reading.get("estimate", math.nan),
                "std_error": reading.get("std_error", math.nan),
                "status": reading["status"], "error": reading["error"],
                "message": reading["message"], "seconds": time.process_time() - start,
            })  # fmt: skip
    path = chunk_path(directory, stream, unit, chunk)
    _write_atomic(pd.DataFrame(rows), path)
    return path


def _read_chunks(directory: Path) -> pd.DataFrame:
    paths = sorted((directory / "chunks").glob("*.csv.gz"))
    if not paths:
        return pd.DataFrame()
    text = {"error": str, "message": str}
    rows = pd.concat([pd.read_csv(p, dtype=text) for p in paths])
    rows[list(text)] = rows[list(text)].fillna("")
    if (rows["status"] == "floor").any():
        raise SystemExit("a study fit hit the floor: the hook did not turn it off")
    est, se, truth = rows["estimate"], rows["std_error"], rows["truth"]
    rows["covered"] = ((est - 1.959963984540054 * se <= truth) & (truth <= est + 1.959963984540054 * se)).astype(int)  # fmt: skip
    return rows.reset_index(drop=True)


def draw_cells(
    directory: Path,
    stream: str,
    bands: dict[str, int],
    tuning: pd.DataFrame,
    laws: Sequence[str],
    records: Sequence[int],
    jobs: int,
) -> pd.DataFrame:
    """Draw in lockstep rounds until every cell has its kept fits or its unit hits its cap.

    A unit ``(law, n, band)`` is active in round ``j`` when some arm's cell of it is short after
    rounds below ``j`` and its own draws are under the cap.  The rounds and the kept sets
    depend only on the seeds, not on the scheduling.
    """
    (directory / "chunks").mkdir(parents=True, exist_ok=True)
    arms = [arm.name for arm in study.ARMS]
    settings = tuning.set_index(["law", "n", "band"])
    unit_list = [u for u in study.units(list(bands)) if u[0] in laws and u[1] in records]
    caps, values = {}, {}
    for unit in unit_list:
        row = settings.loc[unit]
        if not row["ok"]:
            print(f"untuned unit {unit}: it draws nothing and its cells are short", flush=True)
            continue
        values[unit] = float(row["c"])
        chunks = study.draw_cap(bands[unit[2]], float(row["mass"])) / study.CHUNK_DRAWS
        caps[unit] = math.ceil(chunks)
    stopped: set[_Unit] = set()
    round_ = 0
    with ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
        while True:
            rows = _read_chunks(directory)
            if len(rows):
                rows = rows.loc[(rows["stream"] == stream) & rows["gen_band"].isin(list(bands))]
            kept = study.kept_rows(rows, bands, through=round_ - 1) if len(rows) else rows
            counts = kept.groupby(["law", "n", "arm", "band"]).size() if len(kept) else pd.Series()
            active = []
            for unit in values:
                if unit in stopped:
                    continue
                law, n, band = unit
                short = any(counts.get((law, n, arm, band), 0) < bands[band] for arm in arms)
                if not short or round_ >= caps[unit]:
                    stopped.add(unit)
                    continue
                active.append(unit)
            if not active:
                break
            todo = [u for u in active if not chunk_path(directory, stream, u, round_).exists()]
            futures = [
                pool.submit(run_chunk, directory, stream, u, round_, values[u], arms) for u in todo
            ]
            for future in futures:
                future.result()
            print(f"round {round_}: {len(active)} units ({len(todo)} drawn)", flush=True)
            round_ += 1
    rows = _read_chunks(directory)
    if not len(rows):
        return rows
    mine = (rows["stream"] == stream) & rows["gen_band"].isin(list(bands))
    return rows.loc[mine].reset_index(drop=True)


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
    """Counts by cell, status and exception type; crashes over draws against the bound."""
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


def _write_outputs(directory: Path, rows: pd.DataFrame, bands: dict[str, int]) -> pd.DataFrame:
    kept = study.kept_rows(rows, bands)
    cells = readings(kept, bands)
    _write_atomic(rows, directory / "reps.csv.gz")
    _write_atomic(kept, directory / "kept.csv.gz")
    cells.to_csv(directory / "cells.csv", index=False, float_format="%.17g")
    refusal = refusals(rows)
    refusal.to_csv(directory / "refusals.csv", index=False, float_format="%.17g")
    crashes = refusal.loc[refusal["status"] == "crash"]
    worst = float(crashes.groupby(["law", "n", "arm", "gen_band"])["share"].sum().max()) if len(crashes) else 0.0  # fmt: skip
    (directory / "failures.json").write_text(json.dumps(
        {"worst_crash_share": worst, "bound": study.FAILURE_BOUND,
         "within_bound": worst <= study.FAILURE_BOUND}, indent=2))  # fmt: skip
    return cells


def _scope(args: argparse.Namespace) -> tuple[list[str], list[int]]:
    laws = args.laws or list(study.LAWS)
    records = args.records or list(study.RECORDS)
    if (args.laws or args.records or args.kept) and not args.smoke:
        raise SystemExit("--laws, --records and --kept are smoke-only")
    return laws, records


def _tuning(args: argparse.Namespace) -> pd.DataFrame:
    return pd.read_csv(args.tuning)


# ---------------------------------------------------------------- pilot
def pilot(args: argparse.Namespace) -> None:
    directory = args.output
    laws, records = _scope(args)
    key = {"stage": "pilot", "head": _git("rev-parse", "HEAD"), "tuning": _hash(args.tuning),
           "laws": laws, "records": records, "kept": args.kept}  # fmt: skip
    _start(directory, key, args.smoke)
    bands = study.stage_bands("pilot")
    if args.kept:
        bands = dict.fromkeys(bands, args.kept)
    tuning = _tuning(args)
    rows = draw_cells(directory, "pilot", bands, tuning, laws, records, args.jobs)
    cells = _write_outputs(directory, rows, bands)
    family = len(study.family_cells(study.CANDIDATES[0]))
    if not args.smoke and len(cells) < family:
        raise SystemExit(f"the pilot read {len(cells)} of {family} cells: untuned or empty cells")
    plan = study.sizing(cells)
    if plan["extend"]:
        extended = cells.loc[plan["extend"]]
        for band in sorted(extended["band"].unique()):
            subset = extended.loc[extended["band"] == band]
            target = {band: study.PILOT_EXTENSION if not args.kept else 2 * args.kept}
            more = draw_cells(directory / "extension" / band, "pilot_extension", target, tuning,
                              sorted(subset["law"].unique()), sorted(subset["n"].unique()),
                              args.jobs)  # fmt: skip
            more_cells = readings(study.kept_rows(more, target), target)
            for _, row in more_cells.iterrows():
                mask = ((cells["law"] == row["law"]) & (cells["n"] == row["n"])
                        & (cells["arm"] == row["arm"]) & (cells["band"] == row["band"]))  # fmt: skip
                if mask.any() and row["arm"] in set(subset.loc[subset["law"] == row["law"], "arm"]):
                    for column in more_cells.columns:
                        cells.loc[mask, column] = row[column]
        cells.to_csv(directory / "cells_extended.csv", index=False, float_format="%.17g")
        plan = {**study.sizing(cells), "extended": plan["extend"]}
    plan.update({"family_cells": family, "read_cells": len(cells), "head": key["head"],
                 "cpu_hours": float(rows["seconds"].sum()) / 3600.0,
                 "false_pass_at_0.92": study.false_pass(plan["replicates"] or study.REPLICATE_CAP),
                 "smoke": args.smoke})  # fmt: skip
    (directory / "sizing.json").write_text(json.dumps(plan, indent=2, default=float))
    print(json.dumps(plan, indent=2, default=float))


# ---------------------------------------------------------------- primary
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
    key = {"stage": "primary", "head": _git("rev-parse", "HEAD"), "tuning": _hash(args.tuning),
           "replicates": replicates, "laws": laws, "records": records, "kept": args.kept}  # fmt: skip
    _start(directory, key, args.smoke)
    tuning = _tuning(args)
    boundary_kept = args.kept or study.BOUNDARY_KEPT
    bands = study.stage_bands("primary", study.CANDIDATES[0], replicates)
    bands[study.boundary_band(study.CANDIDATES[0]).name] = boundary_kept
    while True:
        rows = draw_cells(directory, "primary", bands, tuning, laws, records, args.jobs)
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
    boundary = (
        cells.loc[cells["band"] == study.boundary_band(floor).name] if floor else cells.iloc[:0]
    )
    kept = pd.read_csv(directory / "kept.csv.gz")
    read = {study.boundary_band(k).name for k in (study.CANDIDATES[0], floor) if k is not None}
    reference = kept.loc[kept["band"].isin(sorted(read))].copy()
    reference["t_covered"] = study.t_covered(reference).astype(int)
    t_rows = (reference.groupby(["law", "n", "arm", "band"])
              .agg(kept=("covered", "size"), coverage=("covered", "mean"),
                   t_coverage=("t_covered", "mean"), mean_k_eff=("k_eff", "mean"))
              .reset_index())  # fmt: skip
    t_rows.to_csv(directory / "t_reference.csv", index=False, float_format="%.17g")
    holds = study.boundary_holds(boundary)
    decision = {
        "floor": floor, "passed_bands": passed, "boundary_holds": holds,
        "below_nominal": boundary.loc[boundary.apply(study.below_nominal, axis=1),
                                      ["law", "n", "arm"]].to_dict("records") if len(boundary) else [],
        "return_to_review": study.returns_to_review(floor, holds), "replicates": replicates,
        "boundary_kept": boundary_kept, "head": key["head"], "smoke": args.smoke,
        "cpu_hours": float(rows["seconds"].sum()) / 3600.0,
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
