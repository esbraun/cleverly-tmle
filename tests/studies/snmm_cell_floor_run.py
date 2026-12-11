r"""The driver of the SNMM cell-floor study (:mod:`tests.studies.snmm_cell_floor`).

Run from the repository root with every BLAS and OpenMP thread variable at 1::

    python -m tests.studies.snmm_cell_floor_run tune --output DIR/tune --jobs N
    python -m tests.studies.snmm_cell_floor_run pilot --tuning DIR/tune/tuning.csv \
        --output DIR/pilot --jobs N
    python -m tests.studies.snmm_cell_floor_run resize --tuning DIR/tune/tuning.csv \
        --output DIR/pilot
    python -m tests.studies.snmm_cell_floor_run primary --tuning DIR/tune/tuning.csv \
        --sizing DIR/pilot/resized.json --output DIR/primary --jobs N

``tune`` reads ``k_eff`` (no learner) on :data:`~tests.studies.snmm_cell_floor.TUNE_DRAWS`
draws of every grid value of every (law, record) and writes ``tuning.csv``: the tuning value,
in-band mass and lower-half share of every (law, record, band).  ``pilot`` runs the
``[K', 2K')`` cells at K = 5 to :data:`~tests.studies.snmm_cell_floor.PILOT_KEPT` kept fits and
applies the sizing rule.  When the fallback or the extend rule names cells, it draws their units again on the
extension stream, fitting only the named arms, until each named cell holds
:data:`~tests.studies.snmm_cell_floor.PILOT_EXTENSION` kept fits with its pilot fits pooled in,
and sizes again.  It writes ``sizing.json``, with the expected count of topped-up cells and
their CPU-h at the tuned yields.  The pilot fits every arm; the sizing reads the gated arms
(:data:`~tests.studies.snmm_cell_floor.FAMILY_ARMS`) and reports the 2-fold arms' pooled
readings.  ``resize`` sizes again from a finished pilot's committed ``cells_extended.csv``,
drawing nothing, into ``resized.json``; it refuses a rule that needs pilot draws.  ``primary``
refuses a sizing with no R.  It fits the gated arms only, and runs the K = 5 family at the sized
R with the ``[2.5, 5)`` boundary band, and reads each family band
as pass, fail or unresolved.  The unresolved cells that can move K draw once more on the top-up
stream into ``topup/``, each to :data:`~tests.studies.snmm_cell_floor.TOPUP_KEPT` kept fits, and
are read again on their primary and top-up fits pooled.  A cell still unresolved, or short of
its top-up at its draw cap, stops the walk and returns the plan to review.  When the chosen floor's boundary band is not yet drawn, it
draws it at :data:`~tests.studies.snmm_cell_floor.BOUNDARY_KEPT` (boundary reps are credited
nowhere, so the family's kept fits do not move).  It screens that band, then confirms the
lowest screened-below arm of each unit on the confirmation stream at
:data:`~tests.studies.snmm_cell_floor.BOUNDARY_CONFIRM_KEPT`, one unit at a time, lowest
screened coverage first, until one confirms at the Bonferroni level.  It writes
``decision.json``.

Every stage writes ``run.json`` first, with the ``cleverly`` it imported (path and version).
Its resume key holds the stage, the committed code (the git tree hashes of ``src`` and
``tests/studies``, so a checkpoint commit does not break a resume), a hash of the tree's uncommitted state under
``src`` and ``tests/studies`` (untracked files' bytes included), the versions of ``cleverly``,
numpy, scipy, scikit-learn and pandas, the hash of the tuning file, the smoke flag and the
arguments.  The same command on the same directory resumes: each generating unit's draws are
checkpointed as ``chunks/<stream>_<law>_n<n>_<band>_<chunk>.csv.gz``, written atomically, and
a present chunk is never refitted.  A directory with a different key, or a declared run on a
dirty tree, is refused.  ``--smoke`` (with ``--kept``, ``--laws``, ``--records``) marks a run as
not declared and lifts the dirty-tree refusal.

Outputs of the pilot and primary: ``reps.csv.gz`` (every rep, with its ``k_eff`` per node and
overall, its shipped interval, status and exception type), ``kept.csv.gz`` (the kept fits with
their receiving band), ``cells.csv`` (one reading per cell, with its failure and refusal shares
and its outcome), ``units.csv`` (each generating unit's tuned and realized in-band mass and its
draw cap), ``refusals.csv`` (counts by cell, status and exception type), ``failures.csv`` and
``failures.json`` (a report: the bound enters each family cell's outcome).  The primary adds
``cells_first.csv`` (the first readings, written before any top-up or boundary redraw),
``topup/`` (the top-up draws and the pooled readings), ``cells_final.csv`` (the readings after
the top-up), ``confirm/`` (one directory per confirmed unit, with the same outputs) and
``t_reference.csv``.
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
    """A hash of the uncommitted state under ``src`` and ``tests/studies``: empty when clean.

    It reads ``git status``, the diff against HEAD and the bytes of every untracked file there,
    so editing an untracked module changes the hash.
    """
    status = _git("status", "--porcelain", "--", "src", "tests/studies")
    if not status:
        return ""
    digest = hashlib.sha256(status.encode())
    digest.update(_git("diff", "HEAD", "--", "src", "tests/studies").encode())
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", "src", "tests/studies")
    for name in sorted(untracked.splitlines()):
        path = Path(name)
        digest.update(name.encode())
        digest.update(path.read_bytes() if path.is_file() else b"")
    return digest.hexdigest()


def _libraries() -> dict[str, str]:
    """The versions of the libraries a fit's numbers depend on."""
    import scipy
    import sklearn

    import cleverly

    return {"cleverly": cleverly.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__}  # fmt: skip


def _key(stage: str, args: argparse.Namespace, **fields: Any) -> dict[str, Any]:
    """The resume key: the stage, the committed code (git tree hashes of ``src`` and
    ``tests/studies``, so committing a checkpoint of results elsewhere does not block a resume),
    the tree state, the library versions, the smoke flag and the arguments."""
    laws, records = _scope(args)
    code = {path: _git("rev-parse", f"HEAD:{path}") for path in ("src", "tests/studies")}
    return {"stage": stage, "code": code, "tree": _tree_state(),
            "libraries": _libraries(), "smoke": bool(args.smoke), "laws": laws,
            "records": records, "kept": args.kept, **fields}  # fmt: skip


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
        {"key": key, "head": _git("rev-parse", "HEAD"), "started": time.time(),
         "cleverly_file": cleverly.__file__,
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
    bands: dict[str, int],
    laws: Sequence[str],
    records: Sequence[int],
    arms: Sequence[str] | None = None,
) -> dict[_Unit, list[str]]:
    """Every generating unit of a stage in scope, each fitting ``arms`` (every arm by default)."""
    names = [arm.name for arm in study.ARMS] if arms is None else list(arms)
    return {u: names for u in study.units(list(bands)) if u[0] in laws and u[1] in records}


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
    """Draw in lockstep rounds until every cell has its kept fits or its unit hits its cap.

    ``arms_for`` names the generating units ``(law, n, band)`` and the arms each fits.  A unit is
    active in round ``j`` when some named arm's cell of it is short after rounds below ``j`` and
    its own draws are under its cap (:func:`~tests.studies.snmm_cell_floor.draw_cap` at its tuned
    mass and lower-half share).  The rounds and the kept sets depend only on the seeds, not on
    the scheduling.  ``credit`` is passed to :func:`~tests.studies.snmm_cell_floor.kept_rows`.
    Writes ``units.csv``.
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
            kept = (study.kept_rows(rows, bands, through=round_ - 1, credit=credit)
                    if len(rows) else rows)  # fmt: skip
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
_CELL = ["law", "n", "arm", "band"]
_SHARES = ["draws", "failures", "refused", "failure_share", "refusal_share"]


def readings(kept: pd.DataFrame, bands: dict[str, int], rows: pd.DataFrame) -> pd.DataFrame:
    """One reading per cell, with its failure and refusal shares (over its own in-band draws in
    ``rows``) and its outcome (:func:`~tests.studies.snmm_cell_floor.cell_status`)."""
    shares = study.failure_shares(rows).rename(columns={"gen_band": "band"}).set_index(_CELL)
    out = []
    for (law, n, arm, band), group in kept.groupby(_CELL, sort=True):
        if len(group) < 3:
            continue
        seed = int(study.stream_seed("bootstrap", law, n, f"{band}/{arm}", 0).generate_state(1)[0])
        reading = study.cell_reading(group, study.band_named(band), seed=seed)
        key = (law, n, arm, band)
        reading.update(
            {name: shares.loc[key, name] if key in shares.index else 0 for name in _SHARES}
        )
        reading["status"] = study.cell_status(reading, bands[band])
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


def failures(directory: Path, rows: pd.DataFrame, candidate: int | None) -> bool:
    """Write ``failures.json`` and return whether every gated cell is within the failure bound.

    The gated cells are those of the ``[K', 2K')`` bands with ``K' >= candidate``.  The bound
    already enters each family cell's outcome, so this is a report.
    """
    shares = study.failure_shares(rows, candidate)
    shares.to_csv(directory / "failures.csv", index=False, float_format="%.17g")
    gated = shares.loc[shares["gated"].astype(bool)] if len(shares) else shares
    worst = float(gated["failure_share"].max()) if len(gated) else 0.0
    within = worst <= study.FAILURE_BOUND
    (directory / "failures.json").write_text(json.dumps(
        {"statuses": list(study.FAILURE_STATUSES), "gated_from": candidate, "worst_share": worst,
         "bound": study.FAILURE_BOUND, "within_bound": within}, indent=2))  # fmt: skip
    return within


def _write_outputs(
    directory: Path,
    rows: pd.DataFrame,
    bands: dict[str, int],
    kept: pd.DataFrame | None = None,
    *,
    credit: bool = True,
) -> pd.DataFrame:
    kept = study.kept_rows(rows, bands, credit=credit) if kept is None else kept
    cells = readings(kept, bands, rows)
    _write_atomic(rows, directory / "reps.csv.gz")
    _write_atomic(kept, directory / "kept.csv.gz")
    cells.to_csv(directory / "cells.csv", index=False, float_format="%.17g")
    if len(rows):
        refusals(rows).to_csv(directory / "refusals.csv", index=False, float_format="%.17g")
    return cells


def _pick(frame: pd.DataFrame, named: set[tuple[Any, ...]], band: str = "band") -> pd.DataFrame:
    """The rows of ``frame`` whose ``(law, n, arm, band)`` is named."""
    if not len(frame):
        return frame
    keys = zip(frame["law"], frame["n"], frame["arm"], frame[band], strict=True)
    return frame.loc[[key in named for key in keys]]


def _combine(cells: pd.DataFrame, update: pd.DataFrame) -> pd.DataFrame:
    """``cells`` with the cells of ``update`` replacing theirs."""
    if not len(update):
        return cells
    return update.set_index(_CELL).combine_first(cells.set_index(_CELL)).reset_index()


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
def _named_units(cells: pd.DataFrame) -> dict[_Unit, list[str]]:
    """The generating units of ``cells``, each with the arms of its named cells."""
    arms_for: dict[_Unit, list[str]] = {}
    for _, cell in cells.iterrows():
        arms_for.setdefault((cell["law"], int(cell["n"]), cell["band"]), []).append(cell["arm"])
    return arms_for


def _named(cells: pd.DataFrame) -> set[tuple[Any, ...]]:
    return set(zip(cells["law"], cells["n"], cells["arm"], cells["band"], strict=True))


def _pool(
    named: set[tuple[Any, ...]],
    kept: Sequence[pd.DataFrame],
    rows: Sequence[pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The kept fits and the reps of the named cells, pooled over several draws."""
    return (pd.concat([_pick(k, named) for k in kept], ignore_index=True),
            pd.concat([_pick(r, named, "gen_band") for r in rows], ignore_index=True))  # fmt: skip


def extend_pilot(
    directory: Path,
    rows: pd.DataFrame,
    kept: pd.DataFrame,
    extend: pd.DataFrame,
    tuning: pd.DataFrame,
    target: int,
    jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extend the named cells on the extension stream and read them with their pilot fits.

    Only the named cells' units draw, and each fits only its named arms, until each named cell
    holds ``target - PILOT_KEPT`` extension kept fits; the pooled cell holds ``target``.  Returns
    the extension's reps and the pooled readings of the named cells.
    """
    more_kept = target - int(extend["target"].max())
    bands = dict.fromkeys(sorted(extend["band"].unique()), more_kept)
    more = draw_cells(directory / "extension", "pilot_extension", bands, tuning,
                      _named_units(extend), jobs)  # fmt: skip
    extra = study.kept_rows(more, bands) if len(more) else more
    pooled, pooled_rows = _pool(_named(extend), [kept, extra], [rows, more])
    _write_atomic(pooled, directory / "kept_extended.csv.gz")
    return more, readings(pooled, dict.fromkeys(bands, target), pooled_rows)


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
    if not args.smoke and len(study.gated(cells)) < family:
        raise SystemExit(
            f"the pilot read {len(study.gated(cells))} of {family} gated cells: untuned or empty"
        )
    plan = study.sizing(cells, tuning)
    all_rows = rows
    if plan["extend"]:
        target = 2 * args.kept if args.kept else study.PILOT_EXTENSION
        extend = cells.loc[plan["extend"]]
        more, extended = extend_pilot(directory, rows, kept, extend, tuning, target, args.jobs)
        all_rows = pd.concat([rows, more], ignore_index=True)
        cells = _combine(cells, extended)
        cells.to_csv(directory / "cells_extended.csv", index=False, float_format="%.17g")
        plan = {**study.sizing(cells, tuning), "extended": extend[_CELL].to_dict("records")}
    failures(directory, all_rows, study.CANDIDATES[0])
    size = plan["replicates"] or study.REPLICATE_CAP
    plan.update({"family_cells": family, "read_cells": len(cells), "head": _git("rev-parse", "HEAD"),
                 "cpu_hours": _cpu_hours(all_rows), "false_pass_at_0.92": study.false_pass(size),
                 "final_false_pass_at_0.92": study.gridded_outcomes(
                     size, study.FALSE_PASS_COVERAGE)["pass_final"],
                 "smoke": args.smoke})  # fmt: skip
    (directory / "sizing.json").write_text(json.dumps(plan, indent=2, default=_json))
    print(json.dumps(plan, indent=2, default=_json))


def resize(args: argparse.Namespace) -> None:
    """Size the primary again from a finished pilot's committed cell readings, drawing nothing.

    Reads ``cells_extended.csv`` (``cells.csv`` when the pilot extended nothing) in the pilot
    directory ``--output`` and writes ``resized.json`` there beside the pilot's own
    ``sizing.json``, which stays as the record of the pilot's gate.  A sizing that needs more
    pilot draws (rule ``fallback`` or ``extend``) is refused: run the pilot stage instead.
    """
    directory = args.output
    source = directory / "cells_extended.csv"
    if not source.exists():
        source = directory / "cells.csv"
    cells = pd.read_csv(source)
    family = len(study.family_cells(study.CANDIDATES[0]))
    if len(study.gated(cells)) < family:
        raise SystemExit(f"{source} reads {len(study.gated(cells))} of {family} gated cells")
    plan = study.sizing(cells, _tuning(args))
    if plan["rule"] in {"fallback", "extend"}:
        raise SystemExit(f"the sizing rule is {plan['rule']!r}: it needs pilot draws")
    size = plan["replicates"] or study.REPLICATE_CAP
    plan.update({"family_cells": family, "read_cells": len(study.gated(cells)),
                 "source": source.name, "source_sha256": _hash(source),
                 "head": _git("rev-parse", "HEAD"), "false_pass_at_0.92": study.false_pass(size),
                 "final_false_pass_at_0.92": study.gridded_outcomes(
                     size, study.FALSE_PASS_COVERAGE)["pass_final"]})  # fmt: skip
    (directory / "resized.json").write_text(json.dumps(plan, indent=2, default=_json))
    print(json.dumps(plan, indent=2, default=_json))


def _json(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return float(value)


# ---------------------------------------------------------------- primary
def _band_statuses(cells: pd.DataFrame, expected: int) -> dict[str, str]:
    """Each K = 5 family band's :func:`~tests.studies.snmm_cell_floor.band_status`, over the
    gated arms' cells (:data:`~tests.studies.snmm_cell_floor.FAMILY_ARMS`)."""
    out = {}
    cells = study.gated(cells)
    for band in study.family_bands(study.CANDIDATES[0]):
        group = cells.loc[cells["band"] == band.name] if len(cells) else cells
        statuses = group["status"] if len(group) else []
        out[band.name] = study.band_status(statuses, len(group), expected)
    return out


def top_up(
    directory: Path,
    unresolved: pd.DataFrame,
    rows: pd.DataFrame,
    kept: pd.DataFrame,
    tuning: pd.DataFrame,
    topup: int,
    jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Top up the unresolved cells once and read each on its primary and top-up fits pooled.

    The cells' units draw on the top-up stream into ``topup/``, each fitting only its unresolved
    arms, until each cell holds ``topup`` own kept fits (no crediting).  Returns the top-up reps
    and the pooled readings at target ``R + topup``; a cell short of that target (its unit hit
    its draw cap) reads unresolved, whatever its coverage.
    """
    bands = dict.fromkeys(sorted(unresolved["band"].unique()), topup)
    where = directory / "topup"
    more = draw_cells(where, "topup", bands, tuning, _named_units(unresolved), jobs, credit=False)
    extra = study.kept_rows(more, bands, credit=False) if len(more) else more
    pooled, pooled_rows = _pool(_named(unresolved), [kept, extra], [rows, more])
    target = int(unresolved["target"].max()) + topup
    cells = readings(pooled, dict.fromkeys(bands, target), pooled_rows)
    if len(cells):
        # A top-up stopped at its draw cap is a cost failure, not evidence: it stays unresolved.
        cells["topup_short"] = cells["kept"] < target
        cells.loc[cells["topup_short"], "status"] = study.UNRESOLVED
    _write_atomic(pooled, where / "kept_pooled.csv.gz")
    cells.to_csv(where / "cells.csv", index=False, float_format="%.17g")
    return more, cells


def confirm_boundary(
    directory: Path,
    screened: pd.DataFrame,
    tuning: pd.DataFrame,
    target: int,
    jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Confirm the lowest screened-below arm of each unit on fresh draws until one confirms.

    Units go in order of their lowest screened upper coverage bound
    (:func:`~tests.studies.snmm_cell_floor.confirm_order`); each draws on the confirmation
    stream into ``confirm/<law>_n<n>``, fitting only that arm, to ``target`` kept fits, and is
    read at the Bonferroni level
    (:func:`~tests.studies.snmm_cell_floor.boundary_holds`).  Returns the confirmation reps and
    cell readings, each with its upper bound at that level and with its refusals counted as
    misses and as hits.
    """
    all_rows, all_cells = [], []
    for _, cell in study.confirm_order(screened).iterrows():
        law, n, band = cell["law"], int(cell["n"]), cell["band"]
        where = directory / "confirm" / f"{law}_n{n}"
        bands = {band: target}
        rows = draw_cells(where, "boundary_confirm", bands, tuning, {(law, n, band): [cell["arm"]]},
                          jobs)  # fmt: skip
        cells = _write_outputs(where, rows, bands)
        for index, reading in cells.iterrows():
            covered, kept, refused = (int(reading[k]) for k in ("covered", "kept", "refused"))
            cells.loc[index, "confirmation_high"] = study.confirmation_high(covered, kept)
            for name, value in study.refusal_bounds(covered, kept, refused).items():
                cells.loc[index, name] = value
        cells.to_csv(where / "cells.csv", index=False, float_format="%.17g")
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


def _records(frame: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, Any]]:
    present = [c for c in columns if c in frame.columns]
    return frame[present].to_dict("records") if len(frame) else []


def primary(args: argparse.Namespace) -> None:
    directory = args.output
    laws, records = _scope(args)
    if args.replicates:
        replicates = args.replicates
    else:
        plan = json.loads(args.sizing.read_text())
        replicates = plan["replicates"]
        family = len(study.family_cells(study.CANDIDATES[0]))
        if plan.get("family_cells") != family:
            raise SystemExit(f"{args.sizing} was not sized on the {family}-cell gated family: "
                             "run the resize stage")  # fmt: skip
        if replicates is None:
            raise SystemExit(f"the sizing rule is {plan['rule']!r} with no R up to the cap: "
                             "the plan returns to review")  # fmt: skip
    if args.kept:
        replicates = args.kept
    key = _key("primary", args, tuning=_hash(args.tuning), replicates=replicates)
    _start(directory, key, args.smoke)
    tuning = _tuning(args)
    boundary_kept = args.kept or study.BOUNDARY_KEPT
    confirm_kept = 2 * args.kept if args.kept else study.BOUNDARY_CONFIRM_KEPT
    topup_kept = 2 * args.kept if args.kept else study.TOPUP_KEPT
    expected = len(laws) * len(records) * len(study.FAMILY_ARMS)
    arms = list(study.FAMILY_ARMS)
    bands = study.stage_bands("primary", study.CANDIDATES[0], replicates)
    bands[study.boundary_band(study.CANDIDATES[0]).name] = boundary_kept
    rows = draw_cells(directory, "primary", bands, tuning, stage_units(bands, laws, records, arms),
                      args.jobs)  # fmt: skip
    kept = study.kept_rows(rows, bands)
    cells = _write_outputs(directory, rows, bands, kept)
    cells.to_csv(directory / "cells_first.csv", index=False, float_format="%.17g")
    first = _band_statuses(cells, expected)
    unresolved = study.decisive_unresolved(cells, first)
    topup_rows, topped = pd.DataFrame(), pd.DataFrame()
    if len(unresolved):
        topup_rows, topped = top_up(directory, unresolved, rows, kept, tuning, topup_kept,
                                    args.jobs)  # fmt: skip
        cells = _combine(cells, topped)
    statuses = _band_statuses(cells, expected)
    floor, open_band = study.chosen_floor(statuses)
    if floor is not None and study.boundary_band(floor).name not in bands:
        # Boundary reps are credited nowhere, so the family's kept fits do not move.
        bands[study.boundary_band(floor).name] = boundary_kept
        rows = draw_cells(directory, "primary", bands, tuning, stage_units(bands, laws, records, arms),
                          args.jobs)  # fmt: skip
        kept = study.kept_rows(rows, bands)
        cells = _combine(_write_outputs(directory, rows, bands, kept), topped)
    cells.to_csv(directory / "cells_final.csv", index=False, float_format="%.17g")
    screened = (
        cells.loc[cells["band"] == study.boundary_band(floor).name] if floor else cells.iloc[:0]
    )
    confirm_rows, confirmed = confirm_boundary(directory, screened, tuning, confirm_kept,
                                               args.jobs)  # fmt: skip
    holds = study.boundary_holds(confirmed)
    failures(directory, pd.concat([rows, topup_rows, confirm_rows], ignore_index=True), floor)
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
    reading = ["law", "n", "arm", "band", "kept", "covered", "coverage", "coverage_low",
               "coverage_high", "status"]  # fmt: skip
    decision = {
        "floor": floor, "band_statuses_first": first, "band_statuses": statuses,
        "unresolved_band": open_band,
        "topped_up_first": _records(unresolved, reading), "topped_up_final": _records(topped, reading),
        "boundary_holds": holds, "confirm_level": study.BOUNDARY_CONFIRM_LEVEL,
        "screened_below": _records(study.screened_below(screened),
                                   ["law", "n", "arm", "coverage_high", "refusal_share"]),
        "confirmed": _records(confirmed, [
            "law", "n", "arm", "kept", "covered", "refused", "refusal_share", "coverage",
            "coverage_high", "confirmation_high", "coverage_high_refusals_as_misses",
            "coverage_high_refusals_as_hits"]),
        "return_to_review": study.returns_to_review(floor, holds, open_band),
        "replicates": replicates, "topup_kept": topup_kept, "boundary_kept": boundary_kept,
        "confirm_kept": confirm_kept, "head": _git("rev-parse", "HEAD"), "smoke": args.smoke,
        "cpu_hours": _cpu_hours(rows, topup_rows, confirm_rows),
        "gated_arms": list(study.FAMILY_ARMS),
    }  # fmt: skip
    (directory / "decision.json").write_text(json.dumps(decision, indent=2, default=str))
    print(json.dumps(decision, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("tune", "pilot", "primary", "resize"):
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
    {"tune": tune, "pilot": pilot, "primary": primary, "resize": resize}[args.stage](args)


if __name__ == "__main__":
    main(sys.argv[1:])
