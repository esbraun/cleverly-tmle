r"""The driver of the two-fold single-split study (:mod:`tests.studies.two_fold`).

Run it from the repository root of a clean, pushed checkout with every BLAS and OpenMP thread
variable at 1::

    python -m tests.studies.two_fold_run draw --stream control --output DIR/control --jobs N
    python -m tests.studies.two_fold_run draw --cells cs --look 1 --output DIR/cs-1 --jobs N
    python -m tests.studies.two_fold_run read --inputs DIR/control DIR/cs-1 --output OUT
    python -m tests.studies.two_fold_run draw --cells cs --look 2 --reading OUT/reading.json \
        --output DIR/cs-2 --jobs N
    python -m tests.studies.two_fold_run read --inputs DIR/control DIR/cs-1 DIR/cs-2 --output OUT

and the same for ``--cells ad``, once every ``cs`` cell is done, with ``--shard i/k`` across
machines.

===========  =====================================================================================
stage        what it does
===========  =====================================================================================
``draw``     fits one look of the named cells.  Draws are named by number, so any sharding gives
             the unsharded draws.  Each chunk of draws is written atomically to
             ``chunks/<stream>_<cell>_<first draw>.parquet``; a present chunk is never refitted.
             ``done.json`` is written last.  Look 2 reads from ``--reading`` which cells go on and
             at which fold counts.
``read``     checks that the inputs were drawn on one commit and that the draws are complete, reads
             every look (:func:`tests.studies.two_fold.read_look`) and writes ``reading.json``: the
             controls, each cell's state and its next look, and the outcome of each estimator
             whose cells are done, if every control returned its verdict.  It fits nothing.
===========  =====================================================================================

``--stream reported`` draws the present-law and known-mechanism cells.  ``--stream conditional``
draws the repeated fit (two folds, eleven splits) on the first-look draws of each estimator that
``--reading`` puts on ``k_defect`` or ``not_shown_to_cover``; it exists to name a refusal's
alternative.  ``--stream smoke --draws k`` draws ``k`` draws of each named cell on a stream of its
own, with no guard.  ``read`` never reads a smoke.

``--round 2`` draws the gated and control streams of :data:`tests.studies.two_fold.ROUND_TWO`, on
its own seeds.  ``read`` refuses inputs of both rounds together.

A sample that the library refuses is a failed fit.  Any other error is kept in the rows and printed
by ``draw``, and ``read`` refuses it until ``--accept-error`` names it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cleverly.exceptions import CapabilityError
from cleverly.validation._failures import recordable
from tests.canonical.declared_run import outside, thread_refusals
from tests.diagnostics.rm18_shared import refusals
from tests.studies import snmm_cell_floor_run as floor_run
from tests.studies import two_fold as study
from tests.studies import two_fold_laws as laws
from tests.studies import two_fold_sizing as sizing

STREAMS = ("gated", "control", "reported", "conditional", "smoke")
#: The seed stream of each ``--stream``: reported and conditional fits use the gated roots, on
#: cells and splits that no gated fit uses.
_SEEDS = {"gated": "gated", "control": "control", "reported": "gated", "conditional": "gated",
          "smoke": "smoke"}  # fmt: skip
#: What decides a number outside ``src`` and ``tests/studies``: the finite laws and the pilot rows,
#: from which the pseudo-splits are drawn.
_ALSO_READ = ("tests/discrete_law*.py", "tests/canonical/two_fold/pilot")
#: The refusal of a sample whose rarer class cannot fill two folds.  It is a property of the draw,
#: so the fit is recorded as failed, although it is a plain ``ValueError`` of the library.
_UNSPLITTABLE = "cannot cross-fit:"
#: The split number that seeds the repeated fit of the conditional stage.
_REPEATED_SPLIT = 11


def expected_failure(error: Exception) -> bool:
    """Whether ``error`` says that a sample cannot be fitted, so the fit counts as failed.

    Beside :func:`~cleverly.validation._failures.recordable` it accepts the library's refusals of a
    sample: the split above, and a ``CapabilityError``, such as a working model whose followers all
    hold one outcome value.  Every draw of a cell has one configuration, so a refusal that other
    draws do not meet belongs to the draw; :func:`_chunk` stops on one that every draw meets.
    """
    refused = isinstance(error, CapabilityError) or str(error).startswith(_UNSPLITTABLE)
    return recordable(error) or refused


def chunk_draws(cell: str) -> int:
    """Draws per chunk: about ten to thirty minutes of an adaptive cell, seconds of another."""
    return 10 if laws.CELLS[cell].arm == "ad" else 250


# ----------------------------------------------------------------------------------- draw


def _fits(stream: str, folds: Sequence[int], name: str = "") -> list[tuple[int, int, int]]:
    """``(folds, split, repeats)`` of every fit of one draw."""
    if stream == "control":
        if name == "sdr:present":
            return [(k, split, 1) for k, split in study.FITS if k in (2, 10)]
        return [(k, split, 1) for k, split in study.CONTROL_FITS]
    if stream == "conditional":
        return [(2, _REPEATED_SPLIT, study.CONDITIONAL_REPEATS)]
    return [(k, split, 1) for k, split in study.FITS if k in folds]


def draw_rows(
    stream: str, name: str, draw: int, folds: Sequence[int], number: int = 1
) -> list[dict[str, Any]]:
    """Every fit of one draw of round ``number``: one row per fit and estimand."""
    cell = laws.CELLS[name]
    named = _SEEDS[stream] + ("" if number == 1 else f"-{number}")
    sample = laws.draw(cell.law, study.seed(named, name, draw))
    truths, exact = laws.truths(cell), laws.oracle(cell, sample)
    rows = []
    for k, split, repeats in _fits(stream, folds, name):
        clock = time.process_time()
        described: dict[str, float] = {}
        error, realized, expected = "", 0, True
        try:
            result = laws.fit(cell, sample.frame, k, study.seed(named, name, draw, k, split),
                              repeats)  # fmt: skip
            realized = laws.realized_folds(result)
            found = laws.readings(cell, result)
            seconds = time.process_time() - clock
            if repeats == 1:
                if cell.arm == "ad":
                    if split == 0:
                        described = laws.nuisance_errors(cell, result, sample.frame)
                elif cell.estimator in laws.SEQUENTIAL:
                    described = laws.finite_shares(cell, result, sample.frame)
        except (MemoryError, OSError):
            raise  # The machine's fault, not the draw's: a relaunch fits the chunk again.
        except Exception as raised:
            # An unexpected error is recorded too, so that one fit cannot end a run of hours.
            # ``draw`` prints it, and :func:`_load` refuses it until a diagnosis accepts it.
            expected = expected_failure(raised)
            seconds = time.process_time() - clock
            error = f"{type(raised).__name__}: {raised}"[:300]
            blank = dict.fromkeys(("psi", "se", "lo", "hi"), math.nan)
            found = [{"estimand": estimand, **blank} for estimand in truths]
        for reading in found:
            estimand = reading["estimand"]
            rows.append({
                "cell": name, "draw": draw, "folds": k, "split": split, "repeats": repeats,
                **reading, "truth": truths[estimand], "oracle": exact[estimand],
                "realized": realized, "error": error, "expected": expected, "seconds": seconds,
                "described": json.dumps(described, sort_keys=True) if described else "",
            })  # fmt: skip
    return rows


def _chunk(
    task: tuple[str, str, str, int, int, tuple[int, ...], int],
) -> tuple[str, float, list[str]]:
    """Fit one chunk unless it exists: its file, its CPU-seconds and its unexpected errors."""
    directory, stream, name, start, stop, folds, number = task
    path = Path(directory) / "chunks" / f"{stream}_{name.replace(':', '_')}_{start:06d}.parquet"
    if path.exists():
        return path.name, 0.0, _unexpected(pd.read_parquet(path, columns=["error", "expected"]))
    clock = time.process_time()
    rows = [
        row for draw in range(start, stop) for row in draw_rows(stream, name, draw, folds, number)
    ]
    if all(row["error"] for row in rows):
        raise RuntimeError(f"every fit of {path.name} failed: {rows[0]['error']}")
    partial = path.with_suffix(".partial")
    frame = pd.DataFrame(rows)
    frame.to_parquet(partial, compression="zstd", index=False)
    os.replace(partial, path)
    return path.name, time.process_time() - clock, _unexpected(frame)


def _unexpected(rows: pd.DataFrame) -> list[str]:
    """The distinct errors that no refusal of a sample explains."""
    return sorted(set(rows.loc[~rows["expected"], "error"]))


def _named_cells(text: str, stream: str, number: int = 1) -> list[str]:
    if stream == "control":
        pool = list(dict.fromkeys(control.cell for control in study.CONTROLS.values()))
    elif stream == "reported":
        pool = list(study.REPORTED)
    elif stream == "smoke":
        pool = list(laws.CELLS)
    else:
        pool = list(study.LOOKS)
    if number == 2:
        pool = [name for name in pool if name in study.ROUND_TWO]
    if text == "all":
        return pool
    if text in ("cs", "ad"):
        return [name for name in pool if laws.CELLS[name].arm == text]
    wanted = text.split(",")
    unknown = [name for name in wanted if name not in pool]
    if unknown:
        raise SystemExit(f"refused: {unknown} are not cells of the {stream} stream: {pool}")
    return wanted


def plan(args: argparse.Namespace) -> list[tuple[str, int, int, tuple[int, ...]]]:
    """``(cell, first draw, stop draw, fold counts)`` of every cell this command draws."""
    if args.round != 1 and args.stream not in ("gated", "control"):
        raise SystemExit(f"refused: round {args.round} has no {args.stream} stream")
    cells = _named_cells(args.cells, args.stream, args.round)
    every = (10, 5, 2)
    if args.stream == "smoke":
        if not args.draws:
            raise SystemExit("refused: a smoke needs --draws")
        return [(name, 0, args.draws, every) for name in cells]
    if args.draws:
        raise SystemExit("refused: only a smoke takes --draws")
    if args.stream == "control":
        most = {name: max(c.draws for c in study.CONTROLS.values() if c.cell == name)
                for name in cells}  # fmt: skip
        return [(name, 0, most[name], (10,)) for name in cells]
    if args.stream == "reported":
        return [(name, 0, study.REPORTED[name], every) for name in cells]
    if args.stream == "gated" and args.look == 1:
        return [(name, 0, study.looks_of(name, args.round)[0], every) for name in cells]
    if args.reading is None:
        raise SystemExit("refused: this stage needs --reading")
    reading = json.loads(Path(args.reading).read_text())
    if not reading["instrument_holds"]:
        raise SystemExit("refused: the reading's controls do not all return their verdicts")
    if reading["environment"]["code"] != _environment()["code"]:
        raise SystemExit("refused: the reading is of another commit's draws")
    if round_of(reading) != args.round:
        raise SystemExit("refused: the reading is of another round's draws")
    if args.stream == "conditional":
        lines = {e: found["two_folds"] for e, found in reading["outcomes"].items()}
        wanted = [e for e, line in lines.items()
                  if line in ("k_defect", "not_shown_to_cover") and e != "blip"]  # fmt: skip
        return [(name, 0, study.LOOKS[name][0], (2,)) for name in cells
                if laws.CELLS[name].estimator in wanted]  # fmt: skip
    out = []
    for name in cells:
        found = reading["cells"].get(name)
        if found is None:
            raise SystemExit(f"refused: {args.reading} holds no first look of {name}")
        if found["next_folds"]:
            out.append((name, *study.looks_of(name, args.round), tuple(found["next_folds"])))
    return out


def _environment() -> dict[str, Any]:
    import catboost

    root = Path(__file__).resolve().parents[2]
    also = floor_run._git("ls-files", "-s", "--", *_ALSO_READ)
    return {
        "code": {**{path: floor_run._git("rev-parse", f"HEAD:{path}")
                    for path in ("src", "tests/studies")},
                 "also": hashlib.sha256(also.encode()).hexdigest()},
        "tree": floor_run._tree_state()
        + floor_run._git("status", "--porcelain", "--", *_ALSO_READ),
        "libraries": {**floor_run._libraries(), "catboost": catboost.__version__},
        "lock": floor_run._hash(root / "uv.lock"),
    }  # fmt: skip


def draw(args: argparse.Namespace) -> None:
    """The ``draw`` stage."""
    smoke = args.stream == "smoke"
    problems = [] if smoke else [*refusals(False), *thread_refusals()]
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    index, total = (int(part) for part in args.shard.split("/"))
    if not 1 <= index <= total:
        raise SystemExit(f"refused: --shard {args.shard} is not one of 1/k to k/k")
    output = outside(args.output, "two-fold")
    cells = plan(args)
    key = {"stream": args.stream, "round": args.round, "look": args.look if args.stream == "gated" else 1,
           "plan": [list(map(str, part)) for part in cells], "shard": args.shard,
           "smoke": smoke, **_environment()}  # fmt: skip
    floor_run._start(output, key, smoke)
    (output / "chunks").mkdir(exist_ok=True)
    tasks = [
        (
            str(output),
            args.stream,
            name,
            start,
            min(start + chunk_draws(name), stop),
            folds,
            args.round,
        )
        for name, first, stop, folds in cells
        for start in range(first, stop, chunk_draws(name))
    ]
    mine = tasks[index - 1 :: total]
    clock = time.time()
    unexpected: set[str] = set()
    with ProcessPoolExecutor(args.jobs) as pool:
        for count, (name, seconds, errors) in enumerate(pool.map(_chunk, mine), 1):
            print(f"{time.strftime('%H:%M:%S')} {name} {seconds:.0f} CPU-s [{count}/{len(mine)}] "
                  f"{time.time() - clock:.0f} s", flush=True)  # fmt: skip
            unexpected.update(errors)
            for error in errors:
                print(f"UNEXPECTED {name}: {error}", flush=True)
    done = {"chunks": len(mine), "unexpected": sorted(unexpected)}
    (output / "done.json").write_text(json.dumps(done) + "\n")


# ----------------------------------------------------------------------------------- read


def _load(
    inputs: Sequence[Path], accepted: Sequence[str] = (), *, here: bool = True
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Every row of the inputs, drawn on one commit with one set of libraries.

    ``accepted`` are the unexpected errors that a diagnosis has put down to the sample, as the rows
    hold them.  Their fits count as failed, like those of any refused sample.  ``here=False`` skips
    the comparison with this checkout's code: the package command reads rows of the run commit.
    """
    keys, frames = [], []
    for directory in inputs:
        if not (directory / "done.json").exists():
            raise SystemExit(f"refused: {directory} is not done")
        key = json.loads((directory / "run.json").read_text())["key"]
        if key["smoke"]:
            raise SystemExit(f"refused: {directory} is a smoke")
        keys.append(key)
        for path in sorted((directory / "chunks").glob("*.parquet")):
            frames.append(pd.read_parquet(path).assign(stream=key["stream"]))
    if len({round_of(key) for key in keys}) > 1:
        raise SystemExit("refused: the inputs hold draws of both rounds")
    present = _environment() if here else keys[0]
    for field in ("code", "tree", "libraries", "lock"):
        if any(key[field] != keys[0][field] for key in keys):
            raise SystemExit(f"refused: the inputs were drawn on different {field}")
        if field in ("code", "tree") and present[field] != keys[0][field]:
            raise SystemExit(
                f"refused: this checkout's {field} is not the one that drew the inputs"
            )
    rows = pd.concat(frames, ignore_index=True)
    _check(rows, accepted)
    return rows, keys


def round_of(key: Mapping[str, Any]) -> int:
    """The round that a run key or a reading names.  Those of round 1 were written without one."""
    return int(key.get("round", 1))


def _check(rows: pd.DataFrame, accepted: Sequence[str] = ()) -> None:
    """Refuse a fit held twice, an unexplained error, or a realized fold count of another size."""
    if rows.duplicated(["stream", "cell", "draw", "folds", "split", "estimand"]).any():
        raise SystemExit("refused: the inputs hold a fit twice")
    unexpected = _unexpected(rows)
    unmatched = [error for error in accepted if error not in unexpected]
    if unmatched:
        raise SystemExit(f"refused: no row holds the accepted errors {unmatched}")
    found = [error for error in unexpected if error not in accepted]
    if found:
        raise SystemExit(f"refused: the inputs hold errors that no sample explains: {found}")
    fitted = rows["error"] == ""
    if (rows.loc[fitted, "realized"] != rows.loc[fitted, "folds"]).any():
        raise SystemExit("refused: a fit realized another fold count than it requested")


def _complete(
    rows: pd.DataFrame, first: int, stop: int, name: str, fits: Sequence[tuple[int, int]]
) -> pd.DataFrame:
    """The rows of draws ``first`` to ``stop``, or a refusal when a declared fit is missing.

    ``fits`` are the ``(folds, split)`` that each draw must hold for every estimand of the cell
    ``name``, and no others.
    """
    part = rows[(rows["draw"] >= first) & (rows["draw"] < stop)]
    counts = part.groupby(["folds", "split", "estimand"])["draw"].nunique()
    declared = {(*fit, e) for fit in fits for e in laws.truths(laws.CELLS[name])}
    if set(counts.index) != declared or (counts != stop - first).any():
        raise SystemExit(f"refused: {name} does not hold every fit of draws {first} to {stop}")
    reports = part["se"].notna().groupby(part["folds"]).any()
    if not reports.all():
        raise SystemExit(f"refused: no fit of {name} reports at {list(reports.index[~reports])} "
                         "folds, which is a design bug")  # fmt: skip
    return part


def _declared_fits(folds: Sequence[int]) -> list[tuple[int, int]]:
    return [fit for fit in study.FITS if fit[0] in folds]


def _oracle(rows: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    table = rows.drop_duplicates(["draw", "estimand"]).pivot(
        index="draw", columns="estimand", values="oracle"
    )
    return np.asarray(table[list(names)].to_numpy())


def read_cell(name: str, rows: pd.DataFrame, *, stopped: bool, number: int = 1) -> dict[str, Any]:
    """One deciding cell: both looks so far, its state, and the fold counts it still needs.

    ``stopped`` says that the estimator was on ``k_defect`` from its ``cs`` cell, so that two folds
    stop at the first look.
    """
    names = list(laws.truths(laws.CELLS[name]))
    seeds = [study.READING_SEED, list(laws.CELLS).index(name)]
    first, last = study.looks_of(name, number)
    opening = study.from_rows(_complete(rows, 0, first, name, study.FITS), names)
    looks = [study.read_look(opening, study.LEVELS[0], [*seeds, 1])]
    needed = (5,) if stopped else (2, 5)
    done = study.settled(looks[0], folds=needed)
    draws, two = opening, opening
    more = rows[rows["draw"] >= first]
    state = looks[0]
    if done and len(more):
        raise SystemExit(f"refused: {name} was settled at its first look and was drawn again")
    if len(more):
        folds = (10, 5) if stopped else (10, 5, 2)
        if set(more["folds"]) != set(folds):
            raise SystemExit(f"refused: {name} went on at folds {set(more['folds'])}, not {folds}")
        _complete(more, first, last, name, _declared_fits(folds))
        whole = rows if not stopped else rows[rows["folds"] != 2]
        draws = study.from_rows(whole, names)
        two = opening if stopped else draws
        due = study.clause_due(looks[0])
        looks.append(study.read_look(draws, study.LEVELS[1], [*seeds, 2], due=due))
        state = study.keep_first(*looks)
        done = True
    at = {10: draws, 5: draws, 2: two}
    intervals = {k: study.calibration(d, k, [*seeds, 3]) for k, d in at.items()}
    ten = [study.calibration_reading(i) for i in intervals[10]]
    readings = {10: ten} | {
        k: [study.calibration_reading(i, ten_folds=t)
            for i, t in zip(intervals[k], ten, strict=True)]
        for k in (5, 2)
    }  # fmt: skip
    exact = _oracle(rows, names)
    shares = {k: study.withheld(d, k) for k, d in at.items()}
    ordering = study.fold_ordering(draws, [*seeds, 4])
    return {
        "estimands": names,
        "draws": {str(k): d.size for k, d in at.items()},
        "looks": [
            {"gates": {f"{g} k{k}": v for (g, k), v in look.gates.items()},
             "clause": look.clause, "numbers": look.numbers}
            for look in looks
        ],
        "gates": {f"{gate} k{folds}": v for (gate, folds), v in state.gates.items()},
        "clause": state.clause,
        "done": done,
        "next_folds": [] if done else [10, 5] if stopped else [10, 5, 2],
        "calibration": {
            str(k): [{**vars(i), "reading": r} for i, r in zip(intervals[k], readings[k],
                                                               strict=True)]
            for k in intervals
        },
        "worst_calibration": study.worst([r for part in readings.values() for r in part]),
        "withheld": {str(k): {"share": s, "above": a} for k, (s, a) in shares.items()},
        "reversed_folds": study.ordering_reversed(ordering),
        "fold_ordering": ordering,
        "reported": {
            str(k): study.describe(d, k, exact[: d.size]) for k, d in at.items()
        },
        "failed_fits": int(rows.loc[rows["error"] != ""].groupby(
            ["draw", "folds", "split"]).ngroups),
        "failures": _failures(rows),
        "cpu_hours": float(rows.drop_duplicates(["draw", "folds", "split"])["seconds"].sum() / 3600),
        "described": _described(rows),
    }  # fmt: skip


def _failures(rows: pd.DataFrame) -> dict[str, int]:
    """The number of draws with a failed fit, by fold count and error."""
    failed = rows[rows["error"] != ""].drop_duplicates(["draw", "folds", "error"])
    labels = "k" + failed["folds"].astype(str) + " " + failed["error"].str.slice(0, 100)
    return {str(k): int(v) for k, v in labels.value_counts().items()}


def _described(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """The mean of every nuisance error or sparse-cell share, by fold count."""
    kept = rows[rows["described"] != ""].drop_duplicates(["draw", "folds", "split"])
    return {
        str(folds): {k: float(v) for k, v in
                     pd.DataFrame([json.loads(t) for t in part["described"]]).mean().items()}
        for folds, part in kept.groupby("folds")
    }  # fmt: skip


def cell_state(found: dict[str, Any]) -> study.CellState:
    """The :class:`~tests.studies.two_fold.CellState` of one entry of ``reading.json``."""
    gates = {(key.split(" k")[0], int(key.split(" k")[1])): v for key, v in found["gates"].items()}
    return study.CellState(
        gates,
        found["clause"],
        frozenset(int(k) for k, share in found["withheld"].items() if share["above"]),
        found["worst_calibration"],
        found["reversed_folds"],
    )


def read_controls(rows: pd.DataFrame) -> dict[str, Any]:
    """Every control's verdicts beside the declared one."""
    out: dict[str, Any] = {}
    for index, (name, control) in enumerate(study.CONTROLS.items()):
        part = rows[rows["cell"] == control.cell]
        if not len(part):
            continue
        names = list(laws.truths(laws.CELLS[control.cell]))
        fits = [(k, split) for k, split, _ in _fits("control", (), control.cell)]
        part = _complete(part, 0, control.draws, control.cell, fits)
        whole = drawn = study.from_rows(part, names)
        # Failed fits alone: ``sdr:present`` withholds many standard errors by design.
        fitted = study.from_rows(part.assign(se=(part["error"] == "").map({True: 1.0})), names)
        failed = {k: study.withheld(fitted, k) for k in sorted({k for k, _ in fits})}
        seeds = [study.READING_SEED, 100, index]
        if control.cell != "sdr:present":
            pool = study.deviation_pool(sizing.pilot(control.cell))
            drawn = study.pseudo_splits(control, drawn, pool, np.random.default_rng(seeds))
        look = study.read_look(drawn, study.CONTROL_LEVEL, [*seeds, 1])
        verdicts = study.control_verdicts(control, look)
        out[name] = {
            "expected": control.expected,
            "verdicts": verdicts,
            "numbers": look.numbers,
            "withheld": {str(k): study.withheld(whole, k)[0] for k in failed},
            "failed": {str(k): {"share": s, "above": a} for k, (s, a) in failed.items()},
            "failures": _failures(part),
            "as_declared": all(v == control.expected for v in verdicts.values())
            and not any(above for _, above in failed.values()),
        }
    return out


def read_reported(rows: pd.DataFrame) -> dict[str, Any]:
    """The reported-only cells: the K gates' numbers, calibration and withheld shares."""
    out: dict[str, Any] = {}
    for name, part in rows.groupby("cell"):
        names = list(laws.truths(laws.CELLS[name]))
        draws = study.from_rows(_complete(part, 0, study.REPORTED[name], name, study.FITS), names)
        seeds = [study.READING_SEED, list(laws.CELLS).index(name)]
        out[name] = {
            "numbers": study.read_look(draws, study.CONTROL_LEVEL, [*seeds, 1]).numbers,
            "calibration": {str(k): [vars(i) for i in study.calibration(draws, k, [*seeds, 3])]
                            for k in (10, 5, 2)},
            "withheld": {str(k): study.withheld(draws, k)[0] for k in (10, 5, 2)},
            "reported": {str(k): study.describe(draws, k, _oracle(part, names))
                         for k in (10, 5, 2)},
            "failures": _failures(part),
            "described": _described(part),
        }  # fmt: skip
    return out


def read_conditional(rows: pd.DataFrame, gated: pd.DataFrame) -> dict[str, Any]:
    """The repeated two-fold fit against ten folds on the same draws, read once at 0.01."""
    out: dict[str, Any] = {}
    for name, part in rows.groupby("cell"):
        names = list(laws.truths(laws.CELLS[name]))
        stop = study.LOOKS[name][0]
        ten = gated[(gated["cell"] == name) & (gated["folds"] == 10)]
        pair = pd.concat([_complete(ten, 0, stop, name, [(10, 0)]),
                          _complete(part.assign(split=0), 0, stop, name, [(2, 0)])])  # fmt: skip
        draws = study.from_rows(pair, names)
        seeds = [study.READING_SEED, list(laws.CELLS).index(name)]
        look = study.read_look(draws, study.CONTROL_LEVEL, [*seeds, 5])
        found = study.calibration(draws, 2, [*seeds, 6])
        readings = [study.calibration_reading(i) for i in found]
        shares = {k: study.withheld(draws, k) for k in (10, 2)}
        out[name] = {
            "gates": {gate: look.gates[gate, 2] for gate in study.GATES},
            "numbers": look.numbers,
            "calibration": [
                {**vars(i), "reading": r} for i, r in zip(found, readings, strict=True)
            ],
            "withheld": {str(k): {"share": s, "above": a} for k, (s, a) in shares.items()},
            "failures": _failures(pair),
            "clean": all(look.gates[gate, 2] == "pass" for gate in study.GATES)
            and not any(above for _, above in shares.values())
            and study.worst(readings) in ("calibrated", "over_conservative"),
        }
    return out


def read(args: argparse.Namespace) -> None:
    """The ``read`` stage."""
    rows, keys = _load(args.inputs, args.accept_error)
    record = record_of(rows, keys[0], args.accept_error)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "reading.json").write_text(json.dumps(record, indent=1) + "\n")
    report(record)


def _last_draw(stream: str, cell: str, number: int = 1) -> int:
    """The declared number of draws of one cell in one stream of round ``number``."""
    if stream == "control":
        return max(c.draws for c in study.CONTROLS.values() if c.cell == cell)
    if stream == "reported":
        return study.REPORTED[cell]
    return study.looks_of(cell, number)[0 if stream == "conditional" else 1]


def refuse_undeclared(stream: str, rows: pd.DataFrame, number: int = 1) -> None:
    """Refuse a draw past the declared last one, and a fit with another number of repeats.

    The driver writes neither.  The packaging command reads the rows again later, and an extra draw
    would move a bound, as one repeat in the conditional stream would read as eleven.
    """
    repeats = study.CONDITIONAL_REPEATS if stream == "conditional" else 1
    if (rows["repeats"] != repeats).any():
        raise SystemExit(f"refused: a fit of the {stream} stream has another count than "
                         f"{repeats} repeat(s)")  # fmt: skip
    for cell, draws in rows.groupby("cell")["draw"]:
        last = _last_draw(stream, str(cell), number)
        if draws.max() >= last:
            raise SystemExit(f"refused: {cell} holds a {stream} draw past the declared {last}")


def record_of(
    rows: pd.DataFrame, key: Mapping[str, Any], accepted: Sequence[str] = ()
) -> dict[str, Any]:
    """The reading of every row drawn so far: the content of ``reading.json``."""
    streams = {name: rows[rows["stream"] == name] for name in STREAMS}
    for name in ("gated", "control", "reported", "conditional"):
        refuse_undeclared(name, streams[name], round_of(key))
    controls = read_controls(streams["control"]) if len(streams["control"]) else {}
    cells: dict[str, Any] = {}
    outcomes: dict[str, Any] = {}
    gated = streams["gated"]
    for estimator in laws.ESTIMATORS:
        stopped = False
        for arm in ("cs", "ad"):
            name = f"{estimator}:{arm}"
            part = gated[gated["cell"] == name]
            if not len(part):
                continue
            if arm == "ad" and not cells.get(f"{estimator}:cs", {}).get("done"):
                raise SystemExit(f"refused: read {estimator}:cs to its end before {name}")
            cells[name] = read_cell(name, part, stopped=stopped, number=round_of(key))
            if arm == "cs" and cells[name]["done"]:
                found = study.outcome([cell_state(cells[name])])
                stopped = found.two_folds == "k_defect"
        mine = [cells.get(f"{estimator}:{arm}") for arm in ("cs", "ad")]
        if all(found is not None and found["done"] for found in mine):
            outcomes[estimator] = vars(study.outcome([cell_state(f) for f in mine if f]))
    missing = [name for name in study.controls_of(round_of(key)) if name not in controls]
    holds = not missing and all(c["as_declared"] for c in controls.values())
    return {
        "study": study.SLUG,
        **({"round": round_of(key)} if round_of(key) > 1 else {}),
        "environment": {k: key[k] for k in ("code", "tree", "libraries", "lock")},
        "accepted_errors": list(accepted),
        "controls": controls,
        "controls_missing": missing,
        "instrument_holds": holds,
        "cells": cells,
        "outcomes": outcomes if holds else {},
        "reported": read_reported(streams["reported"]) if len(streams["reported"]) else {},
        "conditional": (
            read_conditional(streams["conditional"], gated)
            if holds and len(streams["conditional"])
            else {}
        ),
        "critical_values": {str(level): float(stats.norm.isf(level)) for level in study.LEVELS},
    }


def report(record: Mapping[str, Any]) -> None:
    """Print the state of every cell, the controls and the outcomes."""
    controls, holds = record["controls"], record["instrument_holds"]
    for name, found in record["cells"].items():
        print(name, found["draws"], found["gates"], found["clause"], found["worst_calibration"],
              "done" if found["done"] else f"next look at folds {found['next_folds']}")  # fmt: skip
    print("controls as declared:", sum(c["as_declared"] for c in controls.values()),
          "of", len(study.controls_of(round_of(record))))  # fmt: skip
    print("outcomes:", {e: found["two_folds"] for e, found in record["outcomes"].items()}
          if holds else "none, because a control is missing or failed")  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    drawing = stages.add_parser("draw")
    drawing.add_argument("--stream", choices=STREAMS, default="gated")
    drawing.add_argument("--round", type=int, choices=(1, 2), default=1)
    drawing.add_argument("--cells", default="all", help="all, cs, ad or a comma-separated list")
    drawing.add_argument("--look", type=int, choices=(1, 2), default=1)
    drawing.add_argument("--reading", type=Path)
    drawing.add_argument("--draws", type=int, default=0, help="a smoke's draws per cell")
    drawing.add_argument("--output", type=Path, required=True)
    drawing.add_argument("--shard", default="1/1")
    drawing.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    drawing.set_defaults(run=draw)
    reading = stages.add_parser("read")
    reading.add_argument("--inputs", type=Path, nargs="+", required=True)
    reading.add_argument("--output", type=Path, required=True)
    reading.add_argument("--accept-error", action="append", default=[], metavar="TEXT",
                         help="an unexpected error, diagnosed as the sample's: a failed fit")  # fmt: skip
    reading.set_defaults(run=read)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
