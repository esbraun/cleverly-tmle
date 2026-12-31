"""The committed rows of the two-fold study, and the readings that they give.

:mod:`tests.studies.two_fold_run` leaves one directory of chunks per stage.  ``pack`` turns every
directory of one round of the study into the files under ``tests/canonical/two_fold/round-1`` or
``round-2``, and ``check`` reads the round again from those files alone::

    python -m tests.studies.two_fold_package pack --inputs DIR... --pinned OUT/reading.json
    python -m tests.studies.two_fold_package check --round 2
    python -m tests.studies.two_fold_package page --round 2

=======================================  =========================================================
file                                     content
=======================================  =========================================================
``rows/<cell>-estimates.parquet``        one row per fit and estimand: estimate, standard error,
                                         interval
``rows/<cell>-fits.parquet``             one row per fit: realized folds, error, seconds, and the
                                         nuisance errors or sparse-cell shares
``rows/<cell>-draws.parquet``            one row per draw and estimand: truth and exact curve mean
``run.json``                             the packaged cells, and the run key of every directory:
                                         code, libraries, stream
``reading.json``                         every gate, bound, reading and outcome
=======================================  =========================================================

A cell's files are named with ``-`` for the ``:`` of its name.

Every command takes ``--round``, which is 1 by default.  ``page`` writes the round's tables of the
results section from ``reading.json``.  ``pack`` refuses unless
the reading holds every entry of ``--pinned``, the reading that ``two_fold_run read`` wrote at the
commit that drew the rows.  It writes beside ``--output`` and moves the directory there once every
comparison holds.  No command fits anything.  ``pack`` and ``check`` resample every cell 50,000
times, which takes about an hour.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from tests.studies import two_fold as study
from tests.studies import two_fold_laws as laws
from tests.studies import two_fold_run as run

ARTIFACTS = Path(__file__).resolve().parents[1] / "canonical" / "two_fold"
#: The rounds, each with a package and tables of its own.
ROUNDS = (1, 2)
#: The page whose two-fold section holds the tables of :func:`render`.
PAGE = ARTIFACTS.parents[2] / "docs" / "technical-reference" / "cv-tmle.md"
ROADMAP = PAGE.parents[1] / "roadmap.md"
FIT = ["stream", "cell", "folds", "split", "repeats", "draw"]
ESTIMATE = ["psi", "se", "lo", "hi"]
#: Two readings of the same rows on different libraries may differ by rounding.
RELATIVE, ABSOLUTE = 1e-9, 1e-12


def _write(frame: pd.DataFrame, path: Path) -> None:
    """Write one sorted table, with text as codes and counts as 32-bit integers."""
    text = [c for c in frame if not pd.api.types.is_numeric_dtype(frame[c])]
    counts = [c for c in frame if pd.api.types.is_integer_dtype(frame[c])]
    typed = frame.astype({**dict.fromkeys(text, "category"), **dict.fromkeys(counts, "int32")})
    typed.to_parquet(path, compression="zstd", compression_level=15, index=False)


def split_rows(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three tables of the rows of one cell."""
    fits = rows.drop_duplicates(FIT).sort_values(FIT)
    described = [json.loads(text) if text else {} for text in fits["described"]]
    return {
        "estimates": rows.sort_values([*FIT[:2], "estimand", *FIT[2:]])[
            [*FIT, "estimand", *ESTIMATE]
        ],
        "fits": pd.concat(
            [
                fits[[*FIT, "realized", "error", "expected", "seconds"]].reset_index(drop=True),
                pd.DataFrame(described, index=range(len(fits)), dtype=float).add_prefix("mean_"),
            ],
            axis=1,
        ),
        "draws": rows.drop_duplicates([*FIT[:2], "draw", "estimand"])[
            [*FIT[:2], "estimand", "draw", "truth", "oracle"]
        ].sort_values([*FIT[:2], "estimand", "draw"]),
    }


def join_rows(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The rows as :func:`tests.studies.two_fold_run.draw_rows` made them, from the three tables."""
    fits = tables["fits"]
    named = [c for c in fits if c.startswith("mean_")]
    texts = [
        json.dumps(held, sort_keys=True) if held else ""
        for held in (
            {n.removeprefix("mean_"): v for n, v in zip(named, values, strict=True) if v == v}
            for values in fits[named].itertuples(index=False, name=None)
        )
    ]
    fits = fits.drop(columns=named).assign(described=texts)
    rows = tables["estimates"].merge(fits, on=FIT, how="left", validate="many_to_one")
    keys = ["stream", "cell", "draw", "estimand"]
    return rows.merge(tables["draws"], on=keys, how="left", validate="many_to_one")


def directory(number: int) -> Path:
    """The committed package of round ``number``."""
    return ARTIFACTS / f"round-{number}"


def _path(root: Path, cell: str, table: str) -> Path:
    return root / "rows" / f"{cell.replace(':', '-')}-{table}.parquet"


def packaged(root: Path) -> pd.DataFrame:
    """The committed rows, checked as the driver checks a run's."""
    head = json.loads((root / "run.json").read_text())
    out = []
    for cell in head["cells"]:
        tables = {}
        for name in ("estimates", "fits", "draws"):
            table = pd.read_parquet(_path(root, cell, name))
            text = table.select_dtypes("category").columns
            tables[name] = table.astype(dict.fromkeys(text, "str"))
        out.append(join_rows(tables))
    rows = pd.concat(out, ignore_index=True)
    run._check(rows, head["accepted_errors"])
    return rows


def differences(pinned: Any, found: Any, where: str = "") -> list[str]:
    """Where ``found`` lacks or contradicts an entry of ``pinned``.  Extra entries are allowed."""
    if isinstance(pinned, Mapping) and isinstance(found, Mapping):
        out = []
        for key, value in pinned.items():
            at = f"{where}/{key}"
            out += differences(value, found[key], at) if key in found else [f"{at}: missing"]
        return out
    if isinstance(pinned, list) and isinstance(found, list) and len(pinned) == len(found):
        return [
            line
            for index, pair in enumerate(zip(pinned, found, strict=True))
            for line in differences(*pair, f"{where}/{index}")
        ]
    if isinstance(pinned, float) and isinstance(found, float):
        same = math.isclose(pinned, found, rel_tol=RELATIVE, abs_tol=ABSOLUTE)
        if same or (math.isnan(pinned) and math.isnan(found)):
            return []
    elif type(pinned) is type(found) and pinned == found:
        return []
    return [f"{where}: {pinned!r} against {found!r}"]


def _gates(numbers: Mapping[str, Any], level: float) -> dict[str, study.Verdict]:
    """Every gate of one look by the declared rules, from the look's numbers alone."""
    out: dict[str, study.Verdict] = {}
    for folds in (2, 5):
        if f"k{folds}" not in numbers:
            continue
        found = {k: v for k, v in numbers[f"k{folds}"].items() if k != "clause_bounds"}
        held = {name: np.asarray(values, dtype=float) for name, values in found.items()}
        split = stats.norm.isf(level / held["excess"].size)
        low = np.log1p(held["excess"]) - split * held["excess_log_se"]
        size, spread = np.abs(held["shift"]), held["shift_se"]
        passes, fails = study.blowup_p_values(*(int(v) for v in found["blowup"]))
        for gate, clean, broken in (
            ("excess", held["excess_upper"] <= study.EXCESS_MARGIN,
             low > math.log1p(study.EXCESS_MARGIN)),
            ("blowup", passes <= level, fails <= level),
            ("shift", size + stats.norm.isf(level) * spread <= study.SHIFT_MARGIN,
             size - split * spread > study.SHIFT_MARGIN),
        ):  # fmt: skip
            out[f"{gate} k{folds}"] = (
                "pass" if np.all(clean) else "defect" if np.any(broken) else "undetermined"
            )
    return out


def _readings(calibration: Mapping[str, Any]) -> dict[str, list[study.Calibration]]:
    """The calibration reading of every estimand by fold count, from its intervals."""
    intervals = {
        folds: [study.Interval99(**{k: v for k, v in i.items() if k != "reading"}) for i in part]
        for folds, part in calibration.items()
    }
    ten = [study.calibration_reading(i) for i in intervals["10"]]
    return {
        folds: ten if folds == "10" else [
            study.calibration_reading(i, ten_folds=t) for i, t in zip(part, ten, strict=True)
        ]
        for folds, part in intervals.items()
    }  # fmt: skip


def _cell_words(found: Mapping[str, Any], *, stopped: bool) -> dict[str, Any]:
    """Every word of one deciding cell, from its numbers.

    ``stopped`` says that two folds stopped at the first look, as in
    :func:`tests.studies.two_fold_run.read_cell`.
    """
    looks: list[dict[str, Any]] = []
    due = False
    for look in found["looks"]:
        numbers = look["numbers"]
        gates = _gates(numbers, numbers["level"])
        due = due or "defect" in (gates.get("excess k2"), gates.get("shift k2"))
        bounds = numbers.get("k2", {}).get("clause_bounds")
        clause = study.clause_of(bounds) if bounds else None
        if "k2" in numbers and due != bool(bounds):
            clause = "bounds missing" if due else "bounds not due"
        looks.append({"gates": gates, "clause": clause})
    gates, clause = dict(looks[0]["gates"]), looks[0]["clause"]
    for look in looks[1:]:
        gates |= {k: v for k, v in look["gates"].items() if gates[k] == "undetermined"}
        if clause not in ("covers", "under_covers") and look["clause"]:
            clause = look["clause"]
    readings = _readings(found["calibration"])
    needed = (5,) if stopped else (2, 5)
    opening = {(g, k): looks[0]["gates"].get(f"{g} k{k}") for g in study.GATES for k in needed}
    settled = study.settled(study.Look(opening, looks[0]["clause"], {}), folds=needed)
    return {
        "looks": looks,
        "done": len(looks) > 1 or settled,
        "gates": gates,
        "clause": clause,
        "calibration": {k: [{"reading": r} for r in part] for k, part in readings.items()},
        "worst_calibration": study.worst([r for part in readings.values() for r in part]),
        "reversed_folds": study.ordering_reversed(found["fold_ordering"]),
    }


def words(record: Mapping[str, Any]) -> dict[str, Any]:
    """Every verdict, reading and outcome that the numbers of ``record`` give.

    It is a second reading of the declared rules: it takes no word of the record except the
    ``above`` flags of the withheld and failed shares, which :func:`check` recomputes from the rows.
    """
    controls = {}
    for name, found in record["controls"].items():
        gates = _gates(found["numbers"], study.CONTROL_LEVEL)
        read = {(gate, 2): gates[f"{gate} k2"] for gate in study.GATES}
        verdicts = study.control_verdicts(study.CONTROLS[name], study.Look(read, None, {}))
        controls[name] = {
            "expected": study.CONTROLS[name].expected,
            "verdicts": verdicts,
            "as_declared": set(verdicts.values()) == {study.CONTROLS[name].expected}
            and not any(share["above"] for share in found["failed"].values()),
        }
    holds = set(controls) == set(study.controls_of(run.round_of(record))) and all(
        c["as_declared"] for c in controls.values()
    )
    cells: dict[str, Any] = {}
    outcomes = {}
    for estimator in laws.ESTIMATORS:
        states = []
        for name in (f"{estimator}:cs", f"{estimator}:ad"):
            if name in record["cells"]:
                stopped = bool(states) and study.outcome(states).two_folds == "k_defect"
                cells[name] = _cell_words(record["cells"][name], stopped=stopped)
                if cells[name]["done"]:
                    states.append(run.cell_state({**record["cells"][name], **cells[name]}))
        if holds and len(states) == 2:
            outcomes[estimator] = vars(study.outcome(states))
    conditional = {}
    for name, found in record["conditional"].items():
        gates = _gates(found["numbers"], study.CONTROL_LEVEL)
        ten = _readings({"10": found["calibration"]})["10"]
        verdicts = {gate: gates[f"{gate} k2"] for gate in study.GATES}
        conditional[name] = {
            "gates": verdicts,
            "calibration": [{"reading": reading} for reading in ten],
            "clean": set(verdicts.values()) == {"pass"}
            and not any(share["above"] for share in found["withheld"].values())
            and study.worst(ten) in ("calibrated", "over_conservative"),
        }
    return {
        "controls": controls,
        "instrument_holds": holds,
        "cells": cells,
        "outcomes": outcomes,
        "conditional": conditional,
    }


def contradictions(record: Mapping[str, Any]) -> list[str]:
    """Where a word of ``record`` is not the one that its numbers give, or has none behind it."""
    given = words(record)
    out = differences(given, record)
    out += differences(record["outcomes"], given["outcomes"], "/outcomes")
    for name, found in record["controls"].items():
        at = f"/controls/{name}/verdicts"
        out += differences(found["verdicts"], given["controls"][name]["verdicts"], at)
    return out


def _pair(values: Sequence[float], digits: int) -> str:
    # Adding zero turns a rounded -0.0 into 0.0.
    return ", ".join(f"{round(value, digits) + 0.0:.{digits}f}" for value in values)


def _coverage(found: Mapping[str, Any], folds: str) -> str:
    return _pair([i["coverage"] for i in found["calibration"][folds]], 3)


#: What the page calls each verdict, reading and outcome line.
NAMES = {
    "pass": "pass",
    "defect": "**defect**",
    "undetermined": "undetermined",
    "calibrated": "calibrated",
    "over_conservative": "**over-conservative**",
    "k_effect": "**fold effect**",
    "n_defect": "**under-covers**",
    "covers": "within the margin",
    "under_covers": "**lost**",
    None: "not due",
}


def render(record: Mapping[str, Any]) -> dict[str, list[str]]:
    """The tables of one round, by the name of their block on :data:`PAGE`.

    They hold the estimators that have an outcome.  The blocks of round 1 start with ``two-fold``
    and those of round 2 with ``two-fold-2``.
    """
    gates = [
        "| cell | excess, two folds | shift, two folds | gate, two folds | coverage lost "
        "| excess, five folds | gate, five folds |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    calibration = [
        "| cell | folds | SE ratio | coverage | reading |",
        "| --- | ---: | --- | --- | --- |",
    ]
    order = ("defect", "undetermined", "pass")
    for name, found in record["cells"].items():
        if name.split(":")[0] not in record["outcomes"]:
            continue
        last = found["looks"][-1]["numbers"]
        two = last.get("k2") or found["looks"][0]["numbers"]["k2"]
        worst = {
            k: next(v for v in order if v in [found["gates"][f"{g} k{k}"] for g in study.GATES])
            for k in (2, 5)
        }
        gates.append(
            f"| `{name}` | {_pair(two['excess'], 2)} | {_pair(two['shift'], 2)} "
            f"| {NAMES[worst[2]]} | {NAMES[found['clause']]} "
            f"| {_pair(last['k5']['excess'], 2)} | {NAMES[worst[5]]} |"
        )
        for folds in ("10", "5", "2"):
            part = found["calibration"][folds]
            read = study.worst([i["reading"] for i in part])
            calibration.append(
                f"| `{name}` | {folds} | {_pair([i['ratio'] for i in part], 2)} "
                f"| {_coverage(found, folds)} | {NAMES[read]} |"
            )
    number = run.round_of(record)
    prefix = "two-fold" if number == 1 else f"two-fold-{number}"
    return {f"{prefix}:gates": gates, f"{prefix}:calibration": calibration}


def open_readings(record: Mapping[str, Any]) -> dict[str, list[str]]:
    """The calibration readings outside the band at five and ten folds, which the roadmap lists."""
    lines = [
        "| cell | folds | estimate | SE ratio | coverage | reading |",
        "| --- | ---: | --- | ---: | ---: | --- |",
    ]
    for name, found in record["cells"].items():
        for folds in ("10", "5"):
            for estimand, item in zip(found["estimands"], found["calibration"][folds], strict=True):
                if item["reading"] != "calibrated":
                    lines.append(
                        f"| `{name}` | {folds} | `{estimand}` | {item['ratio']:.3f} "
                        f"| {item['coverage']:.3f} | {NAMES[item['reading']]} |"
                    )
    return {"two-fold:open": lines}


def fill(page: Path, tables: Mapping[str, Sequence[str]]) -> list[str]:
    """Write ``tables`` into their blocks of ``page``; return the names of the stale ones."""
    text = page.read_text(encoding="utf-8")
    stale = []
    for name, lines in tables.items():
        start, stop = (f"<!-- {name}:{end} -->" for end in ("start", "stop"))
        head, rest = text.split(start)
        old, tail = rest.split(stop)
        new = "\n" + "\n".join(lines) + "\n"
        stale += [name] if old != new else []
        text = head + start + new + stop + tail
    page.write_text(text, encoding="utf-8")
    return stale


def _refuse(lines: Sequence[str]) -> None:
    if lines:
        raise SystemExit("refused: the readings differ at\n  " + "\n  ".join(lines[:20]))


def _plain(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record as its JSON file holds it."""
    return dict(json.loads(json.dumps(record)))


def pack(args: argparse.Namespace) -> None:
    """The ``pack`` stage."""
    if args.output.exists():
        raise SystemExit(f"refused: {args.output} exists; remove it to package the study again")
    pinned = json.loads(args.pinned.read_text())
    if run.round_of(pinned) != args.round:
        raise SystemExit(f"refused: --pinned is not a reading of round {args.round}")
    accepted = pinned["accepted_errors"]
    rows, keys = run._load(args.inputs, accepted, here=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="two_fold-", dir=args.output.parent) as held:
        record = _package(rows, keys, pinned, Path(held) / "package")
        (Path(held) / "package").rename(args.output)
    run.report(record)


def _package(
    rows: pd.DataFrame, keys: list[Any], pinned: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    """Write the package of ``rows`` into the new directory ``root``; return its reading."""
    accepted = pinned["accepted_errors"]
    (root / "rows").mkdir(parents=True)
    cells = [name for name in laws.CELLS if (rows["cell"] == name).any()]
    for name in cells:
        for table, frame in split_rows(rows[rows["cell"] == name]).items():
            _write(frame, _path(root, name, table))
    head = {"accepted_errors": accepted, "cells": cells, "runs": keys}
    (root / "run.json").write_text(json.dumps(head, indent=1) + "\n")
    order = [*FIT, "estimand"]
    back = packaged(root)[rows.columns].sort_values(order, ignore_index=True)
    pd.testing.assert_frame_equal(
        rows.sort_values(order, ignore_index=True), back, check_dtype=False, check_exact=True
    )
    record = _plain(run.record_of(back, keys[0], accepted))
    _refuse(differences(pinned, record) + contradictions(record))
    (root / "reading.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def check(args: argparse.Namespace) -> None:
    """The ``check`` stage."""
    head = json.loads((args.output / "run.json").read_text())
    rows = packaged(args.output)
    record = _plain(run.record_of(rows, head["runs"][0], head["accepted_errors"]))
    committed = json.loads((args.output / "reading.json").read_text())
    _refuse(
        differences(committed, record) + differences(record, committed) + contradictions(committed)
    )
    run.report(record)


def page(args: argparse.Namespace) -> None:
    """The ``page`` stage: write the tables of the page and the roadmap from ``reading.json``."""
    record = json.loads((args.output / "reading.json").read_text())
    print("rewritten:", fill(PAGE, render(record)))
    if args.round == 1:
        # Every interval of round 2 reads calibrated.
        print("rewritten:", fill(ROADMAP, open_readings(record)))


def main(argv: Sequence[str] | None = None) -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    packing = stages.add_parser("pack")
    packing.add_argument("--inputs", type=Path, nargs="+", required=True)
    packing.add_argument("--pinned", type=Path, required=True)
    packing.set_defaults(run=pack)
    stages.add_parser("check").set_defaults(run=check)
    stages.add_parser("page").set_defaults(run=page)
    for stage in stages.choices.values():
        stage.add_argument("--round", type=int, choices=ROUNDS, default=1)
        stage.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    args.output = args.output or directory(args.round)
    args.run(args)


if __name__ == "__main__":
    main()
