"""The committed rows of the two-fold study, and the readings that they give.

:mod:`tests.studies.two_fold_run` leaves one directory of chunks per stage.  ``pack`` turns every
directory of the study into the files under ``tests/canonical/two_fold``, and ``check`` reads the
study again from those files alone::

    python -m tests.studies.two_fold_package pack --inputs DIR... --pinned OUT/reading.json
    python -m tests.studies.two_fold_package check
    python -m tests.studies.two_fold_package page

=======================================  =========================================================
file                                     content
=======================================  =========================================================
``rows/<estimator>-estimates.parquet``   one row per fit and estimand: estimate, standard error,
                                         interval
``rows/<estimator>-fits.parquet``        one row per fit: realized folds, error, seconds, and the
                                         nuisance errors or sparse-cell shares
``rows/<estimator>-draws.parquet``       one row per draw and estimand: truth and exact curve mean
``run.json``                             the run key of every directory: code, libraries, stream
``reading.json``                         every gate, bound, reading and outcome
=======================================  =========================================================

``page`` writes the tables of the results section from ``reading.json``.  ``pack`` refuses unless the reading holds every entry of ``--pinned``, the reading that
``two_fold_run read`` wrote at the commit that drew the rows.  No command fits anything.
``pack`` and ``check`` resample every cell 50,000 times, which takes about an hour.
"""

from __future__ import annotations

import argparse
import json
import math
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
#: The page whose two-fold section holds the tables of :func:`render`.
PAGE = ARTIFACTS.parents[2] / "docs" / "technical-reference" / "cv-tmle.md"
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
    """The three tables of the rows of one estimator."""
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


def packaged(estimators: Sequence[str] = laws.ESTIMATORS, root: Path = ARTIFACTS) -> pd.DataFrame:
    """The committed rows of ``estimators``, checked as the driver checks a run's."""
    out = []
    for estimator in estimators:
        tables = {}
        for name in ("estimates", "fits", "draws"):
            table = pd.read_parquet(root / "rows" / f"{estimator}-{name}.parquet")
            text = table.select_dtypes("category").columns
            tables[name] = table.astype(dict.fromkeys(text, "str"))
        out.append(join_rows(tables))
    rows = pd.concat(out, ignore_index=True)
    run._check(rows, json.loads((root / "run.json").read_text())["accepted_errors"])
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


def _cell_words(found: Mapping[str, Any]) -> dict[str, Any]:
    """Every word of one deciding cell, from its numbers."""
    looks = []
    for look in found["looks"]:
        numbers = look["numbers"]
        bounds = numbers.get("k2", {}).get("clause_bounds")
        gates = _gates(numbers, numbers["level"])
        looks.append({"gates": gates, "clause": bounds and study.clause_of(bounds)})
    gates, clause = dict(looks[0]["gates"]), looks[0]["clause"]
    for look in looks[1:]:
        gates |= {k: v for k, v in look["gates"].items() if gates[k] == "undetermined"}
        if clause not in ("covers", "under_covers") and look["clause"]:
            clause = look["clause"]
    readings = _readings(found["calibration"])
    return {
        "looks": looks,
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
        verdicts = {gate: gates[f"{gate} k2"] for gate in found["verdicts"]}
        controls[name] = {
            "expected": study.CONTROLS[name].expected,
            "verdicts": verdicts,
            "as_declared": set(verdicts.values()) == {study.CONTROLS[name].expected}
            and not any(share["above"] for share in found["failed"].values()),
        }
    holds = set(controls) == set(study.CONTROLS) and all(
        c["as_declared"] for c in controls.values()
    )
    cells = {name: _cell_words(found) for name, found in record["cells"].items()}
    outcomes = {}
    for estimator in laws.ESTIMATORS:
        named = [f"{estimator}:{arm}" for arm in ("cs", "ad")]
        if holds and all(record["cells"].get(name, {}).get("done") for name in named):
            states = [run.cell_state({**record["cells"][name], **cells[name]}) for name in named]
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
    """The tables of the results section, by the name of their block on :data:`PAGE`."""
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
        if not found["done"]:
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
    return {"gates": gates, "calibration": calibration}


def fill(page: Path, record: Mapping[str, Any]) -> list[str]:
    """Write every table of :func:`render` into ``page``; return the names of the stale ones."""
    text = page.read_text(encoding="utf-8")
    stale = []
    for name, lines in render(record).items():
        start, stop = (f"<!-- two-fold:{name}:{end} -->" for end in ("start", "stop"))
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
    pinned = json.loads(args.pinned.read_text())
    accepted = pinned["accepted_errors"]
    rows, keys = run._load(args.inputs, accepted, here=False)
    rows_dir = args.output / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    estimator = rows["cell"].str.split(":").str[0]
    for name in laws.ESTIMATORS:
        for table, frame in split_rows(rows[estimator == name]).items():
            _write(frame, rows_dir / f"{name}-{table}.parquet")
    head = {"accepted_errors": accepted, "runs": keys}
    (args.output / "run.json").write_text(json.dumps(head, indent=1) + "\n")
    order = [*FIT, "estimand"]
    back = packaged(root=args.output)[rows.columns].sort_values(order, ignore_index=True)
    pd.testing.assert_frame_equal(
        rows.sort_values(order, ignore_index=True), back, check_dtype=False, check_exact=True
    )
    record = _plain(run.record_of(back, keys[0], accepted))
    _refuse(differences(pinned, record) + differences(words(record), record))
    (args.output / "reading.json").write_text(json.dumps(record, indent=1) + "\n")
    run.report(record)


def check(args: argparse.Namespace) -> None:
    """The ``check`` stage."""
    head = json.loads((args.output / "run.json").read_text())
    rows = packaged(root=args.output)
    record = _plain(run.record_of(rows, head["runs"][0], head["accepted_errors"]))
    committed = json.loads((args.output / "reading.json").read_text())
    _refuse(
        differences(committed, record)
        + differences(record, committed)
        + differences(words(committed), committed)
    )
    run.report(record)


def page(args: argparse.Namespace) -> None:
    """The ``page`` stage: write the page's tables from ``reading.json``."""
    print("rewritten:", fill(PAGE, json.loads((args.output / "reading.json").read_text())))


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
        stage.add_argument("--output", type=Path, default=ARTIFACTS)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
