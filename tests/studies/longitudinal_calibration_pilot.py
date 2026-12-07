r"""Pilot P0 of ``longitudinal-calibration``, on its own seed stream (X131 plan C, section 6).

P0 fixes the size of each power law's one moved value (:data:`~tests.studies.longitudinal_calibration.EFFECTS`)
before the declaration, screens the size cells, checks that every continuous-time fit's visit
cap :math:`K^*` reaches the law's :data:`~tests.studies._longitudinal_calibration_laws.VISITS`,
and times each fit. Every key is a key of the declared study's own cell
(:func:`tests.studies.longitudinal_calibration.key_record`) on the pilot stream, its law at one
candidate value.

**The rule.** Each candidate in :data:`CANDIDATES` takes 100 keys (stage 1). From the smallest
candidate whose stage-1 rate reaches 0.75 upward, each candidate takes 100 more keys (stage 2)
until one reaches :data:`TARGET` on its 200; that candidate is selected. A rate counts a withheld
reading as no rejection. The first P0 ran one law ``CTn`` with both drifts at once, gated on both
global readings: at drifts 0.7, 1.0, 1.4 and 2.0 its survival reading rejected 0.39, 0.68, 0.94
and 0.77 of 100 keys and its censoring reading 0.00, 0.00, 0.20 and 0.93, so no candidate met
both, and the law was split, as LF4 is, into ``CTn-d`` and ``CTn-c``, each tuned on its own
reading (the stage-1 rule's redesign clause; those keys stay in the P0 records as groups
``CTn@<value>``). Stage 1 also showed that the continuous-time fits' censoring readings rejected
about 11% of correctly specified fits: the registered law ends follow-up at day 30, after the
clocks' end at day 20, and the engine fits its nuisances on all follow-up, so the end entered the
censoring fit as a mass of censorings no proportional hazards fit carries (an engine finding,
reported for routing). The CT laws were redrawn without an end, and every CT group was rerun
from stage 1; the earlier CT keys are kept outside the records (``archive-end30/``). ``LC`` is
selected on
its unit-sum contrast instead: the smallest frailty whose unit-sum global survival rejection
has a Wilson lower limit above the size gate on 200 keys, so that LC can show what clustering
changes (plan-C review 3, finding 2). If the strongest candidate reads below its target, the
law is redesigned before the declaration. After Fix-21 (the engines fit on the window up to the
clocks' end) every CT group was rerun from stage 1 (the pre-fix keys are kept outside the
records, ``archive-prefix21/``); ``CTn-d`` and ``CTn-c`` then read 0.77 at most and 0.05 to 0.21
at ``n = 2000``, so CF5d and CF5c moved to ``n = 4000`` and their groups reran from stage 1
(``archive-n2000/``) with ``CTn-c``'s candidates at 1.0 to 2.5 (at ``n = 8000`` a drift of 2.0
read more clearly than 3.0). There ``CTn-c`` read 0.43, 0.62, 0.61 and 0.30, so CF5c moved again,
to ``n = 8000``, with the two candidates nearest its peak, 1.5 and 2.0 (``archive-n4000/``).
The oracle screen's stop rule fired on CO2's global survival reading (65 of 1,000, Wilson upper
0.082); the diagnosis re-read 130 of CO2's draws (its 65 rejections and 65 others) on the true
curves directly, as CO1 reads them: the two p-values correlate at 0.9993 and 64 of the 65
rejections reject there too (no non-rejection turns into one; a paired Wilcoxon test reads
0.96), so the engine's pass adds nothing: CO2 read the oracle statistic itself. That statistic is
slightly liberal on law CT: CO1 alone read 169 of 3,000, 0.056, Wilson upper 0.065, and pooled
with CO2 233 of 4,000, 0.058 (0.051 to 0.066), under the gate, where a 1,000-key screen fires
with probability about 0.47. No law or gate moves; the oracle cells take 6,000 draws
(``ORACLE_REPLICATES``) so that the gated size readings pass together with more than 0.89.
The primary's 200 pilot keys read a bias of -0.0028 (2 SE, -0.14 SD); the post-window design
check asked for more before declaring, and on 1,000 keys it read 0.00025 (0.01 SD), coverage
0.951 and SE ratio 1.01, so the primary's learners stay.

**The size screen** reads 100 keys of each fitted size cell (LF1, LF5, LF6, LF7, CF1), 1,000 of
CO2 and 3,000 of each oracle cell (LO1, CO1, and LC at its selected frailty) at the declared
laws (study design review, finding 5). Its stop rule, declared before it is read: an oracle
reading (LO1, CO1, CO2, LC's cluster sums) whose screen Wilson upper limit exceeds the size
gate's 0.075 means the statistic is mis-sized on that law, and the declaration waits until the
thread diagnoses it; no gate, count or law moves to make it pass. The fitted size cells' screen
is a reading.

**The primary pilot** fits 200 primary keys (``PRIMARY``) and reports their bias, coverage and
SE ratio against the registry's margins (finding 8). **The stand-in check** compares the CT
cells' shortened fit with a full fit on one key of each CT cell at ``n = 2000``
(``STANDIN:<cell>``, :func:`~tests.studies.longitudinal_calibration.ct_standin_matches`;
finding 7). The summary also reports each candidate's M4 rates (finding 9).

**Running.** ``python -m tests.studies.longitudinal_calibration_pilot run --output DIR --jobs J
[--groups G ...] [--count K]``. Each group's keys are written in chunks of :data:`CHUNK` to
``DIR/chunks/``; a rerun skips finished chunks. ``summary --output DIR`` joins them and writes
``p0-summary.json``, with the selected value of each law or the candidates still to top up.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.studies import longitudinal_calibration as study

STREAM: Final[str] = study.PILOT_STREAM
CHUNK: Final[int] = 20
STAGE: Final[int] = 100
TARGET: Final[float] = 0.85
#: The stage-1 rate from which stage 2 tops a candidate up.
TOP_UP_FROM: Final[float] = 0.75

#: Per law: its cell, its gated readings and its candidate values, weakest first.
CANDIDATES: Final[Mapping[str, tuple[str, tuple[str, ...], tuple[float, ...]]]] = {
    "LD-h": ("LF2", ("survival_step",), (0.3, 0.4, 0.5, 0.6)),
    "LD-c": ("LF3", ("censoring_step",), (-0.3, -0.4, -0.5, -0.6)),
    "LDq-h": ("LF4h", ("survival_global",), (0.4, 0.6, 0.8, 1.0)),
    "LDq-c": ("LF4c", ("censoring_global",), (-0.2, -0.3, -0.4, -0.6)),
    "CT-d": ("CF2", ("survival_step",), (0.5, 0.75, 1.0, 1.5)),
    "CT-c": ("CF3", ("censoring_step",), (0.6, 1.0, 1.4, 2.0, 2.5)),
    "CT-v": ("CF4", ("visit_step",), (0.4, 0.6, 0.8, 1.2)),
    "CTn-d": ("CF5d", ("survival_global",), (0.7, 1.0, 1.4, 1.8)),
    "CTn-c": ("CF5c", ("censoring_global",), (1.5, 2.0)),
    "LC": ("LC", ("survival_global_unit",), (0.5, 1.0, 1.5, 2.0)),
}
#: The size screen's cells and keys.
SCREEN: Final[Mapping[str, int]] = {
    "LF1": STAGE,
    "LF5": STAGE,
    "LF6": STAGE,
    "LF7": STAGE,
    "CF1": STAGE,
    "CO2": 1_000,
    "LO1": 3_000,
    "CO1": 3_000,
    "LC": 3_000,
}
#: The oracle readings the stop rule reads.
ORACLES: Final[tuple[str, ...]] = ("LO1", "CO1", "CO2", "LC")
PRIMARY: Final[str] = "PRIMARY"
PRIMARY_KEYS: Final[int] = 200
STANDIN: Final[tuple[str, ...]] = tuple(
    f"STANDIN:{c}" for c in ("CF1", "CF2", "CF3", "CF4", "CF5d", "CF5c")
)


def group_name(law: str, value: float) -> str:
    """The group of one candidate."""
    return f"{law}@{value:g}"


def parse(group: str) -> tuple[str, dict[str, float] | None]:
    """A group's cell and its candidate effects (``None`` for a screen group)."""
    if "@" not in group:
        return group, None
    law, value = group.split("@")
    return CANDIDATES[law][0], {law: float(value)}


def all_groups() -> list[str]:
    """Every stage-1 group and the screen."""
    return [
        group_name(law, v) for law, (_, _, values) in CANDIDATES.items() for v in values
    ] + list(SCREEN)


def key(group: str, index: int) -> dict[str, Any]:
    """One P0 key."""
    seed = study.sample_seed(STREAM, group, index)
    if group == PRIMARY:
        frame, truth = study.draw_from_seed(study.PRIMARY_SCENARIO, study.N, seed)
        (row,) = study.primary_rows(
            frame, truth, study.PRIMARY_SCENARIO, index, study.fit_seed(STREAM, group, index)
        )
        return {**row, "group": group, "cell": group, "seconds": math.nan}
    if group.startswith("STANDIN:"):
        cell = group.split(":")[1]
        drawn = study.draw(study.CELLS[cell].law, study.N, seed)
        matches = study.ct_standin_matches(drawn.frame, study.fit_seed(STREAM, group, index), cell)
        return {"group": group, "cell": cell, "replicate": index, "matches": matches}
    cell, effects = parse(group)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.key_record(cell, index, STREAM, group=group, effects=effects)


def _chunk_path(directory: Path, group: str, lo: int) -> Path:
    return directory / "chunks" / f"{group.replace('@', '_at_')}__{lo:05d}.parquet"


def _run_chunk(group: str, lo: int, hi: int, directory: str) -> str:
    rows = pd.DataFrame([key(group, index) for index in range(lo, hi)])
    path = _chunk_path(Path(directory), group, lo)
    temp = path.with_suffix(".tmp")
    rows.to_parquet(temp)
    os.replace(temp, path)
    return f"{group} {lo}-{hi} {rows['seconds'].mean():.1f}s/key"


def run(directory: Path, groups: Sequence[str], count: int, start: int, jobs: int) -> None:
    """Run keys ``start`` to ``start + count`` of each group, skipping finished chunks."""
    (directory / "chunks").mkdir(parents=True, exist_ok=True)
    todo = [
        (group, lo, min(lo + CHUNK, start + count))
        for group in groups
        for lo in range(start, start + count, CHUNK)
        if not _chunk_path(directory, group, lo).exists()
    ]
    with ProcessPoolExecutor(jobs) as pool:
        pending = {pool.submit(_run_chunk, *item, str(directory)) for item in todo}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                print(future.result(), f"({len(pending)} chunks left)", flush=True)


def records(directory: Path) -> pd.DataFrame:
    """Every finished key."""
    paths = sorted((directory / "chunks").glob("*.parquet"))
    frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if frame.duplicated(["group", "replicate"]).any():
        raise ValueError("a key is recorded twice")
    return frame


def _rate(values: pd.Series) -> dict[str, float]:
    p = values.astype(float).to_numpy()
    k, r = int(np.sum(p < study.LEVEL)), int(p.size)
    low, high = (float(v) for v in study.wilson(k, r))
    return {"keys": r, "rejections": k, "rate": k / r, "wilson_low": low, "wilson_high": high}


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    """Each candidate's rates, each law's selection or next step, and the screen."""
    laws_out: dict[str, Any] = {}
    for law, (_cell, readings, values) in CANDIDATES.items():
        rows = []
        for value in values:
            part = frame.loc[frame["group"] == group_name(law, value)]
            if part.empty:
                continue
            rates = {reading: _rate(part[reading]) for reading in readings}
            for extra in ("m4_baseline_p", "m4_permuted_p"):
                if extra in part and part[extra].notna().any():
                    rates[extra] = _rate(part[extra])
            rows.append({"value": value, "rates": rates, "keys": len(part)})
        selected = None
        for row in rows:
            if row["keys"] < 2 * STAGE:
                continue
            if law == "LC":
                ok = row["rates"]["survival_global_unit"]["wilson_low"] > study.SIZE_CEILING
            else:
                ok = min(row["rates"][r]["rate"] for r in readings) >= TARGET
            if ok:
                selected = row["value"]
                break
        laws_out[law] = {"candidates": rows, "selected": selected}
    screen = {}
    for cell in SCREEN:
        part = frame.loc[frame["group"] == cell]
        if part.empty:
            continue
        spec = study.CELLS[cell]
        screen[cell] = {
            reading: _rate(part[reading]) for reading in spec.readings() if reading in part
        }
    caps = frame["cap"].dropna() if "cap" in frame else pd.Series(dtype=float)
    stop = sorted(
        f"{cell}__{reading}"
        for cell in ORACLES
        for reading, rate in screen.get(cell, {}).items()
        if study.CELLS[cell].role(reading) == study.SIZE
        and rate["wilson_high"] > study.SIZE_CEILING
    )
    primary = frame.loc[frame["group"] == PRIMARY]
    primary_out = {}
    if not primary.empty:
        error = primary["estimate"] - primary["truth"]
        primary_out = {
            "keys": len(primary),
            "bias": float(error.mean()),
            "bias_se": float(error.std(ddof=1) / math.sqrt(len(primary))),
            "coverage": float(primary["covered"].mean()),
            "se_ratio": float(primary["std_error"].mean() / primary["estimate"].std(ddof=1)),
        }
    standin = frame.loc[frame["group"].str.startswith("STANDIN:")]
    return {
        "laws": laws_out,
        "screen": screen,
        "oracle_stop": stop,
        "primary": primary_out,
        "standin": {str(r.cell): bool(r.matches) for r in standin.itertuples()},
        "ct_caps": {str(int(c)): int(n) for c, n in caps.value_counts().items()},
        "visits": study.laws.VISITS,
        "seconds": frame.groupby("cell")["seconds"].mean().round(2).to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """The command line."""
    parser = argparse.ArgumentParser(prog="longitudinal_calibration_pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    go.add_argument("--groups", nargs="*", default=None)
    go.add_argument("--count", type=int, default=STAGE)
    go.add_argument("--start", type=int, default=0)
    show = sub.add_parser("summary")
    show.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.output, args.groups or all_groups(), args.count, args.start, args.jobs)
    else:
        summary = summarize(records(args.output))
        (args.output / "p0-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        json.dump(summary, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
