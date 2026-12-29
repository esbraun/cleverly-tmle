"""The step-up rule that sets the switches of P1 to P4 in ``calibration-columns`` (X344).

``PYTHONPATH=. python -m tests.studies.calibration_columns_pilot [--jobs K] [--law LAW]`` runs the
rule of plan rev 5, section 5, and writes every step to
:data:`~tests.studies.calibration_columns.PILOT_ARTIFACT`. For each wrong law it starts at the
registered switch and fits :data:`FITS` samples of the law's power cell. It stops at the first
switch whose broken curve is rejected in at least :data:`FLOOR` of them. Otherwise it raises the
switch by :data:`STEP`, at most :data:`STEPS` times. Each step has seeds of its own, which no
declared cell reads, and the target time of its own law. A step already in the file is not refitted,
so a stopped run resumes at the next one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Mapping, Sequence
from typing import Any, Final

from joblib import Parallel, delayed

from tests.parallel import STUDY_JOBS
from tests.studies import _survival_calibration_laws as laws
from tests.studies import calibration_columns as study

FITS: Final[int] = 400
FLOOR: Final[float] = 0.85
STEP: Final[float] = 0.1
STEPS: Final[int] = 10


def step_cell(law: str, step: int) -> study.Cell:
    """The power cell of ``law`` after ``step`` raises of its registered switch."""
    (declared,) = (
        cell
        for cell in study.CELLS.values()
        if cell.law == law and study.POWER in cell.roles.values()
    )
    switch = round(laws.SWITCH[law] + step * STEP, 10)
    time = round(laws.t80(dataclasses.replace(laws.LAWS[law], size=switch)), 6)
    return dataclasses.replace(declared, name=f"{law}-{switch:g}", raised=(switch, time))


def run_step(law: str, step: int, jobs: int) -> dict[str, Any]:
    """The rejections of one step's fits."""
    cell = step_cell(law, step)
    records = Parallel(n_jobs=jobs)(
        delayed(study.key_record)(cell, index, study.PILOT_STREAM) for index in range(FITS)
    )
    rejections = sum(
        study.rejects(row[f"{study.BROKEN[law]}_p"], cell, study.BROKEN[law]) for row in records
    )
    return {
        "switch": cell.switch,
        "target_time": cell.target_time,
        "fits": FITS,
        "rejections": rejections,
        "rate": rejections / FITS,
        "seconds_mean": round(sum(row["seconds"] for row in records) / FITS, 2),
    }


def settled(steps: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the rule stops after these steps."""
    return bool(steps) and (steps[-1]["rate"] >= FLOOR or len(steps) > STEPS)


def chosen(steps: Sequence[Mapping[str, Any]]) -> tuple[float, float] | None:
    """The switch and the target time that the rule sets, or ``None`` when no switch passed."""
    last = steps[-1]
    return (last["switch"], last["target_time"]) if last["rate"] >= FLOOR else None


def main() -> None:
    """Run the rule from the steps on file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--law", choices=sorted(study.BROKEN))
    options = parser.parse_args()
    path = study.PILOT_ARTIFACT
    found: dict[str, list[dict[str, Any]]] = (
        json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    )
    for law in study.BROKEN if options.law is None else (options.law,):
        steps = found.setdefault(law, [])
        while not settled(steps):
            steps.append(run_step(law, len(steps), options.jobs))
            path.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")
            print(law, steps[-1], flush=True)


if __name__ == "__main__":
    main()
