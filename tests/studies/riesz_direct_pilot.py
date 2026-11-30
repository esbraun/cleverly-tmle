"""The pilots of the ``riesz-direct`` study (R1 plan 5.1, 5.3).

Pilots, not results. Two of them, on streams disjoint from every declared stream:

``calibration`` (stream ``riesz-direct-pilot``)
    :data:`PILOT_DRAWS` draws at n = 4,000 of each gated law (DL-point, DL-mar, DL-mtp, DL-na),
    fitting D-sieve: the gated estimand's estimate, reported SE and coverage, which size R;
    each member's representer error (DL-na's gives the level gate's pass probability); and the
    outcome-limit statistic against ``FLEX``'s declared limit and each witness's limit.
``representer`` (stream ``riesz-direct-rpilot``)
    :data:`REPRESENTER_DRAWS` draws at n = 1,000 and 2,000 of each gated law, giving the
    outcome-limit statistic its fitted representers at the two smaller rungs, and the bias
    cells and root-n rate rows their pass probabilities (design review S1). The plan's
    representer-only fit is run as the whole D-sieve fit: the representer reads no outcome
    regression, so it is the same representer, and ``FLEX`` and the targeting add at most a
    few tenths of a second.

Each unit appends one JSON line with the readings, the ``c1`` of every fold and member, the
Cauchy-Schwarz cap of the statistic, and the CPU seconds. A small number of units
(:data:`AUDIT_UNITS` per pilot, law and rung) also store each fold's ``rho``, scales and
training-ECDF values at the quadrature abscissae, so the design test can recompute their
statistic from the stored fits (an audit of the driver's reading). :func:`summarize` writes
:data:`DRAWS_CSV`, :data:`SELECTIONS_CSV` and :data:`AUDIT_JSON`::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.riesz_direct_pilot --pilot calibration --raw <scratch dir> \\
        --jobs <cores> [--first R --last R]
    python -m tests.studies.riesz_direct_pilot --pilot representer --raw <scratch dir> --jobs <cores>
    python -m tests.studies.riesz_direct_pilot --pilot calibration --raw <scratch dir> \\
        --jobs <cores> --laws dl_point --first 1200 --last 2399   # the fresh-draw check
    python -m tests.studies.riesz_direct_pilot --raw <scratch dir> --summarize
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.studies import _riesz_laws as laws
from tests.studies import riesz_direct as study
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence.seeds import stream_seed

STREAMS: Final[dict[str, str]] = {
    "calibration": "riesz-direct-pilot",
    "representer": "riesz-direct-rpilot",
}
PILOT_DRAWS: Final = 1_200
REPRESENTER_DRAWS: Final = 1_200
RUNGS: Final[dict[str, tuple[int, ...]]] = {
    "calibration": (study.CALIBRATION_N,),
    "representer": (1_000, 2_000),
}
DRAWS: Final[dict[str, int]] = {"calibration": PILOT_DRAWS, "representer": REPRESENTER_DRAWS}
#: The fresh-draw coverage check (design review S2): DL-point's calibration pilot continues on
#: the same stream to this many draws. The draws past :data:`PILOT_DRAWS` size nothing; the
#: design test reads them only as an independent check of DL-point's coverage at n = 4,000.
FRESH_DRAWS: Final[dict[str, int]] = {"dl_point": 2_400}
#: The leading units per pilot, law and rung whose fits are stored for the audit.
AUDIT_UNITS: Final = 3
DRAWS_CSV: Final = Path(__file__).with_name("riesz_direct_pilot_draws.csv.gz")
SELECTIONS_CSV: Final = Path(__file__).with_name("riesz_direct_pilot_selections.csv")
AUDIT_JSON: Final = Path(__file__).with_name("riesz_direct_pilot_audit.json")


def unit_key(unit: tuple[str, str, int, int]) -> str:
    """``<pilot>:<law>:<n>:<replicate>``."""
    return ":".join(str(part) for part in unit)


def _axes(law: str) -> dict[str, np.ndarray]:
    """The quadrature abscissae of each continuous history column of ``law``'s grid."""
    if law == "dl_mtp":
        dose = laws.dose_grid()
        return {"W1": np.unique(dose.w1), "A": np.unique(dose.a)}
    grid = laws.arm_grid(study.ARM_LAWS[law])
    return {"W1": np.unique(grid.w1), "W2": np.unique(grid.w2)}


def stored_fits(law: str, result: Any) -> list[dict[str, Any]]:
    """Each fold's ``rho``, scales, ``c1``, levels and training ECDF at the grid's abscissae."""
    direct = result.stacks[0][0].direct
    axes = _axes(law)
    out = []
    for fold, dictionary in enumerate(direct.dictionaries):
        positions = [c for c, flag in enumerate(dictionary.continuous) if flag]
        ecdf = {
            dictionary.names[c]: (
                np.searchsorted(knots, axes[dictionary.names[c]], side="right") / len(knots)
            ).tolist()
            for c, knots in zip(positions, dictionary.knots, strict=True)
        }
        out.append(
            {
                "fold": fold,
                "terms": dictionary.terms,
                "levels": [list(level) for level in dictionary.levels],
                "ecdf": ecdf,
                "members": {
                    str(member.level): {
                        "rho": member.fits[fold].rho.tolist(),
                        "scales": member.fits[fold].scales.tolist(),
                        "c1": float(member.fits[fold].c1),
                    }
                    for member in direct.members
                },
            }
        )
    return out


def draw(unit: tuple[str, str, int, int]) -> pd.DataFrame:
    """A pilot unit's draw, regenerated from its seed."""
    pilot, law, n, replicate = unit
    return study.draw(law, n, stream_seed(study.STUDY, STREAMS[pilot], law, n, replicate))


def one(unit: tuple[str, str, int, int]) -> dict[str, Any]:
    """Fit one pilot unit (D-sieve on one law, rung and draw) and return its readings."""
    pilot, law, n, replicate = unit
    frame = draw(unit)
    seed = stream_seed(study.STUDY, f"{STREAMS[pilot]}-fit", law, n, replicate)
    result, seconds = tools.timed(lambda: study.fit(law, "D-sieve", frame, seed))
    reading, read_seconds = tools.timed(lambda: study.read(law, result))
    gated = study.GATED[law]
    inference = tools.inference_row(
        study.estimate_of(law, result, gated), study.truth(law, gated), False
    )
    record = {
        "unit": unit_key(unit),
        "pilot": pilot,
        "law": law,
        "n": n,
        "replicate": replicate,
        "inference": inference,
        "reading": tools.describe(reading),
        "seconds": seconds,
        "read_seconds": read_seconds,
    }
    if replicate < AUDIT_UNITS:
        record["fits"] = stored_fits(law, result)
    return record


def summarize(raw: Path) -> pd.DataFrame:
    """Write the pilot tables and return the draws table."""
    records = tools.read_raw(raw)
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    counts: Counter[tuple[Any, ...]] = Counter()
    for record in records.values():
        reading = record["reading"]
        row = {
            "pilot": record["pilot"],
            "law": record["law"],
            "n": record["n"],
            "replicate": record["replicate"],
            **record["inference"],
            "oracle": study.oracle(
                record["law"],
                draw((record["pilot"], record["law"], int(record["n"]), int(record["replicate"]))),
            )[study.GATED[record["law"]]],
            "cap": reading["cap"],
            "seconds": record["seconds"],
        }
        for member, error in reading["errors"].items():
            row[f"error_{member}"] = error
        for limit, values in reading["statistic"].items():
            row[f"statistic[{limit}]"] = values[study.GATED[record["law"]]]
        rows.append(row)
        for member, values in reading["c1"].items():
            for value in values:
                counts[(record["pilot"], record["law"], record["n"], member, value)] += 1
        if "fits" in record:
            audit.append(
                {k: record[k] for k in ("pilot", "law", "n", "replicate", "fits")}
                | {"statistic": reading["statistic"]["declared"], "errors": reading["errors"]}
            )
    table = pd.DataFrame(rows).sort_values(["pilot", "law", "n", "replicate"], ignore_index=True)
    table.to_csv(DRAWS_CSV, index=False, float_format="%.10g")
    pd.DataFrame(
        [
            {"pilot": p, "law": law, "n": n, "member": member, "c1": c1, "count": count}
            for (p, law, n, member, c1), count in sorted(counts.items())
        ]
    ).to_csv(SELECTIONS_CSV, index=False)
    AUDIT_JSON.write_text(
        json.dumps(sorted(audit, key=lambda a: (a["pilot"], a["law"], a["n"], a["replicate"])))
    )
    return table


def draws_of(pilot: str, law: str) -> int:
    """The draws of ``pilot`` for ``law``: the fresh-draw check extends DL-point's calibration."""
    return FRESH_DRAWS.get(law, DRAWS[pilot]) if pilot == "calibration" else DRAWS[pilot]


def units_of(
    pilot: str, first: int, last: int, laws_: tuple[str, ...] = study.LAWS
) -> list[tuple[str, str, int, int]]:
    """Every unit of ``pilot`` for the draws ``first`` to ``last`` of ``laws_``."""
    return [
        (pilot, law, n, r)
        for r in range(first, last + 1)
        for law in laws_
        for n in RUNGS[pilot]
        if r < draws_of(pilot, law)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", choices=tuple(STREAMS), default="calibration")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=PILOT_DRAWS - 1)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--laws", nargs="+", default=list(study.LAWS))
    arguments = parser.parse_args()
    if arguments.count:
        print(len(tools.read_raw(arguments.raw)))
    elif arguments.summarize:
        print(summarize(arguments.raw).groupby(["pilot", "law", "n"]).size().to_string())
    else:
        units = units_of(arguments.pilot, arguments.first, arguments.last, tuple(arguments.laws))
        tag = f"{arguments.pilot}_{arguments.first}_{arguments.last}"
        tools.run_units(units, one, unit_key, arguments.raw, arguments.jobs, tag)


if __name__ == "__main__":
    main()
