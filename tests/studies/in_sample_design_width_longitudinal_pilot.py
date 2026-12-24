"""The pre-read of ``in-sample-design-width-longitudinal``: every design, before the declaration.

Each design of :data:`tests.studies._design_width_longitudinal_law.DESIGNS` is fitted on pilot draws exactly
as the property phase fits it.  The draws come from :data:`PILOT_SEED`, a stream that no study
draws from.  :data:`SUMMARY` holds one row per design, and
``tests/unit/test_in_sample_design_width_longitudinal_design.py`` sizes the study from it.

Run ``python -m tests.studies.in_sample_design_width_longitudinal_pilot run --start S --draws D --jobs J
--out FILE [DESIGN...]`` once per block of draws, and
``python -m tests.studies.in_sample_design_width_longitudinal_pilot summarize FILE...`` to write the summary.
The rows of each draw are not committed.
"""

from __future__ import annotations

import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleverly.exceptions import CleverlyError
from tests.studies import _design_width_longitudinal_law as law
from tests.studies._design_width_law import is_supported, names_width

#: The pilot's own seed stream.
PILOT_SEED = 20267761
SUMMARY = Path(__file__).with_name("in_sample_design_width_longitudinal_pilot.csv")


def pilot_seed(name: str, draw: int) -> int:
    """The seed of one pilot draw of one design."""
    key = zlib.crc32(name.encode())
    return int(np.random.SeedSequence((PILOT_SEED, key, draw)).generate_state(1)[0])


def record(key: tuple[str, int]) -> dict[str, Any]:
    """The reading of one pilot draw of one design."""
    name, index = key
    design = law.DESIGNS[name]
    frame = law.draw(design, pilot_seed(name, index))
    truth = law.truth(design)
    try:
        result = law.fit(design, frame)
        estimate = law.target(design, result)
        low, high = estimate.ci
    except CleverlyError as error:
        return {"design": name, "draw": index, "status": f"failed: {error}"[:200]}
    level = law.level(design, result)
    return {
        "design": name,
        "draw": index,
        "error": float(estimate.psi) - truth,
        "std_error": float(estimate.std_error),
        "covered": int(low <= truth <= high),
        "supported": int(is_supported(estimate)),
        "names_width": int(names_width(estimate)),
        "level_error": float(level.psi) - law.levels(design)[0],
        "level_std_error": float(level.std_error),
        "last_names_width": int(design.early and names_width(law.last(design, result))),
        "status": str(estimate.inference),
    }


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One summary row per design, in the order the law module declares them."""
    out = []
    for name in law.DESIGNS:
        group = rows.loc[rows["design"] == name]
        if group.empty:
            continue
        failed = int(group["error"].isna().sum())
        group = group.dropna(subset=["error"])
        sd = float(group["error"].std(ddof=1))
        out.append(
            {
                "design": name,
                "draws": len(group),
                "failed": failed,
                "coverage": float(group["covered"].mean()),
                "bias_over_sd": float(group["error"].mean()) / sd,
                "se_ratio": float(group["std_error"].mean()) / sd,
                "supported": float(group["supported"].mean()),
                "names_width": float(group["names_width"].mean()),
                "level_se_ratio": float(group["level_std_error"].mean())
                / float(group["level_error"].std(ddof=1)),
                "last_names_width": float(group["last_names_width"].mean()),
            }
        )
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> None:
    """Run a block of draws, or summarize the blocks."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--start", type=int, required=True)
    runner.add_argument("--draws", type=int, required=True)
    runner.add_argument("--jobs", type=int, default=1)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("designs", nargs="*", default=[])
    summary = commands.add_parser("summarize")
    summary.add_argument("files", type=Path, nargs="+")
    arguments = parser.parse_args(argv)
    if arguments.command == "run":
        names = arguments.designs or list(law.DESIGNS)
        stop = arguments.start + arguments.draws
        keys = [(name, index) for name in names for index in range(arguments.start, stop)]
        with ProcessPoolExecutor(arguments.jobs) as pool:
            rows = pd.DataFrame(pool.map(record, keys, chunksize=8))
        rows.to_parquet(arguments.out, index=False)
        print(summarize(rows).round(4).to_string(index=False), flush=True)
        return
    rows = pd.concat([pd.read_parquet(path) for path in arguments.files], ignore_index=True)
    rows = rows.drop_duplicates(["design", "draw"])
    summarize(rows).to_csv(SUMMARY, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
