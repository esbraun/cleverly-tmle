"""The pilot of ``in-sample-design-width-clusters``: every design, before the declaration.

Each design is drawn and fitted as the property phase does it, on :data:`PILOT_SEED`, a stream
that no study draws from.  :data:`SUMMARY` holds one row per design and target, and
``tests/unit/test_in_sample_design_width_clusters_design.py`` sizes the study from it.

``python -m tests.studies.in_sample_design_width_clusters_pilot --jobs J`` writes the summary.
"""

from __future__ import annotations

import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from tests.studies import _design_width_clusters_law as law
from tests.studies.evidence.schema import reported_inference
from tests.studies.in_sample_design_width_clusters_properties import ratio_spread

#: The pilot's own seed stream.
PILOT_SEED = 20277943
#: The draws of each design.
DRAWS = 4_000
SUMMARY = Path(__file__).with_name("in_sample_design_width_clusters_pilot.csv")


def pilot_seed(name: str, draw: int) -> int:
    """The seed of one pilot draw of one design."""
    key = zlib.crc32(name.encode())
    return int(np.random.SeedSequence((PILOT_SEED, key, draw)).generate_state(1)[0])


def record(name: str, draw: int) -> list[tuple[float, float, int, int]]:
    """The error, standard error, coverage and label of each target of one pilot draw."""
    design = law.DESIGNS[name]
    result = law.fit(design, law.draw(design, pilot_seed(name, draw)))
    held = int(law.is_supported(result))
    out = []
    for target in law.TARGETS:
        estimate, truth = law.reading(result[target], target)
        std_error, low, high = reported_inference(result[target])
        out.append((estimate - truth, std_error, int(low <= law.TRUTH[target] <= high), held))
    return out


def attempts(name: str) -> float:
    """The mean number of treatment draws behind one draw of a design."""
    design = law.DESIGNS[name]
    if not design.conditioned:
        return 1.0
    counts = [
        law.draw_treatment(design, np.random.default_rng(pilot_seed(name, draw)))[1]
        for draw in range(DRAWS)
    ]
    return float(np.mean(counts))


def summarize(name: str, values: np.ndarray) -> pd.DataFrame:
    """One row per target of a design, from its ``(draw, target, reading)`` array."""
    rows = []
    for index, target in enumerate(law.TARGETS):
        error, std_error, covered, held = values[:, index].T
        spread = float(error.std(ddof=1))
        rows.append(
            {
                "design": name,
                "target": target,
                "draws": len(error),
                "attempts": attempts(name) if index == 0 else rows[0]["attempts"],
                "coverage": float(covered.mean()),
                "se_ratio": float(std_error.mean()) / spread,
                "ratio_spread": ratio_spread(error, std_error),
                "bias_over_sd": float(error.mean()) / spread,
                "supported": float(held.mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Fit every pilot draw and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    jobs = parser.parse_args().jobs
    tables = []
    with ProcessPoolExecutor(jobs) as pool:
        for name in law.DESIGNS:
            rows = list(pool.map(partial(record, name), range(DRAWS), chunksize=16))
            tables.append(summarize(name, np.asarray(rows, dtype=float)))
            print(tables[-1].round(4).to_string(index=False), flush=True)
    pd.concat(tables).to_csv(SUMMARY, index=False, float_format="%.8g")


if __name__ == "__main__":
    main()
