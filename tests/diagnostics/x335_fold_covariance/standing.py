"""Refit committed seeds and project the effect on the standing verdicts.

Run with an output directory and --smoke for one primary per study. Supply
--draws instead for each primary and property cell and the X332 forecast.
"""

import argparse
from pathlib import Path

import pandas as pd

from tests.diagnostics.x332_fold_covariance.run import PRIMARY, _matched, _modules, _phase, probe

SLUGS = (
    "learned_regimen_ltmle",
    "learned_regimen_ltmle_three_node",
    "learned_regimen_ltmle_three_node_adaptive",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--draws", type=int)
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    forecasts = []
    for slug in SLUGS:
        study, _ = _modules(slug)
        record = study.STUDY
        if args.smoke:
            key = (next(iter(record.scenarios)), 0, record.n)
            rows = pd.DataFrame(study._primary(record, key, study._sample(record, key)))
            old = pd.read_parquet(record.artifacts / "replicates.parquet")
            matched = _matched(rows, old, PRIMARY)
            matched.to_csv(args.folder / f"{slug}-smoke.csv", index=False)
            print(
                slug,
                matched[["estimate", "moved", "std_error_old", "std_error"]].to_dict("records"),
                flush=True,
            )
        else:
            probe(slug, args.draws, args.folder, jobs=1)
            for phase in ("primary", "properties"):
                forecasts.extend(_phase(slug, phase, args.folder))
    if forecasts:
        pd.DataFrame(forecasts).to_csv(args.folder / "forecast.csv", index=False)


if __name__ == "__main__":
    main()
