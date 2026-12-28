"""Regenerate ``calibration-columns`` (X344 plan rev 5, section 5) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`). A shard holds the
``i``-th contiguous replicate block of every cell, so each carries its share of every cost, and the
last shard also fits the primary phase. The design, the gates and the reading of a red cell are in
the docstring of :mod:`tests.studies.calibration_columns`, declared before any run, and
``tests/unit/test_calibration_columns_design.py`` checks them. The study has no comparator, so no
container starts.

While ``DECLARATION_PENDING`` is set the declared run is refused. A smoke run, which passes
``--replicates``, is not.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import calibration_columns, calibration_columns_properties

RUN = ShardedRun(
    calibration_columns, calibration_columns_properties, Path(__file__).resolve().parent
)

if __name__ == "__main__":
    smoke = any(argument.startswith("--replicates") for argument in sys.argv[1:])
    if calibration_columns.DECLARATION_PENDING and not smoke:
        raise SystemExit(
            f"refused: the declaration is pending: {calibration_columns.DECLARATION_PENDING}"
        )
    RUN.main(sys.argv[1:])
