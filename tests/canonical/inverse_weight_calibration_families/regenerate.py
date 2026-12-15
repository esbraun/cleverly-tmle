"""Regenerate ``inverse-weight-calibration-families`` (X132 plan C section 5.1) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`). A shard holds the
``i``-th contiguous replicate block of every fit group, so each carries its share of every
group's cost; the last shard also fits the primary phase. The design is that of
:mod:`tests.studies.inverse_weight_calibration_families` and its properties module, checked by
``tests/unit/test_inverse_weight_calibration_families_design.py``. The study has no comparator
(no maintained implementation computes either reading), so no container starts.

While ``DECLARATION_PENDING`` is set, only a smoke (``--replicates``) runs.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import (
    inverse_weight_calibration_families,
    inverse_weight_calibration_families_properties,
)

RUN = ShardedRun(
    inverse_weight_calibration_families,
    inverse_weight_calibration_families_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    smoke = any(argument.startswith("--replicates") for argument in sys.argv[1:])
    pending = inverse_weight_calibration_families.DECLARATION_PENDING
    if pending and not smoke:
        raise SystemExit(f"refused: the declaration is pending: {pending}")
    RUN.main(sys.argv[1:])
