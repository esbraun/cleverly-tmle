"""Regenerate ``inverse-weight-calibration`` (X132 plan rev 8, section 5.3) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`). A shard holds the
``i``-th contiguous replicate block of every fit group, so each carries its share of every
group's cost; the last shard also fits the primary phase. The design is that of
:mod:`tests.studies.inverse_weight_calibration` and its properties module, checked by
``tests/unit/test_inverse_weight_calibration_design.py``. The study has no comparator (no
maintained implementation computes either reading), so no container starts.

Pending. While ``DECLARATION_PENDING`` is set the declared run is refused (a smoke run, which
passes ``--replicates``, is not). It is set until P0
(:mod:`tests.studies.inverse_weight_calibration_pilot`, committed as
``tests/studies/inverse_weight_calibration_p0.json``) has fixed the floor, the L1 interaction,
``sigma_b`` and the L2 interaction, and the design test has recomputed every gated cell's pass
probability at P0's rates.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import inverse_weight_calibration, inverse_weight_calibration_properties

RUN = ShardedRun(
    inverse_weight_calibration,
    inverse_weight_calibration_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    smoke = any(argument.startswith("--replicates") for argument in sys.argv[1:])
    if inverse_weight_calibration.DECLARATION_PENDING and not smoke:
        raise SystemExit(
            f"refused: the declaration is pending: {inverse_weight_calibration.DECLARATION_PENDING}"
        )
    RUN.main(sys.argv[1:])
