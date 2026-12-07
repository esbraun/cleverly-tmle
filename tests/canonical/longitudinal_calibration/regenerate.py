"""Regenerate ``longitudinal-calibration`` (X131 plan-C rev 4, section 6) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`, :mod:`tests.canonical.declared_run`). A shard holds the
``i``-th contiguous replicate block of every cell, so each carries its share of every law's
cost; the last shard also fits the primary phase. The design is that of
:mod:`tests.studies.longitudinal_calibration` and its properties module, checked by
``tests/unit/test_longitudinal_calibration_design.py``. The study has no comparator, so no
container starts.

Pending. While ``DECLARATION_PENDING`` is set the declared run is refused (a smoke run, which
passes ``--replicates``, is not). It is empty: pilot P0
(:mod:`tests.studies.longitudinal_calibration_pilot`, ``longitudinal_calibration_p0.json``) fixed
the power laws' sizes on Fix-21's windowed fits, and the study design review and the post-window
design check (cleverly-beta-plans ``rows/X131/study-C-review.md``, ``study-C-window-check.md``)
are remediated.

Scope. The global (censored PIT on the paths, Wald on unit or cluster sums) and per-step (the
residual regressed on the full observed history, unit sums read one-sided) readings of
:func:`cleverly.survival.diagnostics.censored_pit` and
:func:`cleverly.survival.diagnostics.local_calibration` on the clocks of ``longitudinal`` and
``continuous_longitudinal`` fits at ``n = 2000`` (4,000 for CF5d, 8,000 for CF5c and the L1
cells). The cells, their laws, counts and gates are the
study module's table; the red-cell readings are its docstring's, declared before any run.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import longitudinal_calibration, longitudinal_calibration_properties

RUN = ShardedRun(
    longitudinal_calibration,
    longitudinal_calibration_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    smoke = any(argument.startswith("--replicates") for argument in sys.argv[1:])
    if longitudinal_calibration.DECLARATION_PENDING and not smoke:
        raise SystemExit(
            f"refused: the declaration is pending: {longitudinal_calibration.DECLARATION_PENDING}"
        )
    RUN.main(sys.argv[1:])
