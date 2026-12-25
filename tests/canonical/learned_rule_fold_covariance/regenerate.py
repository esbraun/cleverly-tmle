"""Regenerate ``learned-rule-fold-covariance`` under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else
(:mod:`tests.canonical.sharded_run`). A shard holds the ``i``-th contiguous replicate block of
every setting, so each carries its share of every setting's cost, and the last shard also fits the
primary phase. The study has no comparator, so no container starts.

:data:`~tests.studies.learned_rule_fold_covariance.DECLARATION_PENDING` refuses a declared run
until the pilot has sized the settings and the design review is closed.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import learned_rule_fold_covariance, learned_rule_fold_covariance_properties

RUN = ShardedRun(
    learned_rule_fold_covariance,
    learned_rule_fold_covariance_properties,
    Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    smoke = any(argument.startswith("--replicates") for argument in sys.argv[1:])
    pending = learned_rule_fold_covariance.DECLARATION_PENDING
    if pending and not smoke:
        raise SystemExit(f"refused: the declaration is pending: {pending}")
    RUN.main(sys.argv[1:])
