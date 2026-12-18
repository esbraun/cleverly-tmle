"""Regenerate ``structural-nested-mean-repeated`` (X165-F10b) under the declared run form.

The stages are in :mod:`tests.studies.structural_nested_mean_repeated_run`: ``pilot`` and
``size`` write ``pilot/sizing.json``, which is committed before the run; then each shard runs
``run --shard i/k`` and one runner runs ``decide --merge D1 ... Dk``.  This entry point is the
same :class:`~tests.canonical.sharded_run.ShardedRun` as those two stages: a declared run
passes ``--output`` (an empty scratch directory outside the repository) and optionally
``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge D1 ... Dk``, and nothing else.

The caller sets ``CLEVERLY_SUPPORT_RECORD`` on every shard, so each fit records its support key
(``SUPPORT_KEYS`` of the study module declares them).  The study has no comparator.
"""

import sys

from tests.studies.structural_nested_mean_repeated_run import RUN

if __name__ == "__main__":
    RUN.main(sys.argv[1:])
