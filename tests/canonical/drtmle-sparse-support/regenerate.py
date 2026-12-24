"""X314 provisional sharded runner. Pilot interpretation and design review pending."""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import drtmle_sparse_support, drtmle_sparse_support_properties

RUN = ShardedRun(
    drtmle_sparse_support,
    drtmle_sparse_support_properties,
    Path(__file__).resolve().parent,
)

REVIEWED = False

if __name__ == "__main__":
    if not REVIEWED:
        raise SystemExit("X314 is awaiting pilot interpretation and design review")
    RUN.main(sys.argv[1:])
