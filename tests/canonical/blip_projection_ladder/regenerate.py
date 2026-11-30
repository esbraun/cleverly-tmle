"""Regenerate ``blip-projection-ladder`` (X99, plan 5.3) under the declared run form.

The flags are ``blip-projection``'s (:mod:`tests.canonical.sharded_run`): ``--output``,
``--jobs``, ``--fresh``, ``--shard i/k`` and ``--merge``.  The primary is L-1000 (1,000 fits of
law N at n = 1,000) and fits in the last shard; the property cell is L-2000.  The record is
``reporting``: it states no verdict, and nothing moves after a reading is seen.
"""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import blip_projection_ladder, blip_projection_ladder_properties

RUN = ShardedRun(
    blip_projection_ladder, blip_projection_ladder_properties, Path(__file__).resolve().parent
)

if __name__ == "__main__":
    from tests.studies.blip_projection import require_study_extra

    require_study_extra()
    RUN.main(sys.argv[1:])
