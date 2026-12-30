"""Regenerate learned-regimen-fold-covariance, optionally in replicate shards."""

import sys
from pathlib import Path

from tests.canonical.sharded_run import ShardedRun
from tests.studies import learned_regimen_fold_covariance as study
from tests.studies import learned_regimen_fold_covariance_properties as properties

RUN = ShardedRun(study, properties, Path(__file__).resolve().parent)

if __name__ == "__main__":
    if study.DECLARATION_PENDING and not any(a.startswith("--replicates") for a in sys.argv[1:]):
        raise SystemExit(study.DECLARATION_PENDING)
    RUN.main(sys.argv[1:])
