"""Regenerate the ``few-cluster-point-estimands`` evidence under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container. Laws, fits, ladders, arms,
margins, seeds and replicate counts are those of :mod:`tests.studies.few_cluster_point_estimands`,
:mod:`tests.studies.few_cluster_point_estimands_properties` and :mod:`tests.studies.few_cluster_floor`,
fixed before any run and recomputed by ``tests/unit/test_few_cluster_point_estimands_design.py``.

The declared run fits the primary (stacked TMLE with an estimated mechanism, the ATT, on
``unequal_share`` at 10 clusters, 3,000 draws). The property record is a moments record
(``record_kind="moments"``, X54 (l) plan 5.7): about a billion per-draw arm rows cannot be
committed, so the run reuses the committed summary, moments, audit block and accounting, which
the module's own sharded run writes (``python -m tests.studies.few_cluster_point_estimands
--stream property --shard I --shards 96`` on each shard, then ``--combine``; the X54 (l)
property brief in the plans repository). ``tests/unit/test_few_cluster_point_estimands_record.py``
holds that record to its moments and its floors to the package tables.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import few_cluster_point_estimands, few_cluster_point_estimands_properties

if __name__ == "__main__":
    run(
        few_cluster_point_estimands,
        few_cluster_point_estimands_properties,
        here=Path(__file__).resolve().parent,
    )
