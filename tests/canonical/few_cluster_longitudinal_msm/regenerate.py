"""Regenerate the ``few-cluster-longitudinal-msm`` evidence under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container. Laws, fits, ladders, arms, margins,
seeds and replicate counts are those of :mod:`tests.studies.few_cluster_longitudinal_msm` and
:mod:`tests.studies.clustered_panel_laws`, fixed before any run.

The declared run fits the primary (the slope of a five-term identity-link working model, cross-fitted
``LTMLE`` with declared mechanisms, on two binary nodes with censoring at 10 clusters, 8,000 draws). The property record
is a moments record (``record_kind="moments"``): its per-draw rows cannot be committed, so the run
reuses the committed summary, looks, moments and audit rows, which the study's own sharded run and
combine write (``tests/studies/few_cluster_longitudinal_looks.py`` and
``few_cluster_longitudinal_record.py``). ``tests/unit/test_few_cluster_longitudinal_committed_record.py``
holds that record to its moments and its floors to the package tables.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import (
    few_cluster_longitudinal_msm,
    few_cluster_longitudinal_msm_properties,
)

if __name__ == "__main__":
    run(
        few_cluster_longitudinal_msm,
        few_cluster_longitudinal_msm_properties,
        here=Path(__file__).resolve().parent,
    )
