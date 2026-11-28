"""Regenerate the ``few-cluster-arm-means-cross-fitted-ltmle`` evidence under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container. Law, fit, ladder, arms, margins, seeds and replicate counts
are those of :mod:`tests.studies.few_cluster_arm_means_ltmle`, :mod:`tests.studies.few_cluster_arm_means_ltmle_properties` and
:mod:`tests.studies.few_cluster_floor`, fixed before any run and recomputed by
``tests/unit/test_few_cluster_arm_means_ltmle_design.py``. The record is not in ``registered()`` until its run is
committed.

**State: declared after the pilot, not yet run.** The pilot
(:mod:`tests.studies.few_cluster_floor_pilot`, on the ``"pilot"`` stream) wrote its tables here,
and the study module holds the declaration: the gates, the floor rule, the R per family, the
predicted reds, the shortfalls, the budget and the red-cell readings, owned by
``X54-estimand-floor``, an item the registration adds to ``docs/roadmap.md``.
"""

from pathlib import Path

from tests.canonical.declared_run import run
from tests.studies import few_cluster_arm_means_ltmle, few_cluster_arm_means_ltmle_properties

if __name__ == "__main__":
    run(
        few_cluster_arm_means_ltmle,
        few_cluster_arm_means_ltmle_properties,
        here=Path(__file__).resolve().parent,
    )
