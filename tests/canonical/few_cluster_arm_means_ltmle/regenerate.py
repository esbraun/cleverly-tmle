"""Regenerate the ``few-cluster-arm-means-cross-fitted-ltmle`` evidence under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container. Law, fit, ladder, arms, margins, seeds and replicate counts
are those of :mod:`tests.studies.few_cluster_arm_means_ltmle`, :mod:`tests.studies.few_cluster_arm_means_ltmle_properties` and
:mod:`tests.studies.few_cluster_floor`, fixed before any run and recomputed by
``tests/unit/test_few_cluster_arm_means_ltmle_design.py``. The record is in ``registered()``.

**State: registered.** The declared run is committed here, and the floor it reads ships as
the cross-fitted ``arm_mean_always_never`` entry of ``LONGITUDINAL_ESTIMAND_FLOORS``. The pilot
(:mod:`tests.studies.few_cluster_floor_pilot`, on the ``"pilot"`` stream) wrote its tables here,
and the study module holds the declaration: the gates, the floor rule, the R, the predicted reds,
the shortfalls, the budget and the red-cell readings, owned by ``X54-estimand-floor``.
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
