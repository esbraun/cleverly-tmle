"""X54 (l) test 7: no estimate's floor falls with the per-estimate floor tables.

``_estimand_floor_snapshot.json`` holds every status of the floor families on a grid of cluster
counts, written by :mod:`tests.unit._estimand_floor_snapshot` on the code before the tables. Each
configuration reruns here on the current code. An estimate reads the status the snapshot
recorded, or moves to ``unmeasured_estimand_plugin`` from an ordinary or measured-estimate
status: the declared moves of an estimate without an entry, or derived after the fit, which read
40 (plan 1.3). A measured estimate (the ATE, a binary fit's arm means, and on the measured
``LTMLE`` designs the always and never means and their contrast) reads exactly what it read.

The test is PR 1's equivalence, so it runs on PR 1's tables (:func:`pr_one_tables`). The floors
the studies registered after it (``few-cluster-point-estimands``, X54 (l) S-l1) move estimates by
their measurement; ``test_few_cluster_point_estimands_design`` holds those tables to the committed
record.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import pytest

from cleverly import _inference_status
from cleverly._inference_status import (
    FEW_CLUSTER_ESTIMAND_STATUS,
    UNMEASURED_ESTIMAND_STATUS,
)
from tests.unit import _estimand_floor_snapshot as snapshot

pytestmark = pytest.mark.xdist_group("estimand_floor_snapshot")

RECORDED: dict[str, dict[str, dict[str, str]]] = json.loads(
    snapshot.SNAPSHOT.read_text(encoding="utf-8")
)
#: The statuses an estimate may leave for the unmeasured one.
MOVABLE = frozenset({"influence_curve", FEW_CLUSTER_ESTIMAND_STATUS})
#: The estimates whose kind has an entry on each configuration's design.
MEASURED: dict[str, frozenset[str]] = {
    "ltmle_in_sample | one node": frozenset(
        {"ey_regimen[always]", "ey_regimen[never]", "ate_regimen[always vs never]"}
    ),
    "ltmle_cross_fitted | two nodes censored rule": frozenset(
        {"ey_regimen[always]", "ey_regimen[never]", "ate_regimen[always vs never]"}
    ),
    "ltmle_cross_fitted | two nodes censored stochastic": frozenset(
        {"ey_regimen[always]", "ey_regimen[never]", "ate_regimen[always vs never]"}
    ),
}
POINT_MEASURED = frozenset({"ate", "ey0", "ey1"})

#: The tables as PR 1 shipped them: the arm-mean entries of part (k), the contrast floors of the
#: shipped studies, and no magnitude bounds.
PR_ONE_TABLES: dict[str, Any] = {
    "CLUSTER_INTERVAL_FLOORS": {
        "tmle_in_sample": 6,
        "tmle_stacked": 6,
        "tmle_fold_evaluated": 8,
        "drtmle_cross_fitted_known_mechanism": 8,
        "ltmle_in_sample": 6,
        "ltmle_cross_fitted": 4,
    },
    "POINT_ESTIMAND_FLOORS": {
        ("tmle_in_sample", "arm_mean"): 10,
        ("tmle_stacked", "arm_mean"): 10,
        ("tmle_fold_evaluated", "arm_mean"): 8,
        ("drtmle_cross_fitted_known_mechanism", "arm_mean"): 15,
    },
    "MEASURED_FOLLOW_SHARES": {},
    "MEASURED_SHIFT_BOUNDS": {},
}


@pytest.fixture(autouse=True)
def pr_one_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every configuration reads PR 1's tables, wherever a module holds them."""
    from types import MappingProxyType

    from cleverly.estimators import _estimand_kinds

    for name, table in PR_ONE_TABLES.items():
        monkeypatch.setattr(_inference_status, name, MappingProxyType(table))
    monkeypatch.setattr(
        _estimand_kinds,
        "MEASURED_SHIFT_BOUNDS",
        MappingProxyType(PR_ONE_TABLES["MEASURED_SHIFT_BOUNDS"]),
    )


def _entries() -> dict[str, tuple[Any, tuple[int, ...]]]:
    out: dict[str, tuple[Any, tuple[int, ...]]] = {}
    for name, entry in snapshot._point_entries().items():
        out[name] = (entry, snapshot.POINT_COUNTS)
    for name, entry in snapshot._ltmle_entries().items():
        out[name] = (entry, snapshot.LTMLE_COUNTS)
    return out


def test_the_snapshot_covers_every_configuration() -> None:
    assert set(RECORDED) == set(_entries())


@pytest.mark.parametrize("configuration", sorted(RECORDED))
def test_no_floor_falls(configuration: str) -> None:
    entry, counts = _entries()[configuration]
    measured = MEASURED.get(configuration, frozenset())
    point = not configuration.startswith("ltmle")
    for clusters in counts:
        before = RECORDED[configuration][str(clusters)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                now = entry(clusters)
            except Exception as error:  # a refusal is the reading
                now = {"REFUSED": type(error).__name__}
        assert set(now) == set(before), (configuration, clusters)
        for name, status in now.items():
            old = before[name]
            where = (configuration, clusters, name, old, status)
            if status == old:
                continue
            arm_mean = point and name in POINT_MEASURED
            assert not arm_mean and name not in measured, where
            assert old in MOVABLE and status == UNMEASURED_ESTIMAND_STATUS, where
