"""X54 (l) test 7: no estimate's floor falls with the per-estimate floor tables.

``_estimand_floor_snapshot.json`` holds every status of the floor families on a grid of cluster
counts, written by :mod:`tests.unit._estimand_floor_snapshot` on the code before the tables. Each
configuration reruns here on the current code. An estimate reads the status the snapshot
recorded, or moves to ``unmeasured_estimand_plugin`` from an ordinary or measured-estimate
status: the declared moves of an estimate without an entry, or derived after the fit, which read
40 (plan 1.3). A measured estimate (the ATE, a binary fit's arm means, and on the measured
``LTMLE`` designs the always and never means and their contrast) reads exactly what it read.

X151-F1 (the effective cluster count) adds three moves, each to a stricter label and each
admitted only where the current estimate's own reading explains it (:func:`explained_move`):
to ``few_cluster_plugin`` where its effective count rounds below the floor that status reads, or
its dominance condition fails; to ``few_cluster_estimand_plugin`` where the count reaches the
family floor and rounds below the estimate's own floor; to ``no_cluster_variance_plugin`` where
the count is below 3. The snapshot stays the pre-X54 (l) output: re-recording it on the current
code would compare the code with itself (implementation review 1, the ruling on option 2).

The test is PR 1's equivalence, so it runs on PR 1's tables (:func:`pr_one_tables`). The floors
the studies registered after it (``few-cluster-point-estimands``, X54 (l) S-l1) move estimates by
their measurement; ``test_few_cluster_point_estimands_design`` holds those tables to the committed
record.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest

from cleverly import _inference_status
from cleverly._inference_status import (
    FEW_CLUSTER_ESTIMAND_STATUS,
    FEW_DECIDING_UNITS_STATUS,
    MINIMUM_T_REFERENCE_CLUSTERS,
    SEPARATED_SCORE_STATUS,
    UNMEASURED_ESTIMAND_STATUS,
)
from cleverly.inference.cluster import EffectiveClusters, rounded_clusters
from tests.unit import _estimand_floor_snapshot as snapshot

pytestmark = pytest.mark.xdist_group("estimand_floor_snapshot")


@pytest.fixture(scope="module", autouse=True)
def _without_sparse_arm_label() -> Iterator[None]:
    """Set the arm support floors to zero for the whole module, module-scoped fits included.

    The subject here is the cluster floors; the sparse-arm label (X151-F5) would otherwise mask
    the cluster status of a small test fit. ``tests/unit/test_arm_leverage.py`` tests the
    sparse-arm floors, and the ``without_sparse_arm_label`` fixture in ``tests/conftest.py`` does
    the same for one test.
    """
    from cleverly.estimators import _arm_leverage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 0.0)
        patch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)
        yield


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
#: The coefficients whose own deciding units can withhold them.
PROJECTED = ("cate_projection[", "msm_regimen[", "msm[")

#: The tables as PR 1 shipped them: the arm-mean entries of part (k), the contrast floors of the
#: shipped studies, and no magnitude bounds. The cross-fitted ``LTMLE`` floors the X151-F1
#: regeneration re-measured (contrast and arm means both 5) are held to their record by
#: ``test_few_cluster_floor_design`` and ``test_few_cluster_arm_means_ltmle_design``.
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
    "LONGITUDINAL_ESTIMAND_FLOORS": {
        ("ltmle_in_sample", _inference_status.IN_SAMPLE_LTMLE_DESIGN, "contrast_always_never"): 6,
        ("ltmle_in_sample", _inference_status.IN_SAMPLE_LTMLE_DESIGN, "arm_mean_always_never"): 12,
        (
            "ltmle_cross_fitted",
            _inference_status.CROSS_FITTED_LTMLE_DESIGN,
            "contrast_always_never",
        ): 4,
        (
            "ltmle_cross_fitted",
            _inference_status.CROSS_FITTED_LTMLE_DESIGN,
            "arm_mean_always_never",
        ): 9,
    },
    "MEASURED_FOLLOW_SHARES": {},
    "MEASURED_SHIFT_BOUNDS": {},
}


_CURRENT_POINT = dict(_inference_status.POINT_ESTIMAND_FLOORS)
_CURRENT_LOOKUPS = {
    (f, k): _inference_status.estimand_interval_floor(f, k, longitudinal=False)
    for f, k in _CURRENT_POINT
}


def test_unverified_point_floors() -> None:
    changes = {
        ("tmle_fold_evaluated", "learned_rule_contrast_static"): 30,
        ("tmle_fold_evaluated", "learned_rule_mean"): 39,
        ("tmle_fold_evaluated", "regime_contrast"): 8,
        ("tmle_fold_evaluated", "regime_mean"): 20,
        ("tmle_in_sample", "regime_contrast"): 15,
        ("tmle_in_sample", "regime_mean"): 30,
        ("tmle_stacked", "learned_rule_contrast_static"): 39,
        ("tmle_stacked", "regime_contrast"): 9,
        ("tmle_stacked", "regime_mean"): 30,
    }
    measured = _inference_status._MEASURED_POINT_FLOORS
    assert {key: measured[key] for key in changes} == changes
    assert dict(measured) | dict.fromkeys(changes, 40) == _CURRENT_POINT
    for family, kind in changes:
        assert _CURRENT_LOOKUPS[family, kind] == (
            40,
            UNMEASURED_ESTIMAND_STATUS,
            "floor not verified for this version",
        )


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


#: The statuses an estimate may leave for a stricter one its own effective count explains.
COUNT_MOVABLE = frozenset({"influence_curve", FEW_CLUSTER_ESTIMAND_STATUS})
#: The inputs a derived estimate of the snapshot reads; its count is their fewest (X54 (l)).
DERIVED_INPUTS = (
    ("ey1", "ey0"),
    ("ey_regimen[always]", "ey_regimen[never]"),
)


class Reading:
    """What the current fit read for one estimate: its own count, floors and dominance."""

    def __init__(
        self,
        effective: float,
        family_floor: int,
        own_floor: int,
        concentrated: bool,
        deciding: float = math.inf,
    ) -> None:
        self.effective = effective
        self.family_floor = family_floor
        self.own_floor = own_floor
        self.concentrated = concentrated
        #: The clusters that decide a projected coefficient, by its working variance alone.
        self.deciding = deciding


def explained_move(old: str, status: str, reading: Reading | None) -> bool:
    """Whether the estimate's own effective count, or its dominance condition, explains a move.

    Each admitted move goes to a stricter label; no floor value changes. ``few_cluster_plugin``
    reads the family floor, or the estimate's own floor where that is lower;
    ``few_cluster_estimand_plugin`` the estimate's own floor above the family floor.
    """
    if reading is None or old not in COUNT_MOVABLE:
        return False
    rounded = rounded_clusters(reading.effective)
    if status == "no_cluster_variance_plugin":
        return reading.effective < MINIMUM_T_REFERENCE_CLUSTERS
    if status == "few_cluster_plugin":
        floor = min(reading.family_floor, reading.own_floor)
        return rounded < floor or reading.concentrated
    if status == FEW_CLUSTER_ESTIMAND_STATUS:
        return (
            old == "influence_curve"
            and reading.family_floor <= rounded < reading.own_floor
            and not reading.concentrated
        )
    return False


@contextmanager
def _readings() -> Iterator[dict[str, Reading]]:
    """Collect each estimate's own reading from the fits one configuration runs.

    The snapshot module keeps only the status strings, so this wraps its ``_statuses`` to read
    each estimate's effective count and floors, and the dominance property to see which counts
    the status code found concentrated.
    """
    out: dict[str, Reading] = {}
    estimates: dict[str, Any] = {}
    concentrated: list[tuple[float, bool]] = []
    statuses = snapshot._statuses
    dominance = EffectiveClusters.concentrated

    def recorded(result: Any) -> dict[str, str]:
        estimates.update(result.estimates)
        return statuses(result)

    def observed(self: EffectiveClusters) -> bool:
        value = bool(dominance.fget(self))  # type: ignore[attr-defined]
        concentrated.append((float(self.effective), value))
        return value

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(snapshot, "_statuses", recorded)
    monkeypatch.setattr(EffectiveClusters, "concentrated", property(observed))
    try:
        yield out
    finally:
        monkeypatch.undo()
    out.update(_readings_of(estimates, concentrated))


def _readings_of(
    estimates: Mapping[str, Any], concentrated: list[tuple[float, bool]]
) -> dict[str, Reading]:
    floors = _inference_status.CLUSTER_INTERVAL_FLOORS
    out: dict[str, Reading] = {}
    for name, estimate in estimates.items():
        family = estimate.floor_family
        if estimate.effective_clusters is None or family not in floors:
            continue
        effective = float(estimate.effective_clusters)
        out[str(name)] = Reading(
            effective,
            floors[family],
            floors[family] if estimate.estimand_floor is None else estimate.estimand_floor,
            any(value and math.isclose(k, effective) for k, value in concentrated),
            min(
                (
                    float(part.design.deciding_dfs(part.coefficients)[0]) + 1.0
                    for part in estimate.deciding
                ),
                default=math.inf,
            ),
        )
    for inputs in DERIVED_INPUTS:
        read = [out[key] for key in inputs if key in out]
        if len(read) == len(inputs):
            fewest = min(read, key=lambda item: item.effective)
            out["derived ratio"] = out["derived log ratio"] = Reading(
                fewest.effective,
                fewest.family_floor,
                40,
                any(item.concentrated for item in read),
            )
    return out


def _check(
    configuration: str,
    clusters: int,
    before: Mapping[str, str],
    now: Mapping[str, str],
    readings: Mapping[str, Reading],
) -> None:
    measured = MEASURED.get(configuration, frozenset())
    point = not configuration.startswith("ltmle")
    assert set(now) == set(before), (configuration, clusters)
    for name, status in now.items():
        old = before[name]
        where = (configuration, clusters, name, old, status)
        if status == old or explained_move(old, status, readings.get(name)):
            continue
        if name.startswith(PROJECTED) and status == FEW_DECIDING_UNITS_STATUS:
            # Fewer than three clusters decide the coefficient (X319), which withholds the
            # interval whatever the floor says.  No cell of these fits is empty or silent.
            assert readings[name].deciding < MINIMUM_T_REFERENCE_CLUSTERS, where
            continue
        if status == SEPARATED_SCORE_STATUS and old != "influence_curve":
            # The correction step has no finite solution (X337).  The interval was withheld for
            # its clusters already, and the later status names the stronger reason.
            continue
        arm_mean = point and name in POINT_MEASURED
        assert not arm_mean and name not in measured, where
        assert old in MOVABLE and status == UNMEASURED_ESTIMAND_STATUS, where


def test_a_withheld_coefficient_that_enough_clusters_decide_is_not_excused() -> None:
    name = "cate_projection[W1]"
    before, now = {name: FEW_CLUSTER_ESTIMAND_STATUS}, {name: FEW_DECIDING_UNITS_STATUS}
    _check("tmle | projection", 8, before, now, {name: Reading(8.0, 5, 40, False, 2.8)})
    with pytest.raises(AssertionError):
        _check("tmle | projection", 8, before, now, {name: Reading(8.0, 5, 40, False, 6.0)})


@pytest.mark.parametrize("configuration", sorted(RECORDED))
def test_no_floor_falls(configuration: str) -> None:
    entry, counts = _entries()[configuration]
    for clusters in counts:
        before = RECORDED[configuration][str(clusters)]
        with warnings.catch_warnings(), _readings() as readings:
            warnings.simplefilter("ignore")
            try:
                now = entry(clusters)
            except Exception as error:  # a refusal is the reading
                now = {"REFUSED": type(error).__name__}
        if "constant_node_plugin" in now.values() and "constant_node_plugin" not in before.values():
            # Test the original floor decision as well as the independent, stronger
            # outcome check. No unrelated parameter may change when it is removed.
            from cleverly.longitudinal import LTMLE

            with (
                pytest.MonkeyPatch.context() as patch,
                _readings() as raw_readings,
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore")
                patch.setattr(LTMLE, "_check_levels", False)
                raw = entry(clusters)
            _check(configuration, clusters, before, raw, raw_readings)
            assert now.keys() == raw.keys()
            for key, status in now.items():
                if status != raw[key]:
                    assert "treat then continue" in key and status == "constant_node_plugin"
        else:
            _check(configuration, clusters, before, now, readings)


class TestTheCountAdmitsOnlyWhatItExplains:
    """Mutant controls of :func:`explained_move` (implementation review 1, option 2)."""

    def test_a_move_below_the_floor_is_admitted(self) -> None:
        reading = Reading(7.31, family_floor=8, own_floor=8, concentrated=False)
        assert explained_move("influence_curve", "few_cluster_plugin", reading)

    def test_a_move_at_the_floor_fails(self) -> None:
        """K = 7.6 rounds to 8, the floor: the count does not explain the label."""
        reading = Reading(7.6, family_floor=8, own_floor=8, concentrated=False)
        assert not explained_move("influence_curve", "few_cluster_plugin", reading)
        with pytest.raises(AssertionError):
            _check(
                "drtmle_known | strata",
                8,
                {"ate": "influence_curve"},
                {"ate": "few_cluster_plugin"},
                {"ate": reading},
            )

    def test_the_dominance_condition_explains_a_move_at_the_floor(self) -> None:
        reading = Reading(7.6, family_floor=8, own_floor=8, concentrated=True)
        assert explained_move("influence_curve", "few_cluster_plugin", reading)

    def test_a_withhold_needs_a_count_below_three(self) -> None:
        assert explained_move(
            "influence_curve", "no_cluster_variance_plugin", Reading(2.9, 6, 6, False)
        )
        assert not explained_move(
            "influence_curve", "no_cluster_variance_plugin", Reading(3.0, 6, 6, False)
        )

    def test_an_estimand_floor_move_reads_the_own_floor(self) -> None:
        reading = Reading(12.7, family_floor=8, own_floor=15, concentrated=False)
        assert explained_move("influence_curve", FEW_CLUSTER_ESTIMAND_STATUS, reading)
        assert not explained_move(
            "influence_curve", FEW_CLUSTER_ESTIMAND_STATUS, Reading(14.6, 8, 15, False)
        )

    def test_a_lighter_move_is_never_admitted(self) -> None:
        reading = Reading(5.0, family_floor=8, own_floor=8, concentrated=True)
        assert not explained_move("few_cluster_plugin", "influence_curve", reading)
        assert not explained_move("few_cluster_plugin", FEW_CLUSTER_ESTIMAND_STATUS, reading)
        assert not explained_move("influence_curve", "few_cluster_plugin", None)
