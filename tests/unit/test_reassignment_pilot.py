"""The reassignment pilot's committed record.

The pilot separated P-mis from the valid pipelines before the registered study ran; the
registry rows now cite the registered study
(``tests/unit/test_learner_assessment_reassignment_run.py``). These tests recompute every gate
from the committed per-sample rows and check that the library rebuilds the committed samples.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from cleverly.validation._interpretation import (
    fit_configuration,
)
from tests.studies import reassignment_pilot as pilot


@pytest.fixture(scope="module")
def recorded() -> dict[str, list[dict[str, Any]]]:
    return pilot.samples()


def test_the_artifact_matches_its_manifest() -> None:
    manifest = json.loads(pilot.MANIFEST.read_text(encoding="utf-8"))
    assert manifest["pilot_commit"] == pilot.PILOT_COMMIT
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((pilot.ARTIFACT / name).read_bytes()).hexdigest() == digest
    assert set(manifest["source_sha256"]) == {f"pilot/{arm}.jsonl" for arm in pilot.ARMS} | {
        "pilot/gates.json"
    }


def test_every_arm_holds_its_declared_samples(recorded: dict[str, list[dict[str, Any]]]) -> None:
    assert set(recorded) == set(pilot.ARMS)
    for arm, rows in recorded.items():
        law, n, pipeline = pilot.ARMS[arm]
        assert [row["index"] for row in rows] == list(range(len(rows))), arm
        assert {(row["law"], row["n"], row["pipeline"]) for row in rows} == {(law, n, pipeline)}
        assert all(row["status"] == "ok" for row in rows), arm


def test_the_gates_recompute_from_the_rows(recorded: dict[str, list[dict[str, Any]]]) -> None:
    record = json.loads(pilot.GATES.read_text(encoding="utf-8"))
    committed = {**record["gates"], **record["controls"], "S6": record["S6"]}
    recomputed = pilot.gates(recorded)
    assert set(recomputed) <= set(committed)
    for name, gate in recomputed.items():
        for key, value in gate.items():
            if key == "any_fails":
                continue
            assert committed[name][key] == pytest.approx(value, rel=1e-9), (name, key)


def test_a_moved_row_moves_its_gate(recorded: dict[str, list[dict[str, Any]]]) -> None:
    # Deliberate-mutation control: push three P-ok2 bias intervals above the band and the
    # witness gate's cap of two is exceeded.
    rows = {arm: [dict(row) for row in values] for arm, values in recorded.items()}
    for row in rows["C-P-ok2"][:3]:
        row["bias_lower"], row["bias_upper"] = 0.5, 0.9
    assert not pilot.gates(rows)["G2"]["passed"]


@pytest.mark.parametrize("arm", ["B-P-mis", "L2s-P-qg"])
def test_the_recorded_event_counts_redraw(
    arm: str, recorded: dict[str, list[dict[str, Any]]]
) -> None:
    law, n, _ = pilot.ARMS[arm]
    for row in recorded[arm][:2]:
        assert pilot.min_event_count(law, n, row["sample_seed"]) == row["min_event_count"]


@pytest.mark.parametrize("pipeline", ["P-mis", "P-ins"])
def test_a_real_fit_records_the_cells_configuration(pipeline: str) -> None:
    # The pilot predates the sparse-arm label. Keep the declared scope frozen
    # and check the status of each current fit against its effective arm count.
    from cleverly.estimators._arm_leverage import sparse_arm_floor
    from tests.studies import _learner_assessment_laws as laws
    from tests.studies import learner_assessment_reassignment as study

    arm = {"P-mis": "C-P-mis", "P-ins": "C-P-ins"}[pipeline]
    claimed = pilot.cells()[arm].configuration
    frame = laws.draw_law("L1", 400, 7)
    result = study.fit("L1", pipeline, frame, 7)
    actual = fit_configuration(result, "ate")
    assert claimed.inference == "influence_curve"
    leverage = result["ate"].leverage
    assert leverage is not None
    sparse = leverage.label_count < sparse_arm_floor(study.PIPELINES[pipeline].cross_fit)
    assert sparse == (pipeline == "P-ins")
    assert actual.inference == ("sparse_arm_plugin" if sparse else claimed.inference)
    for axis in (
        "method",
        "estimand_kind",
        "outcome_family",
        "treatment_kind",
        "cross_fitting",
        "known_mechanism",
        "arms",
        "nodes",
        "targeting",
        "in_sample_adaptive",
    ):
        assert getattr(actual, axis) == getattr(claimed, axis), axis
    assert actual.covariates_per_row * actual.n == pytest.approx(claimed.covariates_per_row * 1000)


@pytest.mark.parametrize("witness", json.loads(pilot.WITNESSES.read_text()), ids=lambda w: w["arm"])
def test_the_library_rebuilds_a_committed_pilot_sample(witness: dict[str, Any]) -> None:
    # Review 2, R4: the pilot ran its own implementation. On the same sample and seeds, the
    # library's selection, reference effect, truth and readings must give the committed numbers.
    from sklearn.linear_model import LogisticRegression

    from cleverly.validation import FrozenReassignment
    from cleverly.validation._readings import EquivalenceBands, band_readings
    from cleverly.validation._reassignment import (
        _reference_learner,
        default_library,
        reference_means,
        select_propensity,
        unit_means,
    )
    from tests.studies import _learner_assessment_laws as laws

    binary = witness["law"] == "L2"
    seed = witness["sample_seed"] % (2**31 - 1)
    frame = laws.draw_law(witness["law"], witness["n"], witness["sample_seed"], slope=0.5)
    x = frame[list(laws.COVARIATES)].to_numpy(float)
    arm = frame["A"].to_numpy(float).astype(int)
    y = frame["Y"].to_numpy(float)
    bounds = tuple(witness["g_bounds"])
    e, selection = select_propensity(
        x,
        arm,
        default_library(seed),
        LogisticRegression(max_iter=2000),
        folds=10,
        seed=seed,
        bounds=bounds,
    )
    committed = witness["selection"]["log_loss"]
    assert selection.chosen == witness["selection"]["chosen"]
    assert dict(zip(selection.names, selection.log_loss, strict=True)) == pytest.approx(
        committed, rel=1e-3
    )
    p0, p1, _, _ = reference_means(
        x,
        arm,
        y,
        e,
        learner=_reference_learner(None, binary, seed),
        folds=10,
        seed=seed,
        binary=binary,
    )
    assert (p0, p1) == pytest.approx(
        (witness["reference"]["p0"], witness["reference"]["p1"]), rel=1e-3
    )
    frozen = FrozenReassignment(
        propensity=e,
        selection=selection,
        reference_effect=(p0, p1) if binary else p1 - p0,
        unit_means=unit_means(arm, y, p0, p1, binary=binary),
        data=None,
        binary=binary,
        null=False,
    )
    assert frozen.truth("ate") == pytest.approx(witness["psi_n"], rel=1e-3)
    readings = band_readings(
        witness["psi"],
        witness["se"],
        witness["psi_n"],
        EquivalenceBands(),
        withheld_variance=witness["U"],
        jitter_variance=witness["J"],
        jitter_seed=0,
    )
    shown = {reading.name: [reading.estimate, reading.lower, reading.upper] for reading in readings}
    for name in ("bias", "se_ratio"):
        assert shown[name] == pytest.approx(witness["readings"][name], rel=1e-9), name
    if witness["J"] == 0.0:  # coverage with no jitter is a plain count, so it matches too
        assert shown["coverage"] == pytest.approx(witness["readings"]["coverage"], rel=1e-9)
