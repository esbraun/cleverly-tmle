"""The underflow rerun's composite gate refuses each altered manifest (mutation controls).

``tests/studies/continuous_survival_underflow_rerun.py`` installs the rerun's replacement rows
as composites; ``tests/unit/test_method_evidence.py`` holds each committed composite to the plan
through :func:`validate_composite_manifest`.  These controls alter one field of a committed
composite at a time and require the gate to refuse it, so a gate that stopped reading a field
fails here.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from tests.studies import continuous_survival_underflow_rerun as underflow


def _composite(slug: str) -> tuple[dict[str, Any], bytes]:
    from tests.studies.evidence.registry import registered

    record = next(r for r in registered() if r.slug == slug)
    manifest = json.loads((record.artifacts / "manifest.json").read_bytes())
    return manifest, underflow.PLAN_PATH.read_bytes()


@pytest.mark.parametrize("slug", list(underflow.INSTALLED))
def test_each_committed_composite_passes_the_gate(slug: str) -> None:
    manifest, plan_raw = _composite(slug)
    underflow.validate_composite_manifest(manifest, plan_raw)


def _restamp(manifest: dict[str, Any]) -> None:
    manifest["generated_with"] = {"subject": {"numpy": "9.0"}}


def _baseline_artifact(manifest: dict[str, Any]) -> None:
    name = next(
        name
        for name, owner in manifest["composite"]["artifact_attribution"].items()
        if owner == underflow.BASELINE_OWNER
    )
    manifest["sha256"][name] = "6" * 64


def _keys(manifest: dict[str, Any]) -> None:
    manifest["composite"]["replacement"]["keys"] = []


def _receipt(manifest: dict[str, Any]) -> None:
    manifest["composite"]["carried_rows_sha256"] = "7" * 64


def _record(manifest: dict[str, Any]) -> None:
    manifest["composite"]["replacement"]["record"]["sha256"] = "8" * 64


def _silent_producer(section: str) -> Any:
    def mutate(manifest: dict[str, Any]) -> None:
        producer = manifest["composite"]["replacement"]["producers"][section]
        producer["cleverly_worktree_clean"] = False
        producer.pop("worktree_note", None)

    mutate.__name__ = f"_silent_{section}_producer"
    return mutate


def _missing_section(manifest: dict[str, Any]) -> None:
    del manifest["composite"]["replacement"]["producers"]["bootstrap"]


def _carried_table(manifest: dict[str, Any]) -> None:
    owners = manifest["composite"]["artifact_attribution"]
    owners["calibration.csv"] = underflow.ANALYSIS


@pytest.mark.parametrize(
    "mutate",
    [
        _restamp,
        _baseline_artifact,
        _keys,
        _receipt,
        _record,
        *(_silent_producer(section) for section in underflow.SECTIONS),
        _missing_section,
        _carried_table,
    ],
    ids=lambda mutate: mutate.__name__.lstrip("_"),
)
def test_the_composite_gate_refuses_each_mutation(mutate: Any) -> None:
    manifest, plan_raw = _composite(underflow.B1)
    altered = copy.deepcopy(manifest)
    mutate(altered)
    with pytest.raises(ValueError):
        underflow.validate_composite_manifest(altered, plan_raw)


def test_a_moved_carried_row_changes_the_receipt() -> None:
    """The carried-rows digest the evidence test compares moves with one row by 1e-12."""
    entry = json.loads(underflow.PLAN_PATH.read_bytes())["studies"][underflow.VARIANCE]
    from tests.studies.evidence.registry import registered

    record = next(r for r in registered() if r.slug == underflow.VARIANCE)
    rows = underflow.read_row_file(entry["kind"], record.artifacts / entry["row_file"])
    assert (
        underflow.carried_digest(entry["kind"], rows, entry["keys"])
        == (entry["carried_rows_sha256"])
    )
    rows.loc[0, "estimate"] += 1e-12
    assert (
        underflow.carried_digest(entry["kind"], rows, entry["keys"])
        != (entry["carried_rows_sha256"])
    )
