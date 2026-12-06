"""The targeted reruns of the slope cells a grown calibration family moves (X132 Parts B, C).

Each stage's plan must name the keys its specs select today, an installed composite must
validate, and the replay rule must free exactly the moved cells' flag fields.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from tests.studies.evidence import family_regen as regen


STAGED = [(stage, slug) for stage, s in sorted(regen.STAGES.items()) for slug in sorted(s.specs)]
SPECS_B = regen.STAGES["B"].specs


def _plan(stage: str) -> dict[str, Any]:
    if not regen.STAGES[stage].plan_path.exists():
        pytest.skip(f"no stage {stage} targeted family regeneration is planned")
    return regen.STAGES[stage].read_plan()


@pytest.mark.parametrize(("stage", "slug"), STAGED)
def test_the_plan_names_the_keys_the_specs_select(stage: str, slug: str) -> None:
    entry = _plan(stage)["studies"][slug]
    spec = regen.STAGES[stage].specs[slug]
    assert entry["selection"]["keys_sha256"] == regen.keys_digest(regen.selected_keys(spec))
    assert entry["witnesses"]["keys_sha256"] == regen.keys_digest(regen.witness_keys(spec))
    assert entry["printed"] == {"recomputed": list(spec.recomputed), "moving": list(spec.moving)}
    assert set(spec.moving) <= set(spec.recomputed)


@pytest.mark.parametrize(("stage", "slug"), STAGED)
def test_a_study_is_its_plan_baseline_or_its_validated_composite(stage: str, slug: str) -> None:
    """A composite validates; a stage not yet installed still finds its baseline's bytes. A
    later complete rerun names another producer, and then no targeted sidecar may outlive it."""
    entry = _plan(stage)["studies"][slug]
    spec = regen.STAGES[stage].specs[slug]
    manifest_bytes = (spec.path / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("generation_mode") == regen.MODE:
        assert regen.validate(slug) == []
        if stage not in regen._composites(manifest):
            assert regen.digest(manifest_bytes) == entry["baseline"]["manifest_sha256"], (
                f"{slug} changed after the stage {stage} plan without its regeneration"
            )
        return
    assert not (spec.path / "family_regen").exists(), (
        f"{slug} was rerun in full: delete its stale family_regen/ directory"
    )
    if manifest["generated_with"] == entry["baseline"]["generated_with"]:
        assert regen.digest(manifest_bytes) == entry["baseline"]["manifest_sha256"], (
            f"{slug} changed after the plan without its targeted regeneration"
        )


def _entry(spec: regen.Spec, key: regen.Key, committed: pd.DataFrame) -> dict[str, Any]:
    cells = regen.key_cells(spec, key)
    indexed = committed.set_index(["property", "cell", "replicate"])
    rows = [
        {"property": p, "cell": c, "replicate": r, **indexed.loc[(p, c, r)].to_dict()}
        for p, c, r in cells
    ]
    return {"key": key, "rows": rows, "sample": {}, "seconds": 0.0}


def test_the_replay_frees_only_the_moved_cells_flags() -> None:
    spec = SPECS_B["learner-assessment-longitudinal"]
    committed = regen._committed_rows(spec)
    key = next(k for k in regen.selected_keys(spec) if k[0] == "history" and k[1] == "P-gdrop")
    clean = _entry(spec, key, committed)
    assert regen.replay_misses(spec, [clean], committed, selected=True) == ([], [])

    moved = _entry(spec, key, committed)
    row = next(r for r in moved["rows"] if r["cell"] == "P-gdrop__slope")
    row["rejected"], row["covered"] = 1 - row["rejected"], 1 - row["covered"]
    row["estimate"] = float(row["rejected"])
    misses, flips = regen.replay_misses(spec, [moved], committed, selected=True)
    assert misses == [] and len(flips) == 1
    # The same flip is a miss on a witness, and on a cell the rerun does not move.
    assert regen.replay_misses(spec, [moved], committed, selected=False)[0]
    history = _entry(spec, key, committed)
    row = next(r for r in history["rows"] if r["cell"] == "P-gdrop__history")
    row["rejected"] = 1 - row["rejected"]
    assert regen.replay_misses(spec, [history], committed, selected=True)[0]
    drifted = _entry(spec, key, committed)
    drifted["rows"][0]["std_error"] = float(drifted["rows"][0]["std_error"]) + 1e-6
    assert regen.replay_misses(spec, [drifted], committed, selected=True)[0]


def test_the_splice_moves_only_the_moved_cells() -> None:
    spec = SPECS_B["learner-assessment-longitudinal"]
    committed = regen._committed_rows(spec)
    key = next(k for k in regen.selected_keys(spec) if k[0] == "slope" and k[1] == "P-overfit")
    entry = _entry(spec, key, committed)
    for row in entry["rows"]:
        row["rejected"], row["covered"] = 1 - row["rejected"], 1 - row["covered"]
    spliced = regen.splice(spec, committed, [entry])
    changed = (spliced["rejected"] != committed["rejected"]).sum()
    assert changed == len(entry["rows"]) == 2
    assert regen.carried_digest(spec, spliced) == regen.carried_digest(spec, committed)


def test_the_old_family_replay_catches_a_flag_the_old_rule_did_not_set() -> None:
    spec = SPECS_B["learner-assessment-longitudinal"]
    committed = regen._committed_rows(spec)
    key = next(k for k in regen.selected_keys(spec) if k[0] == "slope" and k[1] == "P-ok-SL")
    entry = _entry(spec, key, committed)
    flag = bool(entry["rows"][0]["rejected"])
    # A reading whose only slope is far from 1 flags at every family; one at 1 never does.
    slope = 50.0 if not flag else 1.0
    entry["sample"] = {
        "calibration": {
            "slopes": {"regression[t=1]": slope},
            "ses": {"regression[t=1]": 1.0},
            "family": 3,
            "critical": 0.0,
            "regression_flagged": False,
            "mechanism_flagged": False,
        }
    }
    misses = regen.old_family_misses(spec, [entry], committed)
    assert len(misses) == 1 and misses[0]["committed"] is flag
