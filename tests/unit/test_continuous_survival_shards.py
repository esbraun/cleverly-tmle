"""The sharded declared runs of three continuous-time survival records: shards and their merge.

``continuous-time-survival``, ``continuous-survival-bootstrap`` and
``continuous-survival-bootstrap-cross-fitted`` split by replicate through
:mod:`tests.canonical.primary_shards`.  The fits are replaced by cheap stand-ins that are a
function of the key alone, as a real fit is through its seed, so the tests run the shard, merge
and publication code at a smoke count in the fast tier.  The stand-ins write a fixed wall time,
so an unsharded and a merged run publish the same bytes.

``continuous-time-survival`` spends most of its run in its property and reported cells, which
its shards split too (:func:`tests.studies.continuous_survival_properties.fit_shard`).  A smoke
run skips the property phase, so the last tests run that phase's shard and merge directly, at a
small budget per cell.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.canonical import primary_shards
from tests.canonical.continuous_survival import regenerate as survival_run
from tests.canonical.continuous_survival_bootstrap import regenerate as bootstrap_run
from tests.canonical.continuous_survival_bootstrap_cross_fitted import (
    regenerate as cross_fitted_run,
)
from tests.studies import continuous_survival as survival
from tests.studies import continuous_survival_bootstrap as bootstrap
from tests.studies import continuous_survival_bootstrap_cross_fitted as cross_fitted
from tests.studies import continuous_survival_law as law
from tests.studies import continuous_survival_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.seeds import replicate_seed, stream_seed

REPLICATES = 12
#: The replicate whose stand-in fit raises a recordable error, so the merge joins a failure record.
FAILED = 1
#: ``name -> (runner, its regenerate module, the shard count each declared run is split into)``.
RECORDS: dict[str, tuple[ModuleType, ModuleType, int]] = {
    "continuous_survival": (survival, survival_run, 2),
    "continuous_survival_bootstrap": (bootstrap, bootstrap_run, 10),
    "continuous_survival_bootstrap_cross_fitted": (cross_fitted, cross_fitted_run, 8),
}
#: The property budget per cell of the direct property-phase tests.
BUDGET = 5
#: The robustness cell and replicate whose stand-in property fit raises a recordable error.
FAILED_PROPERTY = (next(iter(properties.ROBUSTNESS_CELLS)), 1)


def _draw(key: tuple[str, int, int]) -> None:
    del key


def _extra(column: str, rng: np.random.Generator, estimate: float) -> float:
    """A stand-in value of one of a runner's extra columns, consistent with its row."""
    if column.startswith("early") and column.endswith("_estimate"):
        index = int(column.removeprefix("early").split("_", 1)[0])
        return float(law.TRUTH[law.EARLY[index]] + rng.normal(0.0, 0.02))
    if column.endswith("_std_error"):
        return 0.02
    if column.endswith("_covered"):
        return float(rng.integers(0, 2))
    if column.endswith("_lower"):
        return estimate - 1.96 * 0.02
    if column.endswith("_upper"):
        return estimate + 1.96 * 0.02
    if column in ("seconds", "converged"):
        return 1.0
    if column == "steps":
        return 3.0
    return 0.0


def _replicate(name: str, key: tuple[str, int, int], drawn: None) -> list[dict[str, Any]]:
    """A stand-in for one fit of ``name``'s runner, seeded by its key: every column it writes."""
    del drawn
    study = RECORDS[name][0]
    scenario, replicate, n = key
    if replicate == FAILED:
        raise np.linalg.LinAlgError("a singular stand-in design")
    rng = np.random.default_rng(replicate_seed(study.STUDY, scenario, replicate))
    rows = []
    for estimand in study.ESTIMANDS[scenario]:
        truth = float(law.TRUTH[estimand])
        estimate = truth + float(rng.normal(0.0, 0.02))
        low, high = estimate - 1.96 * 0.02, estimate + 1.96 * 0.02
        row: dict[str, Any] = {
            "implementation": study.STUDY.implementation,
            "scenario": scenario,
            "replicate": replicate,
            "n": n,
            "estimand": estimand,
            "truth": truth,
            "estimate": estimate,
            "inference_estimate": estimate,
            "std_error": 0.02,
            "ci_lower": low,
            "ci_upper": high,
            "inference_scale": "identity",
            "covered": int(low <= truth <= high),
            "initial_estimate": estimate + 0.01,
        }
        row.update({column: _extra(column, rng, estimate) for column in study.EXTRA_COLUMNS})
        rows.append(row)
    return rows


@pytest.fixture
def scratch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """The shared driver's scratch under ``tmp_path``."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    return tmp_path


def _smoke(run: ModuleType, output: Path, *flags: str) -> None:
    run.RUN.main(
        [
            "--replicates",
            str(REPLICATES),
            "--output",
            str(output),
            "--jobs",
            "2",
            "--allow-failures",
            *flags,
        ]
    )


def _published(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


@pytest.mark.parametrize("name", sorted(RECORDS))
def test_the_shards_cover_the_declared_keys_once(name: str) -> None:
    study, run, total = RECORDS[name]
    keys = study.shard_keys(study.PRIMARY_REPLICATES)
    assert len(keys) == len(set(keys)) == len(study.STUDY.scenarios) * study.PRIMARY_REPLICATES
    shards = [study.shard_keys(study.PRIMARY_REPLICATES, (i, total)) for i in range(1, total + 1)]
    joined = [key for shard in shards for key in shard]
    assert len(joined) == len(set(joined))
    assert set(joined) == set(keys)
    for cell in study.STUDY.scenarios:
        counts = [sum(c == cell for c, _ in shard) for shard in shards]
        assert max(counts) - min(counts) <= 1
    assert run.RUN.study is study
    with pytest.raises(ValueError, match=f"shard {total + 1}/{total}"):
        study.shard_keys(10, (total + 1, total))


def test_the_property_shards_cover_every_property_and_reported_key_once() -> None:
    every = properties.shard_checkpoints(None)
    families = len(properties.ROBUSTNESS_CELLS) * properties.ROBUSTNESS_REPLICATES
    calibration = len(properties.CALIBRATION_LABELS) * properties.CALIBRATION_REPLICATES
    reported = sum(count for _, _, count in properties.REPORTED_CELLS.values())
    assert len(every) == len(set(every)) == families + calibration + reported
    for total in (2, 3):
        shards = [properties.shard_checkpoints((i, total)) for i in range(1, total + 1)]
        joined = [path for shard in shards for path in shard]
        assert len(joined) == len(set(joined))
        assert set(joined) == set(every)
        assert max(map(len, shards)) - min(map(len, shards)) <= len(properties.REPORTED_CELLS) + 4
    # A declared shard's checkpoints are its primary keys' and its property keys'; a smoke
    # shard's are its primary keys' alone.
    replicates = survival.PRIMARY_REPLICATES
    declared = [
        survival_run.RUN.checkpoint_files(replicates, (i, 2), properties=True) for i in (1, 2)
    ]
    whole = survival_run.RUN.checkpoint_files(replicates, None, properties=True)
    assert sorted(path for shard in declared for path in shard) == sorted(whole)
    assert len(whole) == len(every) + replicates
    smoke = survival_run.RUN.checkpoint_files(replicates, (1, 2))
    assert len(smoke) == math.ceil(replicates / 2)
    assert not bootstrap_run.RUN.sharded_properties
    assert not cross_fitted_run.RUN.sharded_properties


@pytest.mark.parametrize("name", sorted(RECORDS))
def test_a_merged_run_is_byte_identical_to_an_unsharded_one(
    name: str,
    scratch: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study, run, _ = RECORDS[name]
    monkeypatch.setattr(study, "_replicate", functools.partial(_replicate, name))
    monkeypatch.setattr(study, "_draw", _draw)
    single, merged = scratch / "single", scratch / "merged"
    shards = [scratch / "shard-1", scratch / "shard-2"]
    _smoke(run, single)
    for index, shard in enumerate(shards, start=1):
        _smoke(run, shard, "--shard", f"{index}/2")
    record = json.loads((shards[1] / primary_shards.SHARD_FILE).read_text(encoding="utf-8"))
    cells = len(study.STUDY.scenarios)
    assert record["complete"] and record["keys"] == cells * REPLICATES // 2
    assert (shards[1] / primary_shards.SHARD_FAILURES).exists()  # replicate 1 raised
    assert not (shards[0] / primary_shards.SHARD_FAILURES).exists()
    capsys.readouterr()
    _smoke(run, merged, "--merge", *map(str, shards))
    assert f"reusing {cells * REPLICATES} checkpointed replicates" in capsys.readouterr().out
    one, joined = _published(single), _published(merged)
    assert set(one) == set(joined)
    differing = [name for name in one if name != "manifest.json" and one[name] != joined[name]]
    assert differing == []
    single_manifest = json.loads(one["manifest.json"])
    merged_manifest = json.loads(joined["manifest.json"])
    recorded = merged_manifest["generated_with"].pop("shards")
    assert merged_manifest == single_manifest
    assert [entry["shard"] for entry in recorded] == ["1/2", "2/2"]


# ------------------------------------------------------- the property phase of a split run


def _property_draw(key: tuple[str, str, int, int]) -> None:
    del key


def _property_fit(key: tuple[str, str, int, int], frame: None) -> list[dict[str, Any]]:
    """A stand-in for one property fit, seeded by its key, in the row a real fit writes."""
    del frame
    family, label, replicate, requested = key
    if family == properties.ROBUSTNESS and (label, replicate) == FAILED_PROPERTY:
        raise np.linalg.LinAlgError("a singular stand-in property design")
    rng = np.random.default_rng(
        stream_seed(properties.STUDY, "property_sample", family, label, replicate)
    )
    if family == properties.ROBUSTNESS:
        cell, role = label, properties.ROBUSTNESS_CELLS[label][1]
        truth, n = law.TRUTH[properties.TREATED_C1], properties.ROBUSTNESS_N
    else:
        cell, role = f"{label}__correctly_specified", "positive"
        truth, n = law.TRUTH[properties.RD], properties.CALIBRATION_N
    estimate = truth + float(rng.normal(0.0, 0.02))
    return [
        {
            "property": family,
            "cell": cell,
            "role": role,
            "replicate": replicate,
            "n": n,
            "requested_replicates": requested,
            "failed_replicates": 0,
            "truth": truth,
            "estimate": estimate,
            "std_error": 0.02,
            "covered": int(abs(estimate - truth) <= 1.96 * 0.02),
            "rejected": int(abs(estimate) > 1.96 * 0.02),
        }
    ]


def _reported_fit(key: tuple[str, int], drawn: None) -> list[dict[str, Any]]:
    """A stand-in for one reported fit, seeded by its key."""
    del drawn
    cell, replicate = key
    rng = np.random.default_rng(properties.reported_seed(cell, replicate))
    rows = []
    for name, truth in law.TRUTH.items():
        estimate = truth + float(rng.normal(0.0, 0.02))
        rows.append(
            {
                "scenario": cell,
                "replicate": replicate,
                "n": properties.REPORTED_CELLS[cell][1],
                "estimand": name,
                "truth": truth,
                "estimate": estimate,
                "std_error": 0.02,
                "covered": float(abs(estimate - truth) <= 1.96 * 0.02),
                "failure": "",
            }
        )
    return rows


@pytest.fixture
def budgeted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-in property and reported fits, and a declared run capped at :data:`BUDGET`."""
    keys, reported_keys = properties._keys, properties._reported_keys
    monkeypatch.setattr(properties, "_fit_key", _property_fit)
    monkeypatch.setattr(properties, "_draw", _property_draw)
    monkeypatch.setattr(properties, "_reported_key", _reported_fit)
    monkeypatch.setattr(
        properties, "_keys", lambda budget: keys(BUDGET if budget is None else budget)
    )
    monkeypatch.setattr(
        properties,
        "_reported_keys",
        lambda budget: reported_keys(BUDGET if budget is None else budget),
    )


def _property_phase(
    root: Path,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame | None]:
    """The driver's property phase under the checkpoint root ``root``, and its failure records."""
    with (
        replication.checkpoints(root),
        replication.recording(
            properties.STUDY.implementation, witness=properties.PROPERTY_WITNESS
        ) as recorded,
    ):
        rows, extras = properties.generate_property_artifacts(n_jobs=2)
    return rows, extras, recorded.failures


def test_merged_property_shards_give_the_unsplit_property_rows(
    budgeted: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = survival_run.RUN
    roots = [tmp_path / "shard-1", tmp_path / "shard-2"]
    for index, root in enumerate(roots, start=1):
        with replication.checkpoints(root):
            run._property_shard((index, 2), 2)
        held = run.properties.shard_checkpoints((index, 2))
        assert held and all((root / path).exists() for path in held)
        other = run.properties.shard_checkpoints((3 - index, 2))
        assert not any((root / path).exists() for path in other)
    merged = tmp_path / "merged"
    for index, root in enumerate(roots, start=1):
        for path in run.properties.shard_checkpoints((index, 2)):
            (merged / path).parent.mkdir(parents=True, exist_ok=True)
            (merged / path).write_bytes((root / path).read_bytes())
    capsys.readouterr()
    rows, extras, failures = _property_phase(merged)
    out = capsys.readouterr().out
    families = (len(properties.ROBUSTNESS_CELLS) + len(properties.CALIBRATION_LABELS)) * BUDGET
    reported = len(properties.REPORTED_CELLS) * BUDGET
    assert f"/properties: reusing {families} checkpointed replicates" in out
    assert f"/reported: reusing {reported} checkpointed replicates" in out
    single_rows, single_extras, single_failures = _property_phase(tmp_path / "single")
    pd.testing.assert_frame_equal(rows, single_rows)
    # The failed key's record lives in its checkpoint, so the merge publishes it as one run does.
    assert failures is not None and single_failures is not None
    assert len(single_failures) > 0
    pd.testing.assert_frame_equal(failures, single_failures)
    assert set(extras) == set(single_extras) == set(properties.STUDY.property_artifacts)
    for name, frame in extras.items():
        pd.testing.assert_frame_equal(frame, single_extras[name])
    assert len(single_rows) > families


def test_declared_shards_merge_only_with_every_property_checkpoint(
    budgeted: None, scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Declared shards fit their property and reported keys, and the merge refuses a gap."""
    run = survival_run.RUN
    monkeypatch.setattr(primary_shards.PrimaryShards, "_guard", staticmethod(lambda smoke: None))
    monkeypatch.setattr(survival, "PRIMARY_REPLICATES", REPLICATES)
    monkeypatch.setattr(
        survival, "_replicate", functools.partial(_replicate, "continuous_survival")
    )
    monkeypatch.setattr(survival, "_draw", _draw)
    shards = [scratch / "shard-1", scratch / "shard-2"]
    for index, shard in enumerate(shards, start=1):
        run.main(["--output", str(shard), "--jobs", "2", "--shard", f"{index}/2"])
        record = json.loads((shard / primary_shards.SHARD_FILE).read_text(encoding="utf-8"))
        assert record["declared"] and record["complete"]
        assert record["keys"] == len(run.checkpoint_files(REPLICATES, (index, 2), properties=True))
    key = run.run_key(REPLICATES, survival.PRIMARY_N)
    assert run.merge_refusals(shards, key, REPLICATES, declared=True) == []
    reported = [
        path
        for path in run.properties.shard_checkpoints((2, 2))
        if properties.REPORTED_LABEL in path.parts
    ]
    assert reported
    (shards[1] / primary_shards.SHARD_CHECKPOINTS / reported[0]).unlink()
    refused = run.merge_refusals(shards, key, REPLICATES, declared=True)
    assert refused == [f"shard 2/2 in {shards[1]} misses the checkpoint {reported[0]}"]
