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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.studies import continuous_survival_underflow_rerun as underflow


#: The last composite the rerun installed (the cross-fitted bootstrap's, retired when the Fix-21
#: rerun regenerated that record), kept so the mutation controls still have a subject.
FIXTURE = Path(__file__).parent / "underflow_fixtures" / "cross-fitted-composite-manifest.json"


def _composite() -> tuple[dict[str, Any], bytes]:
    return json.loads(FIXTURE.read_bytes()), underflow.PLAN_PATH.read_bytes()


def test_the_retired_composite_passes_the_gate() -> None:
    manifest, plan_raw = _composite()
    assert manifest["slug"] == underflow.B2
    underflow.validate_composite_manifest(manifest, plan_raw)


def test_no_committed_record_is_a_composite() -> None:
    """With nothing installed, a composite manifest in a record is a stale or stray one."""
    from tests.studies.evidence.registry import registered

    assert not underflow.INSTALLED
    for record in registered():
        manifest = json.loads((record.artifacts / "manifest.json").read_bytes())
        assert manifest.get("generation_mode") != underflow.MODE, record.slug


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
    manifest, plan_raw = _composite()
    altered = copy.deepcopy(manifest)
    mutate(altered)
    with pytest.raises(ValueError):
        underflow.validate_composite_manifest(altered, plan_raw)


def test_a_moved_carried_row_changes_the_receipt() -> None:
    """The carried-rows digest the evidence test compares moves with one row by 1e-12."""
    entry = json.loads(underflow.PLAN_PATH.read_bytes())["studies"][underflow.B2]
    from tests.studies.evidence.registry import registered

    record = next(r for r in registered() if r.slug == underflow.B2)
    rows = underflow.read_row_file(entry["kind"], record.artifacts / entry["row_file"])
    before = underflow.carried_digest(entry["kind"], rows, entry["keys"])
    rows.loc[0, "estimate"] += 1e-12
    assert underflow.carried_digest(entry["kind"], rows, entry["keys"]) != before


# ------------------------------------------------------------------ the bootstrap leg's keys


def test_the_bootstrap_keys_are_every_fit_the_screen_flagged() -> None:
    """33 b1 and 19 b2 fits; the two fits withheld only for underflow are in, the two
    withheld for the no-cause-2 refusal are out."""
    keys = underflow.BOOTSTRAP_KEYS
    assert sum(which == "b1" for which, _ in keys) == 33
    assert sum(which == "b2" for which, _ in keys) == 19
    assert keys[("b1", 2894)] == keys[("b2", 543)] == underflow.WITHHELD
    assert ("b1", 27) not in keys and ("b2", 171) not in keys
    assert sorted(key for key, tag in keys.items() if tag == underflow.WITHHELD) == [
        ("b1", 2894),
        ("b2", 543),
    ]


def _screen_fits(rows: list[tuple[str, int, int, int, bool]]) -> pd.DataFrame:
    slug = {which: underflow.BOOTSTRAP[which][0] for which in ("b1", "b2")}
    return pd.DataFrame(
        [
            {"study": slug[w], "fit": f, "underflow_refits": u, "other_refusals": o,
             "withheld": h}
            for w, f, u, o, h in rows
        ]
    )  # fmt: skip


SYNTHETIC = [
    ("b1", 0, 0, 0, False),
    ("b1", 1, 2, 0, False),
    ("b1", 2, 0, 3, False),
    ("b1", 3, 0, 0, False),
    ("b1", 4, 7, 0, True),
    ("b1", 5, 0, 0, False),
    ("b2", 0, 1, 0, False),
    ("b2", 1, 1, 0, False),
    ("b2", 2, 0, 0, False),
    ("b2", 3, 0, 0, False),
]


def test_key_selection_and_witnesses_read_the_screen() -> None:
    """A fit with an underflow refit is a key, tagged by the screen's withheld flag; a witness
    is the first fit after a study's first and last key with no underflow and no refusal."""
    fits = _screen_fits(SYNTHETIC)
    assert underflow.bootstrap_keys(fits) == {
        ("b1", 1): underflow.KEPT,
        ("b1", 4): underflow.WITHHELD,
        ("b2", 0): underflow.KEPT,
        ("b2", 1): underflow.KEPT,
    }
    # b1 2 refused another refit, so b1 1's witness is b1 3; b2 1 is a key, so b2 0's is b2 2.
    assert underflow.new_witnesses(fits) == (("b2", 2), ("b2", 2), ("b1", 3), ("b1", 5))


def test_the_committed_witnesses_and_queue() -> None:
    assert underflow.new_witnesses() == (("b2", 86), ("b2", 989), ("b1", 19), ("b1", 3020))
    assert underflow.BOOTSTRAP_WITNESSES[:2] == (("b2", 542), ("b1", 2893))
    queue = underflow.bootstrap_queue(underflow.BOOTSTRAP_KEYS, underflow.BOOTSTRAP_WITNESSES)
    roles = [role for _, _, role in queue]
    assert roles == ["witness"] * 6 + ["replacement"] * 52
    replaced = [which for which, _, role in queue if role == "replacement"]
    assert replaced == ["b2"] * 19 + ["b1"] * 33


def test_a_kept_key_holds_one_row_per_target() -> None:
    from tests.studies import continuous_survival_bootstrap as gated
    from tests.studies import continuous_survival_bootstrap_cross_fitted as cross

    assert {underflow.B1: len(gated.ROWS), underflow.B2: len(cross.ROWS)} == underflow.KEY_ROWS
    assert underflow.KEY_ROWS == {underflow.B1: 12, underflow.B2: 18}


# -------------------------------------------------- the declared controls, on synthetic input


def _refits(count: int = 4) -> list[dict[str, Any]]:
    return [
        {"refit": i, "seed": 100 + i, "index_sha256": f"{i:064x}", "reason": "",
         "bounded": False}
        for i in range(count)
    ]  # fmt: skip


def test_index_identity_misses_any_other_draw() -> None:
    refits = _refits()
    screened = [{k: row[k] for k in ("refit", "seed", "index_sha256")} for row in refits]
    flagged = [{"refit": 2, "seed": 102, "index_sha256": f"{2:064x}"}]
    assert underflow.index_misses(refits, screened, flagged) == []
    for mutate in (
        lambda r: r[1].update(seed=7),
        lambda r: r[3].update(index_sha256="f" * 64),
        lambda r: r.pop(),
    ):
        altered = copy.deepcopy(refits)
        mutate(altered)
        assert underflow.index_misses(altered, screened, flagged)
    # A flagged refit the screen recorded with another seed misses even if the JSON agrees.
    assert underflow.index_misses(refits, screened, [{**flagged[0], "seed": 9}])


def test_refusal_dispositions() -> None:
    refits = _refits(8)
    refits[2]["reason"] = "DataError: The initial survival of 3 units at the arm each received"
    refits[5]["reason"] = "DataError: The targeting walk did not converge"
    stops, memory, report = underflow.refusal_findings(refits, {2}, 2.0)
    assert stops == [] and memory == []
    assert [(r["refit"], r["flagged"]) for r in report] == [(2, True), (5, False)]
    assert report[0]["disposition"] != report[1]["disposition"]

    old = copy.deepcopy(refits)
    old[2]["reason"] = "DataError: The initial survival falls below 1e-250 before the last time"
    assert underflow.refusal_findings(old, {2}, 2.0)[0]
    short = copy.deepcopy(refits)
    short[6]["reason"] = "ContinuousSurvivalMemoryError: the replicate needs more memory"
    assert underflow.refusal_findings(short, {2}, 3.0)[1]
    crossed = copy.deepcopy(refits)
    for row in crossed[:6]:
        row["reason"] = "DataError: has no event of cause 2"
    assert underflow.refusal_findings(crossed, set(), 6.0)[0]
    # The fit's own count of failed refits must be the refusals the capture saw.
    assert underflow.refusal_findings(refits, {2}, 1.0)[0]


def _rows(n: int = 3, **changes: Any) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "estimand": [f"t{i}" for i in range(n)],
            "estimate": [0.1 * (i + 1) for i in range(n)],
            "inference_estimate": [0.1 * (i + 1) for i in range(n)],
            "initial_estimate": [0.1 * i for i in range(n)],
            "std_error": [0.01] * n,
            "ci_lower": [0.0] * n,
            "ci_upper": [0.5] * n,
            "bca_lower": [0.01] * n,
            "bca_upper": [0.49] * n,
            "covered": [1] * n,
            "truth": [0.2] * n,
            "n": [1000] * n,
            "failed_refits": [1.0] * n,
            "jump_bounded_refits": [2.0] * n,
            "wald_lower": [0.02] * n,
        }
    )
    for column, value in changes.items():
        frame.loc[0, column] = value
    return frame


def _witness(reference: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    return underflow.compare_rows(
        reference,
        new,
        underflow.WITNESS_CLOSE,
        underflow.WITNESS_EXACT,
        underflow.WITNESS_REQUIRED,
    )


def test_the_witness_replay_misses_each_compared_column() -> None:
    reference = _rows()
    assert _witness(reference, _rows()) == []
    assert _witness(reference, _rows(estimate=0.1 + 1e-12)) == []
    # The Wald interval moves by design and is not compared.
    assert _witness(reference, _rows(wald_lower=0.3)) == []
    for column in (*underflow.WITNESS_CLOSE, *underflow.WITNESS_EXACT):
        moved = _rows().astype({column: float})
        moved.loc[1, column] = float(moved.loc[1, column]) + 1e-6
        assert _witness(reference, moved), column
    assert _witness(reference, _rows(2))
    assert _witness(reference.drop(columns="ci_upper"), _rows())


def test_the_point_fit_control_misses_a_moved_point_fit() -> None:
    entry = {"role": "replacement", "failure": "", "stops": [], "memory": [],
             "misses": [], "rows": _rows().to_dict(orient="records")}  # fmt: skip
    reference = _rows(std_error=0.5, ci_lower=0.1)
    assert underflow.check_entry("b1/1", entry, reference) == []
    for column in underflow.POINT_COLUMNS:
        moved = _rows().astype({column: float})
        moved.loc[2, column] = float(moved.loc[2, column]) * (1 + 1e-6) + 1e-6
        assert underflow.check_entry("b1/1", entry, moved), column
    assert underflow.check_entry("b1/1", {**entry, "failure": "DataError: withheld"}, reference)
    assert underflow.check_entry("b1/1", {**entry, "memory": ["refit 3"]}, reference)
    assert underflow.check_entry("b1/1", {**entry, "stops": ["refit 2: the old refusal"]},
                                 reference)  # fmt: skip


def test_a_witness_entry_stops_on_drift() -> None:
    reference = _rows()
    moved = _rows(std_error=0.02)
    entry = {"role": "witness", "failure": "", "stops": [], "memory": [],
             "misses": _witness(reference, moved), "rows": moved.to_dict(orient="records")}  # fmt: skip
    assert entry["misses"] and underflow.check_entry("b1/19", entry, reference)
    clean = {**entry, "misses": [], "rows": reference.to_dict(orient="records")}
    assert underflow.check_entry("b1/19", clean, reference) == []
    # A witness entry whose recorded misses hide a drift still stops.
    assert underflow.check_entry("b1/19", {**entry, "misses": []}, reference)


def test_the_readings_correction_falls_back_where_its_assumption_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows().assign(jump_bounded_refits=2.0).to_dict(orient="records")
    kept = {"role": "replacement", "tag": underflow.KEPT, "flagged_bounded": 1, "rows": rows}
    assert underflow.readings_mode({"b1/1": kept}) == ("corrected", [])
    mode, misses = underflow.readings_mode({"b1/1": {**kept, "flagged_bounded": 3}})
    assert mode == "carried" and misses
    # #986's rows are read from the history, which a shallow checkout lacks.
    old = 4.0
    monkeypatch.setattr(
        underflow, "_rows_986", lambda which, replicate: _rows().assign(jump_bounded_refits=old)
    )
    same = _rows().assign(jump_bounded_refits=old).to_dict(orient="records")
    withheld = {"role": "replacement", "tag": underflow.WITHHELD, "flagged_bounded": 0,
                "rows": same}  # fmt: skip
    assert underflow.readings_mode({"b1/2894": withheld}) == ("corrected", [])
    moved = _rows().assign(jump_bounded_refits=old + 1).to_dict(orient="records")
    assert underflow.readings_mode({"b1/2894": {**withheld, "rows": moved}})[0] == "carried"


# --------------------------------------------------------------- the replace path for kept keys


def _replicates(replicates: list[int], targets: int = 2, value: float = 0.0) -> pd.DataFrame:
    from tests.studies.evidence.schema import REPLICATE_COLUMNS

    rows = [
        {"implementation": "x", "scenario": "c", "replicate": r, "n": 10,
         "estimand": f"t{t}", "truth": 0.5, "estimate": value + r, "inference_estimate": value + r,
         "std_error": 0.1, "ci_lower": 0.0, "ci_upper": 1.0, "inference_scale": "identity",
         "covered": 1, "initial_estimate": 0.4}
        for r in replicates
        for t in range(targets)
    ]  # fmt: skip
    return pd.DataFrame(rows).loc[:, list(REPLICATE_COLUMNS)]


def _failures(replicates: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"scenarios": ["c"] * len(replicates), "replicates": replicates,
                         "message": ["lost"] * len(replicates)})  # fmt: skip


def test_the_replace_path_swaps_a_kept_fits_rows_and_drops_a_withheld_fits_failure() -> None:
    committed = _replicates([0, 1, 2])
    recorded = _failures([3, 4])
    added = [("c", 1, _replicates([1], value=0.25)), ("c", 3, _replicates([3], value=0.5))]
    rows, left, paths = underflow.splice_primary(committed, recorded, added, key_rows=2)
    assert paths == {("c", 1): underflow.KEPT, ("c", 3): underflow.WITHHELD}
    assert left is not None and left["replicates"].tolist() == [4]
    assert rows["replicate"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert rows.loc[rows["replicate"] == 1, "estimate"].tolist() == [1.25, 1.25]
    assert rows.loc[rows["replicate"] == 0, "estimate"].tolist() == [0.0, 0.0]
    # The last failure gone leaves none.
    _, none_left, _ = underflow.splice_primary(
        committed, _failures([3]), [("c", 3, _replicates([3]))], key_rows=2
    )
    assert none_left is None


def test_the_replace_path_refuses_what_is_neither_kept_nor_withheld() -> None:
    committed = _replicates([0, 1, 2])
    for recorded, added, key_rows in (
        # a kept fit where the study has no replace path
        (None, [("c", 1, _replicates([1]))], None),
        # a kept fit with other than the declared count of rows
        (None, [("c", 1, _replicates([1]))], 3),
        # a refit with another count of rows
        (None, [("c", 1, _replicates([1], targets=3))], 2),
        # a key with both committed rows and a recorded failure
        (_failures([1]), [("c", 1, _replicates([1]))], 2),
        # a key with neither
        (None, [("c", 7, _replicates([7]))], 2),
    ):
        with pytest.raises(RuntimeError):
            underflow.splice_primary(committed, recorded, added, key_rows)


def test_the_readings_correction_moves_only_the_jump_bounded_columns() -> None:
    committed = pd.DataFrame(
        {"scenario": ["c"], "fits": [4], "mean_steps": [3.0], "mean_seconds": [100.0],
         "mean_jump_bounded_refits": [1.0], "fits_with_jump_bounded_refits": [2]}
    )  # fmt: skip
    kept = pd.DataFrame(
        {"scenario": ["c", "c", "c"], "replicate": [1, 1, 2],
         "jump_bounded_refits": [2.0, 2.0, 1.0], "seconds": [9.0, 9.0, 9.0]}
    )  # fmt: skip
    # Fit 1 had 1 bounded refit before (2 - 1); fit 2 had none (1 - 1) and now has one.
    out = underflow.correct_readings(committed, kept, {("c", 1): 1, ("c", 2): 1})
    assert out["mean_jump_bounded_refits"].tolist() == [1.5]
    assert out["fits_with_jump_bounded_refits"].tolist() == [3]
    assert out.drop(columns=list(underflow.JUMP_COLUMNS)).equals(
        committed.drop(columns=list(underflow.JUMP_COLUMNS))
    )
    assert underflow.correct_readings(committed, kept, None).equals(committed)
    with pytest.raises(RuntimeError):
        underflow.correct_readings(committed, kept, {("c", 1): 3, ("c", 2): 0})


def test_the_install_check_tolerates_rounding_and_fails_a_real_change(tmp_path: Any) -> None:
    """In a Clopper-Pearson table a float cell 1e-16 away agrees; 1e-9 away, or any change to a
    non-float cell, misses."""
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    committed = tmp_path / "old" / "performance-tests.csv"
    rebuilt = tmp_path / "new" / "performance-tests.csv"
    committed.write_text("name,count,value,zero\nx,3198,0.9522759198944548,0.0\n")

    def check(text: str) -> tuple[bool, float]:
        rebuilt.write_text(text)
        return underflow.rebuilt_departure(committed, rebuilt, "csv")

    assert check(committed.read_text()) == (True, 0.0)
    agree, largest = check("name,count,value,zero\nx,3198,0.9522759198944547,1e-16\n")
    assert agree and 0 < largest < 1e-12
    for text in (
        "name,count,value,zero\nx,3198,0.9522759208944548,0.0\n",  # 1e-9 in one cell
        "name,count,value,zero\ny,3198,0.9522759198944548,0.0\n",  # a name
        "name,count,value,zero\nx,3199,0.9522759198944548,0.0\n",  # an integer
        "name,count,value,zero\nx,3198,nan,0.0\n",
        "name,count,value,zero\nx,3198,0.9522759198944548,1e-14\n",  # above the floor
        "name,count,value\nx,3198,0.9522759198944548\n",
    ):
        assert not check(text)[0], text


@pytest.mark.parametrize("name", ["summary.csv", "targeting-readings.csv", "replicates.parquet"])
def test_every_other_rebuilt_artifact_stays_byte_exact(tmp_path: Any, name: str) -> None:
    """One ulp in a rebuilt table outside the Clopper-Pearson tables misses."""
    from tests.studies.evidence.manifest import write_csv, write_rows

    assert name not in underflow.ROUNDING_TABLES
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    committed, rebuilt = tmp_path / "old" / name, tmp_path / "new" / name
    value = 0.9522759198944548
    form = "rows" if name.endswith(".parquet") else "csv"
    write = write_rows if form == "rows" else write_csv
    write(pd.DataFrame({"name": ["x"], "value": [value]}), committed)
    write(pd.DataFrame({"name": ["x"], "value": [value]}), rebuilt)
    assert underflow.rebuilt_departure(committed, rebuilt, form)[0]
    write(pd.DataFrame({"name": ["x"], "value": [float(np.nextafter(value, 1.0))]}), rebuilt)
    assert not underflow.rebuilt_departure(committed, rebuilt, form)[0]


def test_a_bootstrap_key_must_take_the_path_of_its_tag() -> None:
    """On the composites a withheld key holds rows and would take the kept path: refused."""
    keys = {("b1", 1): underflow.KEPT, ("b1", 2): underflow.WITHHELD}
    cell = underflow.BOOTSTRAP["b1"][1]
    right = {(cell, 1): underflow.KEPT, (cell, 2): underflow.WITHHELD}
    underflow.check_tags(underflow.B1, right, keys)
    with pytest.raises(RuntimeError):
        underflow.check_tags(underflow.B1, {**right, (cell, 2): underflow.KEPT}, keys)
    with pytest.raises(RuntimeError):
        underflow.check_tags(underflow.B1, {(cell, 3): underflow.KEPT}, keys)
    # A study with no screen tags has nothing to check.
    underflow.check_tags(underflow.VARIANCE, {("v3_half_n", 4272): underflow.WITHHELD})
