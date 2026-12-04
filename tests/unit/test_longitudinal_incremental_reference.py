"""The R ``npcausal`` comparator inputs of ``longitudinal-incremental`` (X135), before any R run.

The reference-only run hands R the record's re-drawn sample and the subject's fold assignment.
These tests check that the refit behind the assignment is the committed fit, that the input
holds what ``run_study.R`` reads, and that each declared mutation changes only what it names.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from tests.studies import canonical_longitudinal_incremental as study

pytestmark = pytest.mark.xdist_group("longitudinal_incremental_reference")


def test_the_fold_assignment_is_the_committed_fit_s() -> None:
    scenario = "ipsi_folds_2"
    frame, truth = study.draw_scenario(scenario, study.PRIMARY_N, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.fit(frame, scenario)
    rows = pd.DataFrame(study.result_rows(result, truth, scenario, 0)).set_index("estimand")
    committed = pd.read_parquet(study.STUDY.artifacts / "replicates.parquet")
    committed = committed.loc[
        (committed["implementation"] == study.STUDY.implementation)
        & (committed["scenario"] == scenario)
        & (committed["replicate"] == 0)
    ].set_index("estimand")
    for column in ("estimate", "std_error"):
        np.testing.assert_allclose(
            rows[column], committed.loc[rows.index, column], rtol=0.0, atol=1e-12
        )
    np.testing.assert_array_equal(
        np.asarray(result.folds.assignment), study.fold_assignment(scenario, study.PRIMARY_N)
    )


def _small() -> tuple[pd.DataFrame, np.ndarray]:
    frame, _ = study.draw_from_seed("ipsi_folds_5", 400, 7)
    return frame, np.arange(len(frame)) % 5


def test_the_input_holds_what_the_runner_reads() -> None:
    frame, folds = _small()
    sample = study.reference_columns(frame, folds, "none")
    assert list(sample.columns) == ["fold", *study.SAMPLE_COLUMNS, "design__mutation"]
    np.testing.assert_array_equal(sample["fold"], folds)
    np.testing.assert_array_equal(
        sample.loc[:, list(study.SAMPLE_COLUMNS)].to_numpy(dtype=float),
        frame.loc[:, list(study.SAMPLE_COLUMNS)].to_numpy(dtype=float),
    )
    assert all(sample[c].dtype == np.int8 for c in study.SAMPLE_COLUMNS[:-1])
    assert set(sample["design__mutation"]) == {0}


def test_each_mutation_changes_only_what_it_names() -> None:
    frame, folds = _small()
    honest = study.reference_columns(frame, folds, "none")
    moved = study.reference_columns(frame, folds, "moved_folds")
    assert (moved["fold"] != honest["fold"]).all()
    pd.testing.assert_frame_equal(
        moved.drop(columns=["fold", "design__mutation"]),
        honest.drop(columns=["fold", "design__mutation"]),
    )
    swapped = study.reference_columns(frame, folds, "swapped_history")
    np.testing.assert_array_equal(swapped["L2"], honest["L3"])
    np.testing.assert_array_equal(swapped["L3"], honest["L2"])
    np.testing.assert_array_equal(swapped["fold"], honest["fold"])
    assert set(moved["design__mutation"]) == {1}
    assert set(swapped["design__mutation"]) == {2}


def test_an_undeclared_mutation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(study.MUTATION_ENV, "drop_folds")
    with pytest.raises(ValueError, match="not a declared mutation"):
        study.mutation()


def test_the_record_pairs_every_estimand_under_g1() -> None:
    record = study.STUDY
    assert record.reference == "npcausal"
    assert not hasattr(study, "COMPARATOR_DECLARATION")
    assert record.reference_replicates == dict.fromkeys(study.FOLDS, study.PRIMARY_REPLICATES)
    assert record.reference_scenarios == dict.fromkeys(study.FOLDS, study.ESTIMANDS)
    cells = {(cell.gate, cell.scenario, cell.estimand) for cell in study.PARITY.cells}
    assert cells == {("G1", s, name) for s in study.FOLDS for name in study.ESTIMANDS}
    assert study.REFERENCE_ENVIRONMENT == {study.MUTATION_ENV: "none"}
