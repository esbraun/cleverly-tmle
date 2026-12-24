"""The R ``txshift`` comparator of ``two-phase-tmle`` (X7 study S3): inputs, mirror and verdict.

:func:`~tests.studies.two_phase_txshift_reference.mirror` is ``txshift`` 0.4.0's augmented TMLE in
NumPy, reading only the columns R reads.  The tests hold it to the committed subject rows within
the declared agreement before any R run, show why the runner reads the first loop pass, check
that each declared mutation reaches its smoke reading, and, once the comparator rows are
committed, hold every paired draw to the declared agreement (the pairing's failing verdict).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from tests.studies import _two_phase_tmle_law as law
from tests.studies import two_phase_tmle as study
from tests.studies import two_phase_txshift_reference as reference
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import replicate_seed

pytestmark = pytest.mark.xdist_group("two_phase_txshift_reference")

ARTIFACTS = ROOT / "tests" / "canonical" / "two_phase_tmle"
RUNNER = ROOT / "tests" / "canonical" / "txshift" / "run_txshift.R"
LABELS = tuple(study.label(arm, reference.FAMILY) for arm in reference.ARMS)
#: Replicates the agreement tests read; 6 is a declared-route draw that takes a second loop pass.
REPLICATES = (0, 2, 6, 9)
SECOND_PASS = 6
SWAP = {"g__down": "g__up", "g__up": "g__down"}


@pytest.fixture(scope="module")
def committed() -> pd.DataFrame:
    rows = pd.read_parquet(ARTIFACTS / "replicates.parquet")
    subject = (rows["scenario"] == reference.FAMILY) & (
        rows["implementation"] == study.STUDY.implementation
    )
    return rows.loc[subject].set_index(["replicate", "estimand"])


def _frame(replicate: int) -> pd.DataFrame:
    return study.reference_sample(reference.FAMILY, study.PRIMARY_N, replicate).frame


def _reading(committed: pd.DataFrame, replicate: int, mutation: str) -> list[tuple[float, float]]:
    """``(|difference| / SE, SE ratio)`` of the mirror under ``mutation``, per arm."""
    frame = _frame(replicate)
    if mutation == "reversed_ratio":
        frame = frame.rename(columns=SWAP)
    out = []
    for arm, label in zip(reference.ARMS, LABELS, strict=True):
        fitted = reference.mirror(
            frame, arm.removeprefix("augmented_"), reference.MUTATIONS[mutation]
        )
        row = committed.loc[(replicate, label)]
        out.append(
            (
                abs(fitted.psi - row["estimate"]) / row["std_error"],
                fitted.std_error / row["std_error"],
            )
        )
    return out


@pytest.mark.parametrize("replicate", REPLICATES)
def test_the_first_txshift_pass_agrees_with_the_committed_rows(committed, replicate):
    low, high = reference.SE_RATIO_BAND
    for standardized, ratio in _reading(committed, replicate, "none"):
        assert standardized <= reference.AGREEMENT_BOUND
        assert low <= ratio <= high


def test_a_second_loop_pass_moves_the_estimate_by_the_rescale_defect(committed):
    """Why the runner reads ``.iter_res[1, ]``: txshift's second pass rescales Q* by its range."""
    fitted = reference.mirror(_frame(SECOND_PASS), "declared")
    row = committed.loc[(SECOND_PASS, study.label("augmented_declared", reference.FAMILY))]
    assert fitted.passes == 2
    assert abs(fitted.psi - row["estimate"]) / row["std_error"] <= reference.AGREEMENT_BOUND
    assert abs(fitted.final_psi - row["estimate"]) / row["std_error"] > 0.3


def test_the_runner_reads_the_first_pass_at_a_runnable_max_iter():
    """``max_iter`` 0 or 1 errors in txshift 0.4.0 (a zero-row table, or pass ``max_iter + 1``)."""
    source = RUNNER.read_text()
    code = "\n".join(line.split("#", 1)[0] for line in source.splitlines())
    calls = re.findall(r"max_iter\s*=\s*(\d+)", code)
    assert calls and all(int(value) >= 2 for value in calls)
    assert ".iter_res$psi[[1]]" in source and ".iter_res$var[[1]]" in source


def test_the_parametric_sampling_fit_is_the_subjects_pi_n():
    """The harness's nuisance error of ``pi_n`` (RMS and ratio range against the law's ``pi``)."""
    harness = pd.read_csv(ARTIFACTS / study.HARNESS_ARTIFACT)
    # The rerun of 0.2.12 wrote a blank row for each txshift fit beside the subject's.
    blank = harness["pi_min"].isna()
    assert harness.loc[blank, list(study.HARNESS_COLUMNS)].isna().all(axis=None)
    harness = harness.loc[~blank]
    harness = harness.loc[harness["scenario"] == reference.FAMILY].set_index(
        ["replicate", "estimand"]
    )
    label = study.label("augmented_parametric", reference.FAMILY)
    for replicate in REPLICATES:
        frame = _frame(replicate)
        truth = law.draw(
            reference.FAMILY,
            study.PRIMARY_N,
            replicate_seed(study.STUDY, reference.FAMILY, replicate),
        )["pi"].to_numpy()
        fitted = frame["pi__parametric"].to_numpy()
        row = harness.loc[(replicate, label)]
        assert np.sqrt(np.mean((fitted - truth) ** 2)) == pytest.approx(row["pi_rmse"], rel=1e-9)
        assert (fitted / truth).min() == pytest.approx(row["pi_ratio_min"], rel=1e-9)
        assert (fitted / truth).max() == pytest.approx(row["pi_ratio_max"], rel=1e-9)
        np.testing.assert_allclose(
            frame["pi__declared"],
            np.clip(truth, reference.lower_bound(study.PRIMARY_N), reference.UPPER_BOUND),
        )


def test_the_harness_holds_no_comparator_row():
    row = {"scenario": reference.FAMILY, "replicate": 0, "estimand": "psi"}
    harness = dict.fromkeys(study.HARNESS_COLUMNS, 0.5)
    rows = pd.DataFrame(
        [
            {**row, "implementation": study.STUDY.implementation, **harness},
            {**row, "implementation": study.STUDY.reference},
        ]
    )
    written = study.extra_artifacts(rows)[study.HARNESS_ARTIFACT]
    assert written["pi_min"].tolist() == [0.5]


def test_the_density_columns_clear_the_floor_and_keep_every_ratio():
    frame = _frame(0)
    selected = frame["C"].to_numpy() == 1.0
    rows = frame.loc[selected]
    assert rows["g__no"].min() == pytest.approx(1.0)
    assert frame.loc[~selected, ["g__down", "g__no", "g__up", "g__upup"]].isna().all().all()
    mean = law.shift_dose_mean(rows["W2"], rows["W3"])
    exact = np.exp(-0.5 * (rows["A"] - law.DELTA - mean) ** 2 + 0.5 * (rows["A"] - mean) ** 2)
    np.testing.assert_allclose(rows["g__down"] / rows["g__no"], exact, rtol=1e-10)


def test_the_basis_spans_the_subjects_phase_one_learner():
    frame = _frame(0)
    rows = frame.loc[frame["C"] == 1.0]
    target = np.random.default_rng(0).normal(size=len(rows))
    subject = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(
        rows[list(reference.PHASE_ONE)].to_numpy(), target
    )
    basis = np.column_stack([np.ones(len(rows)), rows.filter(regex="^V__").to_numpy()])
    coefficients, *_ = np.linalg.lstsq(basis, target, rcond=None)
    np.testing.assert_allclose(
        basis @ coefficients,
        subject.predict(rows[list(reference.PHASE_ONE)].to_numpy()),
        atol=1e-9,
    )
    assert np.linalg.matrix_rank(basis) == basis.shape[1]


def test_each_mutation_reaches_its_smoke_reading(committed):
    low, high = reference.SE_RATIO_BAND
    for replicate in REPLICATES[:2]:
        share = float(_frame(replicate)["C"].mean())
        for standardized, _ in _reading(committed, replicate, "complete_case"):
            assert standardized >= 5.0
        for _, ratio in _reading(committed, replicate, "no_augmentation"):
            assert ratio * np.sqrt(share) >= 1.3
    reversed_cells = [_reading(committed, replicate, "reversed_ratio") for replicate in range(20)]
    for arm in range(len(reference.ARMS)):
        assert any(
            cell[arm][0] > reference.AGREEMENT_BOUND or not low <= cell[arm][1] <= high
            for cell in reversed_cells
        )


def test_the_reversed_ratio_mutation_swaps_the_shifted_densities(monkeypatch):
    plain = _frame(0)
    monkeypatch.setenv(reference.MUTATION_ENV, "reversed_ratio")
    swapped = _frame(0)
    assert swapped["design__mutation"].eq(reference.REVERSED_RATIO).all()
    np.testing.assert_array_equal(swapped["g__up"], plain["g__down"])
    np.testing.assert_array_equal(swapped["g__down"], plain["g__up"])


def test_the_mutation_code_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(reference.MUTATION_ENV, raising=False)
    assert reference.mutation() == 0
    monkeypatch.setenv(reference.MUTATION_ENV, "no_augmentation")
    assert _frame(0)["design__mutation"].eq(2).all()
    monkeypatch.setenv(reference.MUTATION_ENV, "nonsense")
    with pytest.raises(ValueError, match="expected one of"):
        reference.mutation()


def test_a_subject_left_at_its_plug_in_would_fail_the_agreement(committed):
    """The per-draw agreement witnesses targeting, though neither side publishes a plug-in.

    The committed ``txshift`` estimate (its first pass) moves off its untargeted plug-in by more than the agreement bound on some pinned draw,
    so a subject that skipped its targeting step would fail
    ``test_every_paired_draw_meets_the_declared_agreement`` there.
    ``tests/unit/test_method_evidence.py`` names this test in ``AGREEMENT_TARGETING_WITNESSES``.
    """
    rows = pd.read_parquet(ARTIFACTS / "replicates.parquet")
    r_rows = rows.loc[rows["implementation"] == "txshift"].set_index(["replicate", "estimand"])
    moves = []
    for replicate in REPLICATES:
        frame = _frame(replicate)
        for arm, label in zip(reference.ARMS, LABELS, strict=True):
            route = arm.removeprefix("augmented_")
            txshift = float(r_rows.loc[(replicate, label), "estimate"])
            scale = float(committed.loc[(replicate, label), "std_error"])
            moves.append(abs(txshift - reference.plug_in(frame, route)) / scale)
    assert max(moves) > 1.5 * reference.AGREEMENT_BOUND, moves


def test_the_page_quotes_the_committed_agreement():
    """The hand-written agreement table on the study page matches :func:`agreement`."""
    page = (
        ROOT / "docs" / "technical-reference" / "method-evidence" / "two-phase-tmle.md"
    ).read_text(encoding="utf-8")
    rows = pd.read_parquet(ARTIFACTS / "replicates.parquet")
    table = reference.agreement(rows, study.STUDY.implementation).set_index("estimand")
    for arm, label in zip(reference.ARMS, LABELS, strict=True):
        cell = table.loc[label]
        quoted = (
            f"| `{arm}` | {int(cell['paired']):,} | {cell['largest_standardized']:.2f} | "
            f"{cell['ratio_min']:.3f} to {cell['ratio_max']:.3f} |"
        )
        assert quoted in page, quoted


def test_only_the_shift_family_is_paired():
    with pytest.raises(KeyError, match="pairs 'shift' only"):
        study.reference_sample("case_cohort", study.PRIMARY_N, 0)
    assert study.STUDY.reference_scenarios == {"shift": LABELS}


def test_every_paired_draw_meets_the_declared_agreement():
    """The pairing's failing verdict, on the committed rows.

    Strict on purpose: every one of the 1,200 draws must pair. The two sides fit GLMs on the same
    rows, so a recorded txshift failure is a defect to diagnose, not a draw the record's failure
    bound of 0.01 should absorb.
    """
    rows = pd.read_parquet(ARTIFACTS / "replicates.parquet")
    table = reference.agreement(rows, study.STUDY.implementation)
    assert set(table["estimand"]) == set(LABELS)
    low, high = reference.SE_RATIO_BAND
    assert (table["paired"] == study.PRIMARY_REPLICATES).all()
    assert (table["largest_standardized"] <= reference.AGREEMENT_BOUND).all()
    assert ((table["ratio_min"] >= low) & (table["ratio_max"] <= high)).all()
