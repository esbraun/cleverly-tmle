"""The R ``medoutcon`` comparator of ``mediation-static`` (X135), before any R run.

The reference-only run hands R each primary replicate as drawn and fits ``medoutcon`` with
learners matched to the subject's truth cell.  R cannot run in the cloud, so these tests check
what the R side transcribes (the laws, the contrasts, the quadrature), that the matched ``u``
feature is the supplement's Lemma-1 regression, that the input holds what the runner reads, that
each mutation changes only what it names, and that the NumPy mirror of ``medoutcon`` is close to
the committed subject on a replicate.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.polynomial.hermite_e import hermegauss

from tests.studies import _mediation_static_law as law
from tests.studies import mediation_static as study
from tests.studies import mediation_static_reference as reference
from tests.studies.evidence.registry import ROOT

pytestmark = pytest.mark.xdist_group("mediation_static_reference")

CANONICAL = ROOT / "tests" / "canonical" / "medoutcon"
LEARNERS = (CANONICAL / "medoutcon_learners.R").read_text(encoding="utf-8")
RUNNER = (CANONICAL / "medoutcon_runner.R").read_text(encoding="utf-8")


def _r_law(name: str) -> dict[str, tuple[float, ...]]:
    block = re.search(rf"\n  {name} = list\((.*?)has_z = (TRUE|FALSE)", LEARNERS, re.S)
    assert block is not None, name
    out = {
        key: tuple(float(v) for v in values.split(","))
        for key, values in re.findall(r"(\w+) = c\(([^)]*)\)", block.group(1))
    }
    out["has_z"] = block.group(2) == "TRUE"  # type: ignore[assignment]
    return out


@pytest.mark.parametrize("name", study.PRIMARY_LAWS)
def test_the_r_laws_are_the_record_laws(name: str) -> None:
    model = law.LAWS[name]
    transcribed = _r_law(name)
    for key in ("g", "q", "m1", "m2", "y"):
        assert transcribed[key] == tuple(getattr(model, key)), key
    assert transcribed["has_z"] == model.has_z


def test_the_r_quadrature_is_hermegauss() -> None:
    km = int(re.search(r"MEDIATION_KM <- (\d+)L", LEARNERS).group(1))  # type: ignore[union-attr]
    assert km == reference.KM
    # The Golub-Welsch construction the R file uses, restated.
    off = np.sqrt(np.arange(1, km))
    values, vectors = np.linalg.eigh(np.diag(off, 1) + np.diag(off, -1))
    weights = vectors[0] ** 2
    nodes, expected = hermegauss(km)
    np.testing.assert_allclose(values, nodes, atol=1e-10)
    np.testing.assert_allclose(weights / weights.sum(), expected / expected.sum(), atol=1e-12)


def test_the_runner_names_the_record_contrasts_and_effects() -> None:
    found = re.findall(r"(theta\d\d) = c\((\d), (\d)\)", RUNNER.split("effects <-")[0])
    assert {k: (int(a), int(b)) for k, a, b in found} == reference.CONTRASTS
    assert set(reference.CONTRASTS) == set(study.BLOCK_LABELS)
    for scenario in study.PRIMARY_LAWS:
        block = re.search(rf"{scenario} = list\((.*?\))\)", RUNNER, re.S)
        assert block is not None
        pairs = {
            name: (first, second)
            for name, first, second in re.findall(
                r'(\w+) = c\("(theta\d\d)", "(theta\d\d)"\)', block.group(1)
            )
        }
        names = law.effect_names(law.LAWS[scenario])
        assert pairs == dict(zip(names, reference.EFFECT_BLOCKS.values(), strict=True))
    assert {
        effect: (study.BLOCK_LABELS[i], study.BLOCK_LABELS[j])
        for effect, (i, j) in law.EFFECTS.items()
    } == reference.EFFECT_BLOCKS


@pytest.mark.parametrize(("treated", "control", "z"), [(1, 0, 1), (1, 0, 0), (0, 0, 1), (1, 1, 0)])
def test_the_u_feature_is_the_lemma1_regression(treated: int, control: int, z: int) -> None:
    # Where no bound binds, medoutcon's u target is the supplement's Lemma-1 target.
    model = law.LAWS["S"]
    rng = np.random.default_rng(3)
    w = np.column_stack([rng.uniform(-1, 1, 50), rng.uniform(-1, 1, 50), rng.integers(0, 2, 50)])
    ours = reference.u_feature(model, w, treated, control, z, bound=1e-9)
    design = np.column_stack([np.zeros(len(w)), w])
    theirs = law.lemma1_features(model, design, treated, control, z, bound=1e-9)[:, 0]
    np.testing.assert_allclose(ours, theirs, rtol=1e-6)


def test_the_input_holds_what_the_runner_reads() -> None:
    for scenario in study.PRIMARY_LAWS:
        sample = study.reference_sample(scenario, 400, 0)
        frame, truths = study.draw_scenario(scenario, 400, 0)
        expected = ["W1", "W2", "W3", "A", *(["Z"] if scenario == "S" else []), "M1", "M2", "Y"]
        assert list(sample.frame.columns) == [*expected, "design__mutation"]
        if scenario == "S":
            # Sorted by Z (stable), the Z = 0 rows first: no fold triggers the label swap.
            frame = frame.sort_values("Z", kind="stable")
            assert sample.frame["Z"].is_monotonic_increasing
        np.testing.assert_array_equal(
            sample.frame[expected].to_numpy(), frame[expected].to_numpy(dtype=float)
        )
        assert set(sample.frame["design__mutation"]) == {0.0}
        assert dict(sample.truths) == truths


def test_each_mutation_changes_only_what_it_names() -> None:
    frame, _ = study.draw_scenario("S", 400, 0)
    honest = reference.columns(frame, "none", 5)
    flipped = reference.columns(frame, "flipped_treatment", 5)
    np.testing.assert_array_equal(flipped["A"], 1.0 - honest["A"])
    pd.testing.assert_frame_equal(
        flipped.drop(columns=["A", "design__mutation"]),
        honest.drop(columns=["A", "design__mutation"]),
    )
    permuted = reference.columns(frame, "permuted_mediators", 5)
    pd.testing.assert_frame_equal(
        permuted.drop(columns=["M1", "M2", "design__mutation"]),
        honest.drop(columns=["M1", "M2", "design__mutation"]),
    )
    assert sorted(permuted["M2"]) == sorted(honest["M2"])
    assert (permuted["M2"] != honest["M2"]).mean() > 0.9
    assert set(flipped["design__mutation"]) == {1.0}
    assert set(permuted["design__mutation"]) == {2.0}
    natural = reference.columns(frame, "natural_order", 5)
    pd.testing.assert_frame_equal(
        natural.drop(columns="design__mutation"),
        frame.loc[:, list(natural.columns[:-1])].astype(float).reset_index(drop=True),
    )


def test_the_sorted_input_never_triggers_the_label_swap() -> None:
    frame, _ = study.draw_scenario("S", study.N, 0)
    rng = np.random.default_rng(0)
    for name, expected_swaps in (("none", False), ("natural_order", None)):
        z = reference.columns(frame, name, 5)["Z"].to_numpy()
        swaps = []
        for _ in range(20):
            folds = rng.permutation(np.arange(len(z)) % law.N_FOLDS)
            swaps += [reference.label_swap(z[folds != k]) for k in range(law.N_FOLDS)]
        if expected_swaps is False:
            assert not any(swaps)
        else:
            # As drawn, a fold swaps whenever its first training row has Z = 1.
            assert any(swaps) == (z[0] == 1.0 or z[1] == 1.0)
    assert reference.label_swap(np.array([1.0, 0.0, 1.0]))
    assert not reference.label_swap(np.array([0.0, 1.0, 1.0]))
    assert not reference.label_swap(np.array([1.0, 1.0]))


def test_fold_parity_reads_the_runner_rows(tmp_path: Path) -> None:
    # A cache whose "R" rows are the mirror's own on known folds reads zero differences.
    rng = np.random.default_rng(4)
    for scenario in study.PRIMARY_LAWS:
        frame, _ = study.draw_scenario(scenario, 600, 0)
        archive = reference.columns(frame, "none", 5)
        archive.insert(0, "row", np.arange(len(archive)))
        archive.insert(0, "replicate", 0)
        archive.insert(0, "scenario", scenario)
        archive.to_csv(tmp_path / f"samples__{scenario}.csv.gz", index=False)
        folds = {name: rng.permutation(np.arange(600) % 10) for name in reference.CONTRASTS}
        mirrored = reference.mirror(
            archive.drop(columns=["scenario", "replicate", "row"]), scenario, seed=0, folds=folds
        )
        rows = pd.DataFrame(
            [
                {
                    "scenario": scenario,
                    "replicate": 0,
                    "estimand": name,
                    "estimate": estimate,
                    "std_error": std_error,
                    "fold_ids": "".join(chr(ord("a") + k) for k in folds[name])
                    if name in folds
                    else "",
                }
                for name, (estimate, std_error) in mirrored.items()
            ]
        )
        rows.to_csv(tmp_path / f"reference-results__{scenario}.csv", index=False)
    table = reference.fold_parity(tmp_path)
    assert len(table) == 12
    assert table["estimate_difference"].max() <= 1e-12
    assert table["std_error_difference"].max() <= 1e-12
    # Sorted input never swaps: the natural_order arm's witness reads zero here.
    assert (table["swapped_folds"] == 0).all()


def test_fold_parity_counts_the_swapped_folds(tmp_path: Path) -> None:
    # The rows as drawn: the witness counts each fold whose first training row has Z = 1.
    frame, _ = study.draw_scenario("S", 600, 0)
    archive = reference.columns(frame, "natural_order", 5)
    z = archive["Z"].to_numpy()
    archive.insert(0, "row", np.arange(len(archive)))
    archive.insert(0, "replicate", 0)
    archive.insert(0, "scenario", "S")
    archive.to_csv(tmp_path / "samples__S.csv.gz", index=False)
    folds = {name: np.arange(600) % 10 for name in reference.CONTRASTS}
    mirrored = reference.mirror(
        archive.drop(columns=["scenario", "replicate", "row"]), "S", seed=0, folds=folds
    )
    pd.DataFrame(
        [
            {
                "scenario": "S",
                "replicate": 0,
                "estimand": name,
                "estimate": estimate,
                "std_error": std_error,
                "fold_ids": "".join(chr(ord("a") + k) for k in folds[name])
                if name in folds
                else "",
            }
            for name, (estimate, std_error) in mirrored.items()
        ]
    ).to_csv(tmp_path / "reference-results__S.csv", index=False)
    table = reference.fold_parity(tmp_path).set_index("estimand")
    ids = np.arange(600) % 10
    expected = sum(reference.label_swap(z[ids != k]) for k in range(10))
    assert expected > 0
    for name in reference.CONTRASTS:
        assert table.loc[name, "swapped_folds"] == expected
    assert (table.drop(index=list(reference.CONTRASTS))["swapped_folds"] == 0).all()


def test_the_runner_and_the_mirror_encode_folds_alike() -> None:
    assert 'paste(letters[ids], collapse = "")' in RUNNER
    np.testing.assert_array_equal(reference.decode_folds("abj"), [0, 1, 9])


def test_an_undeclared_mutation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reference.MUTATION_ENV, "dropped_folds")
    with pytest.raises(ValueError, match="not a declared mutation"):
        reference.mutation()


@pytest.mark.parametrize("scenario", study.PRIMARY_LAWS)
def test_the_mirror_is_close_to_the_committed_subject(scenario: str) -> None:
    # Two correctly specified TMLEs of the same draw on different folds: their estimates differ
    # by a small share of the SE, and their SEs by a few percent.
    frame, _ = study.draw_scenario(scenario, study.N, 0)
    mirrored = reference.mirror(reference.columns(frame, "none", 5), scenario, seed=0)
    committed = pd.read_parquet(study.STUDY.artifacts / "replicates.parquet")
    committed = committed.loc[
        (committed["implementation"] == study.STUDY.implementation)
        & (committed["scenario"] == scenario)
        & (committed["replicate"] == 0)
    ].set_index("estimand")
    assert set(mirrored) == set(study.SCENARIOS[scenario])
    for name, (estimate, std_error) in mirrored.items():
        row = committed.loc[name]
        assert abs(estimate - row["estimate"]) <= 0.25 * row["std_error"], name
        assert abs(std_error / row["std_error"] - 1.0) <= 0.1, name


def test_the_record_pairs_every_estimand() -> None:
    record = study.STUDY
    assert record.reference == "medoutcon"
    assert not hasattr(study, "COMPARATOR_DECLARATION")
    assert record.reference_replicates == dict.fromkeys(study.SCENARIOS, study.PRIMARY_REPLICATES)
    assert record.reference_scenarios == dict(study.SCENARIOS)
    assert record.accepted_reference_failure == study.MEDOUTCON_ACCEPTED_FAILURE
    assert study.REFERENCE_ENVIRONMENT == {reference.MUTATION_ENV: "none", reference.FOLDS_ENV: "0"}
    assert not hasattr(study, "PARITY")


def test_the_accepted_failure_covers_only_the_s_iie_coverage_row() -> None:
    """The declaration names one row and one check; the committed failures are exactly that.

    ``accepted_reference_failure`` excuses every failed ``medoutcon`` row, so this pins the set: a
    rerun in which ``medoutcon`` also failed another row or another check would not pass here
    under a reason that names only law S's interventional indirect coverage.
    """
    artifacts = study.STUDY.artifacts
    performance = pd.read_csv(artifacts / "performance-tests.csv")
    theirs = performance.loc[performance["implementation"] == "medoutcon"]
    failed = theirs.loc[~theirs["passed"]]
    assert list(zip(failed["scenario"], failed["estimand"], strict=True)) == [("S", "iie")]
    row = failed.iloc[0]
    assert (row["bias_equivalent"], row["coverage_valid"], row["se_calibrated"]) == (
        True,
        False,
        True,
    )
    assert not bool(row["over_covered"])
    equivalence = pd.read_csv(artifacts / "equivalence.csv")
    assert equivalence["passed"].all() and equivalence["subject_valid"].all()
    invalid = equivalence.loc[~equivalence["reference_valid"]]
    assert list(zip(invalid["scenario"], invalid["estimand"], strict=True)) == [("S", "iie")]
    assert "S iie coverage" in study.MEDOUTCON_ACCEPTED_FAILURE
