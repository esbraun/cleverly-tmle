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


def test_an_undeclared_mutation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reference.MUTATION_ENV, "dropped_folds")
    with pytest.raises(ValueError, match="not a declared mutation"):
        reference.mutation()


@pytest.mark.parametrize("scenario", study.PRIMARY_LAWS)
def test_the_mirror_is_close_to_the_committed_subject(scenario: str) -> None:
    # Two correctly specified TMLEs of the same draw on different folds: their estimates differ
    # by a small share of the SE, and their SEs by a few percent.
    frame, _ = study.draw_scenario(scenario, study.N, 0)
    mirrored = reference.mirror(frame, scenario, seed=0)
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


def test_the_declaration_pairs_every_estimand() -> None:
    declared = study.COMPARATOR_DECLARATION
    assert declared["reference_replicates"] == dict.fromkeys(
        study.SCENARIOS, study.PRIMARY_REPLICATES
    )
    assert declared["reference_scenarios"] == dict(study.SCENARIOS)
    assert study.REFERENCE_ENVIRONMENT == {reference.MUTATION_ENV: "none"}
    assert not hasattr(study, "PARITY")
