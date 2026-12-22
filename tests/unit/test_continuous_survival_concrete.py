"""The ``concrete`` comparator phase of ``continuous-time-survival`` (roadmap X6 part f).

CI installs no R, so the first group reads the pinned image and the R runner as text and checks
what they transcribe against :mod:`tests.studies.continuous_survival_concrete`, and checks the
Python side's hazard construction and fit settings.  The second group replays a committed run:
it skips until ``run_phase.py --publish`` has written ``manifest.json``.  Then it gates the
image, the runner and the harness against the bytes that ran, recomputes every table from the
committed rows, and refits the first draw of each cell.
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

from cleverly.survival import CoxHazard
from tests.canonical.continuous_survival_concrete import run_phase
from tests.canonical.reruns_pending import is_pending
from tests.documents import pipe_table
from tests.studies import continuous_survival_concrete as phase
from tests.studies import continuous_survival_law as law
from tests.studies.evidence.manifest import read_rows
from tests.studies.evidence.registry import ROOT

DOCKERFILE = ROOT / phase.REFERENCE_SOURCES[0]
RUNNER = ROOT / phase.REFERENCE_SOURCES[1]
MANIFEST = phase.ARTIFACTS / "manifest.json"
REVISIONS = ROOT / "tests" / "canonical" / "provenance-revisions.md"


# --------------------------------------------------------------------- the pin, as text


def test_the_image_installs_the_archive_tarball_checked_against_its_digest() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert re.search(r"^FROM rocker/r-ver:[0-9.]+@sha256:[0-9a-f]{64}$", text, re.M)
    assert f"ARG CONCRETE_VERSION={phase.VERSION}" in text
    assert f"ARG CONCRETE_SHA256={phase.TARBALL_SHA256}" in text
    assert re.fullmatch(r"[0-9a-f]{64}", phase.TARBALL_SHA256)
    url = phase.TARBALL_URL.replace(phase.VERSION, "${CONCRETE_VERSION}")
    assert url in text
    checked = text.index("sha256sum -c -")
    assert text.index(url) < checked < text.index("R CMD INSTALL /tmp/concrete.tar.gz")
    assert "packageVersion('concrete')) == '${CONCRETE_VERSION}'" in text
    for commit in phase.NEAREST_COMMITS:
        assert commit in text


def _r_vector(source: str, name: str) -> list[str]:
    match = re.search(rf"^{name} <- c\((?P<body>[^)]*)\)", source, re.M)
    assert match is not None, name
    return [item.strip() for item in match.group("body").replace("\n", " ").split(",")]


def test_the_runner_transcribes_the_declared_times_formulas_and_cells() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert [float(value) for value in _r_vector(source, "times")] == list(law.TIMES)
    assert _r_vector(source, "causes") == [
        f'"{code}" = "{label}"' for code, label in law.CAUSES.items()
    ]
    for name, formula in phase.FORMULAS.items():
        assert f'{name} = "{formula}"' in source
    for cell, (hazards, censoring, treatment, folds) in phase.CONCRETE_CELLS.items():
        block = source[source.index(f"  {cell} = list(") :]
        block = block[: block.index("folds = ") + 20]

        def quoted(values: tuple[str, ...]) -> str:
            return "c(" + ", ".join(f'"{value}"' for value in values) + ")"

        assert f"hazards = {quoted(hazards)}" in block, cell
        assert f"censoring = {quoted(censoring)}" in block, cell
        assert f"treatment = {quoted(treatment)}" in block, cell
        assert f"folds = {folds}L" in block, cell
    # concrete's update defaults and its positivity bound, which cleverly's "auto" equals.
    assert "MaxUpdateIter = 500, OneStepEps = 0.1, MinNuisance = bound" in source
    assert "bound <- 5 / sqrt(n) / log(n)" in source
    assert "RenameCovs = FALSE" in source
    assert "Simultaneous = FALSE" in source


def test_the_runner_names_each_target_as_the_engine_does() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert 'sprintf("cif_regimen[%s, %s @ t=%g]", arm, cause, time)' in source
    assert 'sprintf("ate_regimen[treated vs control, %s @ t=%g]", cause, time)' in source
    assert law.level_name("treated", "cause1", 1.12) == "cif_regimen[treated, cause1 @ t=1.12]"
    assert law.difference_name("cause2", 0.46) == (
        "ate_regimen[treated vs control, cause2 @ t=0.46]"
    )
    assert 'arms <- c(treated = "A=1", control = "A=0")' in source


def test_the_runner_writes_the_phase_columns() -> None:
    from tests.unit.test_canonical_runner_parity import published_keys

    assert published_keys(RUNNER.read_text(encoding="utf-8")) == phase.ROW_COLUMNS


# -------------------------------------------------------------- the hazard construction


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return law.sample(600, 20261119)


def _cause1(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = frame[["Z", *law.BASELINE]].to_numpy(dtype=float)
    return X, frame["time"].to_numpy(dtype=float), (frame["event"] == 1).to_numpy(float)


def test_the_concrete_hazard_of_the_treatment_model_is_breslow(frame: pd.DataFrame) -> None:
    X, time, event = _cause1(frame)
    grid = np.linspace(0.05, 2.32, 40)
    ours = phase.ConcreteCoxHazard("treatment").fit(X, time, event).cumulative_hazard(X, grid)
    breslow = CoxHazard("treatment").fit(X, time, event).cumulative_hazard(X, grid)
    np.testing.assert_allclose(ours, breslow, rtol=1e-10)


def test_the_concrete_hazard_takes_the_treatment_models_baseline(frame: pd.DataFrame) -> None:
    """A nonzero witness: with covariates the construction is not the selected model's Breslow."""
    X, time, event = _cause1(frame)
    grid = np.linspace(0.05, 2.32, 40)
    model = phase.ConcreteCoxHazard("interaction").fit(X, time, event)
    breslow = CoxHazard("interaction").fit(X, time, event).cumulative_hazard(X, grid)
    ours = model.cumulative_hazard(X, grid)
    assert np.max(np.abs(ours / breslow - 1.0)) > 0.05
    # The construction written out: the treatment-only baseline at Z = 0 (d over the sum of
    # exp(gamma Z) in the risk set) times exp((x - m) beta), m zero on every 0/1 column.
    gamma = CoxHazard("treatment").fit(X, time, event).coef_[0]
    events = np.sort(time[event > 0])
    jumps = np.array([1.0 / np.exp(gamma * X[time >= u, 0]).sum() for u in events])
    base = np.array([jumps[events <= t].sum() for t in grid])
    design = np.hstack([X, X[:, :1] * X[:, 1:]])
    means = design.mean(axis=0)
    uncentered = [0, 1, 2, 4, 5, 6, 8]  # Z, X1, X2, X4 and their products with Z
    assert np.all(np.isin(design[:, uncentered], (0.0, 1.0)))
    means[uncentered] = 0.0
    risk = np.exp((design - means) @ model.model_.coef_)
    np.testing.assert_allclose(ours, risk[:, None] * base[None, :], rtol=1e-9)
    assert means[3] != 0.0 and means[7] != 0.0, "X3 and Z X3 are centred"


def test_the_concrete_hazard_clones_as_the_engine_clones_a_learner() -> None:
    from cleverly.survival.cox import _clone

    clone = _clone(phase.ConcreteCoxHazard("interaction"))
    assert isinstance(clone, phase.ConcreteCoxHazard) and clone.terms == "interaction"


# ------------------------------------------------------------------------- the settings


def test_the_parity_fit_is_concretes_form() -> None:
    subject = phase.engine("parity")
    assert subject.tilt == "factual"
    assert subject.norm == "euclidean"
    assert subject.cross_fit is False
    assert subject.tol == pytest.approx(1.0 / (3.0 * np.sqrt(phase.N) * np.log(phase.N)))
    assert subject.variance == "influence_curve"
    assert subject.max_iter == 500 and subject.step_size == 0.1
    assert subject.g_bounds == "auto"
    assert [type(m) for m in subject.hazard_library] == [phase.ConcreteCoxHazard]
    assert [m.terms for m in subject.hazard_library] == ["interaction"]
    assert [m.terms for m in subject.censoring_library] == ["main"]


def test_the_wrong_hazard_cell_differs_only_in_the_tilt_and_the_baseline() -> None:
    factual = phase.engine("hazard_wrong_factual")
    default = phase.engine("hazard_wrong")
    assert (factual.tilt, default.tilt) == ("factual", "all")
    assert default.norm == "covariance" and default.tol is None
    assert [m.terms for m in factual.hazard_library] == ["treatment"]
    assert [repr(m) for m in default.hazard_library] == ["CoxHazard('treatment')"]
    assert [repr(m) for m in default.censoring_library] == ["CoxHazard('main')"]


def test_the_treatment_library_is_the_logistic_alone_inside_a_parity_fit() -> None:
    small = law.sample(300, 7)
    result = phase.fit(small, "hazard_wrong")
    assert result.record.propensity.names == ("logistic",)
    default = phase.registered.engine(cross_fit=False)
    assert default.treatment_learner is None


def test_the_draws_and_seeds_are_the_phases_own() -> None:
    seeds = {phase.sample_seed(cell, r) for cell in phase.CELLS for r in range(50)}
    assert len(seeds) == 150
    registered = {phase.registered.replicate_seed(phase.STUDY, "both_cf_1k", r) for r in range(50)}
    assert not seeds & registered
    assert phase.seed_rows(3)["seed"].between(0, 2**31 - 1).all()
    pd.testing.assert_frame_equal(phase.draw("p1_parity", 4, 50), phase.draw("p1_parity", 4, 50))


# ---------------------------------------------------------------- concrete's plug-in form


def test_the_plugin_form_is_concretes_on_a_hand_computed_case() -> None:
    """Two causes, two units, three grid times: exp(-Lambda), the survival after the jump."""
    jumps = np.array(
        [
            [[0.0, 0.1, 0.2], [0.0, 0.3, 0.0]],  # cause 1, units 1 and 2
            [[0.0, 0.2, 0.1], [0.0, 0.0, 0.4]],  # cause 2
        ]
    )
    # Unit 1: S = exp(-0), exp(-0.3), exp(-0.6); unit 2: exp(-0), exp(-0.3), exp(-0.7).
    s1 = [1.0, np.exp(-0.3), np.exp(-0.6)]
    s2 = [1.0, np.exp(-0.3), np.exp(-0.7)]
    f1_unit1 = [0.0, 0.1 * s1[1], 0.1 * s1[1] + 0.2 * s1[2]]
    f1_unit2 = [0.0, 0.3 * s2[1], 0.3 * s2[1]]
    f2_unit1 = [0.0, 0.2 * s1[1], 0.2 * s1[1] + 0.1 * s1[2]]
    f2_unit2 = [0.0, 0.0, 0.4 * s2[2]]
    expected = np.array(
        [
            [(f1_unit1[k] + f1_unit2[k]) / 2 for k in (1, 2)],
            [(f2_unit1[k] + f2_unit2[k]) / 2 for k in (1, 2)],
        ]
    )
    np.testing.assert_allclose(phase.concrete_risks(jumps, [1, 2]), expected, rtol=1e-14)
    # cleverly's form (product limit, the survival before the jump) differs on the same jumps.
    before = 0.5 * (0.1 + 0.3)
    assert abs(phase.concrete_risks(jumps, [1])[0, 0] - before) > 0.05


def test_the_plugin_form_floors_the_survival_as_concrete_does() -> None:
    # exp(-40.5) is below 1e-12, so both later jumps weight the floor, not the survival.
    jumps = np.array([[[0.5, 40.0, 1.0]]])
    risks = phase.concrete_risks(jumps, [2])
    expected = 0.5 * np.exp(-0.5) + 40.0 * 1e-12 + 1.0 * 1e-12
    assert risks[0, 0] == pytest.approx(expected, rel=1e-12)


def test_the_plugin_form_reads_every_target_on_concretes_grid(frame: pd.DataFrame) -> None:
    form = phase.concrete_initial_form(frame)
    assert set(form) == set(phase.ESTIMANDS)
    for cause in law.CAUSES.values():
        for t in law.TIMES:
            assert form[law.difference_name(cause, t)] == pytest.approx(
                form[law.level_name("treated", cause, t)]
                - form[law.level_name("control", cause, t)]
            )
    assert all(
        0.0 < form[law.level_name(a, c, t)] < 1.0
        for a in law.ARMS
        for c in law.CAUSES.values()
        for t in law.TIMES
    )


# ------------------------------------------------------------------- the reading tables


def _synthetic_rows(replicates: int = phase.REPLICATES) -> pd.DataFrame:
    """Rows of a run where concrete equals cleverly's factual fit plus a known offset."""
    records = []
    for cell in phase.CELLS:
        for replicate in range(replicates):
            for name in phase.ESTIMANDS:
                truth = float(law.TRUTH[name])
                base = truth + 0.02 * (-1) ** replicate  # mean zero over the draws
                implementations = [
                    (impl, base if impl == phase.SUBJECT_FACTUAL else base + 0.001)
                    for impl, _ in phase.FITS[cell]
                ]
                shift = 0.03 if cell == "p3_hazard_wrong" and name == phase.DECLARED_TARGET else 0
                reference = base + 0.0005 + shift
                implementations.append((phase.REFERENCE, reference))
                for implementation, value in implementations:
                    factual_p1 = implementation == phase.SUBJECT_FACTUAL and cell == "p1_parity"
                    records.append(
                        {
                            "implementation": implementation,
                            "scenario": cell,
                            "replicate": replicate,
                            "n": phase.N,
                            "estimand": name,
                            "truth": truth,
                            "estimate": value,
                            "inference_estimate": value,
                            "std_error": 0.02,
                            "ci_lower": value - 0.04,
                            "ci_upper": value + 0.04,
                            "inference_scale": "identity",
                            "covered": int(abs(value - truth) <= 0.04),
                            "initial_estimate": value,
                            "ic_std_error": 0.02,
                            "steps": 3.0,
                            "converged": 1.0,
                            "seconds": 1.0,
                            "initial_concrete_form": reference + 1e-7 if factual_p1 else np.nan,
                        }
                    )
    return pd.DataFrame(records, columns=list(phase.PHASE_COLUMNS))


@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    return _synthetic_rows()


def _verdicts(rows: pd.DataFrame) -> dict[str, str]:
    table = phase.tables(rows)["verdicts.csv"]
    return dict(zip(table["reading"], table["verdict"], strict=True))


def test_the_tables_read_the_declared_outcomes(synthetic: pd.DataFrame) -> None:
    tables = phase.tables(synthetic)
    parity = tables["parity.csv"]
    declared = parity[parity["cell"] == "p1_parity"]
    np.testing.assert_allclose(declared["max_abs_difference"], 0.0005, rtol=1e-6)
    np.testing.assert_allclose(declared["max_abs_concrete_form_difference"], 1e-7, rtol=1e-3)
    assert (declared["fits"] == phase.REPLICATES).all()
    agreement = tables["agreement.csv"].set_index(["cell", "quantity"])
    targeted = agreement.loc[("p1_parity", "targeted")]
    assert targeted["draws"] == phase.REPLICATES
    assert targeted["median_max_abs_difference"] == pytest.approx(0.0005)
    assert targeted["share_within_0.002"] == 1.0 and targeted["share_within_0.01"] == 1.0
    assert ("p1_parity", "concrete_form") in agreement.index
    assert _verdicts(synthetic) == {
        "p1_initial_plugins_agree": "pass",
        "p3_concrete_bias_above_margin": "pass",
        "p3_cleverly_bias_within_margin": "pass",
    }
    assert set(tables["verdicts.csv"]["fits"]) == {phase.REPLICATES}


def test_a_mirror_off_by_1e_4_fails_the_plugin_reading(synthetic: pd.DataFrame) -> None:
    """Mutation control: one plug-in in concrete's form moved by 1e-4 turns P1a red."""
    rows = synthetic.copy()
    moved = (
        (rows["implementation"] == phase.SUBJECT_FACTUAL)
        & (rows["scenario"] == "p1_parity")
        & (rows["estimand"] == phase.ESTIMANDS[0])
        & (rows["replicate"] == 7)
    )
    rows.loc[moved, "initial_concrete_form"] += 1e-4
    assert _verdicts(rows)["p1_initial_plugins_agree"] == "fail"


def test_the_targeted_gap_is_reported_and_gates_nothing(synthetic: pd.DataFrame) -> None:
    rows = synthetic.copy()
    moved = (
        (rows["implementation"] == phase.REFERENCE)
        & (rows["scenario"] == "p1_parity")
        & (rows["replicate"] < 50)
    )
    rows.loc[moved, "estimate"] += 0.005
    targeted = phase.tables(rows)["agreement.csv"].set_index(["cell", "quantity"])
    assert targeted.loc[("p1_parity", "targeted"), "share_within_0.002"] == pytest.approx(0.9)
    assert _verdicts(rows)["p1_initial_plugins_agree"] == "pass"


def test_a_concrete_without_bias_fails_the_robustness_reading(synthetic: pd.DataFrame) -> None:
    rows = synthetic.copy()
    target = (
        (rows["implementation"] == phase.REFERENCE)
        & (rows["scenario"] == "p3_hazard_wrong")
        & (rows["estimand"] == phase.DECLARED_TARGET)
    )
    rows.loc[target, "estimate"] -= 0.03
    assert _verdicts(rows)["p3_concrete_bias_above_margin"] == "fail"


def test_too_few_paired_draws_fail_every_gated_reading(synthetic: pd.DataFrame) -> None:
    """S1: below the minimum count a reading fails, whatever its statistic."""
    lost = (synthetic["implementation"] == phase.REFERENCE) & (
        synthetic["replicate"] >= phase.MIN_PAIRED - 1
    )
    verdicts = _verdicts(synthetic[~lost])
    assert verdicts["p1_initial_plugins_agree"] == "fail"
    assert verdicts["p3_concrete_bias_above_margin"] == "fail"
    kept = (synthetic["implementation"] == phase.REFERENCE) & (
        synthetic["replicate"] >= phase.MIN_PAIRED
    )
    assert _verdicts(synthetic[~kept])["p1_initial_plugins_agree"] == "pass"


def test_a_failed_walk_leaves_the_agreement_draws(synthetic: pd.DataFrame) -> None:
    rows = synthetic.copy()
    stalled = (
        (rows["implementation"] == phase.REFERENCE)
        & (rows["scenario"] == "p1_parity")
        & (rows["replicate"] < 10)
    )
    rows.loc[stalled, "converged"] = 0.0
    agreement = phase.tables(rows)["agreement.csv"].set_index(["cell", "quantity"])
    assert agreement.loc[("p1_parity", "targeted"), "draws"] == phase.REPLICATES - 10


def test_the_reference_reader_keeps_every_float(tmp_path) -> None:  # type: ignore[no-untyped-def]
    rows = _synthetic_rows()
    rows = rows[rows["implementation"] == phase.REFERENCE].copy()
    rows["estimate"] = rows["estimate"] + 1e-17 * np.arange(len(rows))
    path = tmp_path / "concrete.csv"
    rows.to_csv(path, index=False)
    read = phase.read_reference(path)
    np.testing.assert_array_equal(read["estimate"].to_numpy(), rows["estimate"].to_numpy())


# ------------------------------------------------------------- a committed run, replayed

committed = pytest.mark.skipif(
    not MANIFEST.exists(), reason="the concrete phase has not run; run_phase.py --publish writes it"
)


def _manifest() -> dict:  # type: ignore[type-arg]
    return json.loads(MANIFEST.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _judged() -> dict[tuple[str, str], str]:
    """``(source, recorded) -> current`` of each result-neutral declaration in the ledger."""
    columns = ("source", "recorded", "current", "judgement")
    return {
        (row["source"].strip("`"), row["recorded"].strip("`")): row["current"].strip("`")
        for row in pipe_table(REVISIONS, columns)
        if row["judgement"].startswith("result-neutral:")
    }


@committed
def test_the_image_runner_and_harness_are_the_bytes_that_ran() -> None:
    """The container and R-runner hashes are gated, as every R comparator's are."""
    recorded = _manifest()["reference_sha256"]
    assert set(recorded) == set(phase.REFERENCE_SOURCES)
    judged = _judged()
    for name, digest in recorded.items():
        current = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert current in (digest, judged.get((name, digest))), (
            f"{name} changed after the concrete phase ran. A result-determining edit reruns the "
            f"phase; a result-neutral one is declared in {REVISIONS.name}"
        )


@committed
def test_the_manifest_records_the_declared_run() -> None:
    manifest = _manifest()
    assert manifest["declaration"] == json.loads(json.dumps(phase.declaration()))
    for name, digest in manifest["sha256"].items():
        path = phase.ARTIFACTS / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


@committed
def test_every_table_is_a_function_of_the_committed_rows() -> None:
    rows = read_rows(phase.ARTIFACTS / "replicates.parquet")
    for name, table in phase.tables(rows).items():
        committed_table = pd.read_csv(phase.ARTIFACTS / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(
            table.reset_index(drop=True), committed_table, check_dtype=False, rtol=1e-12
        )


@committed
@pytest.mark.xfail(
    is_pending("continuous_survival_concrete"),
    reason="the committed cleverly rows predate a change that gives a reason to rerun "
    "(tests/canonical/reruns-pending.md)",
    raises=AssertionError,
    strict=True,
)
def test_the_first_parity_draw_refits_to_its_committed_rows() -> None:
    """One refit, of P1's draw 0 (no saga member), at a tolerance for floating library versions.

    The other cells' rows are covered by the hash gates and the tables-from-rows test, as
    ``docs/development/testing-strategy.md`` asks of the fast tier.
    """
    rows = read_rows(phase.ARTIFACTS / "replicates.parquet")
    held = rows[
        (rows["scenario"] == "p1_parity")
        & (rows["replicate"] == 0)
        & (rows["implementation"] == phase.SUBJECT_FACTUAL)
    ]
    if held.empty:
        pytest.skip("the first draw of p1_parity failed in the committed run")
    refit = pd.DataFrame(phase.fit_replicate("p1_parity", 0))
    joined = held.merge(refit, on=["implementation", "estimand"], suffixes=("", "_refit"))
    if len(joined) != len(held):
        # Not an AssertionError, so the expected failure of a pending rerun cannot absorb it.
        pytest.fail("the refit does not pair with every committed row")
    for column in ("estimate", "std_error", "initial_estimate", "initial_concrete_form"):
        np.testing.assert_allclose(joined[column], joined[f"{column}_refit"], rtol=1e-6)


# ------------------------------------------------------- the resume key and the carried reference


def test_the_resume_key_changes_when_the_code_changes(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A scratch written by another commit, or another dirty tree, is refused."""
    monkeypatch.setattr(run_phase, "git_state", lambda: {"head": "a" * 40, "clean": True})
    before = run_phase.configuration(2)
    run_phase.claim(tmp_path, 2)
    run_phase.claim(tmp_path, 2)  # the same code resumes
    dirty = {"head": "a" * 40, "clean": False, "dirty": "d" * 64}
    for state in ({"head": "b" * 40, "clean": True}, dirty):
        monkeypatch.setattr(run_phase, "git_state", lambda state=state: state)
        after = run_phase.configuration(2)
        assert {key for key in before if before[key] != after[key]} == {"code"}
        with pytest.raises(SystemExit, match="another configuration \\(code\\)"):
            run_phase.claim(tmp_path, 2)


def test_a_carried_run_and_a_reference_run_keep_separate_scratches(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(run_phase, "git_state", lambda: {"head": "a" * 40, "clean": True})
    run_phase.claim(tmp_path, 2)
    with pytest.raises(SystemExit, match="carried_reference"):
        run_phase.claim(tmp_path, 2, "0" * 64)


def _committed_sha() -> str:
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


@committed
def test_a_carry_against_another_manifest_refuses_before_drawing(tmp_path) -> None:  # type: ignore[no-untyped-def]
    wrong = ("0" if _committed_sha()[0] != "0" else "1") * 64
    with pytest.raises(SystemExit, match="not the one named"):
        run_phase.carry_reference(wrong, phase.REPLICATES)
    output = tmp_path / "scratch"
    with pytest.raises(SystemExit, match="not the one named"):
        run_phase.main(["--output", str(output), "--carry-reference", wrong])
    assert not output.exists()


def _copy_committed(directory) -> None:  # type: ignore[no-untyped-def]
    for path in phase.ARTIFACTS.iterdir():
        if path.is_file() and path.suffix not in (".py", ".R"):
            (directory / path.name).write_bytes(path.read_bytes())


@committed
def test_a_carry_refuses_an_artifact_that_does_not_match_its_manifest(tmp_path) -> None:  # type: ignore[no-untyped-def]
    _copy_committed(tmp_path)
    (tmp_path / "failures.csv").write_bytes((tmp_path / "failures.csv").read_bytes() + b"\n")
    with pytest.raises(SystemExit, match=r"failures\.csv does not match"):
        run_phase.carry_reference(_committed_sha(), phase.REPLICATES, tmp_path)


@committed
def test_a_carry_refuses_a_changed_declaration(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    declared = phase.declaration()
    monkeypatch.setattr(
        phase, "declaration", lambda: {**declared, "replicates": declared["replicates"] + 1}
    )
    with pytest.raises(SystemExit, match="the phase's declaration changed since the carried run"):
        run_phase.carry_reference(_committed_sha(), phase.REPLICATES)


@committed
def test_a_carry_refuses_a_changed_reference_source(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    current = run_phase.reference_hashes(ROOT / name for name in phase.REFERENCE_SOURCES)
    moved = phase.REFERENCE_SOURCES[1]
    monkeypatch.setattr(run_phase, "reference_hashes", lambda paths: {**current, moved: "0" * 64})
    message = re.escape(f"the reference sources changed since the carried run (['{moved}'])")
    with pytest.raises(SystemExit, match=message):
        run_phase.carry_reference(_committed_sha(), phase.REPLICATES)


@committed
@pytest.mark.parametrize("module", run_phase.DRAW_MODULES)
def test_a_carry_refuses_when_a_module_that_writes_the_draws_changed(tmp_path, module) -> None:  # type: ignore[no-untyped-def]
    """A law edit after the carried run would pair new fits with concrete rows of other draws."""
    _copy_committed(tmp_path)
    manifest = _manifest()
    assert set(run_phase.DRAW_MODULES) <= set(manifest["study_module_sha256"])
    recorded = manifest["study_module_sha256"][module]
    manifest["study_module_sha256"][module] = ("0" if recorded[0] != "0" else "1") * 64
    text = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (tmp_path / "manifest.json").write_bytes(text)
    sha = hashlib.sha256(text).hexdigest()
    with pytest.raises(SystemExit, match=re.escape(f"{module} changed since the carried run")):
        run_phase.carry_reference(sha, phase.REPLICATES, tmp_path)


def test_r_cores_is_refused_with_a_carried_reference(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "scratch"
    argv = ["--output", str(output), "--carry-reference", "0" * 64, "--r-cores", "2"]
    with pytest.raises(SystemExit) as raised:
        run_phase.main(argv)
    assert raised.value.code == 2
    assert "--r-cores runs concrete, which --carry-reference does not" in capsys.readouterr().err
    assert not output.exists()


@committed
def test_a_carried_run_publishes_the_committed_concrete_side(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The carried rows and failures are the committed ones, and the manifest says it carried."""
    sha = _committed_sha()
    rows, failures, block = run_phase.carry_reference(sha, phase.REPLICATES)
    committed_rows = read_rows(phase.ARTIFACTS / "replicates.parquet")
    held = committed_rows[committed_rows["implementation"] == phase.REFERENCE]
    pd.testing.assert_frame_equal(rows, held.reset_index(drop=True))
    committed_failures = pd.read_csv(phase.ARTIFACTS / "failures.csv")
    pd.testing.assert_frame_equal(
        failures, committed_failures[committed_failures["implementation"] == phase.REFERENCE]
    )
    committed_block = _manifest()["generated_with"]["reference"]
    assert block == {**committed_block, "carried_from": sha}

    # A run whose cleverly rows came out as committed publishes the committed rows again.
    subject = committed_rows[committed_rows["implementation"] != phase.REFERENCE]
    combined = pd.concat([subject, rows], ignore_index=True).sort_values(
        ["scenario", "replicate", "implementation", "estimand"], kind="stable"
    )
    artifacts = run_phase.publish(tmp_path, combined.reset_index(drop=True), failures, block)
    published = read_rows(artifacts / "replicates.parquet")
    pd.testing.assert_frame_equal(published, committed_rows)
    assert (artifacts / "failures.csv").read_bytes() == (
        phase.ARTIFACTS / "failures.csv"
    ).read_bytes()
    manifest = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["generated_with"]["reference"] == block
    assert manifest["generated_with"]["reference"]["carried_from"] == sha

    # A smoke run carries the prefix it fits.
    prefix, prefix_failures, _ = run_phase.carry_reference(sha, 100)
    assert prefix["replicate"].max() < 100
    pd.testing.assert_frame_equal(prefix, rows[rows["replicate"] < 100].reset_index(drop=True))
    assert all(int(value) < 100 for value in prefix_failures["replicates"])
