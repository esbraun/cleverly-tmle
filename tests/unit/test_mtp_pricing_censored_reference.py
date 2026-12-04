"""The R ``lmtp`` comparator inputs of ``mtp-pricing-censored`` (X77), checked before any R run.

:mod:`tests.studies.mtp_pricing_censored_reference` claims that R ``lmtp`` 1.5.4, on the columns
its ``sample`` writes, computes the committed subject's estimate and standard error.  Its
``mirror`` restates ``lmtp``'s one-fold ``estimate_tmle``, ``estimate_sdr`` and ``theta_dr`` in
NumPy and reads only the columns R reads.  These tests hold the mirror to the refit its input was
read from, and that refit to the committed rows, so a wrong ratio, risk set or shift fails here
rather than as a red G1 cell after a queued run, and they check that each declared mutation
reaches the gate and passes the adapter's screens.
"""

from __future__ import annotations

import re
import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest

from tests.studies import canonical_mtp_pricing_censored as study
from tests.studies import mtp_pricing_censored_reference as reference
from tests.studies.evidence.parity import G1_TOLERANCE, MUTATION_FACTOR
from tests.studies.evidence.registry import ROOT

pytestmark = pytest.mark.xdist_group("mtp_pricing_censored_reference")

N = study.PRIMARY_N
#: The replicates the fast tier mirrors; the module docstring of the reference module states the
#: full sweep (all 1,000, ``1.2e-12``).
REPLICATES = (0, 1, 2)
#: The mirror's tolerance against the refit whose columns it reads: three orders under G1, and far
#: above the sweep's ``1.2e-12`` (``5.2e-13`` on these replicates under every OpenBLAS kernel
#: tried), so a solver change in a floating library does not fail it.
MIRROR_TOLERANCE = 1e-9
#: The refit's tolerance against the committed rows.  The learned retention is an L-BFGS fit
#: stopped at sklearn's default tolerance, so the BLAS kernel a runner's CPU selects moves the
#: refit: forcing OpenBLAS's Haswell, Zen, Sandybridge, Prescott or Nehalem kernel moves these three
#: replicates by up to ``2.9e-9`` (estimate) and ``8.8e-9`` (standard error), and replicates 3 to
#: 9 (not in the fast tier) by up to ``7.5e-7``, against ``0`` on the SkylakeX kernel that wrote
#: the record.  The mirror
#: is exact against its own refit on every kernel, so that drift is the subject's, not the
#: mirror's.  G1 is the bound the record's parity reads (an input whose refit drifts further would
#: fail G1 on ``lmtp``'s account), and a real change to the subject or the draw moves a row by far
#: more (the declared mutations move the mirror by at least ``1.15e-4``).  This is not
#: ``reference.REFIT_TOLERANCE`` (``1e-9``), which still refuses to build R inputs from a drifted
#: refit; this test checks the mirror, not where the inputs can be built.  On a Haswell or Zen
#: kernel that refusal stops replicate 2 of both scenarios, so build the R inputs on a host whose
#: OpenBLAS selects SkylakeX, or with ``OPENBLAS_CORETYPE=SkylakeX`` (the module's bytes are the
#: ones the provenance revisions record, so the hint lives here).
COMMITTED_TOLERANCE = G1_TOLERANCE
RUNNER = ROOT / "tests" / "canonical" / "mtp_pricing_censored" / "run_study.R"


@cache
def _committed() -> pd.DataFrame:
    return study.subject_index(pd.read_parquet(study.STUDY.artifacts / "replicates.parquet"))


@cache
def _drawn(scenario: str, replicate: int) -> tuple[pd.DataFrame, object]:
    frame, _ = study.draw_scenario(scenario, N, replicate)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study._subject_fit(frame, scenario)
    return frame, result


def _input(scenario: str, replicate: int, name: str = "none") -> pd.DataFrame:
    frame, result = _drawn(scenario, replicate)
    return pd.DataFrame(reference.columns(result, frame, study.LABELS, name))


@pytest.mark.parametrize("scenario", sorted(study.SCENARIOS))
@pytest.mark.parametrize("replicate", REPLICATES)
def test_the_mirror_of_lmtp_matches_the_committed_subject(scenario: str, replicate: int) -> None:
    mirrored = reference.mirror(
        _input(scenario, replicate), study.LABELS, study.SCENARIOS[scenario], study.REFERENCE
    )
    assert set(mirrored) == set(study.ESTIMANDS[scenario])
    _, result = _drawn(scenario, replicate)
    for name, (estimate, std_error) in mirrored.items():
        refit = result[name]
        assert abs(estimate - float(refit.psi)) <= MIRROR_TOLERANCE, name
        assert abs(std_error - float(refit.std_error)) <= MIRROR_TOLERANCE, name
        row = _committed().loc[(scenario, replicate, name)]
        assert abs(float(refit.psi) - row["estimate"]) <= COMMITTED_TOLERANCE, name
        assert abs(float(refit.std_error) - row["std_error"]) <= COMMITTED_TOLERANCE, name


@pytest.mark.parametrize("scenario", sorted(study.SCENARIOS))
def test_the_supplied_ratio_is_the_one_the_committed_run_wrote(scenario: str) -> None:
    frame, result = _drawn(scenario, 0)
    written = study.pairing_columns(result)
    for label in study.LABELS:
        rebuilt = reference.ratios(result, label, frame)
        for t in range(1, reference.TAU + 1):
            np.testing.assert_allclose(
                rebuilt[:, t - 1], written[f"ratio__{label}__{t}"], rtol=1e-13, atol=0.0
            )


def test_the_hook_writes_what_the_columns_state() -> None:
    sample = study.reference_sample("censored_sdr_tau3", N, 0)
    expected = _input("censored_sdr_tau3", 0)
    pd.testing.assert_frame_equal(sample.frame, expected)
    assert set(sample.truths) == set(study.ESTIMANDS["censored_sdr_tau3"])


def test_the_input_meets_the_adapter_screens() -> None:
    held = _input("censored_ltmle_tau3", 0)
    stays = reference.observed(held)
    for label in study.LABELS:
        word = reference.slug(label)
        for t in range(1, reference.TAU + 1):
            ratio = held[f"ratio__{word}__{t}"].to_numpy()
            assert np.all(ratio[~stays[:, t - 1]] == 0.0)
            assert np.all(np.isfinite(ratio)) and np.all(ratio >= 0.0)
            shift = held[f"shift__{word}__{t}"].to_numpy()
            assert np.array_equal(np.isnan(shift), np.isnan(held[f"A{t}"].to_numpy()))
        first = held[f"ratio__{word}__1"].to_numpy()
        assert abs(first.mean() - 1.0) <= 5.0 * first.std(ddof=1) / np.sqrt(len(first))
    assert set(held["design__mutation"]) == {0.0}


#: Each mutation's declared reading: the quantity it moves, the estimands it moves on, and the
#: least move on replicate 0.  Over all 1,000 replicates the mirror's smallest moves are 8.2e-4
#: (``drop_censoring_factor``, standard error) and 1.15e-4 (``swap_censoring_factors``, the plan
#: means' estimates), each far above ``MUTATION_FACTOR * G1_TOLERANCE``.
MUTATION_READINGS = {
    "drop_censoring_factor": ("std_error", "", 3e-4),
    "swap_censoring_factors": ("estimate", "ey_regimen[", 1e-3),
}


@pytest.mark.parametrize("name", sorted(MUTATION_READINGS))
def test_each_mutation_reaches_the_gate_and_passes_the_screens(name: str) -> None:
    quantity, prefix, least = MUTATION_READINGS[name]
    assert least >= 10 * MUTATION_FACTOR * G1_TOLERANCE
    position = {"estimate": 0, "std_error": 1}[quantity]
    for scenario, estimator in study.SCENARIOS.items():
        honest_input = _input(scenario, 0)
        honest = reference.mirror(honest_input, study.LABELS, estimator, study.REFERENCE)
        mutated_input = _input(scenario, 0, name)
        mutated = reference.mirror(mutated_input, study.LABELS, estimator, study.REFERENCE)
        for estimand in honest:
            if not estimand.startswith(prefix):
                continue
            moved = abs(mutated[estimand][position] - honest[estimand][position])
            assert moved >= least, (scenario, estimand, moved)
        for label in study.LABELS:
            word = reference.slug(label)
            np.testing.assert_array_equal(
                mutated_input[f"ratio__{word}__1"], honest_input[f"ratio__{word}__1"]
            )
        assert set(mutated_input["design__mutation"]) == {float(reference.MUTATIONS[name])}


def test_a_refit_that_drifts_from_the_committed_row_is_refused() -> None:
    def shifted(scenario: str, replicate: int) -> dict[str, tuple[float, float]]:
        rows = study._committed_rows(scenario, replicate)
        name = next(iter(rows))
        return {**rows, name: (rows[name][0] + 1e-8, rows[name][1])}

    with pytest.raises(reference.RefitDrift, match="differs from the committed row"):
        reference.sample(
            "censored_ltmle_tau3",
            N,
            0,
            draw=study.draw_scenario,
            fit=study._subject_fit,
            labels=study.LABELS,
            estimands=study.ESTIMANDS["censored_ltmle_tau3"],
            committed=shifted,
        )


def test_the_committed_rows_ignore_a_committed_comparator() -> None:
    rows = pd.read_parquet(study.STUDY.artifacts / "replicates.parquet")
    rows = rows.loc[rows["implementation"] == study.STUDY.implementation]
    comparator = rows.assign(implementation="lmtp", estimate=rows["estimate"] + 1.0)
    both = study.subject_index(pd.concat([rows, comparator], ignore_index=True))
    pd.testing.assert_frame_equal(both, study.subject_index(rows))


def test_an_undeclared_mutation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(reference.MUTATION_ENV, "drop_policy")
    with pytest.raises(ValueError, match="not a declared mutation"):
        reference.mutation()


def test_the_runner_names_the_record_scenarios() -> None:
    text = RUNNER.read_text(encoding="utf-8")
    (vector,) = re.findall(r"estimators <- c\(([^)]*)\)", text)
    named = dict(re.findall(r"(\w+) = \"(\w+)\"", vector))
    assert named == {
        scenario: {"ltmle": "tmle", "sdr": "sdr"}[engine]
        for scenario, engine in study.SCENARIOS.items()
    }


def test_the_record_pairs_every_estimand_under_g1() -> None:
    record = study.STUDY
    assert record.reference == "lmtp"
    assert record.comparator_state != "pending"
    assert not hasattr(study, "COMPARATOR_DECLARATION")
    assert record.reference_replicates == dict.fromkeys(study.SCENARIOS, study.PRIMARY_REPLICATES)
    assert record.reference_scenarios == study.ESTIMANDS
    cells = {(cell.gate, cell.scenario, cell.estimand) for cell in study.PARITY.cells}
    assert cells == {
        ("G1", scenario, name) for scenario, names in study.ESTIMANDS.items() for name in names
    }
    assert study.REFERENCE_ENVIRONMENT == {reference.MUTATION_ENV: "none"}
