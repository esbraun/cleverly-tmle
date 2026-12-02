"""The RM30 study harness, seed rules, reading table and run form, without a study run.

Every fit here draws from a throwaway seed at a small size, and no test prints or asserts a
bias, a coverage or an SE ratio.  The declared seeds are only computed, never drawn from.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.canonical import declared_run, learned_rule_run
from tests.canonical.regenerate import ARTIFACT_NAMES
from tests.studies import _learned_rule_law as law
from tests.studies import fold_evaluated_strata as strata
from tests.studies import learned_regimen_ltmle as regimen
from tests.studies import learned_rule_arms as arms
from tests.studies import learned_rule_compositions as compositions
from tests.studies import learned_rule_contrast as contrast
from tests.studies import learned_rule_cvtmle as gated
from tests.studies import learned_rule_cvtmle_boundary as boundary
from tests.studies import learned_rule_cvtmle_properties as properties
from tests.studies import learned_rule_ep as ep
from tests.studies import learned_rule_in_sample as in_sample
from tests.studies import learned_rule_intermediate as intermediate
from tests.studies import learned_rule_learners as learners
from tests.studies import learned_rule_optimal_compositions as optimal_compositions
from tests.studies import learned_rule_optimal_value as optimal
from tests.studies import learned_rule_ovb_limits as ovb_limits
from tests.studies import learned_rule_split_mean as split_mean
from tests.studies import learned_rule_stacked as stacked
from tests.studies import learned_rule_strata as learned_strata
from tests.studies.evidence import manifest
from tests.studies.evidence.inference import Interval
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import replicate_seed, stream_seed

#: Throwaway seeds, far from every declared and pilot seed.
THROWAWAY = 9_990_000
N = 400


@pytest.fixture(scope="module")
def fitted() -> tuple[pd.DataFrame, object]:
    frame = law.draw("non_exceptional", N, THROWAWAY)
    return frame, law.fit(frame, law.outcome_learner(), THROWAWAY + 1)


class TestTheSeedRules:
    def test_rule_l3_moves_only_the_calibration_cell(self) -> None:
        assert properties.suffixes(gated.STUDY) == properties.DECLARED_SUFFIXES
        moved = {key for key, suffix in properties.DECLARED_SUFFIXES.items() if suffix}
        assert moved == {("interval_calibration", "non_exceptional__correctly_specified")}

    def test_the_collision_that_moved_it_is_real(self) -> None:
        """The nonzero witness: the unmoved label repeats a primary sample."""
        label = ("property_sample", "interval_calibration", "non_exceptional__correctly_specified")
        assert stream_seed(gated.STUDY, *label, 4_893) == replicate_seed(
            gated.STUDY, "non_exceptional", 4_696
        )
        assert stream_seed(gated.STUDY, *label, 4_893, "retry", 1) != replicate_seed(
            gated.STUDY, "non_exceptional", 4_696
        )

    def test_the_declared_fold_seeds_hold_one_equal_pair(self) -> None:
        seeds = [
            stream_seed(record, "fold_partition", "primary", scenario, r)
            for record in (gated.STUDY, boundary.STUDY)
            for scenario in record.scenarios
            for r in range(6_000)
        ]
        resolved = properties.suffixes(gated.STUDY)
        for draw in properties.PROPERTY_DRAWS:
            suffix = resolved[draw.family, draw.label]
            seeds += [
                stream_seed(gated.STUDY, "fold_partition", draw.family, draw.label, r, *suffix)
                for r in range(draw.replicates)
            ]
        assert (len(seeds), len(set(seeds))) == (64_310, 64_309)

    def test_no_smoke_sample_seed_is_declared(self) -> None:
        declared = learned_rule_run.declared_sample_seeds()
        # RM30's gated and boundary studies, then X11's learned-rule-compositions: 12,000
        # primary and 36,255 property seeds, of which one coincides between
        # clustered__declared and clustered_few__declared. Those cells draw the same law at two
        # sizes and cluster sizes, so the two samples share a prefix of their uniform draws; one
        # replicate of 8,400 in each cell makes the dependence negligible. X11's
        # learned-rule-split-mean adds 4,000 primary and 12,800 property seeds, none shared.
        # X11's learned-rule-learners adds 4,000 primary and 18,400 property seeds (14,400 gated
        # at n = 4,000 and 4,000 of the n = 1,000 diagnostic cells), of which one
        # (weighted_classification__declared replicate 732, n = 4,000) equals the sample seed of
        # learned-rule-compositions' clustered replicate 2,444 (n = 2,000). The two draws share
        # their first 2,000 values of W1 and nothing else (``test_learned_rule_learners_design``).
        # X11's fold-evaluated-strata (X28) adds 8,000 primary and 40,000 property seeds, of
        # which two equal a seed of learned-rule-split-mean or learned-rule-cvtmle and share
        # only their first 1,000 values of W1 (``test_fold_evaluated_strata_design``).
        # X11's learned-rule-strata (X11 PR E2) adds 8,000 primary and 70,800 property seeds,
        # of which one pair coincides within the study (primary weighted replicate 642 and
        # calibration unweighted replicate 4,245 draw the same rows-only sample) and none with
        # another study (``test_learned_rule_strata_design``). X11's learned-rule-stacked (X11 PR
        # F1) adds 6,000 primary and 26,400 property seeds, of which four equal a seed of
        # another X11 study (``test_learned_rule_stacked_design``). X11's learned-rule-in-sample
        # (X11 PR F2) adds 28,800 primary and 16,800 property seeds, of which one pair coincides
        # inside the study and two equal a seed of another X11 study
        # (``test_learned_rule_in_sample_design``). X11's learned-rule-contrast (X11 PR G) adds
        # 1,200 primary and 10,000 property seeds, of which one equals a seed of
        # fold-evaluated-strata and shares only its first 1,000 values of W1
        # (``test_learned_rule_contrast_design``). X11's learned-rule-arms (X11 PR H) adds 1,200
        # primary and 5,600 property seeds, none of which equals another X11 study's seed
        # (``test_learned_rule_arms_design``). X11's learned-rule-optimal-value (X11 PR I) adds
        # 1,600 primary and 16,800 property seeds, none of which equals another X11 study's seed
        # (``test_learned_rule_optimal_value_design``). X11's learned-rule-intermediate (X11 PR J)
        # adds 1,200 primary and 31,200 property seeds, none of which equals another X11 study's
        # seed (``test_learned_rule_intermediate_design``).
        # X11's learned-regimen-ltmle (X11 PR K) adds 1,200 primary and 15,200 property seeds,
        # none of which equals another X11 study's seed (``test_learned_regimen_ltmle_design``).
        # P1 PR-c's learned-rule-ep adds 4,000 primary and 28,500 property seeds, none of which
        # equals another learned-rule study's seed (``test_learned_rule_ep_design``).
        # X11's learned-rule-optimal-compositions (X11 (f3), PR 2) adds 22,000 primary and 51,200
        # property seeds, none of which equals another X11 study's seed or a committed X11 pilot's
        # (``test_learned_rule_optimal_compositions_design``).
        # T58's learned-rule-contrast-comparators adds 1,600 primary and 15,200 property seeds,
        # none of which equals another X11 study's seed
        # (``test_learned_rule_contrast_comparators_design``).
        # X11's learned-rule-ovb-limits (X11 (n2)) adds 24,000 primary and 42,000 property
        # seeds, none of which equals another X11 study's seed
        # (``test_learned_rule_ovb_limits_design``).
        # X11's learned-regimen-ltmle-three-node (X11 (b2)(1)) adds 1,200 primary and 15,600
        # property seeds, and its adaptive arm learned-regimen-ltmle-three-node-adaptive 1,200
        # primary and 8,400 property seeds, none of which equals another X11 study's seed
        # (``test_learned_regimen_three_node_design``,
        # ``test_learned_regimen_three_node_adaptive_design``).
        assert len(declared) == (
            46_310
            + 6_000
            + 12_000
            + 48_254
            + 16_800
            + 22_399
            + 47_998
            + 78_799
            + 32_396
            + 45_597
            + 11_199
            + 6_800
            + 18_400
            + 32_400
            + 16_400
            + 32_500
            + 73_200
            + 16_800
            + 66_000
            + 16_800
            + 9_600
        )
        for study in (
            gated,
            boundary,
            compositions,
            split_mean,
            learners,
            strata,
            learned_strata,
            stacked,
            in_sample,
            contrast,
            arms,
            optimal,
            optimal_compositions,
            intermediate,
            regimen,
            ep,
            ovb_limits,
        ):
            smoke = law.smoke_record(study.STUDY)
            seeds = {replicate_seed(smoke, s, r) for s in smoke.scenarios for r in range(32)}
            assert not seeds & declared
            # The deliberate mutation: the declared record run as a smoke would be refused.
            assert replicate_seed(study.STUDY, next(iter(study.SCENARIOS)), 0) in declared


class TestTheHarness:
    def test_the_refit_reproduces_the_fits_rule_on_every_row(self, fitted) -> None:
        _, result = fitted
        truth = law.harness(result, law.outcome_learner(), "non_exceptional")
        assert truth.rows_checked == N
        assert len(truth.fold_values) == law.N_FOLDS
        assert truth.truth == pytest.approx(np.mean(truth.fold_values), rel=1e-15)
        assert truth.oracle_se > 0.0

    def test_a_rule_that_differs_on_one_row_stops_the_replication(
        self, fitted, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, result = fitted
        honest = law.rule_of(result)

        def flipped(result: object) -> np.ndarray:
            rule = honest.copy()
            rule[7] = ~rule[7]
            return rule

        monkeypatch.setattr(law, "rule_of", flipped)
        with pytest.raises(law.HarnessMismatch, match="1 of"):
            law.harness(result, law.outcome_learner(), "non_exceptional")

    def test_the_validation_row_mutation_learns_a_different_rule(self) -> None:
        frame = law.draw("non_exceptional", N, THROWAWAY + 2)
        local = law.fit(frame, law.outcome_learner(), THROWAWAY + 3)
        mutated = law.fit(frame, law.outcome_learner(), THROWAWAY + 3, mutation=True)
        assert np.array_equal(local.nuisance.folds.assignment, mutated.nuisance.folds.assignment), (
            "the two arms must share one partition"
        )
        assert (law.rule_of(local) != law.rule_of(mutated)).any()
        truth = law.harness(mutated, law.outcome_learner(), "non_exceptional", source="validation")
        assert truth.rows_checked == N
        with pytest.raises(law.HarnessMismatch):
            law.harness(mutated, law.outcome_learner(), "non_exceptional")

    def test_the_untargeted_control_is_the_fit_without_its_fluctuation(self, fitted) -> None:
        _, result = fitted
        nuisance = result.nuisance
        rule = law.rule_of(result)
        plug_in = np.where(rule, nuisance.outcome.arms[1.0], nuisance.outcome.arms[0.0])
        folds = nuisance.folds.assignment
        expected = np.mean([plug_in[folds == v].mean() for v in range(law.N_FOLDS)])
        assert law.untargeted_estimate(result) == pytest.approx(expected, rel=1e-14)
        assert law.untargeted_estimate(result) != result.estimates[law.ESTIMAND].psi

    def test_rule_value_integrates_a_rule_on_the_declared_grid(self) -> None:
        assert law.GRID.size == 4_001
        grid = law.fixed_rule_grid(lambda w1, w2: np.ones_like(w1, dtype=bool))
        value, _ = law.rule_value(grid, "non_exceptional")
        treated = [law.qbar0(1.0, law.GRID, w2, "non_exceptional") for w2 in law.W2_LEVELS]
        assert value == pytest.approx(
            np.mean([np.trapezoid(q, law.GRID) / 2.0 for q in treated]), rel=1e-15
        )

    def test_a_primary_row_carries_its_own_truth_and_the_harness_columns(self) -> None:
        smoke = law.smoke_record(gated.STUDY)
        key = ("misspecified_limit", 0, N)
        row = law.primary_row(smoke, key, law.primary_sample(smoke, key))
        assert row["rule_rows_checked"] == N
        assert row["solver_warnings"] == 0
        assert row["covered"] == int(row["ci_lower"] <= row["truth"] <= row["ci_upper"])
        assert set(law.HARNESS_COLUMNS) <= set(row)


class TestTheBoundaryReading:
    @staticmethod
    def _rows(covered: dict[str, int], replicates: int = 6_000) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"scenario": scenario, "covered": int(index < hits)}
                for scenario, hits in covered.items()
                for index in range(replicates)
            ]
        )

    @pytest.mark.parametrize(
        ("low", "high", "expected"),
        [
            # Both conditions hold, and the first one read names the reading.
            (0.91, 0.94, "under-covers at the exceptional law"),
            (0.92, 0.96, "no under-coverage resolved at the declared budget"),
            (0.89, 0.96, "unresolved"),
        ],
    )
    def test_each_reading_is_the_first_condition_that_holds(
        self, low: float, high: float, expected: str
    ) -> None:
        assert boundary.read(Interval(low, high), "exceptional") == expected

    @pytest.mark.parametrize(
        ("hits", "expected"),
        [
            (5_400, "under-covers at the exceptional law"),
            (5_700, "no under-coverage resolved at the declared budget"),
        ],
    )
    def test_the_table_reads_the_99_percent_exact_interval(self, hits: int, expected: str) -> None:
        table = boundary.reading(self._rows({"exceptional": hits, "weak_blip": 5_700}))
        row = table.set_index("scenario").loc["exceptional"]
        assert row["reading"] == expected
        assert row["confidence_level"] == 0.99
        assert row["coverage"] == hits / 6_000

    def test_a_smoke_run_writes_no_reading(self) -> None:
        table = boundary.reading(self._rows({"exceptional": 3, "weak_blip": 4}, replicates=4))
        assert set(table["reading"]) == {boundary.SMOKE}


class TestTheRunForm:
    """What the RM30 run form adds to the shared one; ``test_declared_run.py`` tests that."""

    def _declared_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sklearn_version: str
    ) -> tuple[dict[str, Any], str]:
        """A declared run under a stand-in driver, on the installed stack but for scikit-learn.

        The declared stack is the installed one, so the only difference a run can see is the
        scikit-learn version it is given.  Returns the copied manifest and ``run.log``.
        """
        installed = {
            name: version
            for name, version in manifest.provenance().items()
            if name in learned_rule_run.DECLARED_STACK
        }
        monkeypatch.setattr(learned_rule_run, "DECLARED_STACK", installed)
        monkeypatch.setattr(importlib.import_module("sklearn"), "__version__", sklearn_version)
        output = tmp_path / "run"
        monkeypatch.setattr(sys, "argv", ["regenerate", "--output", str(output)])
        monkeypatch.setattr(declared_run, "refusals", lambda smoke: [])
        monkeypatch.setattr(declared_run, "thread_refusals", list)

        def driver(study: ModuleType, properties: ModuleType, **_: object) -> None:
            names = (*ARTIFACT_NAMES, *study.STUDY.extra_artifacts, *study.STUDY.property_artifacts)
            paths = [output / name for name in names]
            for path in paths:
                path.write_text("artifact\n", encoding="utf-8", newline="\n")
            manifest.write_manifest(output / "manifest.json", study.STUDY, paths)

        monkeypatch.setattr(declared_run, "regenerate", driver)
        learned_rule_run.run(gated, properties, here=tmp_path / "here")
        here = tmp_path / "here"
        recorded = json.loads((here / "manifest.json").read_text(encoding="utf-8"))
        return recorded, (here / "run.log").read_text(encoding="utf-8")

    def test_a_declared_run_records_its_stack_and_the_lock(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        installed = importlib.import_module("sklearn").__version__
        recorded, log = self._declared_run(monkeypatch, tmp_path, installed)
        subject = recorded["generated_with"]["subject"]
        assert subject["python"] == platform.python_version()
        for name in ("numpy", "scipy", "pandas", "joblib"):
            assert subject[name] == importlib.import_module(name).__version__, name
        assert subject["scikit_learn"] == installed
        lock = ROOT / "uv.lock"
        assert subject["dependency_lock_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
        assert recorded["generated_with"]["declared_stack"] == {
            "versions": learned_rule_run.DECLARED_STACK,
            "differences": {},
        }
        assert "warning" not in capsys.readouterr().err
        assert "warning" not in log

    def test_a_declared_run_on_another_stack_warns_and_records_the_difference(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Rule L7 is a record, not a gate: the witness is a scikit-learn no release carries."""
        declared = importlib.import_module("sklearn").__version__
        recorded, log = self._declared_run(monkeypatch, tmp_path, "0.0.0")
        assert recorded["generated_with"]["subject"]["scikit_learn"] == "0.0.0"
        assert recorded["generated_with"]["declared_stack"]["differences"] == {
            "scikit_learn": {"declared": declared, "ran": "0.0.0"}
        }
        warning = f"warning: scikit_learn is 0.0.0, not the declared {declared}"
        assert warning in capsys.readouterr().err
        assert f"note: {warning}" in log

    def test_the_declared_stack_is_the_l7_list(self) -> None:
        assert learned_rule_run.DECLARED_STACK == {
            "python": "3.13.7",
            "numpy": "2.4.6",
            "scipy": "1.18.0",
            "pandas": "3.0.5",
            "scikit_learn": "1.9.0",
            "joblib": "1.5.3",
        }

    def test_the_declared_stack_is_the_stack_of_every_committed_run(self) -> None:
        """The declared stack records what ran; each study's manifest says what that was.

        The stack is a record, not a gate: a declared run on another stack writes its manifest
        with the declared stack and each difference in ``generated_with.declared_stack``. So a
        manifest may differ from :data:`DECLARED_STACK` only when it records exactly the
        declared stack and exactly those differences. An unrecorded difference fails.
        """
        for module in (
            gated,
            boundary,
            compositions,
            split_mean,
            learners,
            strata,
            learned_strata,
            stacked,
            in_sample,
            contrast,
            arms,
            optimal,
            intermediate,
            regimen,
        ):
            path = module.STUDY.artifact("manifest.json")
            generated = json.loads(path.read_text(encoding="utf-8"))["generated_with"]
            subject = generated["subject"]
            declared = {k: v for k, v in learned_rule_run.DECLARED_STACK.items() if k in subject}
            differences = manifest.stack_differences(declared, subject)
            if differences:
                recorded = generated.get("declared_stack")
                assert recorded is not None, (module.STUDY.slug, differences)
                assert recorded["versions"] == learned_rule_run.DECLARED_STACK, module.STUDY.slug
                assert recorded["differences"] == differences, module.STUDY.slug

    def test_the_harness_check_flag_is_refused_on_a_declared_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["regenerate", "--property-harness-check", "2"])
        monkeypatch.setattr(learned_rule_run, "regenerate", pytest.fail)
        with pytest.raises(SystemExit, match="smoke-only"):
            learned_rule_run.run(gated, properties, here=gated.STUDY.artifacts)

    @pytest.mark.parametrize("learned_rule", [True, False])
    def test_the_harness_check_needs_the_rule_column_of_a_learned_rule_study(
        self, learned_rule: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A learned-rule study whose rows lost ``rule_rows_checked`` stops the check; a study
        that declares ``LEARNED_RULE = False`` (``fold-evaluated-strata``) skips the agreement."""
        module = ModuleType("tests.studies.some_properties")
        rows = pd.DataFrame({"cell": ["a__declared"], "n": [N], "solver_warnings": [0]})
        module.PROPERTY_DRAWS = ()  # type: ignore[attr-defined]
        module.suffixes = lambda record: {}  # type: ignore[attr-defined]
        module.generate_property_rows = lambda **kwargs: rows  # type: ignore[attr-defined]
        if not learned_rule:
            module.LEARNED_RULE = False  # type: ignore[attr-defined]
        record = law.smoke_record(gated.STUDY)
        if learned_rule:
            with pytest.raises(RuntimeError, match="carry no rule_rows_checked"):
                learned_rule_run._property_harness_check(module, record, 1, tmp_path, 1)
        else:
            learned_rule_run._property_harness_check(module, record, 1, tmp_path, 1)
            assert "rule agreement" not in capsys.readouterr().out
        from tests.studies import fold_evaluated_strata_properties as strata_properties

        assert strata_properties.LEARNED_RULE is False
        assert not hasattr(properties, "LEARNED_RULE")

    def test_a_smoke_study_draws_from_the_throwaway_record(self) -> None:
        smoke = law.smoke_record(gated.STUDY)
        proxy = learned_rule_run._smoke_study(gated, smoke)
        assert proxy.STUDY is smoke
        assert proxy.draw_and_fit.keywords == {"record": smoke}
        assert smoke.seed != gated.STUDY.seed
        assert smoke.resampling_seed != gated.STUDY.resampling_seed


def test_a_non_finite_untargeted_estimate_stops_the_replication(
    fitted, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, result = fitted
    monkeypatch.setattr(law.np, "mean", lambda values: float("nan"))
    with pytest.raises(RuntimeError, match="non-finite untargeted"):
        law.untargeted_estimate(result)
