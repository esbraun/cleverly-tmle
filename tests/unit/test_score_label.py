"""A fit whose score equation is unsolved reads experimental (X150-F6).

``score_check()`` is the test of whether targeting solved the equations an estimate relies on,
and ``summary()`` already warns from it. A fit that fails it keeps its row, reads experimental
and names the unsolved equations. The verdict is made once per fit, before the band and the
bootstrap, so every record of the fit and every caller that passes its saved conditions back
states it once.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest

import cleverly.validation.score as score_module
from cleverly._support import SCORE_OPENING, is_score_condition, score_reason
from cleverly.sensitivity._derived import _derived_risk_ratio
from tests.unit.test_truncation_label import _fit


def _labels(result: Any) -> set[str]:
    return {estimate.support.label for estimate in result.estimates.values()}


def _counts(result: Any) -> set[int]:
    return {estimate.support.reason.count(SCORE_OPENING) for estimate in result.estimates.values()}


#: The subject is the score label, which the sparse-arm label (X151-F5, tested in
#: tests/unit/test_arm_leverage.py) would mask on these small in-sample fits.
pytestmark = pytest.mark.usefixtures("without_sparse_arm_label")


class TestTheVerdict:
    def test_an_untargeted_fit_reads_experimental_and_keeps_its_row(self) -> None:
        targeted = _fit()
        assert targeted.score_verdict.passed and _labels(targeted) == {"supported"}
        untargeted = _fit(max_iter=0)
        assert not untargeted.score_verdict.passed
        assert _labels(untargeted) == {"experimental"}
        rows = {e.support.row for e in untargeted.estimates.values()}
        assert rows == {e.support.row for e in targeted.estimates.values()} != {None}
        assert _counts(untargeted) == {1}
        conditions = untargeted.config.support_conditions
        assert [is_score_condition(c) for c in conditions] == [True]
        assert conditions[0].roadmap is None

    def test_the_band_and_the_bootstrap_state_it_once(self) -> None:
        result = _fit(max_iter=0, n_bootstrap=20)
        assert result.simultaneous is not None
        assert result.simultaneous.support.reason.count(SCORE_OPENING) == 1
        for estimate in result.estimates.values():
            assert estimate.bootstrap.support.reason.count(SCORE_OPENING) == 1

    def test_fold_reports_carry_the_fit_record(self) -> None:
        result = _fit(max_iter=0, cross_fit=True, cv_evaluation=True, estimands=("ate",))
        assert result.cv_targeting is not None
        for report in (result.cv_targeting.pooled, result.cv_targeting.fold_evaluated):
            assert {e.support.reason.count(SCORE_OPENING) for e in report.values()} == {1}

    def test_a_saved_result_keeps_the_label(self, tmp_path: Any) -> None:
        import cleverly

        result = _fit(max_iter=0, estimands=("ate",))
        path = tmp_path / "fit.cleverly"
        result.save(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loaded = cleverly.load(path)
        assert loaded.estimates["ate"].support == result.estimates["ate"].support

    def test_the_deliberate_mutation_drops_the_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys

        # ``cleverly.estimators.tmle`` names the function, so read the module itself.
        monkeypatch.setattr(sys.modules["cleverly.estimators.tmle"], "score_reason", lambda c: None)
        assert _labels(_fit(max_iter=0)) == {"supported"}

    def test_a_check_that_cannot_run_leaves_the_label(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(result: Any, **kwargs: Any) -> Any:
            raise RuntimeError("refused")

        monkeypatch.setattr(score_module, "score_check", refuse)
        assert _labels(_fit(max_iter=0)) == {"supported"}

    def test_a_constant_arm_cell_is_left_to_its_status(self) -> None:
        # The cell's equation cannot be solved, and constant_arm_cell_plugin already withholds
        # the intervals that read it; ey0 keeps its interval and its label.
        from tests.unit._capability_sweep_support import fit_constant_arm_cell

        result = fit_constant_arm_cell()
        assert not result.score_verdict.passed
        assert _counts(result) == {0}
        assert result.estimates["ey0"].support.label == "supported"

    def test_the_projections_carry_the_fit_record(self) -> None:
        result = _fit(max_iter=0, cross_fit=True, cv_evaluation=True, estimands=("ate",))
        assert result.cv_targeting is not None
        for name, estimate in result.cv_targeting.pooled.items():
            assert estimate.support == result.estimates[name].support

    def test_the_reason_skips_rows_that_are_not_equations(self) -> None:
        from types import SimpleNamespace

        def row(kind: str, passed: bool) -> Any:
            return SimpleNamespace(name=kind, kind=kind, passed=passed, score=3.0, threshold=1.0)

        defect = SimpleNamespace(rows=(row("identity", False), row("fluctuation", True)))
        assert score_reason(defect) is None
        unsolved = SimpleNamespace(rows=(row("correction", False),))
        assert "correction: the largest score is 3 times" in str(score_reason(unsolved))


class TestPassedBack:
    """Callers that retarget the fit inherit its verdict once and never raise on repeats."""

    def test_a_repeated_fit_derives_and_sweeps_with_one_sentence(self) -> None:
        result = _fit(
            max_iter=0,
            cross_fit=True,
            n_folds=5,
            repeats=3,
            simultaneous=False,
            estimands=("ate", "ey1", "ey0"),
        )
        assert _counts(result) == {1}
        for repeat in result._repeats:
            assert repeat.estimates is not None
            for estimate in repeat.estimates.values():
                assert estimate.support.reason.count(SCORE_OPENING) == 1
        ratio = _derived_risk_ratio(result, "ate")
        assert ratio.support.reason.count(SCORE_OPENING) == 1
        lower = float(result.config.g_bounds[0])
        frame = result.diagnostics.truncation_curve([0.05, lower]).to_frame()
        for reason in frame["support_reason"]:
            assert isinstance(reason, str) and reason.count(SCORE_OPENING) == 1

    def test_a_solved_fit_derives_with_no_sentence(self) -> None:
        result = _fit(
            cross_fit=True, repeats=3, simultaneous=False, estimands=("ate", "ey1", "ey0")
        )
        assert SCORE_OPENING not in _derived_risk_ratio(result, "ate").support.reason


class TestOtherEstimators:
    def test_drtmle_reads_the_condition(self) -> None:
        from sklearn.linear_model import LinearRegression

        from cleverly.estimators import DRTMLE
        from tests.unit.test_truncation_label import _frame, _glm

        settings = {
            "outcome_learner": _glm(),
            "treatment_learner": _glm(),
            "reduced_outcome_learner": LinearRegression(),
            "reduced_mechanism_residual_learner": LinearRegression(),
            "estimands": ("ate",),
            "cross_fit": False,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits = {
                cap: DRTMLE(**settings, max_iter=cap).fit(_frame(), outcome="Y", treatment="A")
                for cap in (0, 20)
            }
        unsolved, solved = fits[0].single(), fits[20].single()
        assert solved.score_verdict.passed and _labels(solved) == {"supported"}
        assert not unsolved.score_verdict.passed and _counts(unsolved) == {1}
        assert unsolved.estimates["ate"].support.row == solved.estimates["ate"].support.row

    def test_a_two_phase_fit_reads_its_own_equations(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from cleverly.estimators import two_phase
        from tests.unit import test_two_phase as design

        original = two_phase.augmented

        def zero_off_phase(
            estimates: Any, basis: Any, fit: Any, selected: Any, sampling: Any
        ) -> Any:
            return original(estimates, basis, fit * selected[:, None], selected, sampling)

        monkeypatch.setattr(two_phase, "augmented", zero_off_phase)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = design._oracle_fit()
        # The inner pass solves its equations; the mutated outer influence curve does not.
        assert not result.score_verdict.passed
        support = result.estimates["ate"].support
        assert support.row is not None and support.label == "experimental"
        assert support.reason.count(SCORE_OPENING) == 1
