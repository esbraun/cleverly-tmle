"""Downstream replay of a DR-TMLE warning above the effective-row floor."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, DRTMLEMethod, PointTreatment, load
from cleverly._inference_status import DRTMLE_SPARSE_REASON, SPARSE_ARM_STATUS
from cleverly.estimators import DRTMLE, drtmle
from cleverly.exceptions import CapabilityError
from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
from cleverly.validation import refute


def _fit() -> Any:
    # Two covariate groups with treatment frequencies 1/10 and 1/2.
    # Use the D2 procedure and sample size to isolate its inference qualification.
    frame = pd.DataFrame(
        {
            "W": np.repeat([0, 1], [320, 1680]),
            "A": np.repeat([1, 0, 1, 0], [32, 288, 840, 840]),
            "Y": np.tile([1, 0, 0, 1, 1, 0, 0, 0], 250),
        }
    )

    def logistic() -> LogisticRegression:
        return LogisticRegression(C=np.inf, max_iter=2000)

    study = CausalStudy(frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",)))
    return study.identify(ATE()).estimate(
        method=DRTMLEMethod(
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=logistic(),
            reduced_crossfit="pooled",
        ),
        outcome_learner=logistic(),
        treatment_learner=logistic(),
        n_folds=5,
        simultaneous=False,
        random_state=17,
    )


@pytest.fixture(scope="module")
def fits() -> tuple[Any, Any]:
    flagged = _fit()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(drtmle, "_with_dr_support", lambda estimates, *args: estimates)
        baseline = _fit()
    assert baseline["ate"].inference == "influence_curve"
    assert flagged["ate"].inference == SPARSE_ARM_STATUS
    assert flagged["ate"].support.reason.count(DRTMLE_SPARSE_REASON) == 1
    assert flagged["ate"].psi == baseline["ate"].psi
    assert flagged["ate"].plugin_std_error == baseline["ate"].plugin_std_error
    return baseline, flagged


def test_saved_warning_and_truncation_replay(
    fits: tuple[Any, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline, flagged = fits
    restored = load(flagged.save(tmp_path / "dr.joblib"))
    assert restored["ate"].support == flagged["ate"].support
    assert "This check leaves the standard error unchanged." in " ".join(
        str(restored.summary()).split()
    )
    frame = restored.to_frame()
    pd.testing.assert_frame_equal(frame, flagged.to_frame(), check_exact=True)
    assert frame.loc[0, "inference"] == SPARSE_ARM_STATUS
    assert frame.loc[0, "support"] == "experimental"
    assert DRTMLE_SPARSE_REASON in frame.loc[0, "support_reason"]
    assert frame.loc[0, "arm_count"] > 20
    bounds = [restored.config.g_bounds[0], 0.3]
    sweep = restored.diagnostics.truncation_curve(bounds).to_frame()
    fitted, changed = sweep.sort_values("bound").to_dict("records")
    assert fitted["support_reason"] == restored["ate"].support.reason
    assert DRTMLE_SPARSE_REASON not in changed["support_reason"]
    assert "truncated at g_bounds=(0.3, 0.7)" in changed["support_reason"]
    assert changed["psi"] != fitted["psi"]
    monkeypatch.setattr(drtmle, "_with_dr_support", lambda estimates, *args: estimates)
    control = baseline.diagnostics.truncation_curve(bounds).to_frame()
    numbers = ["psi", "std_err", "ci_lower", "ci_upper"]
    pd.testing.assert_frame_equal(sweep[numbers], control[numbers], check_exact=True)


def test_confounding_replay(fits: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    baseline, flagged = fits
    module = import_module("cleverly.sensitivity.simulated_confounding")
    monkeypatch.setattr(module, "_draw_latent", lambda n, *args: np.linspace(-2, 2, n))
    calls = []

    def replay(_self: Any, replacement: Any, **kwargs: Any) -> Any:
        calls.append(replacement.outcome)
        return {"ate": replace(flagged["ate"], psi=0.1)}

    monkeypatch.setattr(DRTMLE, "refit", replay)
    grid = ConfounderStrengthGrid(treatment=(0.0,), outcome=(0.0, 0.2))

    def surface(result: Any) -> Any:
        return simulated_confounding(result, grid=grid, random_state=17)

    for result in fits:
        with pytest.raises(CapabilityError) as error:
            surface(replace(result, identified_effect=None))
        assert str(error.value) == (
            "simulated_confounding needs identification metadata for a backdoor parameter; "
            "this result records none"
        )
    observed = surface(flagged)
    assert observed.complete
    assert observed.cells[0].estimate == flagged["ate"].psi
    assert observed.cells[1].estimate == 0.1
    assert observed.cells[1].displacement == 0.1 - flagged["ate"].psi
    assert observed.cells == surface(baseline).cells
    assert len(calls) == 2
    assert not np.array_equal(calls[0], flagged.data.outcome)
    np.testing.assert_array_equal(*calls)


def test_d2_placebo_uses_original_status_and_keeps_raw_reading(
    fits: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline, flagged = fits
    module = import_module("cleverly.validation.refute")
    monkeypatch.setattr(module, "_placebo_data", lambda data, *args: data)
    values = tuple((i - 9) * 0.001 for i in range(20))

    def reading(original: Any, refit: Any) -> Any:
        sequence = iter(values)

        def replay(*args: Any, **kwargs: Any) -> Any:
            return {"ate": replace(refit["ate"], psi=next(sequence))}

        monkeypatch.setattr(DRTMLE, "refit", replay)
        return refute(original, tests=("placebo",), n_replicates=20, random_state=17)["placebo"]

    control = reading(baseline, baseline)
    assert control.passed is True, control.scope_sentence
    assert control.statistic is not None and 0 < control.statistic_pvalue < 1
    for original, refit in ((baseline, flagged), (flagged, baseline), (flagged, flagged)):
        test = reading(original, refit)
        assert test.values == control.values == values
        assert (
            test.standard_errors
            == control.standard_errors
            == (baseline["ate"].plugin_std_error,) * 20
        )
        assert test.statistic == control.statistic
        assert test.statistic_pvalue == control.statistic_pvalue
        if original is flagged:
            assert test.passed is None
            assert "inference status 'sparse_arm_plugin'" in test.scope_sentence
        else:
            assert test.passed is True
