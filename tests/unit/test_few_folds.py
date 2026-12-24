"""One cross-fitted split of two to four folds is refused for the four measured estimators (X310)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.exceptions import MethodConfigurationError
from cleverly.interventions import Incremental
from cleverly.learners import GLM, SplitPlan, crossfit, random_partition
from cleverly.learners.crossfit import FitSplits, refuse_few_folds
from cleverly.longitudinal import IPSI, LTMLE, SDR
from cleverly.longitudinal.collaborative import SurvivalCTMLE
from cleverly.longitudinal.drift import SurvivalDRTMLE
from cleverly.riesz.engine import RieszTMLE
from tests import few_folds
from tests.studies.fold_floor import few_folds_allowed

REFUSED = "cross-fits one split of {} folds"
ESTIMATORS = (TMLE, LTMLE, SDR, IPSI)


def _frame(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 0.5, n)
    l2 = w + a1 + rng.normal(size=n)
    a2 = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-0.4 * l2 - 0.3 * a2)))
    frame = pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})
    return frame.assign(few=np.arange(n) % 3)


def _estimator(kind: Any, **settings: Any) -> Any:
    learners: dict[str, Any] = {
        "outcome_learner": GLM(),
        "treatment_learner": GLM(),
        "random_state": 0,
        "simultaneous": False,
    }
    if kind is TMLE:
        return TMLE(estimands=("ate",), **learners, **settings)
    learners["pseudo_learner"] = GLM()
    if kind is IPSI:
        return IPSI({"tilted": (Incremental(2.0),) * 2}, **learners, **settings)
    return kind({"always": 1}, **learners, **settings)


def _columns(kind: Any, **extra: Any) -> dict[str, Any]:
    if kind is TMLE:
        return {"outcome": "Y", "treatment": "A2", "covariates": ["W", "L2"], **extra}
    return {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W"],
        "time_varying": [[], ["L2"]],
        **extra,
    }


def _fit(kind: Any, cluster: str | None = None, **settings: Any) -> Any:
    extra = {} if cluster is None else {"id": cluster}
    result = _estimator(kind, **settings).fit(_frame(), **_columns(kind, **extra))
    return result.single() if kind is TMLE else result


@pytest.mark.parametrize("folds", [2, 3, 4])
@pytest.mark.parametrize("kind", ESTIMATORS)
def test_one_split_of_two_to_four_folds_is_refused(kind: Any, folds: int) -> None:
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(folds)) as raised:
        _fit(kind, n_folds=folds)
    text = str(raised.value)
    assert text.startswith(kind.__name__)
    assert "n_folds >= 5" in text
    assert ("cross_fit=False" if kind is TMLE else "n_folds=1") in text


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_five_folds_an_in_sample_fit_and_several_splits_run(kind: Any) -> None:
    in_sample = {"cross_fit": False} if kind is TMLE else {"n_folds": 1}
    settings: list[dict[str, Any]] = [{"n_folds": 5}, in_sample, {"n_folds": 2, "repeats": 3}]
    for options in settings:
        assert _fit(kind, **options).estimates


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_the_realized_count_is_read(kind: Any) -> None:
    """Three clusters cap ten folds at three."""
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(3)):
        _fit(kind, cluster="few", n_folds=10)


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_a_refit_on_frozen_splits_is_refused(kind: Any) -> None:
    result = _fit(kind, n_folds=5)
    split = random_partition(240, 2, seed=1)
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
        result.estimator.refit(result.data, frozen_folds=(split,), frozen_seeds=(1,))
    # The marker of a refuter's sliced splits passes, and the estimator of the fit is not changed.
    sliced = FitSplits((split,))
    result.estimator.refit(result.data, frozen_folds=sliced, frozen_seeds=(1,))
    assert not result.estimator._exempt_fold_floor


def test_a_supplied_plan_is_refused() -> None:
    plan = SplitPlan.from_folds([random_partition(240, 2, seed=1)])
    with pytest.raises(MethodConfigurationError, match=REFUSED.format(2)):
        _fit(TMLE, n_folds=2, split_plan=plan)


def test_copies_of_one_split_are_one_split() -> None:
    split = random_partition(12, 2, seed=1)
    swapped = crossfit.Folds(1 - np.asarray(split.assignment), 2)
    options = {"estimator": "TMLE", "in_sample": "fit in sample"}
    for splits in ([split], [split, split], [split, swapped]):
        with pytest.raises(MethodConfigurationError):
            refuse_few_folds(splits, **options)
    refuse_few_folds([split, random_partition(12, 2, seed=2)], **options)


def test_fold_evaluated_targeting_runs_at_two_folds() -> None:
    assert _fit(TMLE, n_folds=2, cv_evaluation=True).estimates


@pytest.mark.parametrize("kind", [CTMLE, DRTMLE, RieszTMLE, SurvivalCTMLE, SurvivalDRTMLE])
def test_engines_with_another_correction_are_exempt(kind: Any) -> None:
    assert kind._exempt_fold_floor


@pytest.mark.parametrize("kind", ESTIMATORS)
def test_the_floor_is_the_only_refusal_of_two_folds(kind: Any) -> None:
    """The control: with the floor at two the same fit runs."""
    with few_folds_allowed():
        assert _fit(kind, n_folds=2).estimates
    assert crossfit.MIN_SINGLE_SPLIT_FOLDS == 5


def test_every_listed_module_exists() -> None:
    """And the helper that reads the list lowers the floor for no other module than its readers."""
    assert all((few_folds.ROOT / name).is_file() for name in few_folds.modules())
    assert not few_folds.allowed(Path(__file__).resolve())
