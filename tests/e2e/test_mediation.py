"""A mediation fit end to end through ``CausalStudy``, against a law whose truth is enumerated.

The finite law of :mod:`tests.discrete_law_mediation` is sampled with replacement, so the
sample's law is not the population's.  A cross-fitted fit with saturated learners must solve
every tilt, land within sampling error of the enumerated blocks, and survive a save and load.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import cleverly
from cleverly import (
    CausalStudy,
    CrossFitting,
    InterventionalMediation,
    MediatedTreatment,
    ModelSpec,
    TMLEMethod,
)
from tests import discrete_law_mediation as law_module
from tests.unit._mediation_support import CellMean


def _sample(n: int, seed: int) -> pd.DataFrame:
    law = law_module.draw()
    frame = law.frame()
    rng = np.random.default_rng(seed)
    return frame.iloc[rng.integers(0, len(frame), size=n)].reset_index(drop=True)


def test_a_sampled_law_is_estimated_within_sampling_error(tmp_path) -> None:
    study = CausalStudy(
        _sample(4000, seed=11),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
    )
    learners = {
        name: CellMean()
        for name in (
            "outcome_learner",
            "treatment_learner",
            "intermediate_learner",
            "pseudo_learner",
        )
    }
    method = TMLEMethod(
        models=ModelSpec(**learners),
        cross_fitting=CrossFitting(n_folds=5),
    ).with_overrides(random_state=3)
    result = study.identify(InterventionalMediation()).estimate(method)
    assert max(result.scores.values()) < 1e-10
    truth = law_module.truth(law_module.draw())
    for name, value in zip(list(result.estimates)[:3], truth, strict=True):
        estimate = result[name]
        assert abs(estimate.psi - value) < 4.0 * estimate.std_error, name
    assert result.validate().passed
    path = tmp_path / "mediation.cleverly"
    result.save(path)
    loaded = cleverly.load(path)
    assert loaded["ite"].psi == result["ite"].psi
    assert loaded.identified_effect.functional.mediators == ("M1", "M2")
