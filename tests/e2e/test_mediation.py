"""Each mediation family's fit end to end through ``CausalStudy``, against a law whose truth is enumerated.

The finite law of :mod:`tests.discrete_law_mediation` is sampled with replacement, so the
sample's law is not the population's.  A cross-fitted fit with saturated learners must solve
every tilt, land within sampling error of the enumerated blocks, and survive a save and load.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import cleverly
from cleverly import (
    CausalStudy,
    CrossFitting,
    InterventionalMediation,
    MediatedTreatment,
    ModelSpec,
    NaturalMediation,
    TMLEMethod,
)
from tests import discrete_law_mediation as law_module
from tests.unit._mediation_support import CellMean


def _sample(law: law_module.MediationLaw, n: int, seed: int) -> pd.DataFrame:
    frame = law.frame()
    rng = np.random.default_rng(seed)
    return frame.iloc[rng.integers(0, len(frame), size=n)].reset_index(drop=True)


FAMILIES = [
    pytest.param(law_module.draw, "Z", InterventionalMediation, "ite", id="interventional"),
    pytest.param(law_module.no_z, None, NaturalMediation, "nte", id="natural"),
]


@pytest.mark.parametrize(("make_law", "confounder", "estimand", "total"), FAMILIES)
def test_a_sampled_law_is_estimated_within_sampling_error(
    tmp_path, make_law, confounder, estimand, total
) -> None:
    law = make_law()
    study = CausalStudy(
        _sample(law, 4000, seed=11),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder=confounder,
        ),
    )
    roles = ["outcome_learner", "treatment_learner", "pseudo_learner"]
    if confounder is not None:
        roles.append("intermediate_learner")
    method = TMLEMethod(
        models=ModelSpec(**{name: CellMean() for name in roles}),
        cross_fitting=CrossFitting(n_folds=5),
    ).with_overrides(random_state=3)
    result = study.identify(estimand()).estimate(method)
    assert max(result.scores.values()) < 1e-10
    for name, value in zip(list(result.estimates)[:3], law_module.truth(law), strict=True):
        estimate = result[name]
        assert abs(estimate.psi - value) < 4.0 * estimate.std_error, name
    assert result.validate().passed
    path = tmp_path / "mediation.cleverly"
    result.save(path)
    loaded = cleverly.load(path)
    assert loaded[total].psi == result[total].psi
    assert isinstance(loaded.identified_effect.estimand, estimand)
    assert loaded.identified_effect.functional.mediators == ("M1", "M2")
