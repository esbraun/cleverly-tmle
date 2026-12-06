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
    IncrementalMediation,
    InterventionalMediation,
    MediatedTreatment,
    ModelSpec,
    NaturalMediation,
    Targeting,
    TMLEMethod,
)
from cleverly.interventions import Incremental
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


@pytest.mark.parametrize("make_law", [law_module.draw, law_module.no_z], ids=["z", "no_z"])
def test_the_incremental_effects_are_estimated_within_sampling_error(tmp_path, make_law) -> None:
    law = make_law()
    confounder = "Z" if law.has_z else None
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
    estimand = IncrementalMediation([Incremental(delta) for delta in law_module.DELTAS])
    effect = study.identify(estimand)
    methods = {record.name: record for record in effect.available_methods()}
    assert methods["tmle"].available and not methods["ipsi"].available
    result = effect.estimate(method)
    assert max(result.scores.values()) < 1e-10
    blocks = list(result.estimates)[:5]
    for name, value in zip(blocks, law_module.ipsi_truth(law), strict=True):
        estimate = result[name]
        assert abs(estimate.psi - value) < 4.0 * estimate.std_error, name
    key = result.parameter_keys["de_ipsi[odds x2]"]
    assert (key.value, key.reference) == ("odds x2", "natural")
    assert result.parameter_keys["ey_med_ipsi[odds x2|natural mediator]"].value == (
        "odds x2|natural mediator"
    )
    path = tmp_path / "incremental.cleverly"
    result.save(path)
    loaded = cleverly.load(path)
    assert loaded["te_ipsi[odds x2]"].psi == result["te_ipsi[odds x2]"].psi
    assert isinstance(loaded.identified_effect.estimand, IncrementalMediation)


def test_the_incremental_loop_reads_an_explicit_pass_cap() -> None:
    law = law_module.draw()
    study = CausalStudy(
        law.frame(),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
    )
    effect = study.identify(IncrementalMediation([Incremental(2.0)]))
    method = TMLEMethod(targeting=Targeting(max_iter=7))
    assert effect._mediation_estimator(method).resolved_max_iter == 7
    assert effect._mediation_estimator(TMLEMethod()).resolved_max_iter == 2000


def test_incremental_effects_refuse_a_treatment_with_three_levels() -> None:
    law = law_module.three_arm()
    study = CausalStudy(
        law.frame(),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
    )
    with pytest.raises(cleverly.exceptions.CapabilityError, match="binary treatment"):
        study.identify(IncrementalMediation([Incremental(2.0)]))
