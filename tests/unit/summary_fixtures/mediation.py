"""Static mediation fits, whose summaries the contract test checks (X5).

A direct fit of :class:`~cleverly.estimators.MediationTMLE` of the natural effects, and the
interventional effects fitted through :class:`~cleverly.CausalStudy` with a study protocol,
each on the capability sweep's 400-row draw with explicit fast learners.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from cleverly._summary import vocabulary
from tests.unit import _capability_sweep_support as sweep
from tests.unit.summary_fixtures import Case
from tests.unit.summary_fixtures._check_fidelity import header_values

__all__ = ["FIXTURES"]

_NAMES = ("Y", "A", "W", "M1", "M2", "Z")


def read_mediation(result: Any, text: str) -> None:
    """Check every header value and every estimates cell against the result.

    Parameters
    ----------
    result : MediationResult
        The fit.
    text : str
        Its short summary.
    """
    import pandas as pd

    from tests.unit.test_summary_contract import _check_fidelity

    facts = header_values(text)
    data = result.data
    assert facts[vocabulary.ROWS] == f"{data.n:,}"
    assert facts[vocabulary.MEDIATION_MEDIATORS] == ", ".join(data.mediator_columns)
    if data.confounder_name is not None:
        assert facts[vocabulary.MEDIATION_CONFOUNDER] == data.confounder_name
    folds = result.nuisance.folds.n_folds
    assert facts[vocabulary.OUT_OF_FOLD] == (f"{folds} folds" if result.cross_fitted else "no")
    frame = pd.concat([estimate.to_frame() for estimate in result.estimates.values()])
    _check_fidelity(SimpleNamespace(to_frame=lambda: frame), text)


def study() -> Any:
    """The interventional effects through ``CausalStudy``, with a study protocol."""
    from cleverly import CausalStudy, InterventionalMediation, MediatedTreatment
    from tests.unit.summary_fixtures.setup import protocol

    effect = CausalStudy(
        sweep._mediation_frame(),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
        protocol=protocol(
            treatment_strategies=["Treatment given", "Treatment withheld"],
            treatment_versions=["Given once", "Not given"],
        ),
    ).identify(InterventionalMediation())
    return effect.estimate(**sweep._mediation_learners(), n_folds=2, random_state=0)


FIXTURES: dict[str, Any] = {
    "direct": Case(sweep.fit_mediation_natural, names=_NAMES, fidelity=read_mediation),
    "study": Case(study, names=_NAMES, fidelity=read_mediation),
}
