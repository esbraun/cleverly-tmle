r"""Property families of ``deep-ltmle-crossfit`` (X94 part (c), study S-c).

One family, ``interval_calibration``, with one cell per target of
:data:`~tests.studies.deep_ltmle_crossfit.TARGETS` and per arm.  Every arm fits each draw at
n = 2,000 with the same outer folds, and the arms that read a network share J's
(:func:`~tests.studies.deep_ltmle_crossfit.shared_networks`).

=====================  =====  =========================================================
cell kind              arm    rule
=====================  =====  =========================================================
``joint_default``      J      positive: the shared calibration rule on the 99% intervals
                              of the SE ratio and the coverage
``joint_declared``     K      positive: the same rule
``shipped_declared``   K0     diagnostic: published, no verdict (the red-cell diagnosis)
``wrong_treatment``    M      diagnostic: published, no verdict
``observed_pass_       X1     control where the pilot gates it (:data:`X_GATED`): the upper
control``                     99% bound of the coverage below the calibration band.
                              Diagnostic elsewhere
``shifted_read_        X2     as X1
control``
=====================  =====  =========================================================

**The paired shift.**  X94 plan 5.1 gates each mutation first on its paired shift against M,
``|mean(X - M)| > c * MCSE``, and second on its coverage.  The shared framework has no paired
family that reads a reporting arm as its reference, so the declared run gates the coverage rule
only, and the shift selects the gated targets in the pilot
(:func:`tests.studies.deep_ltmle_crossfit_pilot.select_gates`), which the design test recomputes
from the pilot's committed paired draws.  The run publishes each X cell's rows, so the shift at
the declared ``R`` is recomputable from ``property-replicates.parquet``.

**Streams.**  Replicate ``r`` draws ``stream_seed(STUDY, "property_sample", r)`` and fits with
outer folds and the network seed ``stream_seed(STUDY, "property_fit", r)``.  The pilot draws
from ``stream_seed(STUDY, "pilot", ...)``, disjoint from both (the architecture invariant "Keep
feature selection separate from statistical certification").
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import deep_ltmle_crossfit as study
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyCell, replicate_row
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    calibration_verdicts,
    finish,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAILURE_BOUND = study.FAILURE_BOUND
FAMILY = "interval_calibration"
N = study.PRIMARY_N
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: Each arm's cell kind.
KIND: dict[str, str] = {
    "J": "joint_default",
    "K": "joint_declared",
    "K0": "shipped_declared",
    "M": "wrong_treatment",
    "X1": "observed_pass_control",
    "X2": "shifted_read_control",
}
POSITIVE_KINDS = (KIND["J"], KIND["K"])


def role_of(arm: str, target: str) -> str:
    """A cell's role: a gated arm is positive, a gated X cell a control, the rest diagnostic."""
    if arm in study.GATED_ARMS:
        return "positive"
    if arm in study.CONTROL_ARMS and (arm, target) in study.X_GATED:
        return "control"
    return DIAGNOSTIC_ROLE


def cell(arm: str, target: str) -> str:
    return f"{target}__{KIND[arm]}"


def sample_seed(replicate: int) -> int:
    return stream_seed(STUDY, "property_sample", replicate)


def fit_seed(replicate: int) -> int:
    return stream_seed(STUDY, "property_fit", replicate) % (2**31 - 1)


def declared_replicates() -> int:
    """The declared count, refused until the pilot sets it."""
    if study.DECLARED_REPLICATES is None:
        raise RuntimeError(
            "deep-ltmle-crossfit is declared and not sized: run the pilot "
            "(python -m tests.studies.deep_ltmle_crossfit_pilot) and declare R before the run"
        )
    return study.DECLARED_REPLICATES


class DeclaredLaw:
    """The law of :mod:`tests.studies.deep_ltmle_crossfit`, as a cell's ``dgp``."""

    name = "deep_ltmle_survival"

    def truth(self) -> dict[str, float]:
        return dict(study.TRUTH)


def declared_cells(replicates: int | None = None) -> tuple[PropertyCell, ...]:
    """Every cell, with its role: positives J and K, gated X controls, diagnostics the rest."""
    count = study.DECLARED_REPLICATES or study.PLANNING_REPLICATES
    return tuple(
        PropertyCell(
            property=FAMILY,
            cell=cell(arm, target),
            dgp=DeclaredLaw(),
            outcome_learner=lambda: None,
            treatment_learner=lambda: None,
            n=N,
            replicates=count if replicates is None else replicates,
            seed=sample_seed(0),
            role=role_of(arm, target),
            estimand=estimand,
        )
        for target, estimand in study.TARGETS.items()
        for arm in study.ARMS
    )


def rows_of(
    fits: dict[str, Any], replicate: int, requested: int, n: int = N
) -> list[dict[str, Any]]:
    """One draw's rows: every arm at every target."""
    rows = []
    for target, estimand in study.TARGETS.items():
        for arm, result in fits.items():
            rows.append(
                replicate_row(
                    property_name=FAMILY,
                    cell=cell(arm, target),
                    role=role_of(arm, target),
                    replicate=replicate,
                    n=n,
                    requested=requested,
                    truth=study.TRUTH[estimand],
                    estimate=result[estimand],
                    alpha=STUDY.margins.alpha,
                )
            )
    return rows


_Key = tuple[int, int, int]


def _draw(key: _Key) -> pd.DataFrame:
    replicate, n, _ = key
    return study.sample(n, sample_seed(replicate))


def _fit(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    replicate, n, requested = key
    return rows_of(study.fit_all(frame, fit_seed(replicate)), replicate, requested, n)


def _cells_of(key: _Key) -> list[str]:
    return [f"{FAMILY}/{cell(arm, target)}" for target in study.TARGETS for arm in study.ARMS]


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every arm on each draw; ``budget`` caps the draws (a smoke keeps nothing)."""
    requested = declared_replicates() if budget is None else budget
    keys: list[_Key] = [(r, N, requested) for r in range(requested)]
    outcomes = fit_properties(
        keys,
        _fit,
        cells_of=_cells_of,
        cell_of=lambda key: _cells_of(key)[0],
        replicate_of=lambda key: key[0],
        n_jobs=n_jobs,
        draw=_draw,
        seed_of=lambda key: sample_seed(key[0]),
    )
    rows = pd.DataFrame([row for result in outcomes for row in result])
    return rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    calibration_verdicts(summary, margins=STUDY.margins, positive_suffix=POSITIVE_KINDS)
    return finish(summary, rates)


#: The failure accounting's declared rules: the shared calibration rule, with no efficiency band.
PROPERTY_RULES = (property_verdicts.calibration_rule(efficiency_band=None),)

__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_RULES",
    "PROPERTY_WITNESS",
    "declared_cells",
    "generate_property_rows",
    "rows_of",
    "summarize_properties",
]
