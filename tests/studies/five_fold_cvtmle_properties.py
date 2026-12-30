"""Property cells of ``five-fold-cvtmle`` (X310): the ``canonical-cvtmle`` families and one band.

The shared cross-fitted cells come from :func:`tests.studies.cvtmle_properties.cells` with this
study's own seeds and replication counts, and are fitted with five folds. The joint cell is the
``default_fit`` cell of ``default-simultaneous-bands`` with ``n_folds=5``. The verdicts are the shared
ones, at the shared margins.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from tests.parallel import STUDY_JOBS
from tests.studies import cvtmle_properties
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import REPLICATE_COLUMNS, PropertyBatch, PropertyCell
from tests.studies.evidence.property_verdicts import finish, simultaneous_coverage_verdicts
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed
from tests.studies.evidence.simultaneous import (
    FAMILY,
    joint_cells,
    joint_coverage_rows,
    joint_property_cells,
)
from tests.studies.five_fold_cvtmle import N_FOLDS, STUDY, draw_from_seed, require_five_folds

#: The variant name of :mod:`tests.studies.cvtmle_properties` for this construction.
VARIANT = "stacked"

#: Replications of each cell of a shared family.
REPLICATES = {
    "double_robustness": 4_000,
    "root_n_and_efficiency": 4_000,
    "interval_calibration": 10_000,
    "type_i_error": 4_000,
    "power": 4_000,
    "crossfit_overfitting": 4_000,
}

BAND_LABEL = "default_fit"
BAND_N = 1_000
BAND_REPLICATES = 6_000
#: What the default binary fit reports, in its order: the family the band covers.
BAND_ESTIMANDS = ("ate", "att", "atc", "ey1", "ey0", "rr", "or")
CRITICAL = float(norm.ppf(1.0 - STUDY.margins.alpha / 2.0))

#: The share of a cell's replications that the failure accounting lets a run lose.
FAILURE_BOUND = 0.01
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS


def shared_cells(record: StudyRecord = STUDY) -> tuple[PropertyCell, ...]:
    """The shared cross-fitted cells, with the seeds and the sizes of this study.

    Each root is a stream of ``record`` named by the root the cell has in the shared module. Cells
    that share a root there share one here: the two overfitting arms, which are paired.
    """
    return tuple(
        dataclasses.replace(
            cell,
            seed=stream_seed(record, "property_root", cell.seed),
            replicates=REPLICATES[cell.property],
        )
        for cell in cvtmle_properties.cells(VARIANT)
    )


def band_seed(replicate: int, record: StudyRecord = STUDY) -> int:
    """The sample seed of one joint replication."""
    return stream_seed(record, "property_sample", FAMILY, BAND_LABEL, replicate)


def declared_cells() -> tuple[PropertyCell, ...]:
    """Every property cell of the study."""
    return (
        *shared_cells(),
        *joint_property_cells(
            BAND_LABEL, n=BAND_N, replicates=BAND_REPLICATES, seed=band_seed(0), control=True
        ),
    )


@dataclasses.dataclass(frozen=True)
class FiveFoldFit:
    """An estimator whose every fit passes :func:`~tests.studies.five_fold_cvtmle.require_five_folds`."""

    estimator: TMLE

    def fit(self, frame: pd.DataFrame, **kwargs: Any) -> Any:
        """The estimator's own fit, checked."""
        fitted = self.estimator.fit(frame, **kwargs)
        require_five_folds(fitted.single())
        return fitted


def estimator(cell: PropertyCell) -> Callable[[], Any]:
    """The shared factory at five folds, with every cross-fitted fit checked."""
    build = cvtmle_properties.estimator(VARIANT, n_folds=N_FOLDS)(cell)
    return build if cell.cell == "in_sample_control" else lambda: FiveFoldFit(build())


def sampling_batches() -> tuple[PropertyBatch, ...]:
    """The sampling call of the shared cells. The joint cells have their own loop."""
    return (PropertyBatch("shared", shared_cells(), estimator),)


def fit_default(frame: pd.DataFrame) -> Any:
    """The shipped default fit at five folds: only the learners, the folds and the seed are set."""
    covariates = [column for column in frame.columns if column.startswith("W")]
    result = (
        TMLE(
            outcome_learner=LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs"),
            treatment_learner=LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs"),
            n_folds=N_FOLDS,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=covariates)
        .single()
    )
    if tuple(result.estimates) != BAND_ESTIMANDS:
        raise AssertionError(f"the default fit reported {tuple(result.estimates)}")
    return require_five_folds(result)


_Key = tuple[int, int, int]


def _draw_band(key: _Key) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_from_seed("binary", BAND_N, key[2])


def _fit_band(key: _Key, drawn: tuple[pd.DataFrame, dict[str, float]]) -> list[dict[str, Any]]:
    replicate, requested, _ = key
    frame, truth = drawn
    return joint_coverage_rows(
        fit_default(frame),
        {name: truth[name] for name in BAND_ESTIMANDS},
        BAND_ESTIMANDS,
        label=BAND_LABEL,
        replicate=replicate,
        n=BAND_N,
        requested=requested,
        pointwise_critical=CRITICAL,
    )


def _band_cells(key: _Key) -> list[str]:
    del key
    return [f"{FAMILY}/{cell}" for cell in joint_cells(BAND_LABEL)]


def _band_cell(key: _Key) -> str:
    return _band_cells(key)[0]


def _band_replicate(key: _Key) -> int:
    return key[0]


def _band_sample_seed(key: _Key) -> int:
    return key[2]


def band_rows(
    *, n_jobs: int, replicates: int = BAND_REPLICATES, record: StudyRecord = STUDY
) -> pd.DataFrame:
    """Fit the joint cell and its pointwise control, which read the same fits."""
    outcomes = fit_properties(
        [(index, replicates, band_seed(index, record)) for index in range(replicates)],
        _fit_band,
        cells_of=_band_cells,
        cell_of=_band_cell,
        replicate_of=_band_replicate,
        n_jobs=n_jobs,
        label="properties/band",
        draw=_draw_band,
        seed_of=_band_sample_seed,
    )
    rows = [row for result in outcomes for row in result]
    return pd.DataFrame(rows, columns=list(REPLICATE_COLUMNS)).sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def generate_property_rows(*, n_jobs: int = STUDY_JOBS) -> pd.DataFrame:
    """The deterministic preflight, then the shared cells above the joint cells."""
    (batch,) = sampling_batches()
    cvtmle_properties.assert_double_robustness_preflight(
        VARIANT,
        batch.cells,
        repeats=1,
        n_folds=N_FOLDS,
        targeting_scheme="pooled",
        cv_evaluation=False,
    )
    # First, so that a reader of the joint cell alone (``test_support_scope_sources``) reaches it.
    bands = band_rows(n_jobs=n_jobs)
    return pd.concat([batch.run(n_jobs=n_jobs), bands], ignore_index=True)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """Every shared verdict, then the joint-coverage rule."""
    summary, rates = cvtmle_properties.summarize(rows, STUDY, VARIANT, return_parts=True)
    simultaneous_coverage_verdicts(summary, margins=STUDY.margins)
    return finish(summary, rates)
