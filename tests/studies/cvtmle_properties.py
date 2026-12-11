"""Shared repeated-sampling claims for point-treatment CV-TMLE reports.

Every cell here is cross-fitted, so every cell samples from a **bounded** law and declares
``q_bounds=(0, 1)``.  :mod:`tests.studies.bounded_cv_laws` says why at length: without a
declared outcome support the estimator reads the scale off every observed outcome, and
each fold's training predictions then depend on the rows it is predicting.  The inherited
canonical cells come through :func:`~tests.studies.bounded_cv_laws.bounded_cells` and the
overfitting cells through :func:`~tests.studies.bounded_cv_laws.bounded_twin`, so each one
keeps the budget, seed, role and size its Gaussian original declared.  The in-sample
Gaussian rows are unaffected: they stay in :mod:`tests.studies.canonical_properties`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from cleverly.datasets import nonlinear_dgp
from cleverly.estimators import TMLE
from cleverly.inference import cross_validated_variance
from tests.parallel import STUDY_JOBS
from tests.studies import bounded_cv_laws, canonical_properties
from tests.studies.canonical_cvtmle import G_BOUNDS as CV_G_BOUNDS
from tests.studies.canonical_cvtmle import STRATIFY_FOLDS
from tests.studies.evidence.properties import PropertyBatch, PropertyCell
from tests.studies.evidence.property_verdicts import (
    apply_shared_verdicts,
    crossfit_overfitting_verdicts,
    finish,
)
from tests.studies.evidence.registry import StudyRecord

OVERFIT_REPLICATES = 400
OVERFIT_N = 500


def cells(variant: str, *, include_overfitting: bool = True) -> tuple[PropertyCell, ...]:
    """The ordinary TMLE claims plus the overfitting experiment CV-TMLE exists for.

    Both blocks are stated on the Gaussian originals and transformed, rather than retyped
    on the bounded laws.  A budget or a seed written twice is a budget that can be changed
    in one copy, and a moved seed publishes rows that no longer redraw.
    """
    inherited = bounded_cv_laws.bounded_cells("cvtmle_properties")
    dgp = nonlinear_dgp()
    overfit = (
        PropertyCell(
            property="crossfit_overfitting",
            cell=f"{variant}_cvtmle",
            dgp=dgp,
            outcome_learner=lambda: DecisionTreeRegressor(min_samples_leaf=1, random_state=0),
            treatment_learner=canonical_properties.LogisticRegression,
            n=OVERFIT_N,
            replicates=OVERFIT_REPLICATES,
            seed=10_100,
        ),
        PropertyCell(
            property="crossfit_overfitting",
            cell="in_sample_control",
            dgp=dgp,
            outcome_learner=lambda: DecisionTreeRegressor(min_samples_leaf=1, random_state=0),
            treatment_learner=canonical_properties.LogisticRegression,
            n=OVERFIT_N,
            replicates=OVERFIT_REPLICATES,
            # The same seed as the cross-fit arm on purpose: the coverage-gain statement is
            # paired on ``replicate``, so the two arms must see the same samples and differ
            # only in whether the tree saw the rows it predicts.
            seed=10_100,
            role="control",
        ),
    )
    bounded = tuple(bounded_cv_laws.bounded_twin(cell) for cell in overfit)
    return (*inherited, *bounded) if include_overfitting else inherited


def estimator(
    variant: str,
    *,
    repeats: int = 1,
    n_folds: int = 10,
    targeting_scheme: str = "pooled",
    cv_evaluation: bool | None = None,
) -> Callable[[PropertyCell], Callable[[], Any]]:
    evaluate_by_fold = variant == "fold_evaluated" if cv_evaluation is None else cv_evaluation

    def factory(cell: PropertyCell) -> Callable[[], Any]:
        control = cell.property == "crossfit_overfitting" and cell.cell == "in_sample_control"
        return lambda: TMLE(
            outcome_learner=cell.outcome_learner(),
            treatment_learner=cell.treatment_learner(),
            cross_fit=not control,
            n_folds=n_folds,
            repeats=repeats if not control else 1,
            targeting_scheme=targeting_scheme if not control else "pooled",
            cv_evaluation=evaluate_by_fold and not control,
            estimands=cell.estimand,
            simultaneous=False,
            g_bounds=CV_G_BOUNDS,
            # Every cell here samples from a beta law, so every cell declares the support.
            # The in-sample control declares it too: the two arms of the overfitting claim
            # differ in whether the tree saw the rows it predicts, and nothing else, so a
            # control on a derived scale would confound the comparison with a second change.
            q_bounds=bounded_cv_laws.Q_BOUNDS,
            stratify_folds=STRATIFY_FOLDS,
            max_iter=100,
            tol=1e-10,
            random_state=0,
        )

    return factory


def assert_double_robustness_preflight(
    variant: str,
    declared: tuple[PropertyCell, ...],
    *,
    repeats: int,
    n_folds: int,
    targeting_scheme: str,
    cv_evaluation: bool | None,
) -> None:
    """Run deterministic controls before a CV property driver spends its full budget."""
    result = canonical_properties.run_double_robustness_preflight(
        declared,
        estimator(
            variant,
            repeats=repeats,
            n_folds=n_folds,
            targeting_scheme=targeting_scheme,
            cv_evaluation=cv_evaluation,
        ),
        g_bounds=CV_G_BOUNDS,
        design=bounded_cv_laws.DESIGN,
    )
    # The condition ``OracleOutcomeUnit`` cannot check for itself, and the one the whole
    # bounded family rests on: a scaler derived from the observed range maps the outcome
    # into a subset of what the identity produces, so no prediction distinguishes the two.
    bounded_cv_laws.assert_unit_outcome_scaler(result)

    fluctuation = result.fluctuations["mean"]
    if targeting_scheme == "fold":
        if len(fluctuation.folds) != n_folds:
            raise RuntimeError("fold targeting did not retain one fluctuation per fold")
        if any(np.max(np.abs(fold.epsilon)) <= 1e-8 for fold in fluctuation.folds):
            raise RuntimeError("a fold-targeted preflight epsilon is zero")
        # ``converged`` reports the solver against *its own* configured ``tol``, so a study
        # that loosened ``tol`` would still report every fold converged.  The second clause
        # holds each fold to the tolerance this module configures, whatever the estimator
        # was built with.  A raw score threshold cannot do that job: it reads a different
        # quantity on a fold than on the whole sample.  The fold-targeted preflight measures
        # 1.5e-13 here, so this leaves three orders of headroom.
        if any(
            not fold.converged or fold.relative_score_norm > canonical_properties.SOLVED_SCORE_TOL
            for fold in fluctuation.folds
        ):
            raise RuntimeError("a fold-targeted preflight score is unsolved")

    evaluate_by_fold = variant == "fold_evaluated" if cv_evaluation is None else cv_evaluation
    if evaluate_by_fold and repeats == 1:
        detail = result.cv_targeting
        if detail is None:
            raise RuntimeError("fold evaluation produced no cross-validated targeting detail")
        expected_point = float(np.mean(detail.fold_estimates["ate"]))
        if result.psi("ate") != expected_point:
            raise RuntimeError("the fold-evaluated ATE is not the equal 1/V fold average")
        indices = (
            [fold.index for fold in fluctuation.folds]
            if fluctuation.folds
            else [test for _, test in result.nuisance.folds]
        )
        expected_variance = cross_validated_variance(
            result["ate"].influence_curve,
            indices,
        )
        # A sparse arm's leverage correction scales the retained CV variance by its
        # multiplier (X151 F5); the check is that the CV variance is what it scales.
        leverage = result["ate"].leverage
        if leverage is not None and leverage.scales_variance:
            expected_variance *= leverage.multiplier
        if not np.isclose(result["ate"].variance, expected_variance, rtol=1e-12):
            raise RuntimeError("the fold-evaluated ATE did not retain the CV variance")


def generate(
    variant: str,
    *,
    repeats: int = 1,
    n_folds: int = 10,
    targeting_scheme: str = "pooled",
    cv_evaluation: bool | None = None,
    include_overfitting: bool = True,
    n_jobs: int = STUDY_JOBS,
) -> pd.DataFrame:
    batch = sampling_batch(
        variant,
        repeats=repeats,
        n_folds=n_folds,
        targeting_scheme=targeting_scheme,
        cv_evaluation=cv_evaluation,
        include_overfitting=include_overfitting,
    )
    declared = batch.cells
    assert_double_robustness_preflight(
        variant,
        declared,
        repeats=repeats,
        n_folds=n_folds,
        targeting_scheme=targeting_scheme,
        cv_evaluation=cv_evaluation,
    )
    return batch.run(n_jobs=n_jobs)


def sampling_batch(
    variant: str,
    *,
    repeats: int = 1,
    n_folds: int = 10,
    targeting_scheme: str = "pooled",
    cv_evaluation: bool | None = None,
    include_overfitting: bool = True,
) -> PropertyBatch:
    """The shared CV sampling call, with the same factory on either execution path."""
    return PropertyBatch(
        "shared",
        cells(variant, include_overfitting=include_overfitting),
        estimator(
            variant,
            repeats=repeats,
            n_folds=n_folds,
            targeting_scheme=targeting_scheme,
            cv_evaluation=cv_evaluation,
        ),
    )


@overload
def summarize(
    rows: pd.DataFrame,
    record: StudyRecord,
    variant: str,
    *,
    extra_columns: Sequence[str] = (),
    include_overfitting: bool = True,
    return_parts: Literal[False] = False,
) -> pd.DataFrame: ...


@overload
def summarize(
    rows: pd.DataFrame,
    record: StudyRecord,
    variant: str,
    *,
    extra_columns: Sequence[str] = (),
    include_overfitting: bool = True,
    return_parts: Literal[True],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]: ...


def summarize(
    rows: pd.DataFrame,
    record: StudyRecord,
    variant: str,
    *,
    extra_columns: Sequence[str] = (),
    include_overfitting: bool = True,
    return_parts: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Summarize the shared cells, optionally making the overfitting control load-bearing."""
    summary, rates = apply_shared_verdicts(
        rows,
        record,
        extra_columns=("coverage_gain_ci_lower", "coverage_gain_ci_upper", *extra_columns),
    )

    if include_overfitting:
        crossfit_overfitting_verdicts(summary, rows, record, positive_cell=f"{variant}_cvtmle")

    return (summary, rates) if return_parts else finish(summary, rates)
