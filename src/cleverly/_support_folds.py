"""The measured fold and repeat counts of every cross-fitted support row (X310).

:data:`MEASURED_FOLDS` holds the realized fold count each cross-fitted row's study measured, and
:data:`MEASURED_REPEATS` the number of splits each repeated row's study combined.
:func:`with_measured_splits` stamps them onto the rows as the key options of
:func:`~cleverly._support.split_options` and states them in the row's limits.

A row's value follows one rule. For each claim the row's label makes, take the smallest realized
fold count among the passing cells the row cites for that claim. The row takes the largest of
those counts over its claims, so every claim was measured at that count or a smaller one. A
fold-evaluated row covers its count alone, so its cells all ran it. The values are read from
the study declarations and their committed manifests. ``tests/unit/test_support_fold_axis.py``
checks that the table is complete, and the support cases of ``tests/unit/test_support_key.py``
that each row still covers its own study's fit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Final

from ._support import (
    EVALUATION_FOLDS,
    MEAN_REPEATS,
    OUTER_FOLDS,
    REPEATS,
    SINGLE_SPLIT_FOLDS,
    SupportRow,
    split_options,
)

__all__ = [
    "MEAN_COMBINED_ROWS",
    "MEASURED_FOLDS",
    "MEASURED_REPEATS",
    "with_measured_splits",
]

#: Row id to the realized fold count of its study's splits.
MEASURED_FOLDS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "T02.binary": 10,
        "T02.continuous": 10,
        # Exact. The two-fold fits of fold-targeted-cvtmle also target by fold, so T04 holds them.
        "T03.binary": 10,
        "T03.continuous": 10,
        # Exact: every fit of its study has two folds.
        "T04": 2,
        "T05.binary": 5,
        "T05.continuous": 5,
        "T10.unweighted": 5,
        "T10.cluster_average": 5,
        "T10.fold_evaluated": 10,
        "T11.stacked": 5,
        "T11.fold_evaluated": 5,
        "T14": 10,
        "T16.natural_course": 10,
        "T-point-shift-learned-density": 3,
        "T-point-mtp-tuning.fitted": 5,
        "T24": 10,
        "T37.fold_targeted": 10,
        "T37.weighted": 10,
        "T37.clustered": 10,
        "T37.few_cluster": 10,
        "T38.split_mean": 10,
        "T39.blip": 10,
        "T39.weighted_classification": 10,
        "T40.binary": 5,
        "T40.continuous": 5,
        "T40.binary_weighted": 5,
        "T40.continuous_weighted": 5,
        "T41.binary": 5,
        "T41.continuous": 5,
        "T41.binary_weighted": 5,
        "T41.continuous_weighted": 5,
        "T42.rows": 10,
        "T42.weighted": 10,
        "T42.clustered": 10,
        "T42.clustered_equal_sizes": 10,
        "T44.fold_evaluated": 10,
        "T44.stacked": 10,
        "T58.combined.fold_evaluated": 10,
        "T58.combined.stacked": 10,
        "T58.stochastic.fold_evaluated": 10,
        "T58.stochastic.stacked": 10,
        "T58.natural_course.fold_evaluated": 10,
        "T58.natural_course.stacked": 10,
        "T46": 10,
        "T47": 10,
        "T48": 10,
        "T57.weighted": 10,
        "T57.strata": 10,
        "T57.known_regimes": 10,
        "T57.intermediate": 10,
        "T51": 10,
        "T51.optimal": 10,
        "T26.binary": 10,
        "T26.continuous": 10,
        "T26.three_arm": 10,
        "T26.three_arm_continuous": 10,
        "T32": 5,
        "D01": 10,
        "D02": 5,
        "D03": 10,
        "D04": 5,
        "D05": 5,
        # The four cited regimes ran 10 folds; the uncited ate__k5 cell ran 5.
        "D11": 10,
        # Every cited cell ran 5 folds.
        "D12": 5,
        "D13": 10,
        # Its cross-fitted property cells ran 5 folds; the primary cells are in sample.
        "C03.stacked": 5,
        "C05.binary_stacked": 5,
        "C05.three_arm_stacked": 5,
        "C05.weighted_stacked": 5,
        "C05.repeated": 5,
        "C06.missing_outcome_stacked": 5,
        "C06.strata_missing_stacked": 5,
        "C06.weighted_strata_missing_stacked": 5,
        "C10.stacked": 5,
        "C10.clustered": 5,
        "C11.stacked": 5,
        "C11.repeated": 5,
        "C11.weighted_stacked": 5,
        "C11.stacked_k_arms": 5,
        "C11.stacked_k_arms_weighted": 5,
        "T35.cross_fitted": 5,
        "T35.known": 5,
        "T35.strata": 5,
        "AI.known_arms.targeted": 10,
        "AI.known_arms.one_step": 10,
        "AI.known_regimes.targeted": 10,
        "AI.known_regimes.one_step": 10,
        "AI.known_weighted": 10,
        "AI.known_clustered": 10,
        "AI.known_stratified": 10,
        "AI.points.cross_fit": 10,
        # Law M ran 5 folds; the other laws of the study ran 10.
        "AI.points_three_arm": 5,
        "AI.points_missing_outcome.cross_fit": 10,
        "AI.points_composite_three_arm.cross_fit": 10,
        "AI.points_weighted": 10,
        "AI.points_clustered": 10,
        "AI.points_stratified": 10,
        "AI.points_regime": 10,
        "AI.points_regime_missing.cross_fit": 10,
        "AI.points_regime_missing_treatment.cross_fit": 10,
        "AI.points_missing_treatment.cross_fit": 10,
        "AI.known_arms.targeted.repeated": 10,
        "AI.known_arms.one_step.repeated": 10,
        "AI.known_regimes.targeted.repeated": 10,
        "AI.known_regimes.one_step.repeated": 10,
        "AI.points.cross_fit.repeated": 10,
        # The projection fits keep the default 10 folds, except the ones that name 5.
        "T49": 10,
        "T49.known": 10,
        "T49.arms3": 10,
        "T49.weighted": 5,
        "T49.clustered": 10,
        "T49.missing": 10,
        "T50": 10,
        "T50.missing": 10,
        "T49.strata": 10,
        "T49.repeats": 10,
        "T50.strata": 10,
        "T50.repeats": 10,
        "T49.intermediate": 5,
        "T49.pooled": 10,
        "T50.intermediate": 5,
        "T50.pooled": 10,
        "T53.stacked.binary": 5,
        "T53.stacked.bounded": 5,
        "T54.stacked": 10,
        "T56": 5,
        "T55.stacked": 5,
        # The realized folds of each replicate design: 2, or 5 under jk1 (scenario U).
        "T59.linearized_stacked_brr": 2,
        "T59.linearized_stacked_fay": 2,
        "T59.linearized_stacked_jkn": 2,
        "T59.linearized_stacked_bootstrap": 2,
        "T59.linearized_stacked_jk1": 5,
        "RZ01": 10,
        "RZ02": 10,
        "RZ03": 10,
        "G02": 5,
        "G04": 5,
        "G05.cross_fitted": 5,
        "G07": 5,
        "G08.cross_fitted": 5,
        "G10.continuous_cross_fitted": 5,
        "G12": 5,
        "G12.nodes4": 5,
        "G13.cross_fitted": 5,
        "G17.survival": 5,
        "G17.three_arm": 5,
        "G32.survival": 5,
        "G32.survival_per_horizon": 5,
        "G32.competing": 5,
        "G20": 5,
        "G37.cross_fitted": 5,
        "G23.cross_fitted": 5,
        "G24.survival.cross_fitted": 5,
        "G24.competing": 5,
        "G24.mtp.cross_fitted": 5,
        "G24.policy.cross_fitted": 5,
        "G24.msm": 5,
        "G25": 5,
        "G26.clusters_200": 5,
        "G26.clusters_20": 5,
        # Every cited cell ran 5 folds; the two-fold primary scenario licenses nothing here.
        "G33.cross_fitted": 5,
        "G33.known": 5,
        "G33.two_nodes": 5,
        "G34.cross_fitted": 5,
        "G34.survival.cross_fitted": 5,
        "G34.competing": 5,
        "G34.msm": 5,
        "G34.weighted": 5,
        "G34.clustered": 5,
        "G38.cross_fitted": 5,
        # Every estimate was measured at 10 folds and at 5.
        "G42.two_nodes": 5,
        "G42.three_nodes": 10,
        "G42.categorical": 10,
        "G42.dose": 10,
        # As G42.two_nodes: measured at 10 folds and at 5.
        "G42.covariate_feature": 5,
        "G42.weighted": 10,
        # Law S2C, the cited source of the Wald interval, ran 10 folds. The gated cells of
        # snmm-clustered-thin ran 5 and carry the t interval alone.
        "G42.clustered": 10,
        "G42.repeated": 2,
        "G42.repeated_covariate_feature": 2,
        "G39.ltmle.tau3_cross_fitted": 5,
        "G39.sdr.tau3_cross_fitted": 5,
        "G39.ltmle.tau3_cross_fitted_censored": 5,
        "G39.sdr.tau3_cross_fitted_censored": 5,
        "G41.ltmle_cross_fitted": 5,
        "G41.ltmle_cross_fitted_classifier": 5,
        "G41.ltmle_cross_fitted_atoms": 5,
        "G41.ltmle_cross_fitted_fitted": 5,
        "G41.ltmle_cross_fitted_stopping": 5,
        "G41.ltmle_repeated_classifier": 5,
        "G44.law_d.tmle": 5,
        "G44.law_d.sdr": 5,
        "G44.law_s": 5,
        "G44.law_c": 5,
        "G44.law_m": 5,
        "G44.law_i": 5,
        "G43.cross_fitted": 5,
        "G43.complete": 5,
        "G46.tmle.categorical_k5_crossfit": 5,
        "G46.sdr.sdr_categorical_k5_crossfit": 5,
        "G47": 10,
        "G47.three_node": 10,
        "G48.cross_fitted": 2,
        "G49.cross_fitted": 2,
        # Points only: the row claims no interval.
        "G50.cross_fitted": 2,
        "G51.estimated": 10,
        "G51.declared": 10,
        "G61.cross_fitted": 5,
        "G64": 5,
        "G63.held.cross_fitted": 5,
        "G63.multinode.cross_fitted": 5,
        "G56.ltmle.cross_fitted": 5,
        "G56.sdr.cross_fitted": 5,
        "G65.iterative.cross_fitted": 5,
        "G65.one_step.cross_fitted": 5,
        "G66.end_of_study.two_nodes": 10,
        "G66.end_of_study.categorical": 10,
        "G66.end_of_study.three_nodes": 10,
        "G66.pre_node_censoring.three_nodes": 10,
        # Its scene with learned nuisances ran 5 folds, the others 10.
        "G66.pre_node_censoring.two_nodes": 5,
        "G66.survival": 10,
        "RZ04": 10,
        "RZ05": 10,
        "G68": 5,
    }
)

#: Repeated row id to the number of splits its study combined.
MEASURED_REPEATS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "T05.binary": 3,
        "T05.continuous": 3,
        "T38.split_mean": 5,
        "C05.repeated": 3,
        "C11.repeated": 3,
        "AI.known_arms.targeted.repeated": 5,
        "AI.known_arms.one_step.repeated": 5,
        "AI.known_regimes.targeted.repeated": 5,
        "AI.known_regimes.one_step.repeated": 5,
        "AI.points.cross_fit.repeated": 5,
        "T49.repeats": 3,
        "T50.repeats": 3,
        "G42.repeated": 11,
        "G42.repeated_covariate_feature": 11,
        "G41.ltmle_repeated_classifier": 3,
        "G44.law_d.tmle": 3,
        "G44.law_d.sdr": 3,
        "G44.law_s": 3,
        "G44.law_c": 3,
        "G44.law_m": 3,
        "G44.law_i": 3,
    }
)

#: The repeated rows whose study reports the mean over the splits, not the median.
MEAN_COMBINED_ROWS: Final[frozenset[str]] = frozenset({"T38.split_mean"})


def _split_limit(options: Mapping[str, Any]) -> str:
    """The limit sentence of a row's measured splits."""
    if SINGLE_SPLIT_FOLDS in options:
        return (
            f"Measured with one split of at least {options[SINGLE_SPLIT_FOLDS]} folds: a fit whose "
            "split has fewer reads experimental."
        )
    if EVALUATION_FOLDS in options:
        return (
            f"Measured with one split of {options[EVALUATION_FOLDS]} folds, which also target or "
            "evaluate the estimate: a fit at any other fold count reads experimental."
        )
    folds = options[OUTER_FOLDS]
    if MEAN_REPEATS in options:
        return (
            f"Measured with the mean of {options[MEAN_REPEATS]} splits of {folds} folds: a fit "
            "with fewer splits or another fold count reads experimental."
        )
    return (
        f"Measured with the median of {options[REPEATS]} splits of {folds} folds: a fit with "
        "fewer splits, an even number of them or another fold count reads experimental."
    )


def with_measured_splits(rows: Iterable[SupportRow]) -> tuple[SupportRow, ...]:
    """Stamp the measured fold and repeat counts onto the cross-fitted rows.

    Parameters
    ----------
    rows : iterable of SupportRow
        The assembled rows.

    Returns
    -------
    tuple of SupportRow
        The rows, in order. Each cross-fitted row's key gains its split options and its limits
        gain one sentence; an in-sample row is unchanged.

    Raises
    ------
    ValueError
        If a cross-fitted row has no fold count, a repeated row has no repeat count, or a row
        holds a count its splitting does not use.
    """
    out = []
    for row in rows:
        splitting = row.key.splitting
        cross_fitted, repeated = splitting != ("in_sample",), "repeated" in splitting
        for table, needed, what in (
            (MEASURED_FOLDS, cross_fitted, "fold"),
            (MEASURED_REPEATS, repeated, "repeat"),
        ):
            if (row.id in table) != needed:
                state = "has no" if needed else "takes no"
                raise ValueError(
                    f"support row {row.id} ({' and '.join(splitting)}) {state} measured {what} "
                    "count (cleverly._support_folds)"
                )
        if not cross_fitted:
            out.append(row)
            continue
        measured = split_options(
            MEASURED_FOLDS[row.id],
            repeats=MEASURED_REPEATS.get(row.id, 1),
            fold_evaluated=splitting[0] not in ("stacked", "cross_fitted"),
            mean_combined=row.id in MEAN_COMBINED_ROWS,
        )
        options = (*row.key.options, *measured.items())
        if row.key.kind == "point":
            options = tuple(sorted(options))
        out.append(
            replace(
                row,
                key=replace(row.key, options=options),
                limits=(*row.limits, _split_limit(measured)),
            )
        )
    return tuple(out)
