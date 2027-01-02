"""The inference statuses, and the one table of what each labelled status says.

An estimate declares one :data:`InferenceStatus`. ``"influence_curve"`` is the ordinary
case: the package supplies ``std_error``, ``ci`` and ``pvalue``. Every other status is
labelled, and :data:`STATUS_RECORDS` holds its reason with every text a report prints for it.
A record has an ``interval`` of ``"shown"`` or ``"withheld"``. A shown status supplies
``std_error``, ``ci`` and ``pvalue`` from the plug-in curve, and the estimate carries the
experimental label with the record's ``shown_reason``. A withheld status supplies none of the
three and names the reason. A consumer reads the table and never branches on a status name, so
a new status is one new entry here and one new member of the Literal. The one exception is the
estimator that stamps a parameter status (:data:`PARAMETER_STATUSES`), which names it through
:data:`CONSTANT_NODE_STATUS`, :data:`UNSEEN_HISTORY_STATUS` or :data:`TRUNCATED_CUMULATIVE_STATUS`.

A leaf module. It imports the standard library and the leaf :mod:`cleverly._refusal` only, so
:mod:`cleverly.exceptions`, which the rest of the package imports, can read the table at
module level without an import cycle.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, cast

from . import _longitudinal_floors
from ._adaptive_evidence import ADAPTIVE_MEASURED_COUNTS
from ._refusal import NO_ALTERNATIVE, RefusalReason

__all__ = [
    "ADAPTIVE_BASELINE_STATUS",
    "ARM_COUNT_UNAVAILABLE_REASON",
    "ARM_DF_CAP_SCOPE",
    "ARM_DF_CAP_SCOPES",
    "ARM_LEVERAGE_ALLOWANCE",
    "ARM_LEVERAGE_COUNT_FLOOR",
    "ARM_LEVERAGE_EXACT",
    "ARM_SUPPORT_FLOOR",
    "ARM_SUPPORT_FLOOR_IN_SAMPLE",
    "ATT_ARM_FLOOR",
    "BOUNDARY_NODE_BAND_NOTE",
    "BOUNDARY_NODE_OUT_OF_REACH",
    "CLUSTER_INTERVAL_FLOORS",
    "CONSTANT_ARM_CELL_STATUS",
    "CONSTANT_NODE_STATUS",
    "CONSTANT_OUTCOME_REASON",
    "COUNTED_RULE_ROWS",
    "CROSS_FITTED_LTMLE_DESIGN",
    "DECIDING_ROWS_NOTE",
    "DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS",
    "DEFAULT_POINT_INTERVAL_CLUSTERS",
    "ESTIMAND_FLOOR_STATUSES",
    "FEW_CLUSTER_ESTIMAND_STATUS",
    "FEW_CLUSTER_THRESHOLD",
    "FEW_DECIDING_UNITS_STATUS",
    "FLOOR_FAMILY_NAMES",
    "HELD_OUT_SCALE",
    "IN_SAMPLE_LTMLE_DESIGN",
    "JACKKNIFE_REFIT_STATUS",
    "KIND_RANGES",
    "LONGITUDINAL_ESTIMAND_FLOORS",
    "LONGITUDINAL_ESTIMAND_KINDS",
    "MEASURED_CONTRASTS",
    "MEASURED_DESIGNS",
    "MEASURED_FOLLOW_SHARES",
    "MEASURED_MODEL_PLANS",
    "MEASURED_POINT_ESTIMAND",
    "MEASURED_SHIFT_BOUNDS",
    "MINIMUM_FOLD_TRAINING_CLUSTERS",
    "MINIMUM_T_REFERENCE_CLUSTERS",
    "NO_CONSTANT_ARM_BANDS",
    "NO_JACKKNIFE_BANDS",
    "NO_KNOWN_REGIME_BANDS",
    "NO_LOGIT_RANGE_BANDS",
    "NO_REPEATED_BANDS",
    "NO_SIMULTANEOUS_BANDS",
    "NO_T_REFERENCE_BANDS",
    "OUT_OF_RANGE_STATUS",
    "PARAMETER_STATUSES",
    "POINT_ESTIMAND_FLOORS",
    "POINT_ESTIMAND_KINDS",
    "PROPENSITY_CALIBRATION_MIN_TREATED",
    "REPLICATE_DF_FLOOR",
    "REPLICATE_REFIT_FLOOR_STATUS",
    "REPLICATE_REFIT_STATUS",
    "SEPARATED_SCORE_STATUS",
    "SPARSE_ARM_STATUS",
    "SPARSE_ROWS_REASON",
    "STACKED_MEASURED_G_BOUNDS",
    "STACK_FAILURE_STATUS",
    "STATUS_RECORDS",
    "TRIMMED_RATIO_STATUS",
    "TRUNCATED_CUMULATIVE_STATUS",
    "T_REFERENCE_NOTE",
    "UNMEASURED_ESTIMAND_STATUS",
    "UNMEASURED_LONGITUDINAL_ENTRIES",
    "UNMEASURED_REASONS",
    "UNREPORTED_INTERVAL_STATUSES",
    "UNSEEN_HISTORY_STATUS",
    "WORKING_MODEL_STATUS",
    "InferenceStatus",
    "Interval",
    "PanelDesign",
    "StatusRecord",
    "cluster_interval_floor",
    "estimand_interval_floor",
    "floor_table",
    "is_labelled",
    "longitudinal_floor_family",
    "measured_truncation",
    "point_floor_family",
    "precedent_status",
    "status_record",
    "supplies_inference",
]

#: Whether the package supplies an interval for an estimate, and what label it carries.
#: ``"influence_curve"`` is the ordinary case. Each other member is a key of
#: :data:`STATUS_RECORDS`, and ``tests/unit/test_inference_status_registry.py`` pins that the
#: two lists agree.
InferenceStatus = Literal[
    "influence_curve",
    "working_mechanism_plugin",
    "generated_design_plugin",
    "estimated_mechanism_plugin",
    "reduced_regression_plugin",
    "estimated_weight_plugin",
    "unseen_history_plugin",
    "trimmed_ratio_plugin",
    "truncated_cumulative_plugin",
    "adaptive_baseline_plugin",
    "no_cluster_variance_plugin",
    "few_deciding_units_plugin",
    "few_cluster_plugin",
    "unmeasured_estimand_plugin",
    "few_cluster_estimand_plugin",
    "constant_node_plugin",
    "stack_failure_plugin",
    "jackknife_refit_plugin",
    "replicate_refit_plugin",
    "replicate_refit_floor_plugin",
    "concentrated_psu_plugin",
    "low_dose_support_plugin",
    "sparse_arm_plugin",
    "working_model_projection",
    "constant_arm_cell_plugin",
    "separated_score_plugin",
    "out_of_range_plugin",
    "riesz_fixed_dictionary_plugin",
    "riesz_score_unsolved",
]

# Below this many effective clusters, floor(K + 0.5) of cleverly.inference.cluster's
# effective_clusters, in the fit or in the stratum an estimate reads, the estimate takes a Student
# t reference with max(K_df - 2, 1) degrees of freedom, which is J - 2 at equal cluster masses.
# Nugent, Marquez, Charlebois, Abbott and Balzer (2024), Biostatistics 25(3):599-616,
# Section 2.2, last paragraph: "In CRTs with fewer than 40 clusters randomized (N < 40),
# we recommend using the Student's t distribution with N - 2 degrees of freedom", citing
# Hayes and Moulton (2009). That is the only explicit threshold in a source read here.
# Benitez et al. (2023), Stat Med 42(19):3443-3466, Section 3.1.2, paragraph on inference,
# and Section 3.2.1, last paragraph, recommend t with J - 2 degrees of freedom at every
# cluster count. At this count and above, the normal reference stays.
#: The cluster count below which a clustered estimate takes a Student t reference.
FEW_CLUSTER_THRESHOLD: Final[int] = 40

#: The fewest clusters with positive weight mass for which a point-treatment fit that no
#: registered study measures below it reports an interval without the few-cluster label. It is
#: the smallest count ``clustered-few-cluster-tmle`` measures: at 4 clusters a share of draws
#: admits no fit at all. From :data:`MINIMUM_T_REFERENCE_CLUSTERS` to one below it the fit takes
#: ``"few_cluster_plugin"``, which shows a labelled interval on ``t(J - 2)``.
DEFAULT_POINT_INTERVAL_CLUSTERS: Final[int] = 10

#: The fewest clusters with positive weight mass a training complement of a fold-evaluated
#: ``TMLE`` (``cv_evaluation=True``) must hold for the fit to report its interval without the
#: few-cluster label, keyed by the treatment mechanism: ``"estimated"``, or ``"known"`` when the
#: propensity is declared through ``treatment_probabilities=``. The training complement of a
#: validation fold is every cluster outside it, the clusters its nuisances are fitted on. The
#: registered ``few-cluster-fold-variance`` study measures the centred fold cluster variance from
#: 2 to 24 training clusters: with either mechanism every cell and every control passes from 4.
#: At 2 the interval covers, but on one law the deflated control covers too, so the study could
#: not see a variance that is too small there. A fit whose smallest training complement holds
#: fewer takes ``"few_cluster_plugin"``, on top of the fit family's floor in
#: :data:`CLUSTER_INTERVAL_FLOORS` on the whole fit.
MINIMUM_FOLD_TRAINING_CLUSTERS: Final[Mapping[str, int]] = MappingProxyType(
    {"estimated": 4, "known": 4}
)

#: The dominance condition: a clustered estimate whose working-model inflation ``I`` of the
#: delete-one-cluster variance exceeds this reads ``"few_cluster_plugin"`` at any cluster count
#: (:func:`cleverly.inference.cluster.effective_clusters`). One cluster of share ``s`` among
#: singletons gives ``I^2 = s/(1-s) + 1 - s``, so the bound holds exactly when ``s <= 0.315``.
#: A convention: the upper edge of the calibration band.
DOMINANCE_INFLATION: Final[float] = 1.07

#: The allowance ``b`` of the arm leverage correction, in units of the summed squared leverage
#: ``B`` of the arm's fluctuation. Under :data:`ARM_LEVERAGE_EXACT` an inverse-propensity arm's
#: variance takes the factor ``(1 + (1 + b) B) / (1 - 2A + B)``
#: (:meth:`cleverly.inference.influence.ArmLeverage.factor`): ``b = -1`` is the unbiased level
#: of the plug-in variance, exact in expectation at any weights, and ``b = 0`` the delete-one
#: jackknife (HC3) to first order. At unit weights ``A = B = 1/c`` and the factor is
#: ``(c + 1 + b) / (c - 1)``, where ``c`` is the variance-share count of the arm's weights
#: (:func:`cleverly.inference.influence.arm_variance_share`). Without
#: :data:`ARM_LEVERAGE_EXACT` the factor is the first-order ``1 + (2 + b)/c``. The first
#: development selection (rows/X151/fixes/F5/d5, plans commit 83106aa1) chose
#: ``b = 0`` on the first-order factor; the 0.2.12 selection (rows/X151/fixes/F5/v0212)
#: fixes it at 0, the jackknife level, on the calibrated variance propensity, and its
#: corrected rule (rule v3, ``results-v3.md``) keeps it. The registered ``sparse-arm-support``
#: declaration pins it. It rules the fits of independent rows: a clustered fit reads each arm's
#: level on its clusters instead (:class:`cleverly.inference.cluster.ClusterForm`).
ARM_LEVERAGE_ALLOWANCE: Final[float] = 0.0

#: Whether the arm leverage correction reads the derived factor of each arm's weighted
#: fluctuation and the share-weighted factor of a contrast (``True``), or the first-order
#: factor ``1 + (2 + b)/c`` at the smallest count over the arms (``False``). The derived form
#: (X151-F5 0.2.12 plan, section 4.3) is the factor ``(1 + (1 + b) B) / (1 - 2A + B)`` with
#: ``A`` and ``B`` read off the observation weights and the clever covariate, a contrast's factor
#: ``1 + sum_a s_a (m_a - 1)`` over the residual shares ``s_a`` of the arms it reads, the count
#: floor :data:`ARM_LEVERAGE_COUNT_FLOOR`, and the degrees-of-freedom cap at the Satterthwaite
#: count ``c_S`` inside :data:`ARM_DF_CAP_SCOPE`. It replaces the two conservative bounds the
#: first-order form stood for. The 0.2.12 selection (rows/X151/fixes/F5/v0212) read every candidate
#: on the derived form, and it is the shipped form. The selection is a disclosed post-hoc correction
#: of the registered rule on the same draws (``diagnosis-5c.md`` section 4, departures D-1 to D-6);
#: the registered rule's own fallback picked the same candidate.
ARM_LEVERAGE_EXACT: Final[bool] = True

#: The count below which an arm's leverage is concentrated: where ``1 - 2A + B`` is under
#: ``1 / ARM_LEVERAGE_COUNT_FLOOR`` (``c < 2`` at unit weights) one row or one cluster holds
#: more than half the arm's variance share. The estimate then takes :data:`SPARSE_ARM_STATUS`. On
#: independent rows its factor is held at its value at the floor (``3 + b``) and its degrees of
#: freedom at their floor of 5. Derived, not selected: the
#: exact factor grows without bound as the count falls to 1. A clustered fit reads the floor for
#: the label alone, because its own factor and degrees of freedom are continuous there.
ARM_LEVERAGE_COUNT_FLOOR: Final[float] = 2.0

#: The scopes of the degrees-of-freedom cap at the Satterthwaite count ``c_S`` of the arm's
#: weighted residual variance: ``"weighted"`` caps a fit with non-constant observation weights
#: only, ``"every"`` caps every fit.
ARM_DF_CAP_SCOPES: Final[tuple[str, ...]] = ("weighted", "every")

#: Where the arm leverage correction caps the degrees of freedom at ``c_S - 1``, one of
#: :data:`ARM_DF_CAP_SCOPES`. ``c_S`` is the Satterthwaite count of the weighted plug-in
#: variance (X151-F5 0.2.12 plan, section 4.3); at unit weights it is the factor count, so under
#: ``"every"`` an unweighted fit reads ``t(min(c_lab, c) - 1)``. Weights that are all equal read
#: as unweighted. Without :data:`ARM_LEVERAGE_EXACT` no cap applies. The 0.2.12 selection
#: chooses the scope ``"weighted"`` unless ``"every"`` passes a condition
#: it fails; it chose ``"weighted"`` (``results-v3.md``). A clustered fit reads the degrees of
#: freedom of :class:`cleverly.inference.cluster.ClusterForm` in its place.
ARM_DF_CAP_SCOPE: Final[str] = "weighted"

#: The variance-share count below which a cross-fitted inverse-propensity arm estimate takes
#: :data:`SPARSE_ARM_STATUS`: below it the corrected interval is not measured to reach its
#: coverage bar (X151-F5). The first development selection (plans commit 83106aa1) chose 20:
#: at allowance 0 a floor of 15 fails the per-cell coverage rule and 25 fails the supported-share
#: rule. The 0.2.12 selection (rows/X151/fixes/F5/v0212, ``results-v3.md``) re-read it on the
#: derived factor: 15 fails the near-floor bands and the clustered stratum, so its rule keeps 20.
#: The registered ``sparse-arm-support`` declaration pins it.
ARM_SUPPORT_FLOOR: Final[float] = 20.0

#: The same floor for an in-sample fit (``cross_fit=False``), whose nuisance fits read the rows they
#: divide by and overfit a sparse arm, which the leverage does not capture. The first development
#: selection (plans commit 83106aa1) read the in-sample group on the rungs ``F, 2F, ..., 16F`` at
#: the selected allowance and floor: rungs 20, 40 and 80 fail, so 160 is the smallest that passes.
#: The 0.2.12 selection keeps 160 as a declared post-hoc call (``diagnosis-5c.md``, D-6): on the
#: derived factor rung 40 passes development draws but fails held ones (three-arm in-sample arms,
#: SE/SD 0.874), and rung 20 fails development draws. The registered ``sparse-arm-support``
#: declaration pins it.
ARM_SUPPORT_FLOOR_IN_SAMPLE: Final[float] = 160.0

#: The cross-fitted floor of an ATT or an ATC, on its pooled label count. The registered
#: ``sparse-arm-support`` design review (X151-F15) found ATT fits with a pooled label count in
#: ``[ARM_SUPPORT_FLOOR, 2 ARM_SUPPORT_FLOOR)`` covering about 0.932, under the 0.935 per-cell bar.
#: The third development selection (X151-F5, plans ``rows/X151/fixes/F5/d7``) chose 24, the smallest
#: of 20, 24, 28, 32 and 40 at which it and every larger candidate passed the per-cell bar and the
#: pooled 0.945 bar. The 0.2.12 selection keeps 24 as a declared post-hoc call (``diagnosis-5c.md``,
#: D-5): its corrected rule would read 20, but fits in ``[20, 24)`` show a 99% lower coverage end of
#: only 0.909-0.911. An ATT or ATC reads the larger of this and its fit's floor
#: (:func:`sparse_arm_floor`), so an in-sample fit keeps :data:`ARM_SUPPORT_FLOOR_IN_SAMPLE`.
ATT_ARM_FLOOR: Final[float] = 24.0

#: The fewest treated rows (distinct treated clusters on a clustered fit) each level set of the
#: calibrated variance propensity holds (X151-F18,
#: :mod:`cleverly.estimators._propensity_calibration`). Chosen by a development selection
#: (plans ``rows/X151/fixes/F18/d1/results.md``) from 1, 5, 10 and 20: every candidate
#: met the rule's bars, and 20 gave the narrowest valid interval. The 0.2.12
#: selection of the leverage factor read its candidates at this value, and the registered
#: ``sparse-arm-support`` declaration pins it.
PROPENSITY_CALIBRATION_MIN_TREATED: Final[int] = 20

#: The fewest clusters with positive weight mass for which a Student t reference has a positive
#: degree of freedom, ``J - 2 >= 1``. A fit that reads fewer takes ``"no_cluster_variance_plugin"``
#: and reports its point estimate only.
MINIMUM_T_REFERENCE_CLUSTERS: Final[int] = 3

#: The same floor for a longitudinal fit that no registered study measures below it: SDR,
#: IPSI, the structural fits and repeated splits. ``LTMLE`` in sample and cross-fitted take their
#: measured floors in :data:`CLUSTER_INTERVAL_FLOORS`.
DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS: Final[int] = 20

#: The fit families whose interval floor a registered few-cluster study sets on its own
#: ladder of counts, with the plain name a status text gives each. A family's floor is the
#: smallest count from which every registered count of that family passes (X54 parts (a) and
#: (b); ``few-cluster-floor-tmle`` and ``few-cluster-floor-cross-fitted-ltmle``). Every other
#: configuration takes :data:`DEFAULT_POINT_INTERVAL_CLUSTERS` or
#: :data:`DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS`.
FLOOR_FAMILY_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tmle_in_sample": "in-sample TMLE",
        "tmle_stacked": "stacked cross-fitted TMLE",
        "tmle_fold_evaluated": "fold-evaluated TMLE",
        "drtmle_cross_fitted_known_mechanism": (
            "cross-fitted DR-TMLE with a declared treatment mechanism"
        ),
        "ltmle_in_sample": "in-sample LTMLE",
        "ltmle_cross_fitted": "cross-fitted LTMLE",
    }
)

#: The smallest positive-mass cluster count from which each measured fit family reports the
#: interval of its measured contrast (:data:`MEASURED_CONTRASTS`) without the few-cluster label:
#: the smallest count from which every registered count of the family passes, each passing count
#: certifying an all-draw coverage whose exact 99% lower end is at least 0.90. The ``LTMLE``
#: floors are ``few-cluster-floor-tmle``'s and ``few-cluster-floor-cross-fitted-ltmle``'s. The
#: point floors are the larger of those studies' (``few-cluster-floor-stacked``'s for stacked
#: TMLE, X54 part (j)) and ``few-cluster-point-estimands``' (X54 part (l)), which measured the ATE
#: again on its unequal-share, unequal-arm and heavy-tailed laws: there the in-sample and stacked
#: ATE first passes at 9 clusters (shipped at 6), and cross-fitted DR-TMLE with a declared
#: mechanism at 9 (shipped at 8). The reruns under the clustered arm rule read 5, 6, 7 and 8 for the
#: four point families in the earlier studies and 6, 8, 8 and 9 in ``few-cluster-point-estimands``,
#: none above its floor here, and 6 again for in-sample ``LTMLE``. A rerun raises a floor and does
#: not lower one, so these floors are kept. A floor certifies the contrast alone; every
#: other estimate of the fit reads its own kind's floor (:data:`POINT_ESTIMAND_FLOORS`,
#: :data:`LONGITUDINAL_ESTIMAND_FLOORS`, :func:`estimand_interval_floor`). Stacked TMLE's floor
#: holds for a declared mechanism, and for an estimated one truncated at ``g_bounds="auto"`` or
#: at a fixed bound at least as wide as :data:`STACKED_MEASURED_G_BOUNDS`
#: (:func:`measured_truncation`). A narrower fixed bound keeps the default floor.
CLUSTER_INTERVAL_FLOORS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "tmle_in_sample": 9,
        "tmle_stacked": 9,
        "tmle_fold_evaluated": 8,
        "drtmle_cross_fitted_known_mechanism": 9,
        "ltmle_in_sample": 6,
        "ltmle_cross_fitted": 5,
    }
)

#: The fixed truncation bound ``few-cluster-floor-stacked`` measured on an estimated treatment
#: mechanism beside ``g_bounds="auto"``. Its arm passed at every count from the stacked floor, and
#: its pilot read the same coverage at ``1e-9``, so a wider bound is measured too; a narrower one
#: adds a truncation bias no study measured at few clusters.
STACKED_MEASURED_G_BOUNDS: Final[tuple[float, float]] = (0.01, 0.99)

#: The point-treatment estimand a point floor family's study measured at every count: the ATE.
MEASURED_POINT_ESTIMAND: Final[str] = "ate"

#: The contrast each floor family's study measured at every count, as a status text names it.
#: A point fit's is the ATE (:data:`MEASURED_POINT_ESTIMAND`). An ``LTMLE`` fit's is the
#: difference between the static plan that treats at every node and the static plan that treats
#: at none, on an outcome without horizons, causes or a policy-weighted variance
#: (:func:`~cleverly.longitudinal.estimator.measured_contrast`).
MEASURED_CONTRASTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "tmle_in_sample": "the ATE",
        "tmle_stacked": "the ATE",
        "tmle_fold_evaluated": "the ATE",
        "drtmle_cross_fitted_known_mechanism": "the ATE",
        "ltmle_in_sample": (
            "the always-treat versus never-treat contrast of one binary node without censoring"
        ),
        "ltmle_cross_fitted": (
            "the always-treat versus never-treat contrast of two binary nodes with censoring"
        ),
    }
)


@dataclass(frozen=True)
class PanelDesign:
    """The panel design an ``LTMLE`` estimate's floor is keyed on.

    Parameters
    ----------
    nodes : int
        The treatment nodes, 1 to 3.
    levels : int or "continuous"
        The levels of every categorical node (2 or 3), or ``"continuous"`` for a continuous
        node design.
    censoring : {"none", "censored"}
        ``"censored"`` when the panel holds a realized censoring event on declared censoring
        columns (``LongitudinalData.has_censoring``). Declared columns without an event read
        ``"none"``, because the estimator is then the uncensored one.
    outcome : {"end", "survival", "competing"}
        An end-of-study outcome, a survival curve, or a competing-risks curve.
    """

    nodes: int
    levels: int | Literal["continuous"]
    censoring: Literal["none", "censored"]
    outcome: Literal["end", "survival", "competing"]


def _measured_designs() -> frozenset[PanelDesign]:
    censorings: tuple[Literal["none", "censored"], ...] = ("none", "censored")
    curve_outcomes: tuple[Literal["survival", "competing"], ...] = ("survival", "competing")
    end = {
        PanelDesign(nodes, levels, censoring, "end")
        for nodes in (1, 2, 3)
        for levels in (2, 3)
        for censoring in censorings
    }
    curves = {
        PanelDesign(nodes, levels, censoring, outcome)
        for nodes in (2, 3)
        for levels in (2, 3)
        for censoring in censorings
        for outcome in curve_outcomes
    }
    continuous = {
        PanelDesign(1, "continuous", "none", "end"),
        PanelDesign(2, "continuous", "censored", "end"),
    }
    return frozenset(end | curves | continuous)


#: The 30 panel designs X54 (l) declares (12 categorical end-of-study designs, 16 categorical
#: curve designs and 2 continuous end-of-study designs). An ``LTMLE`` estimate on a panel
#: outside them reads ``"outside the measured designs"``
#: (:func:`~cleverly.longitudinal.estimator.panel_design`).
MEASURED_DESIGNS: Final[frozenset[PanelDesign]] = _measured_designs()

#: The design ``few-cluster-floor-tmle``'s in-sample ``LTMLE`` cells measure: one binary node,
#: no censoring, an end-of-study outcome.
IN_SAMPLE_LTMLE_DESIGN: Final[PanelDesign] = PanelDesign(1, 2, "none", "end")
#: The design ``few-cluster-floor-cross-fitted-ltmle`` measures: two binary nodes with
#: censoring, an end-of-study outcome.
CROSS_FITTED_LTMLE_DESIGN: Final[PanelDesign] = PanelDesign(2, 2, "censored", "end")


def _longitudinal_kinds(design: _longitudinal_floors.Design) -> tuple[str, ...]:
    """The kinds of a floor row on ``design``, in column order."""
    if design in _longitudinal_floors.SHIFT_BOUNDS:
        return _longitudinal_floors.POLICY_KINDS
    return _longitudinal_floors.CATEGORICAL_KINDS


def _model_floor(
    family: str,
    design: _longitudinal_floors.Design,
    kind: str,
    measured: int,
    unmeasured: Collection[tuple[str, _longitudinal_floors.Design, str]] = (
        _longitudinal_floors.UNMEASURED_ENTRIES
    ),
) -> int:
    """A working-model entry: the measured floor, raised after the run by
    ``_longitudinal_floors.MODEL_ENTRY_RAISES``, and raised where a coefficient can equal a plan's
    mean or a contrast whose own entry is higher. That entry holds its raise in ``ENTRY_RAISES``,
    or 40 in ``unmeasured``.

    Under the identity link the coefficients of a model saturated in its plans are those means and
    contrasts, with nearly the same standard error, so the entry is at least the largest of the
    design. On one binary node the intercept of the measured model is the never mean under every
    link. In sample ``few-cluster-arm-means`` read that mean red at 11 clusters on a law the
    working-model study did not run, so there every link takes the mean's entry.
    """
    if (family, design, kind) in _longitudinal_floors.UNMEASURED_MODEL_ENTRIES:
        measured = max(measured, FEW_CLUSTER_THRESHOLD)
    for name, key, raised in _longitudinal_floors.MODEL_ENTRY_RAISES:
        if (name, key) == (family, design):
            after_run = raised[_longitudinal_floors.MODEL_KINDS.index(kind)]
            measured = max(measured, after_run or 0)
    rows = {(name, key): floors for name, key, floors in _longitudinal_floors.FLOORS}
    entries = dict(zip(_longitudinal_kinds(design), rows[(family, design)], strict=True))
    for name, key, entry, floor in _longitudinal_floors.ENTRY_RAISES:
        if (name, key) == (family, design):
            entries[entry] = max(entries[entry] or 0, floor)
    entries |= {
        entry: FEW_CLUSTER_THRESHOLD
        for name, key, entry in unmeasured
        if (name, key) == (family, design)
    }
    if kind == "msm_identity":
        return max(measured, *(floor for floor in entries.values() if floor is not None))
    if PanelDesign(*design) == IN_SAMPLE_LTMLE_DESIGN:
        return max(measured, entries["arm_mean_always_never"] or 0)
    return measured


#: The estimate kinds of a point-treatment fit (X54 (l) plan 1.2 item 2). A kind is one floor,
#: and it covers only estimates that a study measures together.
POINT_ESTIMAND_KINDS: Final[frozenset[str]] = frozenset(
    {
        "arm_mean",
        "att",
        "atc",
        "rr",
        "or",
        "ey_obs",
        "par",
        "paf",
        "msm_identity",
        "msm_log",
        "msm_logit",
        "regime_mean",
        "regime_contrast",
        "ipsi_mean",
        "ipsi_contrast",
        "tilt_mean",
        "tilt_contrast",
        "shift_mean",
        "shift_contrast",
        "learned_rule_mean",
        "learned_rule_contrast_static",
        "learned_rule_contrast_natural",
        "known_regime_mean",
        "natural_course_mean",
        "cate_projection",
        "log_crr_projection",
        "arms3_mean",
        "arms3_contrast",
        "arms3_rr",
        "arms3_or",
        *(
            f"stratum_{kind}"
            for kind in ("arm_mean", "ate", "att", "atc", "rr", "or", "ey_obs", "par", "paf")
        ),
    }
)

#: The estimate kinds of an ``LTMLE`` fit on one panel design (plan 1.2 item 3).
LONGITUDINAL_ESTIMAND_KINDS: Final[frozenset[str]] = frozenset(
    {
        "contrast_always_never",
        "arm_mean_always_never",
        "arm_mean_static",
        "contrast_static",
        "rule_mean",
        "rule_contrast",
        "stochastic_mean",
        "stochastic_contrast",
        "policy_mean",
        "policy_contrast",
        "msm_identity",
        "msm_log",
        "msm_logit",
    }
)

#: The measured magnitude of each magnitude-bearing kind (plan 1.2 item 2): an interval of the
#: magnitude the kind reads before any learner, the route a policy kind needs, or a working
#: model's term count. A magnitude outside its range reads ``"outside the measured magnitudes"``.
KIND_RANGES: Final[Mapping[str, object]] = MappingProxyType(
    {
        "regime_treated_share": (0.2, 0.8),
        "ipsi_delta": (0.5, 2.0),
        "tilt_ratio": (0.5, 2.0),
        "shift_route": "classifier",
        "policy_route": "classifier",
        # The largest probability the study's one density assigns at a node, expit(1.2).
        "stochastic_probability": 0.7685247834990175,
        "point_msm_terms": 4,
        "projection_terms": 2,
        "end_msm_terms": 5,
        "curve_msm_terms": 6,
        # The least share of the fit's clusters that decides a coefficient, read for LTMLE and
        # point working models and for point projections. LTMLE's study stays above it on about
        # 99% of draws at every measured count. The point study does on 91% to 100%, and its own
        # lowest hundredth, about 0.65, is not used: in pilots on skewed covariates, intervals
        # between the two shares covered 0.90 to 0.92.
        "msm_cluster_share": 0.75,
        # The same share of the clusters that follow a curve model's plans, whose rows fall out
        # of a plan at an event. About the lowest hundredth of the study's draws with an entry.
        "msm_curve_follower_share": 0.4,
    }
)

#: The declared bound of each point shift kind on :math:`|\delta| / \mathrm{sd}(A)` and of
#: each ``LTMLE`` policy kind on :math:`\max_k |\delta_k| / \mathrm{sd}(A_k)`, by family.
#: The point entries are ``few-cluster-point-estimands``' (X54 (l)): the smallest, over the
#: family's ladder, of the 95th percentile of the realized ratio on the dose laws' pilot draws.
#: The ``LTMLE`` entries are ``few-cluster-longitudinal-designs``', read the same way.
MEASURED_SHIFT_BOUNDS: Final[Mapping[tuple[object, ...], float]] = MappingProxyType(
    {
        ("tmle_fold_evaluated", "shift_contrast"): 0.37883895645903076,
        ("tmle_fold_evaluated", "shift_mean"): 0.37883895645903076,
        ("tmle_in_sample", "shift_contrast"): 0.3785880938390012,
        ("tmle_in_sample", "shift_mean"): 0.3785880938390012,
        ("tmle_stacked", "shift_contrast"): 0.3785880938390012,
        ("tmle_stacked", "shift_mean"): 0.3785880938390012,
        **{
            (family, PanelDesign(*design), kind): _longitudinal_floors.SHIFT_BOUNDS[design]
            for family, design, _ in _longitudinal_floors.FLOORS
            if design in _longitudinal_floors.SHIFT_BOUNDS
            for kind in _longitudinal_floors.POLICY_KINDS
        },
    }
)

#: The declared follow-share bound :math:`f_{min}` of each point non-static regime key, each
#: learned-rule key and each ``LTMLE`` rule and stochastic key (plan 1.2 items 2 and 3): an
#: estimate whose follow share on the fit's rows is below its key's bound,
#: or that carries a follow share where its key has no bound, reads ``"outside the measured
#: magnitudes"``
#: (:func:`~cleverly.inference.cluster.follow_share`). The point entries are
#: ``few-cluster-point-estimands``' (X54 (l)): per ladder count the smallest, over the measured
#: regimens and laws, of a regimen's 5th percentile of the realized follow share, and the largest
#: of those over the ladder. The learned-rule kinds of a family share one bound, read from
#: ``learned_rule_mean``. The ``LTMLE`` entries are ``few-cluster-longitudinal-designs``', read the
#: same way.
MEASURED_FOLLOW_SHARES: Final[Mapping[tuple[object, ...], float]] = MappingProxyType(
    {
        ("tmle_fold_evaluated", "learned_rule_contrast_natural"): 0.3767948717948718,
        ("tmle_fold_evaluated", "learned_rule_contrast_static"): 0.3767948717948718,
        ("tmle_fold_evaluated", "learned_rule_mean"): 0.3767948717948718,
        ("tmle_fold_evaluated", "regime_contrast"): 0.27692307692307694,
        ("tmle_fold_evaluated", "regime_mean"): 0.27692307692307694,
        ("tmle_in_sample", "learned_rule_contrast_natural"): 0.3767948717948718,
        ("tmle_in_sample", "learned_rule_contrast_static"): 0.3767948717948718,
        ("tmle_in_sample", "learned_rule_mean"): 0.3767948717948718,
        ("tmle_in_sample", "regime_contrast"): 0.27692307692307694,
        ("tmle_in_sample", "regime_mean"): 0.27692307692307694,
        ("tmle_stacked", "learned_rule_contrast_natural"): 0.3767948717948718,
        ("tmle_stacked", "learned_rule_contrast_static"): 0.3767948717948718,
        ("tmle_stacked", "learned_rule_mean"): 0.3767948717948718,
        ("tmle_stacked", "regime_contrast"): 0.27692307692307694,
        ("tmle_stacked", "regime_mean"): 0.27692307692307694,
        **{
            (family, PanelDesign(*design), f"{regimen}_{effect}"): bound
            for family, design, _ in _longitudinal_floors.FLOORS
            if design in _longitudinal_floors.FOLLOW_BOUNDS
            for regimen, bound in zip(
                ("rule", "stochastic"), _longitudinal_floors.FOLLOW_BOUNDS[design], strict=True
            )
            for effect in ("contrast", "mean")
        },
    }
)

#: The magnitude bounds of the plans inside an ``LTMLE`` working model, by family, design and the
#: plan's class: the smallest follow share of a rule or a stochastic plan, and the largest
#: :math:`\max_k |\delta_k| / \mathrm{sd}(A_k)` of a shift. ``few-cluster-longitudinal-msm``'s pilot
#: declared them as the two tables above were, and the stricter of its bound and the one of the
#: plan means holds, so a plan outside the measured range of a mean is outside it here too. A model
#: that holds a plan outside its bound, or of a class without one, reads no entry.
MEASURED_MODEL_PLANS: Final[Mapping[tuple[str, PanelDesign, str], float]] = MappingProxyType(
    {
        (family, PanelDesign(*design), regimen): max(bound, mean)
        for family, design, _ in _longitudinal_floors.MODEL_FLOORS
        if design in _longitudinal_floors.MODEL_FOLLOW_BOUNDS
        for regimen, bound, mean in zip(
            ("rule", "stochastic"),
            _longitudinal_floors.MODEL_FOLLOW_BOUNDS[design],
            _longitudinal_floors.FOLLOW_BOUNDS[design],
            strict=True,
        )
    }
    | {
        (family, PanelDesign(*design), "policy"): min(
            _longitudinal_floors.MODEL_SHIFT_BOUNDS[design],
            _longitudinal_floors.SHIFT_BOUNDS[design],
        )
        for family, design, _ in _longitudinal_floors.MODEL_FLOORS
        if design in _longitudinal_floors.MODEL_SHIFT_BOUNDS
    }
)

#: The interval floor of each measured point-treatment estimate kind, by ``(family, kind)``.
#: Every measured key has an entry, also one equal to the default floor, so a lookup of a
#: measured key never falls through. The ATE keeps its family floor
#: (:data:`CLUSTER_INTERVAL_FLOORS`). Each entry is the floor ``few-cluster-point-estimands``
#: measured for the key (X54 (l), its ``point-floors.csv``), raised to the family's ATE floor
#: where it measured lower, since an estimate of a fit never reads a floor below the fit's. A key
#: the shipped studies had measured keeps the larger of the two: ``few-cluster-arm-means`` (X54
#: part (k)) gave the ``arm_mean`` entries 10, 10, 8 and 15, and part (l) raised the in-sample and
#: stacked ones to 15. An entry is the largest reading of the study's records under this rule: the
#: first run's (``point-floors-registered.csv``), or the rerun's under the clustered arm rule
#: (``point-floors.csv``) where that one is higher. The rerun reads four ``DRTMLE`` kinds higher
#: (``arms3_mean``, ``par``, ``rr`` and ``stratum_arm_mean``) and no other key.
_MEASURED_POINT_FLOORS: Final[Mapping[tuple[str, str], int]] = MappingProxyType(
    {
        ("drtmle_cross_fitted_known_mechanism", "arm_mean"): 15,
        ("drtmle_cross_fitted_known_mechanism", "arms3_contrast"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("drtmle_cross_fitted_known_mechanism", "arms3_mean"): 15,
        ("drtmle_cross_fitted_known_mechanism", "arms3_or"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("drtmle_cross_fitted_known_mechanism", "arms3_rr"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("drtmle_cross_fitted_known_mechanism", "cate_projection"): 20,
        ("drtmle_cross_fitted_known_mechanism", "ey_obs"): 9,
        ("drtmle_cross_fitted_known_mechanism", "or"): 15,
        ("drtmle_cross_fitted_known_mechanism", "paf"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("drtmle_cross_fitted_known_mechanism", "par"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("drtmle_cross_fitted_known_mechanism", "rr"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("drtmle_cross_fitted_known_mechanism", "stratum_arm_mean"): 20,
        ("drtmle_cross_fitted_known_mechanism", "stratum_ate"): 15,
        ("drtmle_cross_fitted_known_mechanism", "stratum_ey_obs"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("drtmle_cross_fitted_known_mechanism", "stratum_or"): 15,
        ("drtmle_cross_fitted_known_mechanism", "stratum_paf"): 15,
        ("drtmle_cross_fitted_known_mechanism", "stratum_par"): 15,
        ("drtmle_cross_fitted_known_mechanism", "stratum_rr"): 15,
        ("tmle_fold_evaluated", "arm_mean"): 8,
        ("tmle_fold_evaluated", "arms3_contrast"): 8,
        ("tmle_fold_evaluated", "arms3_mean"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_fold_evaluated", "atc"): 8,
        ("tmle_fold_evaluated", "att"): 8,
        ("tmle_fold_evaluated", "ey_obs"): 8,
        ("tmle_fold_evaluated", "ipsi_contrast"): 8,
        ("tmle_fold_evaluated", "ipsi_mean"): FEW_CLUSTER_THRESHOLD,
        ("tmle_fold_evaluated", "known_regime_mean"): 9,
        ("tmle_fold_evaluated", "learned_rule_contrast_natural"): FEW_CLUSTER_THRESHOLD,
        ("tmle_fold_evaluated", "learned_rule_contrast_static"): 30,
        ("tmle_fold_evaluated", "learned_rule_mean"): 39,
        ("tmle_fold_evaluated", "natural_course_mean"): 8,
        ("tmle_fold_evaluated", "paf"): FEW_CLUSTER_THRESHOLD,
        ("tmle_fold_evaluated", "par"): 8,
        ("tmle_fold_evaluated", "regime_contrast"): 8,
        ("tmle_fold_evaluated", "regime_mean"): 20,
        ("tmle_fold_evaluated", "shift_contrast"): 8,
        ("tmle_fold_evaluated", "shift_mean"): 8,
        ("tmle_fold_evaluated", "tilt_contrast"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_fold_evaluated", "tilt_mean"): FEW_CLUSTER_THRESHOLD,
        ("tmle_in_sample", "arm_mean"): 15,
        ("tmle_in_sample", "arms3_contrast"): 15,
        ("tmle_in_sample", "arms3_mean"): 20,
        ("tmle_in_sample", "arms3_or"): 9,
        ("tmle_in_sample", "arms3_rr"): 9,
        ("tmle_in_sample", "atc"): 15,
        ("tmle_in_sample", "att"): 15,
        ("tmle_in_sample", "cate_projection"): 30,
        ("tmle_in_sample", "ey_obs"): 9,
        ("tmle_in_sample", "ipsi_contrast"): 9,
        ("tmle_in_sample", "ipsi_mean"): FEW_CLUSTER_THRESHOLD,
        ("tmle_in_sample", "known_regime_mean"): 15,
        ("tmle_in_sample", "learned_rule_contrast_natural"): FEW_CLUSTER_THRESHOLD,
        ("tmle_in_sample", "learned_rule_contrast_static"): FEW_CLUSTER_THRESHOLD,
        ("tmle_in_sample", "learned_rule_mean"): FEW_CLUSTER_THRESHOLD,
        ("tmle_in_sample", "log_crr_projection"): 9,
        ("tmle_in_sample", "msm_identity"): FEW_CLUSTER_THRESHOLD,
        ("tmle_in_sample", "msm_log"): 30,
        ("tmle_in_sample", "msm_logit"): 30,
        ("tmle_in_sample", "natural_course_mean"): 9,
        ("tmle_in_sample", "or"): 9,
        ("tmle_in_sample", "paf"): 9,
        ("tmle_in_sample", "par"): 9,
        ("tmle_in_sample", "regime_contrast"): 15,
        ("tmle_in_sample", "regime_mean"): 30,
        ("tmle_in_sample", "rr"): 9,
        ("tmle_in_sample", "shift_contrast"): 20,
        ("tmle_in_sample", "shift_mean"): 9,
        ("tmle_in_sample", "stratum_arm_mean"): 30,
        ("tmle_in_sample", "stratum_atc"): 30,
        ("tmle_in_sample", "stratum_ate"): 15,
        ("tmle_in_sample", "stratum_att"): 30,
        ("tmle_in_sample", "stratum_ey_obs"): 9,
        ("tmle_in_sample", "stratum_or"): 9,
        ("tmle_in_sample", "stratum_paf"): 9,
        ("tmle_in_sample", "stratum_par"): 15,
        ("tmle_in_sample", "stratum_rr"): 9,
        ("tmle_in_sample", "tilt_contrast"): 15,
        ("tmle_in_sample", "tilt_mean"): FEW_CLUSTER_THRESHOLD,
        ("tmle_stacked", "arm_mean"): 15,
        ("tmle_stacked", "arms3_contrast"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_stacked", "arms3_mean"): 15,
        ("tmle_stacked", "arms3_or"): 9,
        ("tmle_stacked", "arms3_rr"): 9,
        ("tmle_stacked", "atc"): 15,
        ("tmle_stacked", "att"): 15,
        ("tmle_stacked", "cate_projection"): 30,
        ("tmle_stacked", "ey_obs"): 9,
        ("tmle_stacked", "ipsi_contrast"): 9,
        ("tmle_stacked", "ipsi_mean"): FEW_CLUSTER_THRESHOLD,
        ("tmle_stacked", "known_regime_mean"): 9,
        ("tmle_stacked", "learned_rule_contrast_natural"): FEW_CLUSTER_THRESHOLD,
        ("tmle_stacked", "learned_rule_contrast_static"): 39,
        ("tmle_stacked", "learned_rule_mean"): FEW_CLUSTER_THRESHOLD,
        ("tmle_stacked", "log_crr_projection"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_stacked", "msm_identity"): FEW_CLUSTER_THRESHOLD,
        ("tmle_stacked", "msm_log"): 20,
        ("tmle_stacked", "msm_logit"): 15,
        ("tmle_stacked", "natural_course_mean"): 9,
        ("tmle_stacked", "or"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_stacked", "paf"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_stacked", "par"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_stacked", "regime_contrast"): 9,
        ("tmle_stacked", "regime_mean"): 30,
        ("tmle_stacked", "rr"): 9,
        ("tmle_stacked", "shift_contrast"): 9,
        ("tmle_stacked", "shift_mean"): 9,
        ("tmle_stacked", "stratum_arm_mean"): 30,
        ("tmle_stacked", "stratum_atc"): 20,
        ("tmle_stacked", "stratum_ate"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_stacked", "stratum_att"): 20,
        ("tmle_stacked", "stratum_ey_obs"): DEFAULT_POINT_INTERVAL_CLUSTERS,
        ("tmle_stacked", "stratum_or"): 9,
        ("tmle_stacked", "stratum_paf"): 9,
        ("tmle_stacked", "stratum_par"): 15,
        ("tmle_stacked", "stratum_rr"): 9,
        ("tmle_stacked", "tilt_contrast"): 15,
        ("tmle_stacked", "tilt_mean"): FEW_CLUSTER_THRESHOLD,
    }
)

_UNMEASURED_POINT_ENTRIES: Final = frozenset(
    {
        ("tmle_fold_evaluated", "learned_rule_contrast_static"),
        ("tmle_fold_evaluated", "learned_rule_mean"),
        ("tmle_fold_evaluated", "regime_contrast"),
        ("tmle_fold_evaluated", "regime_mean"),
        ("tmle_in_sample", "regime_contrast"),
        ("tmle_in_sample", "regime_mean"),
        ("tmle_stacked", "learned_rule_contrast_static"),
        ("tmle_stacked", "regime_contrast"),
        ("tmle_stacked", "regime_mean"),
    }
)

#: Shipped point floors after applying the defaults awaiting verification.
POINT_ESTIMAND_FLOORS: Final[Mapping[tuple[str, str], int]] = MappingProxyType(
    dict(_MEASURED_POINT_FLOORS) | dict.fromkeys(_UNMEASURED_POINT_ENTRIES, FEW_CLUSTER_THRESHOLD)
)


def _direct_floors() -> dict[tuple[str, PanelDesign, str], int]:
    """Apply the largest direct raise for each present mean or contrast."""
    entries = {
        (family, PanelDesign(*design), kind): floor
        for family, design, floors in _longitudinal_floors.FLOORS
        for kind, floor in zip(_longitudinal_kinds(design), floors, strict=True)
        if floor is not None
    }
    for family, design, kind, raised in _longitudinal_floors.ENTRY_RAISES:
        key = (family, PanelDesign(*design), kind)
        entries[key] = max(entries[key], raised)
    return entries


#: The interval floor of each measured ``LTMLE`` estimate kind, by ``(family, design, kind)``.
#: Each entry is the floor ``few-cluster-longitudinal-designs`` measured for the key (X54 (l), its
#: ``point-floors.csv``; :mod:`cleverly._longitudinal_floors` holds the rows). Four keys were
#: measured before it, by ``few-cluster-floor-tmle``, ``few-cluster-floor-cross-fitted-ltmle``
#: and the two arm-mean studies, and keep the larger of the two floors. No entry lies below its
#: family's floor (:data:`CLUSTER_INTERVAL_FLOORS`). The ``msm_*`` entries are
#: ``few-cluster-longitudinal-msm``'s, some of them raised by :func:`_model_floor`. Three others
#: are raised after the run by ``_longitudinal_floors.ENTRY_RAISES``, and those of
#: :data:`UNMEASURED_LONGITUDINAL_ENTRIES` read 40.
LONGITUDINAL_ESTIMAND_FLOORS: Final[Mapping[tuple[str, PanelDesign, str], int]] = MappingProxyType(
    _direct_floors()
    | {
        (family, PanelDesign(*design), kind): FEW_CLUSTER_THRESHOLD
        for family, design, kind in _longitudinal_floors.UNMEASURED_ENTRIES
    }
    | {
        (family, PanelDesign(*design), kind): _model_floor(family, design, kind, floor)
        for family, design, floors in _longitudinal_floors.MODEL_FLOORS
        for kind, floor in zip(_longitudinal_floors.MODEL_KINDS, floors, strict=True)
    }
)

#: Unverified 40s on means, contrasts and models, including coefficients that reach 40
#: only by inheritance (:func:`_model_floor`).
UNMEASURED_LONGITUDINAL_ENTRIES: Final[frozenset[tuple[str, PanelDesign, str]]] = (
    frozenset(
        (family, PanelDesign(*design), kind)
        for family, design, kind in _longitudinal_floors.UNMEASURED_ENTRIES
    )
    | frozenset(
        (family, PanelDesign(*design), kind)
        for family, design, kind in _longitudinal_floors.UNMEASURED_MODEL_ENTRIES
    )
    | frozenset(
        (family, PanelDesign(*design), kind)
        for family, design, floors in _longitudinal_floors.MODEL_FLOORS
        for kind, floor in zip(_longitudinal_floors.MODEL_KINDS, floors, strict=True)
        if _model_floor(family, design, kind, floor, ())
        < FEW_CLUSTER_THRESHOLD
        <= _model_floor(family, design, kind, floor)
    )
)

#: Why no study sets an estimate's floor below 40 clusters: the closed set of reasons an
#: ``unmeasured_estimand_plugin`` estimate records (plan 1.2 item 5 and 1.3).
UNMEASURED_REASONS: Final[frozenset[str]] = frozenset(
    {
        "optimal target needs C3",
        "data-tuned policy",
        "four or more arms",
        "outside the measured designs",
        "two non-static regimens",
        "outside the measured magnitudes",
        "derived after the fit",
        "no floor study",
        "floor not verified for this version",
    }
)

#: The point-treatment splitting schemes a floor family names, by the first entry of a support
#: key's ``splitting`` axis.
_POINT_FLOOR_SCHEMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "in_sample": "tmle_in_sample",
        "stacked": "tmle_stacked",
        "fold_evaluated": "tmle_fold_evaluated",
    }
)


def measured_truncation(g_bounds: object) -> bool:
    """Whether a ``g_bounds`` specification lies where ``few-cluster-floor-stacked`` measured.

    Parameters
    ----------
    g_bounds : str, float or tuple of float
        The estimator's ``g_bounds`` as set: ``"auto"``, a lower bound, or a pair.

    Returns
    -------
    bool
        ``True`` for ``"auto"`` and for a fixed bound at least as wide as
        :data:`STACKED_MEASURED_G_BOUNDS`.
    """
    if isinstance(g_bounds, str):
        return g_bounds == "auto"
    if isinstance(g_bounds, (int, float)):
        lower, upper = float(g_bounds), 1.0 - float(g_bounds)
    else:
        lower, upper = (float(value) for value in g_bounds)  # type: ignore[attr-defined]
    return lower <= STACKED_MEASURED_G_BOUNDS[0] and upper >= STACKED_MEASURED_G_BOUNDS[1]


def point_floor_family(
    method: str,
    scheme: str,
    *,
    repeated: bool = False,
    known_mechanism: bool = False,
    foldwise: bool = False,
    truncation_measured: bool = True,
) -> str | None:
    """The floor family of a point-treatment fit, or ``None`` for an unmeasured configuration.

    Parameters
    ----------
    method : str
        The estimator's assessment method: ``"tmle"`` or ``"drtmle"`` name a family; every other
        method keeps the default floor.
    scheme : str
        The splitting scheme, the first entry of the support key's ``splitting`` axis.
    repeated : bool
        Whether the fit combines several fold draws (``repeats`` above 1), which no floor study
        measures.
    known_mechanism : bool
        Whether the data declare the treatment mechanism (``treatment_probabilities=``).
    foldwise : bool
        Whether a DR-TMLE fit builds the foldwise reduced regressions
        (``reduced_crossfit="foldwise"`` with ``cross_fit=True``).
    truncation_measured : bool
        Whether the fit's ``g_bounds`` lie where the stacked floor study measured them
        (:func:`measured_truncation`). A stacked TMLE fit that estimates its mechanism and
        truncates it more tightly keeps the default floor.

    Returns
    -------
    str or None
        A key of :data:`CLUSTER_INTERVAL_FLOORS`, or ``None``.
    """
    if repeated:
        return None
    if method == "tmle":
        if scheme == "stacked" and not known_mechanism and not truncation_measured:
            return None
        return _POINT_FLOOR_SCHEMES.get(scheme)
    if method == "drtmle" and scheme == "stacked" and known_mechanism and foldwise:
        # The DR-TMLE linear remainder vanishes only under a declared mechanism (plan H2), so
        # an estimated mechanism keeps the default floor.
        return "drtmle_cross_fitted_known_mechanism"
    return None


def longitudinal_floor_family(
    estimator: str, *, cross_fitted: bool, repeated: bool = False
) -> str | None:
    """The floor family of a longitudinal fit, or ``None`` for an unmeasured configuration.

    Parameters
    ----------
    estimator : str
        The recursion: ``"tmle"`` (``LTMLE``) names a family; SDR, IPSI and the baselines keep
        the default floor.
    cross_fitted : bool
        Whether the fit draws more than one outer fold.
    repeated : bool
        Whether the fit combines several fold draws (``repeats`` above 1).

    Returns
    -------
    str or None
        A key of :data:`CLUSTER_INTERVAL_FLOORS`, or ``None``.
    """
    if estimator != "tmle" or repeated:
        return None
    return "ltmle_cross_fitted" if cross_fitted else "ltmle_in_sample"


def cluster_interval_floor(family: str | None, *, longitudinal: bool) -> int:
    """The interval floor of a floor family, or the default floor of the fit's kind.

    Parameters
    ----------
    family : str or None
        A key of :data:`CLUSTER_INTERVAL_FLOORS`, or ``None`` for an unmeasured configuration.
    longitudinal : bool
        Whether the fit is longitudinal, which picks the default floor.

    Returns
    -------
    int
        The fewest positive-mass clusters from which the fit's interval carries no
        few-cluster label.
    """
    if family is not None:
        return CLUSTER_INTERVAL_FLOORS[family]
    return (
        DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS if longitudinal else DEFAULT_POINT_INTERVAL_CLUSTERS
    )


def estimand_interval_floor(
    family: str | None,
    kind: str | None,
    *,
    longitudinal: bool,
    design: PanelDesign | None = None,
    follow: float | None = None,
    reason: str | None = None,
) -> tuple[int, InferenceStatus, str | None]:
    """The interval floor, status and reason of an estimate other than its family's contrast.

    The key, family included, is read here and nowhere else: ``(family, kind)`` in
    :data:`POINT_ESTIMAND_FLOORS` for a point fit, ``(family, design, kind)`` in
    :data:`LONGITUDINAL_ESTIMAND_FLOORS` for an ``LTMLE`` fit. A key with an entry reads its
    floor and :data:`FEW_CLUSTER_ESTIMAND_STATUS` when verified. A default pending a new run
    reads 40 and :data:`UNMEASURED_ESTIMAND_STATUS` with the reason
    ``floor not verified for this version``. A floor family's key without an entry (kind
    ``None`` included) reads :data:`FEW_CLUSTER_THRESHOLD` and
    :data:`UNMEASURED_ESTIMAND_STATUS`: no study sets a floor for the
    estimate below that count. When
    a key with an entry has a :data:`MEASURED_FOLLOW_SHARES` bound and ``follow`` is below it,
    or ``follow`` is given and the key has no bound, the estimate reads the threshold with
    ``"outside the measured magnitudes"``. An unmeasured configuration (``family=None``) reads
    the default floor of its kind, since its fit status already applies.

    Parameters
    ----------
    family : str or None
        A key of :data:`CLUSTER_INTERVAL_FLOORS`, or ``None`` for an unmeasured configuration.
    kind : str or None
        The estimate's kind (:data:`POINT_ESTIMAND_KINDS`, :data:`LONGITUDINAL_ESTIMAND_KINDS`),
        or ``None`` when the classifier found none.
    longitudinal : bool
        Whether the fit is longitudinal, which picks the table and the default floor.
    design : PanelDesign or None, default None
        The ``LTMLE`` fit's panel design; ``None`` outside the measured designs.
    follow : float or None, default None
        The follow share on the fit's rows of a non-static regime or a learned rule
        (:func:`~cleverly.inference.cluster.follow_share`); ``None`` for every other kind.
    reason : str or None, default None
        The classifier's reason for kind ``None``, one of :data:`UNMEASURED_REASONS`.

    Returns
    -------
    tuple of (int, str, str or None)
        The floor, the parameter status below it, and the reason (``None`` for a measured key).

    Examples
    --------
    >>> from cleverly._inference_status import estimand_interval_floor
    >>> estimand_interval_floor("tmle_fold_evaluated", "arm_mean", longitudinal=False)
    (8, 'few_cluster_estimand_plugin', None)
    >>> estimand_interval_floor("tmle_fold_evaluated", "msm_identity", longitudinal=False)[1:]
    ('unmeasured_estimand_plugin', 'no floor study')
    """
    if family is None:
        default = (
            DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS
            if longitudinal
            else DEFAULT_POINT_INTERVAL_CLUSTERS
        )
        return default, FEW_CLUSTER_ESTIMAND_STATUS, None
    if kind is None:
        return FEW_CLUSTER_THRESHOLD, UNMEASURED_ESTIMAND_STATUS, reason or "no floor study"
    key: tuple[object, ...]
    entry: int | None
    if longitudinal:
        if design is None:
            return FEW_CLUSTER_THRESHOLD, UNMEASURED_ESTIMAND_STATUS, "outside the measured designs"
        key = (family, design, kind)
        entry = LONGITUDINAL_ESTIMAND_FLOORS.get((family, design, kind))
        if key in UNMEASURED_LONGITUDINAL_ENTRIES:
            return (
                FEW_CLUSTER_THRESHOLD,
                UNMEASURED_ESTIMAND_STATUS,
                "floor not verified for this version",
            )
    else:
        key = (family, kind)
        entry = POINT_ESTIMAND_FLOORS.get((family, kind))
        if entry is not None and (family, kind) in _UNMEASURED_POINT_ENTRIES:
            return (
                FEW_CLUSTER_THRESHOLD,
                UNMEASURED_ESTIMAND_STATUS,
                "floor not verified for this version",
            )
    if entry is None:
        return FEW_CLUSTER_THRESHOLD, UNMEASURED_ESTIMAND_STATUS, reason or "no floor study"
    if follow is not None:
        bound = MEASURED_FOLLOW_SHARES.get(key)
        if bound is None or not follow >= bound:
            return (
                FEW_CLUSTER_THRESHOLD,
                UNMEASURED_ESTIMAND_STATUS,
                "outside the measured magnitudes",
            )
    return entry, FEW_CLUSTER_ESTIMAND_STATUS, None


def floor_table() -> str:
    """The interval floors by fit and estimate, as one clause a status text prints.

    Returns
    -------
    str
        Each family's plain name and floor with the contrast it holds for (and, for stacked
        TMLE, the truncation bounds it holds at), the per-estimate floor tables, and the default
        floors of every fit outside the families.
    """
    parts = []
    for name, floor in CLUSTER_INTERVAL_FLOORS.items():
        held = f" for {MEASURED_CONTRASTS[name]}"
        if name == "tmle_stacked":
            low, high = STACKED_MEASURED_G_BOUNDS
            held += (
                f" with a declared mechanism or g_bounds 'auto' or at least as wide as "
                f"({low}, {high})"
            )
        parts.append(f"{FLOOR_FAMILY_NAMES[name]} {floor}{held}")
    parts.append(
        "per-estimate floors: POINT_ESTIMAND_FLOORS and LONGITUDINAL_ESTIMAND_FLOORS; an estimate "
        f"of those fits without an entry, {FEW_CLUSTER_THRESHOLD} "
        "(docs/technical-reference/inference.md, Clusters)"
    )
    parts.append(f"every other point-treatment fit, {DEFAULT_POINT_INTERVAL_CLUSTERS}")
    parts.append(f"every other longitudinal fit, {DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS}")
    return ", ".join(parts)


_STACKED_COUNTS = ADAPTIVE_MEASURED_COUNTS["point"]
_LTMLE_COUNTS = ADAPTIVE_MEASURED_COUNTS["longitudinal"]

#: The paragraph a result summary prints under a table whose estimates use a t reference.
#: ``{clusters}`` is the positive-mass cluster count of the fit, followed by its effective count
#: when the two differ (:func:`cleverly.inference.cluster.clusters_text`), and ``{stratum}`` is
#: :data:`T_REFERENCE_STRATUM` on a fit with strata and empty otherwise.
T_REFERENCE_NOTE: Final[str] = (
    "An estimate based on fewer than "
    f"{FEW_CLUSTER_THRESHOLD} effective clusters reports its interval and p-value on a "
    "Student t reference with K - 2 degrees of freedom, where K is the effective number of "
    "clusters: the count of clusters with positive weight mass at equal cluster masses, and "
    "fewer when the mass is concentrated in some clusters or the treated rows in few of them "
    "(Nugent et al. (2024), Section 2.2's J - 2, carried to the effective count). Where the "
    "influence curve is correlated within clusters and a few clusters carry its variance, the "
    "degrees of freedom are smaller still, at least 1, and the interval is wider. A coefficient "
    "of a projection, a marginal structural model or a structural nested mean model can rest on "
    f"a few of the fit's clusters: when fewer than {FEW_CLUSTER_THRESHOLD} clusters decide it, "
    "its degrees of freedom are at most that number less one. An estimate "
    "averaged over V cross-fitting folds takes J - V at every cluster count, or less below "
    f"{FEW_CLUSTER_THRESHOLD} effective clusters. "
    "The fit has {clusters} clusters with positive weight "
    "mass{stratum}. The df "
    "column gives each estimate's degrees of freedom, and 'normal' marks the normal "
    "reference. The validation evidence for few clusters uses parametric models for the "
    "outcome and the treatment, so a fit with a data-adaptive outcome or treatment learner is "
    "experimental; Wang et al. (2024), Remark 3, caution against complex learners at about 20 "
    "clusters. For information, few-cluster-adaptive-learners measured the default learner "
    f"library cross-fitted, stacked TMLE at {min(_STACKED_COUNTS)} to {max(_STACKED_COUNTS)} "
    "clusters and LTMLE at "
    f"{', '.join(str(count) for count in _LTMLE_COUNTS)} clusters, and every gated cell passed."
)

#: The clause :data:`T_REFERENCE_NOTE` adds on a fit with strata.
T_REFERENCE_STRATUM: Final[str] = ", and the fewest in one reported stratum is {fewest}"

#: What a result summary says when a few rows decide a coefficient of a fit with no clusters.
DECIDING_ROWS_NOTE: Final[str] = (
    "A coefficient of a projection or a marginal structural model can rest on a few of the fit's "
    f"rows. When fewer than {FEW_CLUSTER_THRESHOLD} rows decide it, its interval and p-value use a "
    "Student t reference whose degrees of freedom are at most that number less one. The df "
    "column gives each estimate's degrees of freedom."
)

#: Where ``q_bounds=None`` takes the scale of a continuous outcome from. Both outcome-scale
#: refusals of :class:`~cleverly.TMLE` say it, so the two name one fact in one wording.
HELD_OUT_SCALE: Final[str] = "from every observed outcome, held-out rows included"

#: The line a result summary prints when a fit that supplies no inference builds no
#: simultaneous band. ``TMLEResult.summary`` and ``LongitudinalResult.summary`` both
#: print it, and both estimators skip the default band on such a fit.
NO_SIMULTANEOUS_BANDS: Final[str] = (
    "No simultaneous bands: a band is a joint confidence statement, and this fit reports no "
    "confidence interval."
)

#: The line a result summary prints when a fit skips its default band because an estimate
#: carries a Student t reference.
NO_T_REFERENCE_BANDS: Final[str] = (
    "No simultaneous bands: an estimate of this fit uses a t reference, because it is based on "
    f"fewer than {FEW_CLUSTER_THRESHOLD} effective clusters, because fewer clusters or rows than "
    "that decide it, or because it is averaged over cross-fitting folds, and no source gives a "
    "band calibrated to a t reference, so the fit reports one-at-a-time intervals only."
)

#: The line a result summary prints when a replicate-weight fit has no simultaneous band: its
#: t reference is the replicate design's df, whatever the PSU count (X2).
NO_REPLICATE_T_BANDS: Final[str] = (
    "No simultaneous bands: the estimates of this fit read a replicate-weight design, whose "
    "variance takes a Student t reference on the design's degrees of freedom, and no source "
    "gives a band calibrated to a t reference, so the fit reports one-at-a-time intervals only."
)

#: The line a point result summary prints when a repeated fit (``repeats`` above 1) with the
#: default ``simultaneous=None`` skips its band (X150-F3). An explicit ``True`` refuses instead.
NO_REPEATED_BANDS: Final[str] = (
    "No simultaneous bands: the estimates of this fit are medians over repeated sample "
    "splits, and no multiplier band is defined for the median rule, so the fit reports "
    "one-at-a-time intervals only."
)

#: The line a result summary prints when a fit with ``cluster_variance="jackknife"`` and 40 or
#: more clusters skips its default band (X54 part (c)). Below 40 the t reference skips it first.
NO_JACKKNIFE_BANDS: Final[str] = (
    "No simultaneous bands: the estimates of this fit report the delete-one-cluster jackknife "
    "variance, which the influence curves behind a band's multiplier draws do not carry, so "
    "the fit reports one-at-a-time intervals only."
)

#: The line a result summary prints when a learned-rule fit with known regimes skips its
#: default band. It names no roadmap item, as no summary does; the refusal of
#: ``simultaneous_bands()`` called on these estimates names X11 (c2).
NO_KNOWN_REGIME_BANDS: Final[str] = (
    "No simultaneous bands: no source or validation study covers a joint band over the "
    "value of a learned treatment rule and the fixed rules beside it, so the fit reports "
    "one-at-a-time intervals only. simultaneous_bands() refuses these rows and says what "
    "is missing."
)

#: The line a result summary prints when a fit with ``band_scale="logit"`` skips its band
#: because a probability or a difference of probabilities sits on or outside its range.
#: ``{names}`` lists them.
NO_LOGIT_RANGE_BANDS: Final[str] = (
    "No simultaneous bands: band_scale='logit' builds the band of a probability, or of a "
    "difference of two probabilities, on the logit of its position in its range, and "
    "{names} lies on or outside that range, so the fit reports one-at-a-time intervals only. "
    "band_scale='identity' builds the band on the estimates' own scale."
)


#: The summary line of a longitudinal fit whose estimates add the boundary-node supplement.
BOUNDARY_NODE_BAND_NOTE: Final[str] = (
    "{names} add a boundary-node variance that neither the multiplier process nor a row "
    "resample carries, so no simultaneous band covers them."
)

#: The line a result summary prints when a fit skips its band because an estimate of the band's
#: family reads a treatment arm whose observed outcomes in its stratum take a single value
#: (the status ``"constant_arm_cell_plugin"``). ``{names}`` lists them.
NO_CONSTANT_ARM_BANDS: Final[str] = (
    "No simultaneous band is reported: the estimate {names} reads a treatment arm whose "
    "observed outcomes are equal within numerical tolerance, so its standard error leaves that "
    "arm's variance out and no critical value can cover it. A band over the remaining "
    "estimates would be a statement about a different family."
)


#: Whether a labelled status shows an interval (``"shown"``) or withholds it (``"withheld"``).
Interval = Literal["shown", "withheld"]


@dataclass(frozen=True)
class StatusRecord:
    """Every text the package prints for one labelled status.

    Parameters
    ----------
    reason : str
        The sentences that say what the fit reports, what result is missing, and which
        roadmap item reopens it. They open with a capital letter. Every refusal of a withheld
        status ends with them. ``summary()`` prints :attr:`plain_reason` instead.
    assessment_note : str
        The clause the nuisance report and the assessment's nuisance-model item add.
    bootstrap_note : str
        The parenthesis ``summary()`` prints beside a bootstrap percentile range under a
        withheld status. A shown status prints the note of ``"few_cluster_plugin"`` when the fit
        reads fewer clusters than the floor, and none otherwise.
    diagnostic_noun : str
        The noun a coverage-study report uses for the spread it measured.
    reopened_by : str or None
        The roadmap id whose anchor in ``docs/roadmap.md`` holds the reopen route, or ``None``
        when no roadmap item plans one and the record's alternative is the route.
    alternative : str
        The sentence a refusal of an inferential operation at this status ends with: the
        estimator that supplies an interval for the same question, or
        :data:`~cleverly._refusal.NO_ALTERNATIVE`.
    code : RefusalReason
        The reason code of that refusal. A status the theory leaves without inference takes
        :attr:`~cleverly._refusal.RefusalReason.INFERENCE_GAP`. A status that one sample's
        numerical failure sets takes
        :attr:`~cleverly._refusal.RefusalReason.INVALID_DECLARATION`.
    interval : {"shown", "withheld"}, default "withheld"
        ``"shown"`` supplies ``std_error``, ``ci`` and ``pvalue`` from the plug-in curve under
        the experimental label. ``"withheld"`` refuses all three.
    shown_reason : str or None, default None
        For a shown status, the sentences the experimental label adds to say what the interval
        does not cover. Required when ``interval`` is ``"shown"``.
    plain_reason : str
        One or two plain sentences, with no roadmap id, that a result summary prints in its
        note for this status: why the interval is withheld or labelled, and the alternative
        when one exists. Required.

    Raises
    ------
    ValueError
        When a shown record has no ``shown_reason``, or a withheld record has one, or a
        record has no ``plain_reason``.
    """

    reason: str
    assessment_note: str
    bootstrap_note: str
    diagnostic_noun: str
    reopened_by: str | None
    alternative: str
    code: RefusalReason = RefusalReason.INFERENCE_GAP
    interval: Interval = "withheld"
    shown_reason: str | None = None
    plain_reason: str = ""

    def __post_init__(self) -> None:
        if (self.interval == "shown") != (self.shown_reason is not None):
            raise ValueError("a shown status states a shown_reason, and a withheld one states none")
        if not self.plain_reason:
            raise ValueError("a status states its plain_reason, the sentences a summary prints")


#: One record per labelled status. The insertion order is the precedence inside a tier: when a
#: fit meets more than one withheld status, it takes the first one here. When it meets none,
#: it takes the first shown one. :func:`precedent_status` applies that rule. The text of each
#: record is asserted by importing it, so a report and a raise cannot drift apart.
STATUS_RECORDS: Mapping[str, StatusRecord] = MappingProxyType(
    {
        "working_mechanism_plugin": StatusRecord(
            plain_reason=(
                "The collaborative search chose the treatment model, and for a time-to-event "
                "outcome the censoring model, from the data, and no result shows that the "
                "reported spread is a valid standard error after that choice. For an interval, "
                "fit TMLE or DR-TMLE on the same design."
            ),
            reason=(
                "The greedy, ordered, discrete, lasso and learners collaborative paths report "
                "no confidence interval, no p-value and no standard error, and so does "
                "SurvivalCTMLE's greedy selection of its treatment and censoring models. The "
                "reported curve "
                "is the ordinary efficient influence curve at the candidate the search "
                "stopped at, or at the final-step candidate, and no result shows it is this "
                "estimator's influence curve when that "
                "working mechanism is not consistent for the treatment law. The point "
                "estimate and the selection path stand. The plug-in standard error of that "
                "curve remains as a diagnostic under plugin_std_error and plugin_interval. "
                "F18 in docs/roadmap.md reopens this when it supplies the estimator's "
                "influence curve. A discrete fit that declares one candidate, equal to the "
                "full adjustment set, selects nothing and takes the ordinary TMLE status. A "
                "learners fit that declares no candidate does the same."
            ),
            assessment_note=(
                "the reported curve is a working-mechanism diagnostic: no confidence "
                "interval or p-value is available for this path, and F18 in the roadmap is "
                "the condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; the full-refit bootstrap reruns the selection, and no result "
                "validates its coverage for this path"
            ),
            diagnostic_noun="working-mechanism plug-in diagnostic",
            reopened_by="F18",
            alternative="For an interval, fit TMLE or DRTMLE on the same design.",
        ),
        "generated_design_plugin": StatusRecord(
            plain_reason=(
                "The outcome-adaptive collaborative fit builds its treatment model on fitted "
                "outcome predictions, and the reported spread leaves out the uncertainty of that "
                "step (a validation study of the per-arm design found it 8 to 24 percent too "
                "small). For an interval, fit TMLE, or the per-arm design with ParametricOutcome "
                "and ParametricMechanism learners."
            ),
            reason=(
                "This outcome-adaptive collaborative fit, strategy='oat', reports no confidence "
                "interval, no p-value and no standard error. The shared design, "
                "oat_design='shared', fits one treatment mechanism on the outcome predictions of "
                "every arm, and no result covers it. The per-arm design, oat_design='per_arm', "
                "applies the construction of Benkeser, Cai and van der Laan (2020), Theorem 1, "
                "to each arm, inside each baseline stratum, and to the composite indicator of a "
                "missing outcome or treatment. That theorem needs its condition (v) (preprint "
                "Appendix F, the remainder R24), which fails for an estimated outcome "
                "regression, so the reported curve omits a first-order generated-design term. "
                "The registered study ctmle-oat-per-arm measured standard errors 8 to 24 percent "
                "too small in its calibration, primary coverage, estimated-design and band "
                "cells, flat in n, while its oracle-design cells were calibrated. The point "
                "estimate stands. The plug-in standard error of the ordinary curve remains as a "
                "diagnostic under plugin_std_error and plugin_interval. F19 in docs/roadmap.md "
                "tracks the generated-design term of both designs."
            ),
            assessment_note=(
                "the reported curve is a generated-design diagnostic: no confidence interval "
                "or p-value is available for this path, and F19 in the roadmap is the "
                "condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; the full-refit bootstrap reruns the generated design, and no "
                "result validates its coverage for this path"
            ),
            diagnostic_noun="generated-design plug-in diagnostic",
            reopened_by="F19",
            alternative=(
                "For an interval, fit TMLE, or fit the per-arm design with "
                "ParametricOutcome and ParametricMechanism (X58), in sample or cross-fitted. "
                "per_arm_parametric_support(estimator, data) in cleverly.estimators.ctmle "
                "names the first requirement a fit does not meet. That fit admits any number "
                "of arms and observation weights."
            ),
        ),
        "estimated_mechanism_plugin": StatusRecord(
            plain_reason=(
                "Adaptive IPTW with an estimated treatment or missingness model carries a bias of "
                "the same order as that model's error unless conditions hold that no fit can "
                "check, so no valid standard error is available. For an interval, pass the known "
                "treatment probabilities on complete data and fit those estimates on their own, "
                "or fit TMLE or DR-TMLE."
            ),
            reason=(
                "An AdaptiveIPTW fit with an estimated treatment or missingness mechanism "
                "reports no confidence interval, no p-value and no standard error. Van der "
                "Laan (2012, WP302) Theorem 1 then needs "
                "P_0[(Q_0 - Qr_0)(g_0 - g_n)/g_0] = o_P(n^(-1/2)), where g is that mechanism "
                "and Qr_0 is the regression of the outcome on the true g. That term is linear "
                "in g_n - g_0. It vanishes when the outcome regression is a function of the "
                "true g, or when the fitted g is a function of the true one, and no fit can "
                "check either. The point estimate stands. The plug-in standard error of the "
                "Theorem 1 curve remains as a diagnostic under plugin_std_error and "
                "plugin_interval, but it is not valid inference here: when the outcome "
                "regression is not a function of the true g, it can be too wide under a "
                "parametric mechanism, and under a learner whose error is not a function of "
                "the true g the estimate it is centred on can be biased at first order. X36 in "
                "docs/roadmap.md reopens this for a declared parametric mechanism."
            ),
            assessment_note=(
                "the plug-in interval is not valid inference here: the mechanism is estimated, "
                "and the condition of WP302 Theorem 1 cannot be checked; X36 in the roadmap is "
                "the condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; AdaptiveIPTW refuses n_bootstrap=, so no bootstrap range is printed"
            ),
            diagnostic_noun="estimated-mechanism plug-in diagnostic",
            reopened_by="X36",
            alternative=(
                "On complete data, pass the known treatment probabilities "
                "(treatment_probabilities=) and fit those estimates on their own to get an "
                "interval, or fit tmle or drtmle for an interval."
            ),
        ),
        "reduced_regression_plugin": StatusRecord(
            plain_reason=(
                "DR-TMLE fits its extra regressions on the fitted values of an estimated "
                "treatment model. Its estimate of a projection coefficient can then carry a bias "
                "of the same order as that model's error, unless conditions hold that no fit can "
                "check. The point estimate stands. For an interval, pass the known treatment "
                "probabilities, or fit method='tmle' with model=. With replicate weights, the "
                "replicate variance does not remove that term, so no interval is shown either."
            ),
            reason=(
                "A DRTMLE fit of a conditional contrast's projection with an estimated treatment "
                "mechanism reports no confidence interval, no p-value and no standard error. For "
                "each "
                "basis term its remainder holds "
                "P_0[(phi_j (Qbar_0 - Qbar) - E[phi_j (Qbar_0 - Qbar) | g_0]) (g_0 - g_n) / g_0], "
                "which is linear in g_n - g_0 (docs/technical-reference/dr-tmle/theorem.md, 'The "
                "conditioning terms are linear in one error'). It vanishes when the mechanism is "
                "declared known, when g_n keeps the level sets of g_0, when phi_j (Qbar_0 - Qbar) "
                "is a function of g_0, or, with a wrong treatment model, when the error of Qbar_n "
                "is a function of Qbar_0. No fit can check the last three. The scalar DR-TMLE "
                "keeps its interval under a contract that predates the rule of guide/science.md; "
                "theorem.md's route table records both. F5 in docs/roadmap.md reopens this. The "
                "plug-in standard error remains as a diagnostic under plugin_std_error and "
                "plugin_interval."
            ),
            assessment_note=(
                "the plug-in interval is not valid inference here: the treatment mechanism is "
                "estimated, and the conditioning term of the reduced regressions cannot be "
                "checked; F5 in the roadmap is the condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic: the bootstrap resamples the same estimator, so its range rests on "
                "the same remainder"
            ),
            diagnostic_noun="reduced-regression plug-in diagnostic",
            reopened_by="F5",
            alternative=(
                "Pass treatment_probabilities= on complete data, or fit method='tmle' with model=."
            ),
        ),
        "estimated_weight_plugin": StatusRecord(
            plain_reason=(
                "The interval treats the estimated observation weights as fixed, so it leaves out "
                "the uncertainty of estimating them, and cleverly marks it experimental."
            ),
            reason=(
                "A DR-TMLE fit with a guard and weights declared estimated "
                "(weights_estimated=True) reports its interval, p-value and standard error "
                "from the plug-in curve with the weights held fixed, under the experimental "
                "label. The DR-TMLE fit adds reduced-dimension regressions of the weighted law, "
                "and no result read here gives the contribution of the weight estimate to its "
                "curve. X50 in docs/roadmap.md reopens this for DRTMLE: the conditional reading "
                "of the weights does not use efficiency, so it covers the fixed-weight DR-TMLE "
                "curve. A sequential g-computation or IPW fit, and a per-arm outcome-adaptive "
                "C-TMLE fit (strategy='oat', oat_design='per_arm') that "
                "per_arm_parametric_support admits, take this status too with estimated "
                "weights, because each one's stacked estimating-equation curve conditions on "
                "the weights. A StructuralNestedMean fit with estimated weights takes it for the "
                "same reason: its curve treats the weights as known. An AdaptiveIPTW fit with "
                "a known treatment mechanism takes it too, because its curve rests on the "
                "reduced regression of the weighted law and holds the weights fixed."
            ),
            assessment_note=(
                "the reported interval conditions on the weights and is experimental: no "
                "result gives the weight-estimation term, and X50 in the roadmap is the "
                "condition that reopens it for DRTMLE"
            ),
            bootstrap_note=("the bootstrap resamples rows and does not estimate the weights again"),
            diagnostic_noun="fixed-weight plug-in interval",
            reopened_by="X50",
            alternative=(
                "The ordinary TMLE (DRTMLE with guard=(), or TMLE) keeps an interval that "
                "conditions on the weights."
            ),
            interval="shown",
            shown_reason=(
                "The interval conditions on the weights, and no result gives the contribution "
                "of the weight estimate to the curve. X50 in docs/roadmap.md holds the result "
                "that reopens it."
            ),
        ),
        "unseen_history_plugin": StatusRecord(
            plain_reason=(
                "The policy sends people to treatments that nobody in the data who follows it "
                "received after the same earlier treatments. The outcome model alone answers for "
                "them, and its error there could move the estimate by half its standard error or "
                "more. Report an earlier horizon, or choose a policy that the data can follow."
            ),
            reason=(
                "An estimate reports no confidence interval, no p-value and no standard error "
                "when its policy uses treatment histories that no unit following the policy has, "
                "and an error of the outcome model there could move the estimate by half its "
                "standard error or more. The error counted is one standard deviation of the "
                "outcome. The influence curve cannot see it, because it sums over units and these "
                "histories have none. The point estimate stands and depends on the outcome model "
                "in those histories. An inverse probability weighted estimate has no outcome "
                "model and leaves out the part of the policy's population that is in them. The "
                "plug-in standard error remains as a diagnostic under plugin_std_error and "
                "plugin_interval. F46 in docs/roadmap.md reopens this with a bound on the "
                "outcome model's error in a history that no unit has."
            ),
            assessment_note=(
                "the reported curve leaves out treatment histories that the policy uses and no "
                "unit has: no confidence interval or p-value is available where an error of the "
                "outcome model there could move the estimate by half its standard error, and F46 "
                "in the roadmap is the condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; every resample lacks the same treatment histories, so the "
                "bootstrap does not see the outcome model's error there"
            ),
            diagnostic_noun="unseen-history plug-in diagnostic",
            reopened_by="F46",
            alternative=(
                "Report an earlier horizon, choose a policy that gives these histories no "
                "probability, or use a sample that holds them."
            ),
        ),
        "trimmed_ratio_plugin": StatusRecord(
            plain_reason=(
                "Trimming the density ratios (ratio_trim=) leaves a bias of the size of the "
                "error of the outcome regressions, or of the hazard models on a hazard fit, at "
                "every sample size, and no result gives an interval for the trimmed fit. "
                "ratio_trim=None fits the untrimmed estimator, which has one."
            ),
            reason=(
                "A longitudinal fit that trims its per-node density ratios at a declared "
                "quantile (ratio_trim=) reports no confidence interval, no p-value and no "
                "standard error. The trim binds on a fixed share of the ratios at every "
                "sample size, so the remainder keeps a term of the size of the error of the "
                "outcome regressions or, on a hazard fit, the hazard models, and no result read "
                "here gives an interval for the trimmed fit. The point estimate stands. The "
                "plug-in standard error of the efficient influence curve at the trimmed "
                "ratios remains as a diagnostic "
                "under plugin_std_error and plugin_interval; it is the standard error lmtp "
                "reports. F30 in docs/roadmap.md reopens this when a paper supplies that "
                "result."
            ),
            assessment_note=(
                "the reported curve is a trimmed-ratio diagnostic: no confidence interval or "
                "p-value is available for a fit that trims its ratios, and F30 in the roadmap "
                "is the condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; the bootstrap repeats the trim on each resample, and no result "
                "validates its coverage for a trimmed fit"
            ),
            diagnostic_noun="trimmed-ratio plug-in diagnostic",
            reopened_by="F30",
            alternative=(
                "ratio_trim=None fits the untrimmed estimator, whose interval the shipped "
                "evidence covers."
            ),
        ),
        "truncated_cumulative_plugin": StatusRecord(
            plain_reason=(
                "The cumulative bound (g_bounds=) leaves too much out of the estimate or of a "
                "level it reads (bound_ratio below 0.95, with an omission_reach of at least 0.65 "
                "or one that cannot be computed), "
                "or a plan admits weights so large that few rows carry the curve, and no "
                "result gives an interval for that fit. "
                "Lower a bound that clips, or add data. A bound_ratio of 0 can mean that a learner "
                "gave a probability of 0 to what some unit did. A lower bound does not help "
                "there: use a smoother learner, larger leaves or fewer strata."
            ),
            reason=(
                "The cumulative bound can leave too much out of this coefficient, including "
                "retention before a blip visit. A ratio below 0.95 withholds inference "
                "when omission_reach is at least "
                "0.65 or cannot be computed. The point remains available. The plug-in spread and "
                "interval are diagnostics. A function inherits a refusal from a named input. "
                "An LTMLE or SDR plan estimate reports no confidence interval, no p-value and no "
                "standard error in three cases. First, its bound_ratio is below 0.95: the "
                "ratio of its standard error to the error that the same residuals give at the "
                "weights before the cumulative bound (g_bounds=), and its omission_reach is "
                "at least 0.65, or cannot be computed: an upper bound clips, or the plan has a "
                "modified dose, an odds tilt, trimmed ratios or a policy whose retention is "
                "not predicted for each arm. Then the ratio decides alone. "
                "Second, it is a contrast of a "
                "level that is withheld. Third, for plans alone under automatic bounds, "
                "the resolved bound lies below 0.01, "
                "a regimen it reads admits a cumulative probability below 0.01, and a few rows "
                "carry the influence curve (relative SD of the variance above 0.125). A binding "
                "bound leaves the term (1 - g/g_b)(Q* - Q0) on the clipped rows, of the size "
                "of the error of the outcome regressions, and the plug-in curve omits it; "
                "large admitted weights make the plug-in standard error run low. No result "
                "read here gives an interval for either fit. The point estimate stands. The "
                "plug-in standard error of the efficient influence curve at the bounded "
                "mechanism remains as a diagnostic under plugin_std_error and "
                "plugin_interval. F33 in docs/roadmap.md reopens this with a bound-selection "
                "rule that carries interval theory."
            ),
            assessment_note=(
                "the reported curve is a truncated-mechanism diagnostic: no confidence "
                "interval or p-value is available for an estimate that the cumulative bound "
                "leaves too much out of, or whose bound admits weights that a few rows "
                "dominate, and F33 in the roadmap is the condition that reopens it"
            ),
            bootstrap_note=(
                "a sensitivity check; the full-refit bootstrap repairs the variance at the "
                "fixed bound but centres on the truncated parameter, so it does not reopen "
                "the interval"
            ),
            diagnostic_noun="plug-in interval",
            reopened_by="F33",
            alternative=(
                "When the bound clips, lower it (g_bounds='auto' or a smaller lower limit), "
                "unless a raw probability is zero. Check overlap and prediction there. When a few "
                "rows dominate, add data. The opt-in full-refit bootstrap "
                "(n_bootstrap=) is a sensitivity check, not an interval."
            ),
        ),
        "adaptive_baseline_plugin": StatusRecord(
            plain_reason=(
                "This fit reads a regression from a learner other than cleverly.learners.GLM, and "
                "no result makes that learner's error negligible for this estimator, so no valid "
                "standard error is available. For an interval, use GLM models, or fit LTMLE or "
                "SDR; a StructuralNestedMean fit gets one from cross-fitting (n_folds above 1)."
            ),
            reason=(
                "A sequential g-computation or IPW fit reports no confidence interval, no "
                "p-value and no standard error when a regression it reads is fitted by a "
                "learner other than cleverly.learners.GLM. That covers a data-adaptive learner, "
                "and a parametric scikit-learn model whose score the package does not stack. "
                "The estimator solves no efficient influence-curve equation, so its "
                "first-order bias is of the order of the learner's error, and no result read "
                "here makes that bias negligible over several time points. The point estimate "
                "stands. The diagnostic curve remains under plugin_std_error and "
                "plugin_interval: for g-computation it is the efficient influence curve at the "
                "untargeted fits, and for IPW it is the fixed-mechanism curve. A "
                "StructuralNestedMean fit "
                "with n_folds=1 and a learner other than GLM takes this status too, because no "
                "result read here covers in-sample adaptive nuisances in a g-estimating "
                "equation. Cross-fitting, which is the default, gives that estimator its "
                "interval."
            ),
            assessment_note=(
                "the reported curve is a baseline diagnostic: no confidence interval or "
                "p-value is available for a g-computation or IPW fit with a data-adaptive "
                "learner"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of a g-computation or IPW "
                "fit with a data-adaptive learner"
            ),
            diagnostic_noun="baseline plug-in diagnostic",
            reopened_by=None,
            alternative="For an interval, pass GLM models, or fit LTMLE or SDR.",
        ),
        "no_cluster_variance_plugin": StatusRecord(
            plain_reason=(
                f"The estimate reads fewer than {MINIMUM_T_REFERENCE_CLUSTERS} effective "
                "clusters, in the whole fit or in one reported stratum: its clusters with "
                "positive weight mass are too few, or their mass is concentrated in too few of "
                "them. A cluster-robust variance needs at least "
                f"{MINIMUM_T_REFERENCE_CLUSTERS} effective clusters, so no interval is reported."
            ),
            reason=(
                "A clustered estimate reports no confidence interval, no p-value and no "
                f"standard error when it reads fewer than {MINIMUM_T_REFERENCE_CLUSTERS} "
                "effective clusters over the rows, arms and centring mass it reads, in the fit "
                "or in one reported baseline stratum. The effective count is the number of "
                "clusters with positive weight mass at equal cluster masses, and fewer when the "
                "mass is concentrated in some clusters or an arm's rows in few of them "
                "(docs/technical-reference/inference.md, The effective number of clusters). A "
                "Student t reference with K - 2 degrees of freedom needs at least one degree of "
                f"freedom, and below {MINIMUM_T_REFERENCE_CLUSTERS} effective clusters no "
                "independent-cluster argument applies. The point estimate stands. The plug-in "
                "standard error of the reported curve remains as a diagnostic under "
                "plugin_std_error and plugin_interval. F28 in docs/roadmap.md holds estimates "
                f"below {MINIMUM_T_REFERENCE_CLUSTERS} effective clusters."
            ),
            assessment_note=(
                "the reported curve is a no-cluster-variance diagnostic: no confidence "
                "interval or p-value is available for an estimate that reads fewer than "
                f"{MINIMUM_T_REFERENCE_CLUSTERS} effective clusters, and F28 in the roadmap is "
                "the condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of a clustered estimate that "
                f"reads fewer than {MINIMUM_T_REFERENCE_CLUSTERS} effective clusters"
            ),
            diagnostic_noun="no-cluster-variance plug-in diagnostic",
            reopened_by="F28",
            alternative=NO_ALTERNATIVE,
        ),
        "few_deciding_units_plugin": StatusRecord(
            plain_reason=(
                f"Fewer than {MINIMUM_T_REFERENCE_CLUSTERS} clusters (rows, on data without "
                "clusters) decide this estimate, although the fit holds more, or one of them "
                "alone sets a coefficient that it reads, or no row of one treatment group holds a "
                "feature that it reads, or every outcome of such a group is the same, as with no "
                "event, or the rows that decide it, or that could hold over a tenth of its "
                "variance, have one outcome value, or the fit is updated in each validation fold "
                "separately and one fold holds no row of positive weight. The variance of the "
                "estimate cannot be read there, so no interval is reported. "
                "Dropping the feature that rests on them, or merging its levels with others, can "
                "give an estimate that more of the data decide. For a fold without weight, "
                "update the fit on all rows together or drop the rows of weight 0."
            ),
            reason=(
                "A coefficient of a projection, a marginal structural model or a structural "
                "nested mean model, or a function of such coefficients, reports no confidence "
                "interval, no p-value and no standard error when fewer than "
                f"{MINIMUM_T_REFERENCE_CLUSTERS} units decide it. The unit is the cluster, and "
                "the row on data without clusters. The number of units that decide an estimate "
                "is the Bell-McCaffrey degrees of freedom of its variance plus one, read from "
                "each unit's share of the working variance "
                "(cleverly.inference.cluster.deciding_clusters_df). On replicate weights the "
                "unit is the sampling unit, and the degrees of freedom are those of the "
                "replicate variance of the estimate. They are 0 when no replicate deletes the "
                "units that decide it. A coefficient can rest "
                "on the rows of a few units in a fit that holds many, and the units that "
                "do not inform it add nothing to its variance estimate. The interval is withheld "
                "too when more than 1% of the working variance lies where one unit alone sets a "
                "coefficient, such as a level with one row: the residual there is 0 whatever the "
                "outcome is, so its variance cannot be read. It is withheld too when the estimate "
                "reads a cell of the modifiers in which no row received one of the arms, because "
                "no outcome shows how far the fitted mean there is from the truth. A coefficient "
                "of a longitudinal working model that only cells of one outcome value set, such as "
                "cells with no event, is withheld for the same reason: the residuals there are 0. "
                "Under targeting_scheme='fold', every coefficient of a working model is withheld "
                "when a validation fold holds no row of positive weight. The variance check reads "
                "that fold as one it cannot assess, however many rows decide the estimate. "
                "A risk of a score assessment is withheld only when such a cell could move it by "
                "more than 0.25 standard errors. "
                "An estimate of a structural nested mean model is withheld in two more cases. "
                "The first is that the rows whose outcome differs from the most common one "
                "carry less variance than half of an average deciding row. The deciding rows "
                "then have one outcome value, or a few heavy rows of one value carry the "
                "variance. The second is that more than a tenth of the working variance lies "
                "where "
                "only rows of one outcome value read a direction of the model. "
                "An estimate of a projection, a marginal structural model or a score's "
                "calibration is withheld when the rows with the largest loadings on one side of "
                "it share one outcome value, or cells of one outcome value carry it, and more "
                "than a tenth of its variance could lie in such rows. "
                "The point "
                "estimate "
                "stands, and so do the intervals of the fit's other estimates. The plug-in "
                "standard error of the reported curve remains as a diagnostic under "
                "plugin_std_error and plugin_interval. On a structural nested mean model "
                "structural_diagnostics.limiting_cell names the thinnest cell of each node and "
                "the estimates that rest on it. F28 in docs/roadmap.md holds estimates that "
                f"fewer than {MINIMUM_T_REFERENCE_CLUSTERS} units decide."
            ),
            assessment_note=(
                "the reported curve is a diagnostic: no confidence interval or p-value is "
                f"available for an estimate that fewer than {MINIMUM_T_REFERENCE_CLUSTERS} "
                "clusters or rows decide, and F28 in the roadmap is the condition that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of an estimate that fewer than "
                f"{MINIMUM_T_REFERENCE_CLUSTERS} clusters or rows decide"
            ),
            diagnostic_noun="few-deciding-units plug-in diagnostic",
            reopened_by="F28",
            alternative=(
                "Drop the feature that rests on those clusters or rows, or merge its levels or "
                "the treatment levels, so that more of them decide the estimate."
            ),
        ),
        "few_cluster_plugin": StatusRecord(
            plain_reason=(
                f"With {MINIMUM_T_REFERENCE_CLUSTERS} effective clusters up to one below the "
                f"fit's interval floor ({floor_table()}), or with one cluster holding so much "
                "of the weight mass that its variance is seen through one draw, the interval "
                "uses a t distribution with the degrees of freedom in the df column, and no "
                "validation study supports intervals at such a design for this fit, so "
                "cleverly marks it experimental. "
                "A fold-evaluated fit takes the same mark when the clusters outside one "
                "validation fold, which fit that fold's models, number fewer than "
                f"{min(MINIMUM_FOLD_TRAINING_CLUSTERS.values())}."
            ),
            reason=(
                "A clustered fit whose effective number of clusters K "
                "(cleverly.inference.cluster.effective_clusters: Carter, Schnepel and "
                "Steigerwald's G*(0) on the summed squared weights, or the treated arm's "
                "count where assignment varies by cluster) rounds, as floor(K + 0.5), to "
                f"{MINIMUM_T_REFERENCE_CLUSTERS} up to one below its interval floor, in the "
                "fit or in one reported baseline stratum, or in which one cluster holds so "
                "much of the mass that the delete-one-cluster variance's inflation I exceeds "
                f"{DOMINANCE_INFLATION}, reports its interval and p-value on a Student t "
                "reference with max(Kdf - 2, 1) degrees of freedom, Nugent et al. (2024), "
                "Section 2.2's J - 2 carried to the effective count. "
                f"The floors by fit are: {floor_table()}. Each measured fit's floor is the "
                "smallest count from which every count the registered few-cluster-floor-tmle, "
                "few-cluster-floor-stacked or few-cluster-floor-cross-fitted-ltmle study "
                "measures passes; below it a measured count fails or no study measures it. "
                "Every cell of those studies reads one contrast, so the floor holds for that "
                "contrast alone. Every other estimate takes its own floor from "
                "POINT_ESTIMAND_FLOORS or LONGITUDINAL_ESTIMAND_FLOORS, or "
                f"{FEW_CLUSTER_THRESHOLD} when no study sets its floor "
                "(unmeasured_estimand_plugin). "
                "The estimate carries the experimental label. F28 in docs/roadmap.md records "
                "the measured limits below each floor. A fold-evaluated "
                "TMLE whose smallest training complement holds fewer positive-mass clusters "
                "than MINIMUM_FOLD_TRAINING_CLUSTERS at its treatment mechanism ("
                f"{MINIMUM_FOLD_TRAINING_CLUSTERS['estimated']} estimated, "
                f"{MINIMUM_FOLD_TRAINING_CLUSTERS['known']} known) takes the same status: the "
                "registered few-cluster-fold-variance study measures the fold-evaluated "
                "cluster variance from those counts."
            ),
            assessment_note=(
                "the reported interval is experimental: no registered study supports it for "
                f"this fit below its interval floor ({floor_table()}), and F28 in the roadmap "
                "records the measured limits"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap coverage of a clustered fit "
                "with few clusters"
            ),
            diagnostic_noun="few-cluster plug-in interval",
            reopened_by="F28",
            alternative=NO_ALTERNATIVE,
            interval="shown",
            shown_reason=(
                "The interval uses a Student t reference with max(Kdf - 2, 1) degrees of "
                "freedom, and no registered study supports a clustered interval of this fit "
                "below its floor in effective clusters, or with one cluster this dominant "
                f"({floor_table()}), or a fold-evaluated interval whose smallest training "
                "complement holds fewer than MINIMUM_FOLD_TRAINING_CLUSTERS. F28 in "
                "docs/roadmap.md records the measured limits."
            ),
        ),
        "unmeasured_estimand_plugin": StatusRecord(
            plain_reason=(
                "The fewest clusters this estimate's interval needs in this kind of fit are not "
                "known: no validation study sets them, or an earlier study set them and they are "
                f"not verified for this version. So below {FEW_CLUSTER_THRESHOLD} clusters "
                "cleverly marks it "
                "experimental; the estimate's floor reason says why (estimand_floor_reasons). A "
                "study at one cluster count does not set that floor. The interval uses a t "
                "distribution with the degrees of freedom in the df column."
            ),
            reason=(
                "A clustered fit of a measured fit family that reads at least its family's "
                "interval floor in positive-mass clusters, and fewer than "
                f"{FEW_CLUSTER_THRESHOLD}, shows under the experimental label the interval of "
                "every estimate without an interval floor of its own, on the Student t "
                "reference of its effective clusters, at most J - 2 degrees of freedom: an "
                "estimate whose kind has no entry in POINT_ESTIMAND_FLOORS or "
                "LONGITUDINAL_ESTIMAND_FLOORS, whose magnitude or follow share lies outside the "
                "measured range, whose working model or projection lies outside what the study "
                "ran, whose panel lies outside the measured designs, whose floor an earlier study "
                "measured and no run verified for this version, or that was "
                "derived after the fit. A registered study may have measured such an estimate "
                "at one cluster count, which sets no floor. The estimate records its reason, "
                "one of UNMEASURED_REASONS, in estimand_floor_reasons. F28 in docs/roadmap.md "
                "records the studies that set the floors."
            ),
            assessment_note=(
                "the reported interval is experimental: no registered study sets, for this "
                "version, an interval floor for this estimate of the fit below "
                f"{FEW_CLUSTER_THRESHOLD} clusters, and "
                "the estimate records why; F28 in the roadmap records the studies that set the "
                "floors"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap coverage of this estimate at so "
                "few clusters"
            ),
            diagnostic_noun="unmeasured-estimate few-cluster interval",
            reopened_by="F28",
            alternative=NO_ALTERNATIVE,
            interval="shown",
            shown_reason=(
                "The interval uses a Student t reference with at most J - 2 degrees of freedom "
                "for J clusters: the df column of the summary, or in a frame the smaller of "
                "reference_df and leverage_df. No registered study sets an interval floor for "
                f"this estimate below {FEW_CLUSTER_THRESHOLD} clusters, and a study at one "
                "cluster count does not set one; the estimate's floor reason says why. F28 in "
                "docs/roadmap.md records the studies that set the floors."
            ),
        ),
        "few_cluster_estimand_plugin": StatusRecord(
            plain_reason=(
                "No validation study supports this estimate's interval at so few clusters in "
                "this kind of fit: the fit has fewer than the estimate's own floor, so cleverly "
                "marks it experimental. The interval uses a t distribution with the degrees of "
                "freedom in the df column."
            ),
            reason=(
                "A clustered fit of a measured fit family that reads at least its family's "
                "interval floor in positive-mass clusters shows, under the experimental label, "
                "the interval of every measured estimate that reads fewer clusters than the "
                "estimate's own floor, on the Student t reference "
                "of its effective clusters, at most J - 2 degrees of freedom. The floor is "
                "the estimate kind's entry in "
                "POINT_ESTIMAND_FLOORS or LONGITUDINAL_ESTIMAND_FLOORS: the smallest count from "
                "which every count its registered study measured passes "
                "(few-cluster-point-estimands, few-cluster-longitudinal-designs, "
                "few-cluster-longitudinal-msm and the two few-cluster-arm-means studies). A fit "
                "outside "
                f"every floor family takes the default floor of its kind ({floor_table()}). F28 "
                "in docs/roadmap.md records the floors."
            ),
            assessment_note=(
                "the reported interval is experimental: no registered study supports this "
                "estimate of the fit below its own floor (POINT_ESTIMAND_FLOORS or "
                "LONGITUDINAL_ESTIMAND_FLOORS); F28 in the roadmap records the floors"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap coverage of this estimate at so "
                "few clusters"
            ),
            diagnostic_noun="estimate-floor few-cluster interval",
            reopened_by="F28",
            alternative=NO_ALTERNATIVE,
            interval="shown",
            shown_reason=(
                "The interval uses a Student t reference with at most J - 2 degrees of freedom "
                "for J clusters: the df column of the summary, or in a frame the smaller of "
                "reference_df and leverage_df. No registered study supports this estimate's "
                "interval below its own floor (POINT_ESTIMAND_FLOORS or "
                "LONGITUDINAL_ESTIMAND_FLOORS), and the estimate reads fewer clusters. F28 in "
                "docs/roadmap.md records the floors."
            ),
        ),
        "low_dose_support_plugin": StatusRecord(
            plain_reason=(
                "Few rows have a dose near this point of the dose-response curve: the effective "
                "number of rows behind it, or the number of rows in its window, is below the "
                "declared floor, so cleverly marks its interval experimental. No validation "
                "study establishes the coverage of an interval below the default floor of 60."
            ),
            reason=(
                "A smoothed dose-response estimate whose clever covariate has a node Kish "
                "effective size, or a window row count, below the declaration's support_floor "
                "reports its interval with the experimental label. An acceptance study on fresh "
                "seeds accepted the default floor of 60: it measured the intervals at and above "
                "it. Below 60 the registered dose-response study reports coverage only for the "
                "fits that happened to fall there, which does not establish coverage. The "
                "estimate stays in the simultaneous band. X95 in docs/roadmap.md holds the "
                "measurements below the floor."
            ),
            assessment_note=(
                "the reported interval is experimental: the effective number of rows behind "
                "this dose-response point, or the number of rows in its window, is below the "
                "declared floor, and X95 in the roadmap holds the measurements below the "
                "default floor"
            ),
            bootstrap_note="a diagnostic; no result validates it at low dose support",
            diagnostic_noun="low-support dose-response interval",
            reopened_by="X95",
            alternative=NO_ALTERNATIVE,
            interval="shown",
            shown_reason=(
                "The effective number of rows behind this dose-response point, or the number of "
                "rows in its window, is below the declared floor. Below the default floor of "
                "60, the registered dose-response study reports coverage only for the fits that "
                "happened to fall there, which does not establish the coverage of an interval "
                "there. X95 in docs/roadmap.md holds the measurements."
            ),
        ),
        "sparse_arm_plugin": StatusRecord(
            plain_reason=(
                "The inverse-propensity weights behind this estimate rest on few effective rows of "
                "one treatment arm, or mostly on a single row or cluster of it, or the fit has no "
                "count of those rows. No validation study supports its interval there, so cleverly "
                "marks it experimental."
            ),
            reason=(
                "An estimate that reads inverse-propensity weights takes the experimental label "
                "when an arm's variance-share count, the smallest over the arms it reads, is "
                "below ARM_SUPPORT_FLOOR (ARM_SUPPORT_FLOOR_IN_SAMPLE for an in-sample fit, and "
                "ATT_ARM_FLOOR for a cross-fitted ATT or ATC), or when one row or cluster holds "
                "more than half of an arm's variance share. An arm estimate of a "
                "point-treatment TMLE-family fit (an arm mean, a difference, ratio or odds "
                "ratio of arm means, an ATT or an ATC) then reports its leverage-corrected "
                "interval. A jackknife or replicate-weight variance keeps its own value, and an "
                "estimand without a derived correction reports its uncorrected interval. An "
                "estimator that exposes no fitted treatment mechanism to the count takes the "
                "label on every such estimate, without a correction, because the count is not "
                "available. The sparse-arm-support study registered for X151-F5 pins all three "
                "floors. A structural nested mean model reads two counts of its own in place of "
                "the arm's. With a binary outcome or unequal weights it takes the label when "
                "fewer rows decide an estimate than ATT_ARM_FLOOR (FEW_CLUSTER_THRESHOLD in "
                "sample). "
                "With any outcome it takes the label when cells whose outcome never varies hold "
                "from a hundredth to a tenth of the estimate's working variance. The estimate "
                "stays in "
                "the simultaneous band, which takes the label with it. F44 in docs/roadmap.md "
                "holds the measurements below the floor."
            ),
            assessment_note=(
                "the reported interval is experimental: the inverse-propensity weights of an "
                "arm this estimate reads sit on few effective rows, or mostly on one row or "
                "cluster, or no count of those rows is available, and F44 in the roadmap holds "
                "the measurements below the floor"
            ),
            bootstrap_note=(
                "a diagnostic; in the development pilot the bootstrap interval on sparse arms "
                "covered 0.90 to 0.94, short of the 0.95 bar, and no registered result validates "
                "it there"
            ),
            diagnostic_noun="sparse-arm leverage-corrected interval",
            reopened_by="F44",
            alternative=NO_ALTERNATIVE,
            interval="shown",
            shown_reason=(
                "The inverse-propensity weights of an arm this estimate reads sit on few "
                "effective rows, or mostly on one row or cluster, where no registered study "
                "supports the interval. F44 in docs/roadmap.md holds the measurements."
            ),
        ),
        "constant_node_plugin": StatusRecord(
            plain_reason=(
                "The outcome did not vary at a step or within a treatment level this estimate "
                "uses, or the rows a coefficient uses could not be determined. The reported "
                "spread can be too small."
            ),
            reason=(
                "A longitudinal parameter reports no confidence interval, no p-value and no "
                "standard error when a node reads a constant target, "
                "such as a grid node at which no follower of the regimen had the event, and the "
                "fit is outside the reach of the boundary-node supplement. The final outcomes "
                "may all be equal within numerical tolerance, even just among scored followers "
                "who received one treatment level at an earlier or current visit. The mean "
                "then lacks a variance bound. A coefficient also loses its interval "
                "when the rows it reads cannot be resolved. "
                "On an eligible binary LTMLE iterated-mean or "
                "hazard fit whose estimate lies inside its bounds, the interval instead bounds the "
                "error the node can hide, at the exact one-sided binomial bound of its hazard. The "
                "fits outside that reach keep this status, because no construction here bounds "
                "their node variance: SDR reads a doubly robust transform of every later node; "
                "IPSI adds a mechanism term at each tilt node; IPW and g-formula baselines fit no "
                "targeted node regression; a fit with repeated fold draws takes a median over "
                "draws whose constant nodes differ; variance='policy_weighted' reports a maximum "
                "of two variances that no rule here combines with a node bound; the "
                "drift-corrected and separable-effects survival fits, a fold-average plan and an "
                "isotonic projection change the node's term of the curve; a collaborative survival "
                "fit and a learned rule choose the node's coefficient along the fit, which no "
                "bound here covers; a hazard fit with covariates measured after baseline adds "
                "the residual of a regression of the future at each node; and a continuous "
                "outcome's node has no binomial bound. The fit's warning names which. A "
                "contrast or restricted mean inherits the loss unless a direct risk difference "
                "accounts for all variance hidden within a varying node. The band leaves "
                "that difference out too. The plug-in standard error"
                " remains as a diagnostic under plugin_std_error and "
                "plugin_interval. F31 in docs/roadmap.md holds these kinds and the rare-event "
                "regime in which the node hazard shrinks with n."
            ),
            assessment_note=(
                "the reported curve is a constant-node diagnostic: no confidence interval or "
                "p-value is available for a parameter whose recursion read a constant node "
                "regression on a fit outside the boundary-node supplement's reach, and F31 in "
                "the roadmap holds those fits"
            ),
            bootstrap_note=(
                "a diagnostic; a row resample keeps the node's one value, so the bootstrap "
                "spread leaves out the node's variance"
            ),
            diagnostic_noun="constant-node plug-in diagnostic",
            reopened_by="F31",
            alternative=NO_ALTERNATIVE,
        ),
        "stack_failure_plugin": StatusRecord(
            plain_reason=(
                "The stacked estimating equation of an arm this estimate reads failed on this "
                "sample, and the fit's warning says why, so no standard error is available."
            ),
            reason=(
                "A per-arm outcome-adaptive C-TMLE fit with parametric learners "
                "(ParametricOutcome and ParametricMechanism) reports no confidence interval, "
                "no p-value and no standard error for an estimate that reads an arm whose "
                "stacked estimating equation failed on this sample. The stack fails when the "
                "fluctuation did not converge, when a diagonal block of its Jacobian is "
                "numerically singular, or when the targeted predictions cannot be recomputed "
                "from the fluctuation coefficient because the solver path met the outer "
                "re-shrink. The fit's warning names the failed condition. The point estimate "
                "stands. The plug-in standard error of the shipped curve remains as a "
                "diagnostic under plugin_std_error and plugin_interval, and it omits the "
                "generated-design term. X58 in docs/roadmap.md holds this status."
            ),
            assessment_note=(
                "the reported curve is a stacked-equation failure diagnostic: no confidence "
                "interval or p-value is available for an estimate whose arm stack failed on "
                "this sample, and X58 in the roadmap holds this status"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap coverage of the per-arm "
                "outcome-adaptive fit"
            ),
            diagnostic_noun="stack-failure plug-in diagnostic",
            reopened_by="X58",
            alternative=NO_ALTERNATIVE,
            code=RefusalReason.INVALID_DECLARATION,
        ),
        "jackknife_refit_plugin": StatusRecord(
            plain_reason=(
                "The cluster jackknife refits the analysis once with each cluster left out, and "
                "at least one of those refits failed or gave no interval for this estimate, so "
                "no jackknife standard error is available."
            ),
            reason=(
                "A fit with cluster_variance='jackknife' reports no confidence interval, no "
                "p-value and no standard error for an estimate whose leave-one-cluster-out "
                "refit raised an error or withheld that estimate's interval on at least one "
                "cluster, because the jackknife variance needs every refit. The fit's warning "
                "and the estimate's jackknife record (failed_refits, failures) name each "
                "cluster and what happened. The point estimate stands. The plug-in standard "
                "error of the influence curve remains as a diagnostic under plugin_std_error "
                "and plugin_interval. F28 in docs/roadmap.md holds the finite-sample limits of "
                "clustered intervals."
            ),
            assessment_note=(
                "the reported curve is a jackknife-refit diagnostic: no confidence interval or "
                "p-value is available for an estimate whose leave-one-cluster-out refit failed, "
                "and F28 in the roadmap holds the finite-sample limits of clustered intervals"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of a fit whose jackknife "
                "refit failed"
            ),
            diagnostic_noun="jackknife-refit plug-in diagnostic",
            reopened_by="F28",
            alternative=(
                "Fit with the default cluster_variance='influence_curve', or collect more "
                "clusters so that no leave-one-cluster-out sample loses an arm or a level."
            ),
            code=RefusalReason.INFERENCE_GAP,
        ),
        "replicate_refit_plugin": StatusRecord(
            plain_reason=(
                "A refit under one of the replicate weight columns raised or withheld this "
                "estimate, so its refitted replicate variance is undefined. The point estimate "
                "stands."
            ),
            reason=(
                "A fit with replicate_variance='refit' reports no confidence interval, no "
                "p-value and no standard error for an estimate whose refit under a replicate "
                "weight column raised an error or withheld that estimate's interval, because "
                "the refitted replicate variance needs every replicate, and dropping one would "
                "break the balance of BRR and Fay and the one-deletion-per-PSU structure of "
                "the jackknife. The estimate's replicate record (failed_replicates, failures) "
                "names each column and what happened. The point estimate stands. The "
                "linearized replicate variance remains as a diagnostic under plugin_std_error "
                "and plugin_interval. F28 in docs/roadmap.md holds refit variances."
            ),
            assessment_note=(
                "the reported curve is a replicate-refit diagnostic: no confidence interval or "
                "p-value is available for an estimate whose refit under a replicate weight "
                "column failed, and F28 in the roadmap holds refit variances"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of a fit whose replicate "
                "refit failed"
            ),
            diagnostic_noun="replicate-refit plug-in diagnostic",
            reopened_by="F28",
            alternative=(
                "Fit with the default replicate_variance='linearized', which needs no refit."
            ),
            code=RefusalReason.INFERENCE_GAP,
        ),
        "replicate_refit_floor_plugin": StatusRecord(
            plain_reason=(
                "This refitted replicate variance rests on fewer degrees of freedom than the "
                "smallest df the replicate-weight-tmle study measured, and at that size the "
                "delete-one-PSU refit is the jackknife the registered few-cluster-floor-tmle "
                "study refuses. The point estimate stands."
            ),
            reason=(
                "A point TMLE fit with replicate_variance='refit' reports no confidence "
                "interval, no p-value and no standard error for an estimate whose design "
                "degrees of freedom are below the smallest df the replicate-weight-tmle study "
                "measured (cleverly._inference_status.REPLICATE_DF_FLOOR), because below "
                "it the refit of JK1 deletions is the delete-one-cluster jackknife that "
                "few-cluster-floor-tmle finds not non-inferior at 6 clusters. The point "
                "estimate stands. The linearized replicate variance remains as a diagnostic "
                "under plugin_std_error and plugin_interval. F28 in docs/roadmap.md holds "
                "refit variances."
            ),
            assessment_note=(
                "the reported curve is a replicate-refit diagnostic below the measured df "
                "floor: no confidence interval or p-value is available, and F28 in the roadmap "
                "holds refit variances"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of a refit below the df floor"
            ),
            diagnostic_noun="replicate-refit floor diagnostic",
            reopened_by="F28",
            alternative=(
                "Fit with the default replicate_variance='linearized', or a design with more "
                "degrees of freedom."
            ),
            code=RefusalReason.INFERENCE_GAP,
        ),
        "concentrated_psu_plugin": StatusRecord(
            plain_reason=(
                "The replicate design's PSUs hold unequal weight mass, and the PSUs that carry "
                "this estimate amount to fewer effective PSUs than the default interval floor "
                "of the fit's kind, so cleverly marks the interval experimental. The interval "
                "keeps the replicate variance and the design's degrees of freedom."
            ),
            reason=(
                "A replicate-weight fit keeps R survey's replicate variance and design degrees "
                "of freedom, and labels an estimate experimental when the PSU groups holding "
                "its non-zero curve rows differ in weight mass and their effective number "
                "(cleverly.inference.cluster.effective_clusters, rounded as floor(K + 0.5)) is "
                "below the default floor of the fit's kind "
                f"({DEFAULT_POINT_INTERVAL_CLUSTERS} for a point fit, "
                f"{DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS} for a longitudinal one). No "
                "replicate study measured a floor on concentrated PSU mass, and equal-mass "
                "designs never take the label. F28 in docs/roadmap.md records the measured "
                "limits."
            ),
            assessment_note=(
                "the reported interval is experimental: the PSUs that carry it hold "
                "concentrated weight mass, and no replicate study measured such a design (F28 "
                "in the roadmap)"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of a replicate design with "
                "concentrated PSU mass"
            ),
            diagnostic_noun="concentrated-PSU replicate interval",
            reopened_by="F28",
            alternative=NO_ALTERNATIVE,
            interval="shown",
            shown_reason=(
                "The PSUs that carry the estimate hold concentrated weight mass, fewer "
                "effective PSUs than the default interval floor of the fit's kind, and no "
                "replicate study measured such a design. F28 in docs/roadmap.md records the "
                "measured limits."
            ),
        ),
        "constant_arm_cell_plugin": StatusRecord(
            plain_reason=(
                "One treatment group in this estimate's subgroup shows a single outcome value "
                "(for example, the same cost), so we cannot infer that group's spread and "
                "no standard error or interval can be estimated. More data in that group, or a "
                "coarser question, is needed."
            ),
            reason=(
                "An estimate reports no confidence interval, no p-value and no standard error "
                "when a treatment arm it reads holds a single observed outcome value within its "
                "stratum (equal within numerical tolerance), for example a fixed cost. "
                "The arm's term of the influence curve is then "
                "close to zero although the true outcome variance there can be positive, so the "
                "plug-in standard error leaves that arm's variance out, and no "
                "degrees-of-freedom rule can detect it. On the registered boundary law such "
                "intervals covered in none of 191 samples. A mean under a regime, a learned "
                "rule, a tilt or a policy of a discrete treatment checks each arm on the rows "
                "where its density or ratio is nonzero. The observed course reads none. "
                "A working-model or projection "
                "coefficient reads every arm, and on a model saturated over its "
                "arm-by-modifier cells also each cell it is a function of; a pooled model's "
                "coefficient is checked on the whole rows only. A contrast or ratio that reads "
                "such an estimate takes this status too unless a direct risk difference "
                "accounts for all variance hidden within a varying arm. The fit reports "
                "no simultaneous band. The plug-in standard error remains as a diagnostic under "
                "plugin_std_error. F41 in docs/roadmap.md holds the route that reopens it."
            ),
            assessment_note=(
                "the reported spread is a constant-cell diagnostic: an arm the estimate reads "
                "shows one outcome value, so the spread leaves that arm's variance out, and F41 "
                "in the roadmap holds the route that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; a resample has the same constant cell, so the bootstrap spread "
                "leaves the same variance out"
            ),
            diagnostic_noun="constant-cell plug-in diagnostic",
            reopened_by="F41",
            alternative=(
                "If the control cost is fixed by design, subtract it from both limits of the "
                "treated mean's interval, if available, for the average effect. With complete "
                "outcomes and equal weights the treated part of ATT is then the sample mean "
                "among the treated. A constant observed in the sample alone does not suffice."
            ),
        ),
        "separated_score_plugin": StatusRecord(
            plain_reason=(
                "The outcomes of the followers lie at a limit that a declared bound excludes, "
                "or the treatment groups or working model separate the outcomes, "
                "as when a combination of groups shows "
                "no events. No standard error or interval can be estimated. More data in that "
                "combination, or a coarser question, is needed."
            ),
            reason=(
                "An estimate reports no confidence interval, no p-value and no standard error "
                "when the outcomes of the followers lie at a limit that a declared bound excludes, "
                "or when its own column of the targeting score has no finite solution, although "
                "no treatment arm it reads holds a single outcome value (that case is "
                "constant_arm_cell_plugin). The fitted probabilities of some rows then run to 0 "
                "or 1, so the residuals of those rows are close to zero and the plug-in standard "
                "error leaves their variance out. The check reads the existence of a solution "
                "and not the size of the score, because the score itself goes to zero on the way "
                "to the boundary. The plug-in standard error remains as a diagnostic under "
                "plugin_std_error. F41 in docs/roadmap.md holds the route that reopens it."
            ),
            assessment_note=(
                "the reported spread is a separation diagnostic: the targeting step has no "
                "finite solution, so the spread leaves the variance of some rows out, and F41 in "
                "the roadmap holds the route that reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; most resamples have the same separation, so the bootstrap spread "
                "leaves the same variance out"
            ),
            diagnostic_noun="separated-score plug-in diagnostic",
            reopened_by="F41",
            alternative=NO_ALTERNATIVE,
        ),
        "out_of_range_plugin": StatusRecord(
            plain_reason=(
                "This estimate sits at the edge of the possible range (for example exactly 0% or "
                "100%), where cleverly cannot form an interval that stays inside the range."
            ),
            reason=(
                "An estimate of a mean or a difference of a yes/no outcome reports no confidence "
                "interval, no p-value and no standard error when its value lies on or outside "
                "the range the parameter can take. There the logit interval of an unclustered "
                "mean is undefined, and an interval on the outcome's own scale, which a "
                "difference or a clustered estimate takes, would reach past the range. A "
                "contrast or ratio that reads such an estimate takes this status too. The plug-in "
                "standard error remains as a diagnostic under plugin_std_error. F41 "
                "in docs/roadmap.md holds the route that reopens it."
            ),
            assessment_note=(
                "the reported spread is an out-of-range diagnostic: the estimate lies on or "
                "outside the parameter's range, and F41 in the roadmap holds the route that "
                "reopens it"
            ),
            bootstrap_note=(
                "a diagnostic; the bootstrap does not repair an estimate on the edge of its range"
            ),
            diagnostic_noun="out-of-range plug-in diagnostic",
            reopened_by="F41",
            alternative=NO_ALTERNATIVE,
        ),
        "riesz_fixed_dictionary_plugin": StatusRecord(
            plain_reason=(
                "The functions used to learn the weights may fail to approximate them. "
                "A declared sieve stops at its basis limits. The point estimate remains "
                "available with only diagnostic measures of uncertainty."
            ),
            reason=(
                "The dictionary may fail to approximate the required weights. A declared sieve "
                "stops at its basis limits, even when its size rule keeps growing. The point "
                "estimate remains available. Use plugin_std_error and plugin_interval only as "
                "diagnostics. The fit reports no confidence interval, no p-value and no standard "
                "error. "
                "With a fixed span, the minimum-distance fit targets the projection of the "
                "representer onto that span. Projection error can leave a remainder linear in "
                "the outcome regression error (Chernozhukov, Newey and Singh 2022, Assumption 1). "
                "R2 in docs/roadmap.md holds this status."
            ),
            assessment_note=(
                "the dictionary may fail to approximate the required weights. A declared sieve "
                "stops at its basis limits. The reported curve is diagnostic only and R2 in "
                "the roadmap holds this status"
            ),
            bootstrap_note=(
                "a diagnostic; the Riesz engine refuses n_bootstrap=, so no bootstrap range is "
                "printed"
            ),
            diagnostic_noun="fixed-dictionary plug-in diagnostic",
            reopened_by="R2",
            alternative=(
                "Use the default dictionary, DirectRiesz(), or representer=AnalyticRepresenter()."
            ),
        ),
        "riesz_score_unsolved": StatusRecord(
            plain_reason=(
                "The targeting step, or the fit of the weights, did not solve the equation of "
                "one stage on this sample, and the fit's warning names the stage, so no valid "
                "standard error is available."
            ),
            reason=(
                "A Riesz-representer TMLE fit whose fluctuation stopped before solving a "
                "stage's score equation, or whose direct representer's minimum-distance "
                "solve at the chosen penalty reached its sweep limit, reports no confidence "
                "interval, no p-value and no standard error. The stored influence curve then "
                "has a nonzero mean, or reads "
                "a representer that is not the minimizer the rate theorem reads, so the "
                "curve's spread does not describe it. The fit's warning and "
                "score_equations() name the stage and the solver's failure. The point estimate "
                "stands. The plug-in standard error of the targeted curve remains as a "
                "diagnostic under plugin_std_error and plugin_interval. R2 in docs/roadmap.md "
                "holds this status."
            ),
            assessment_note=(
                "the reported curve is an unsolved-score diagnostic: no confidence interval or "
                "p-value is available for a fit whose stage score equation was not solved, and "
                "R2 in the roadmap holds this status"
            ),
            bootstrap_note=(
                "a diagnostic; the Riesz engine refuses n_bootstrap=, so no bootstrap range is "
                "printed"
            ),
            diagnostic_noun="unsolved-score plug-in diagnostic",
            reopened_by="R2",
            alternative=NO_ALTERNATIVE,
            code=RefusalReason.INVALID_DECLARATION,
        ),
        "working_model_projection": StatusRecord(
            plain_reason=(
                "The interval is valid for the effect within the model the fit selected. It is "
                "valid for the trial effect itself only if that model is rich enough to describe "
                "how the external data differ from the trial, which the data cannot confirm."
            ),
            reason=(
                "An adaptive TMLE fit of a trial with external data (method='atmle') reports "
                "its interval, p-value and standard error from the influence curve of the "
                "working-model projection, under the experimental label. The interval covers "
                "the working-model projection of the trial effect. It covers the trial effect "
                "itself only when the selected working model approximates the true "
                "conditional effect and bias well enough (the oracle-approximation condition "
                "of arXiv:2405.07186v2, Theorem 1), and no data check can confirm that. F40 "
                "in docs/roadmap.md holds the testable condition that would reopen it."
            ),
            assessment_note=(
                "the reported interval covers the working-model projection of the trial "
                "effect, and covers the effect itself only under the oracle-approximation "
                "condition, which no data check confirms; F40 in the roadmap holds a testable "
                "form of that condition"
            ),
            bootstrap_note=(
                "a diagnostic; no result validates the bootstrap of an adaptive working-model fit"
            ),
            diagnostic_noun="working-model projection interval",
            reopened_by="F40",
            alternative=(
                "For an interval for the trial effect that needs no working model, fit TMLE on "
                "the trial rows alone with PointTreatment."
            ),
            interval="shown",
            shown_reason=(
                "The interval covers the working-model projection of the trial effect. It "
                "covers the trial effect itself only when the selected working model "
                "approximates the true conditional effect and bias well enough (the "
                "oracle-approximation condition of arXiv:2405.07186v2, Theorem 1), and no data "
                "check can confirm that. F40 in docs/roadmap.md holds the testable condition "
                "that would reopen it."
            ),
        ),
    }
)


#: The status of a longitudinal estimate whose policy uses treatment histories that no unit has,
#: where an error of the outcome model there could move it by half its standard error or more
#: (:mod:`cleverly.inference.unseen_history`). A parameter status.
UNSEEN_HISTORY_STATUS: Final = "unseen_history_plugin"
#: The status of a longitudinal fit whose ``ratio_trim=`` moved a positive per-node ratio.
#: The estimator stamps it by name, so the name lives here once.
TRIMMED_RATIO_STATUS: Final = "trimmed_ratio_plugin"
#: The status of an LTMLE or SDR estimate that the cumulative bound leaves too much out of
#: (:func:`~cleverly.inference.influence.bound_hides`), or whose sub-0.01 "auto" bound admits
#: weights that a few rows dominate. A parameter status, which the estimator stamps by name.
TRUNCATED_CUMULATIVE_STATUS: Final = "truncated_cumulative_plugin"
#: The status of a sequential g-computation or IPW fit that reads a regression fitted by a
#: learner other than :class:`~cleverly.learners.GLM`.
ADAPTIVE_BASELINE_STATUS: Final = "adaptive_baseline_plugin"
#: What the experimental label of :data:`SPARSE_ARM_STATUS` says in place of the record's
#: ``shown_reason`` when the fit exposes no arm count: nothing was measured to be sparse, and no
#: correction was applied. A reader of ``support.reason`` recognizes the case by this text.
ARM_COUNT_UNAVAILABLE_REASON: Final[str] = (
    "This fit has no count of the effective rows behind its inverse-propensity weights, so the "
    "arm support floor cannot be checked and the variance carries no leverage correction. F44 in "
    "docs/roadmap.md holds the measurements by count."
)

#: What the experimental label of :data:`SPARSE_ARM_STATUS` says when few rows decide a
#: coefficient of a projection or a working model, whatever its arms hold. A reader of
#: ``support.reason`` recognizes the case by this text.
SPARSE_ROWS_REASON: Final[str] = (
    "Few rows decide this estimate. Its interval carries the leverage correction of those rows "
    "and reads a t distribution on their number. Registered studies checked it on a few "
    "laws at most. F44 in docs/roadmap.md holds the open question."
)

#: What the experimental label of :data:`SPARSE_ARM_STATUS` says when a part of the variance of an
#: estimate comes from cells whose outcome never varies. Such an estimate can rest on thousands of
#: rows. A reader of ``support.reason`` recognizes the case by this text.
CONSTANT_OUTCOME_REASON: Final[str] = (
    "Up to a tenth of the variance of this estimate comes from cells of the data whose "
    "outcome never varies, such as cells with no event. The data cannot show the variance there, "
    "so the interval can be slightly too short. It can be far too short when such a cell could "
    "have had a value far from all the others, such as one very large cost. No registered study "
    "supports it. F44 in docs/roadmap.md holds the open question."
)

#: What the count of a :data:`SPARSE_ARM_STATUS` estimate counts when it is the value of one
#: treatment rule: the rows that follow the rule, in whichever arm. A reader of
#: ``support.reason`` recognizes the case by this text.
COUNTED_RULE_ROWS: Final[str] = "rows that follow the rule"

#: The status of an inverse-propensity arm estimate whose arm count is below
#: :data:`ARM_SUPPORT_FLOOR`. The estimator stamps it by name, so the name lives here once.
SPARSE_ARM_STATUS: Final = "sparse_arm_plugin"
#: The status of every adaptive TMLE estimate of a trial with external data.
WORKING_MODEL_STATUS: Final = "working_model_projection"

#: The status of a longitudinal parameter whose recursion read a node regression as a
#: constant 0 or 1. The estimator stamps it by name, so the name lives here once.
CONSTANT_NODE_STATUS: Final = "constant_node_plugin"

#: The fits whose constant node keeps :data:`CONSTANT_NODE_STATUS` rather than taking the
#: boundary-node supplement (X54 part (i)), by key: what the fit is, and why no construction
#: here bounds its node variance. The fit's warning reads this table.
BOUNDARY_NODE_OUT_OF_REACH: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        "level": (
            "a treatment level within a varying node",
            "the mean lacks a bound for people with unlike risks",
        ),
        "sdr": (
            "a sequentially doubly robust (SDR) fit",
            "its curve reads a doubly robust transform of every later node",
        ),
        "ipsi": ("an IPSI fit", "its curve adds a mechanism term at each tilt node"),
        "ipw": ("an IPW baseline", "it fits no targeted node regression"),
        "gcomp": ("a g-computation baseline", "it fits no targeted node regression"),
        "parametric_gformula": (
            "a parametric g-formula baseline",
            "it fits no targeted node regression",
        ),
        "repeats": (
            "a fit with repeated fold draws",
            "it takes a median over draws whose constant nodes differ",
        ),
        "policy_weighted": (
            "a fit with variance='policy_weighted'",
            "it reports a maximum of two variances, and no rule here combines a node bound "
            "with that maximum",
        ),
        "drift": (
            "a drift-corrected survival TMLE",
            "its curve subtracts residual-regression terms at each node",
        ),
        "collaborative": (
            "a collaborative survival TMLE",
            "its mechanism is selected along the fit, so the node's coefficient in the curve "
            "is chosen by data the curve does not account for, and no bound here covers that "
            "choice",
        ),
        "separable": (
            "a separable-effects fit",
            "its curve weights each cause's residual by a different clever covariate",
        ),
        "learned_rule": (
            "a learned-rule fit",
            "its regimen is learned on the folds, so which rows follow it, and with them the "
            "node's coefficient in the curve, are chosen by data the curve does not account for",
        ),
        "fold_average": (
            "a fold-average plan",
            "its curve averages fold-specific fluctuations, not one node residual",
        ),
        "isotonic": (
            "an isotonic projection",
            "a projected level pools the fits of several horizons, whose node loadings the "
            "projection does not carry",
        ),
        "continuous": (
            "a fit of a continuous outcome",
            "a run of one value of a bounded continuous outcome has no binomial bound",
        ),
        "hazard_later_covariates": (
            "a hazard fit with covariates measured after baseline",
            "its curve adds at each node the residual of the regression of the future on the "
            "node's covariates, a continuous target that no binomial bound covers",
        ),
    }
)

#: The status of an estimate of a measured fit family other than its measured contrast, when the
#: fit reads at least the family's floor but fewer than the estimate's own floor: the default
#: floor of its kind (:data:`POINT_ESTIMAND_FLOORS`, :data:`LONGITUDINAL_ESTIMAND_FLOORS`). A
#: parameter status, the one that shows its interval
#: (:func:`~cleverly.inference.cluster.unmeasured_estimand_status`).
FEW_CLUSTER_ESTIMAND_STATUS: Final[InferenceStatus] = "few_cluster_estimand_plugin"

#: The status of an estimate of a measured fit family that no study gives a floor below
#: :data:`FEW_CLUSTER_THRESHOLD` clusters: its key has no floor-table entry, a magnitude lies
#: outside its measured range, or it was derived after the fit. A parameter status that shows
#: its interval, with the estimate's reason (:data:`UNMEASURED_REASONS`) on the estimate.
UNMEASURED_ESTIMAND_STATUS: Final[InferenceStatus] = "unmeasured_estimand_plugin"

#: The status of an estimate of a clustered :class:`~cleverly.longitudinal.StructuralNestedMean`
#: fit that fewer than :data:`MINIMUM_T_REFERENCE_CLUSTERS` clusters decide
#: (:func:`~cleverly.inference.cluster.deciding_clusters_df`), whatever the fit's own count is. A
#: parameter status: the other estimates of the fit keep their intervals.
FEW_DECIDING_UNITS_STATUS: Final[InferenceStatus] = "few_deciding_units_plugin"

#: The parameter statuses of an estimate below its own floor rather than its fit's: a measured
#: estimate below its kind's entry, or one no study gives a floor below 40 clusters. A reader that
#: treats one treats the other the same way (X54 (l) plan test 9).
ESTIMAND_FLOOR_STATUSES: Final[frozenset[str]] = frozenset(
    {FEW_CLUSTER_ESTIMAND_STATUS, UNMEASURED_ESTIMAND_STATUS}
)

#: The statuses one parameter takes beside the status of its fit. Every other status holds
#: for the whole fit. :data:`CONSTANT_NODE_STATUS` marks a longitudinal parameter whose
#: recursion read a constant node regression, :data:`UNSEEN_HISTORY_STATUS` one whose policy
#: uses treatment histories that no unit has, and :data:`TRUNCATED_CUMULATIVE_STATUS` one
#: that a cumulative bound leaves too much out of; the other parameters of that fit keep their
#: status. A derived estimate that reads such a parameter takes it too. A reader therefore
#: asks each estimate's ``supplies_inference``, and never the fit's status alone.
PARAMETER_STATUSES: Final[frozenset[str]] = frozenset(
    {
        CONSTANT_NODE_STATUS,
        UNSEEN_HISTORY_STATUS,
        TRUNCATED_CUMULATIVE_STATUS,
        FEW_CLUSTER_ESTIMAND_STATUS,
        UNMEASURED_ESTIMAND_STATUS,
        FEW_DECIDING_UNITS_STATUS,
        "stack_failure_plugin",
        "jackknife_refit_plugin",
        "replicate_refit_plugin",
        "replicate_refit_floor_plugin",
        "concentrated_psu_plugin",
        "constant_arm_cell_plugin",
        "separated_score_plugin",
        "out_of_range_plugin",
        SPARSE_ARM_STATUS,
    }
)

#: The status of a bounded mean whose estimate reads a treatment arm that holds a single
#: observed outcome value in its stratum, and of every contrast that reads one. A parameter
#: status, set by the estimate's builder (:func:`~cleverly.inference.influence.bounded_status`).
CONSTANT_ARM_CELL_STATUS: Final = "constant_arm_cell_plugin"

#: The status of an estimate whose own score column has no finite solution in the targeting
#: step (:func:`~cleverly.fluctuation._score.separated_columns`). A constant arm cell comes first.
SEPARATED_SCORE_STATUS: Final = "separated_score_plugin"

#: The status of an estimate with ``bounds`` whose value lies on or outside them, and of every
#: contrast that reads one. A parameter status, set where the bounds are attached.
OUT_OF_RANGE_STATUS: Final = "out_of_range_plugin"

#: The parameter statuses whose plug-in interval and p-value are not reported even as
#: diagnostics: ``plugin_interval`` is ``(nan, nan)`` and the plug-in p-value is ``nan``. A
#: constant cell's or a separated fit's plug-in standard error is near zero, so its interval
#: and test would read as a near-certain statement, and an estimate on its bound has no
#: range-logit interval.
UNREPORTED_INTERVAL_STATUSES: Final[frozenset[str]] = frozenset(
    {CONSTANT_ARM_CELL_STATUS, SEPARATED_SCORE_STATUS, OUT_OF_RANGE_STATUS}
)


#: The status of an estimate of a per-arm outcome-adaptive fit whose arm stack failed on
#: one sample (:mod:`cleverly.estimators._oat_stack`). A parameter status, like
#: :data:`CONSTANT_NODE_STATUS`.
STACK_FAILURE_STATUS: Final = "stack_failure_plugin"

#: The status of an estimate of a ``cluster_variance="jackknife"`` fit whose
#: leave-one-cluster-out refit raised or withheld it (:mod:`cleverly.inference.cluster_jackknife`).
#: A parameter status.
JACKKNIFE_REFIT_STATUS: Final = "jackknife_refit_plugin"

#: The status of an estimate of a ``replicate_variance="refit"`` fit whose refit under a
#: replicate weight column raised or withheld it (:mod:`cleverly.inference.replicate`). A
#: parameter status.
REPLICATE_REFIT_STATUS: Final = "replicate_refit_plugin"

#: The status of a ``replicate_variance="refit"`` estimate of a point ``TMLE`` whose design df
#: is below :data:`REPLICATE_DF_FLOOR`, the backstop of the preflight floor. A parameter status.
REPLICATE_REFIT_FLOOR_STATUS: Final = "replicate_refit_floor_plugin"

#: The fewest design degrees of freedom at which a replicate fit reads the ``"replicate"``
#: support tier, and below which ``replicate_variance="refit"`` on an in-sample ``TMLE`` is
#: refused. It is the smallest df the ``replicate-weight-tmle`` study measured (15); its df-15
#: cells passed, so its declared reading kept 15 rather than 31. Below it, the refit of JK1
#: deletions is the delete-one-cluster jackknife that
#: ``few-cluster-floor-tmle`` refuses for an in-sample ``TMLE``.
REPLICATE_DF_FLOOR: Final[int] = 15


def supplies_inference(status: str) -> bool:
    """Whether the package supplies an interval at an inference status.

    The one test a consumer applies before it reads ``std_error``, ``ci`` or ``pvalue``. An
    estimate, a fit, a frame and a report each ask it of the status they hold. It is ``True``
    for ``"influence_curve"`` and for a labelled status whose record shows its interval. Any
    other string fails closed at :func:`status_record` rather than reporting an interval.

    Parameters
    ----------
    status : str
        A declared :data:`InferenceStatus`.

    Returns
    -------
    bool
        ``True`` when ``std_error``, ``ci`` and ``pvalue`` answer. ``False`` for every
        status that withholds its interval.

    Raises
    ------
    KeyError
        When ``status`` is neither ``"influence_curve"`` nor a key of :data:`STATUS_RECORDS`.
    """
    if status == "influence_curve":
        return True
    return STATUS_RECORDS[status].interval == "shown"


def display_status(status: str) -> str:
    """Return the public interval status, preserving each reason for withholding.

    Parameters
    ----------
    status : str
        Internal inference status of an estimate.

    Returns
    -------
    str
        The ordinary status for a shown interval, otherwise its refusal status.
    """
    return "influence_curve" if supplies_inference(status) else status


def is_labelled(status: str) -> bool:
    """Whether a status is a labelled status, shown or withheld.

    Parameters
    ----------
    status : str
        A declared :data:`InferenceStatus`.

    Returns
    -------
    bool
        ``False`` for ``"influence_curve"`` and ``True`` for every other status.
    """
    return status != "influence_curve"


def status_record(status: str) -> StatusRecord:
    """The record of a labelled status.

    Parameters
    ----------
    status : str
        A declared :data:`InferenceStatus` other than ``"influence_curve"``.

    Returns
    -------
    StatusRecord
        The texts the package prints for ``status``.

    Raises
    ------
    KeyError
        When ``status`` has no record, which includes ``"influence_curve"``.
    """
    return STATUS_RECORDS[status]


def precedent_status(statuses: Iterable[str]) -> InferenceStatus:
    """The one status a fit takes when several apply.

    Two tiers. The first applied status whose interval is withheld, in the order of
    :data:`STATUS_RECORDS`, wins. When none is withheld, the first applied shown status wins.
    ``"influence_curve"`` when none applies. A withheld status wins over a shown one, so a fit
    that loses an interval for one reason does not regain it for another. A hook that finds
    more than one reason passes them all here, so the precedence lives in the table and not in
    the order a subclass happens to call its parent.

    Parameters
    ----------
    statuses : iterable of str
        The statuses that apply to one fit. ``"influence_curve"`` entries are ignored.

    Returns
    -------
    str
        One of :data:`InferenceStatus`.

    Raises
    ------
    KeyError
        When an entry is neither ``"influence_curve"`` nor a key of :data:`STATUS_RECORDS`.
    """
    applied = {status for status in statuses if is_labelled(status)}
    for status in applied:
        status_record(status)
    for tier in ("withheld", "shown"):
        for status, record in STATUS_RECORDS.items():
            if status in applied and record.interval == tier:
                return cast(InferenceStatus, status)
    return "influence_curve"
