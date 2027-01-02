"""Every reader of a one-column treatment or a level set dispatches on the node kind."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

#: The functions allowed to read ``.treatment[...]`` or call ``is_continuous_node``, each
#: because it dispatches on the node kind first or reads another object's ``treatment``.
_DISPATCHING: dict[tuple[str, str], str] = {
    ("longitudinal/_baseline_memory.py", "_density_bytes"): (
        "continues past every node whose kind is not continuous before it reads the dose"
    ),
    ("validation/_weight_longitudinal.py", "_Scores.arm"): (
        "a mechanism's arm probability, read only after longitudinal_members continues past a "
        "mixed or continuous node and after _cumulative_builder returns that node's omission"
    ),
    ("learners/torch/transformer.py", "PanelTokens.subset"): (
        "the joint learner's token block, not a node slot"
    ),
    ("learners/torch/transformer.py", "_at"): "a joint network's treatment head, not a node slot",
    ("learners/torch/transformer.py", "TDTransformer.joint_loss.loss"): (
        "a joint network's treatment head, not a node slot"
    ),
    ("learners/torch/transformer.py", "TDTransformer._fit_batches"): (
        "the joint learner's token block, gathered per training batch, not a node slot"
    ),
    ("longitudinal/joint.py", "panel_tokens"): (
        "after its own refusal of every node that is not a binary categorical node"
    ),
    ("longitudinal/sequential.py", "fit_mechanism"): (
        "the joint heads' supplied factors, keyed by node; refuse_joint_data admits only "
        "binary categorical nodes"
    ),
    ("data/causal_data.py", "CausalData.treated_fraction"): "point CausalData",
    ("data/causal_data.py", "CausalData.subset"): "point CausalData",
    ("data/causal_data.py", "RowDesign.__reduce__"): "a counterfactual block, not a node slot",
    ("data/causal_data.py", "RowDesign.block"): "a counterfactual block, not a node slot",
    ("data/causal_data.py", "RowDesign.dtype"): "a counterfactual block's dtype, not a node slot",
    ("data/known_mechanism.py", "KnownNodeMechanisms.treatment_at"): "declared matrices",
    ("estimators/iptw.py", "AdaptiveIPTW._assemble.regime_records"): "point CausalData",
    ("estimators/iptw.py", "AdaptiveIPTW._leveraged"): "point CausalData",
    (
        "estimators/targeting.py",
        "solve_projection_once",
    ): "point CausalData arm indicators for (10)",
    ("estimators/ctmle.py", "CTMLE._derivative_nuisances"): "point CausalData",
    ("estimators/ctmle.py", "_Selector._intercept_propensity.proportions"): "point CausalData",
    ("estimators/ctmle.py", "_Selector._fluctuate"): "point CausalData",
    ("estimators/ctmle.py", "_Selector._lasso_propensities"): "point CausalData",
    ("estimators/ctmle.py", "_Selector._ordering"): "point CausalData",
    ("interventions/policy.py", "discrete_policy_reads"): "point CausalData with arms",
    ("learners/screeners.py", "_TreatmentBasis.build"): "a plain treatment array of point data",
    ("longitudinal/collaborative.py", "_Mechanisms.__init__"): (
        "after survival_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/collaborative.py", "_assembled"): (
        "the candidates' fitted factors; called only from assemble_mechanism and "
        "full_set_mechanism, after survival_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/drift.py", "SurvivalDRTMLE._horizons"): (
        "after drift_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/drift.py", "paper_view"): (
        "after drift_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/drift.py", "run_drift"): (
        "after drift_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/data.py", "LongitudinalData.node_present"): "presence of every kind",
    ("longitudinal/data.py", "LongitudinalData.node_codes"): "raises at a mixed node",
    ("longitudinal/data.py", "LongitudinalData.node_values"): "dispatches on the kind",
    ("longitudinal/data.py", "LongitudinalData.subset"): "indexes the slot by row",
    ("longitudinal/data.py", "LongitudinalData.followed_through"): "compares presence codes",
    ("longitudinal/data.py", "LongitudinalData.observed_labels"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData.policy_frame"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData._arm_blocks"): "mixed branch first",
    ("longitudinal/_node_widths.py", "WidthLog._level_arms"): "categorical nodes only",
    ("longitudinal/_node_widths.py", "WidthLog._plan_cells"): "categorical policy nodes only",
    ("longitudinal/data.py", "LongitudinalData.treatment_block_width"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData.history_shape"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData.encode_assignment"): "mixed branch first",
    ("longitudinal/estimator.py", "_observed_cumulative"): (
        "after refuse_multinode_design: every node categorical (H22, H21)"
    ),
    ("longitudinal/estimator.py", "_run_hazard"): "after refuse_hazard_design",
    ("longitudinal/_estimand_kinds.py", "panel_design"): (
        "returns None on a mixed node before reading its column"
    ),
    ("longitudinal/gformula.py", "Layout.build"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "ModelBook.models"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "ModelBook.natural_law"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator.__init__"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._modified"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._set_treatment"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._tilted"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_support_rows"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "fit_models"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "plan_models"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "natural_nodes"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "observed_table"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "write_treatment"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "has_set_dose"): "is_continuous_node raises at a mixed node",
    ("longitudinal/hazard.py", "hazard_inputs"): "after refuse_hazard_design",
    ("longitudinal/hazard_backward.py", "node_slots"): "after refuse_hazard_design",
    ("longitudinal/hazard_backward.py", "_multinode_slots"): (
        "after refuse_multinode_time_varying: every node categorical (H22)"
    ),
    ("longitudinal/ratio_trim.py", "node_ratio_entries"): "mixed branch first",
    ("longitudinal/ratio_trim.py", "_node_factor"): (
        "fitted factors, hazard path only: after refuse_hazard_design (H22)"
    ),
    ("longitudinal/regimen.py", "_fitted_frame"): "mixed branch first",
    ("longitudinal/regimen.py", "_resolve_mtp_node"): "mixed branch first",
    ("longitudinal/sdr.py", "node_factors"): "fitted factors",
    ("longitudinal/sequential.py", "Mechanism._cumulative_with_unbounded"): "fitted factors",
    ("riesz/longitudinal.py", "analytic_regimen_representer"): (
        "fitted factors, after the Riesz regimen row refuses a continuous or mixed node"
    ),
    ("longitudinal/sequential.py", "_policy_block"): "mixed branch first",
    (
        "longitudinal/sequential.py",
        "_level_rows",
    ): "categorical visits only, held copies skipped",
    ("longitudinal/sequential.py", "node_ratios"): "fitted factors",
    ("longitudinal/sequential.py", "_node_records"): (
        "fitted factors at a categorical node only: _skips_positivity skips every node whose "
        "node_kind is mixed or continuous (X163-F4, X355)"
    ),
    ("study.py", "LongPanel._check_prepared"): (
        "a panel container only: from_long_panel refuses a vector node with a dose"
    ),
    ("study.py", "TimeToEvent._check_prepared"): "one baseline column",
    ("study.py", "TrialWithExternalData.prepare"): "point CausalData",
    ("sensitivity/_simulated_confounding_longitudinal.py", "_calibrate"): (
        "after the node_law rule of longitudinal_fit_refusal refuses a mixed node"
    ),
    ("sensitivity/_simulated_confounding_longitudinal.py", "_node_kinds"): (
        "after the node_law rule of longitudinal_fit_refusal refuses a mixed node"
    ),
    ("sensitivity/_simulated_confounding_longitudinal.py", "_flipped_declaration"): (
        "reads the declared known-mechanism tuple, not a node column"
    ),
    ("sensitivity/_simulated_confounding_longitudinal.py", "_refuse_known_later_node"): (
        "reads the declared known-mechanism tuple, not a node column"
    ),
    ("sensitivity/_simulated_confounding_longitudinal.py", "longitudinal_surface"): (
        "reads the declared known-mechanism tuple, not a node column"
    ),
    ("validation/longitudinal.py", "_hazard_nuisances"): "a hazard fit only",
    ("survival/_path_calibration.py", "_observed_hazards"): (
        "reads result.initial_hazards, which only a hazard fit has: after refuse_hazard_design"
    ),
    ("plotting/_overlap_time.py", "baseline"): "after _refuse_ratio_nodes refuses node 1",
    ("plotting/_overlap_time.py", "per_node"): (
        "after _refuse_ratio_nodes refuses a non-categorical node"
    ),
    ("plotting/_overlap_time.py", "selected_probability"): (
        "survival CTMLE only, after survival_design_refusal refuses a non-categorical node"
    ),
    ("validation/longitudinal.py", "_treatment_report"): "mixed branch first",
    ("validation/refute.py", "_LongitudinalGenerated.draw"): (
        "after _held_parameter refuses a mixed node"
    ),
    ("validation/refute.py", "_SurvivalGenerated.draw"): (
        "after _held_parameter refuses a mixed node"
    ),
    ("validation/refute.py", "_future_history"): "after _refuse_future_treatment",
    ("validation/refute.py", "_future_treatment_fit"): "after _refuse_future_treatment",
    ("validation/refute.py", "_refuse_future_treatment"): "a mixed node is refused first",
    ("survival/_longitudinal_data.py", "ContinuousLongitudinalData.previous_treatment"): (
        "a continuous-time visit's treatment, one binary column with no node slots"
    ),
    ("survival/_longitudinal_data.py", "ContinuousLongitudinalData.baseline_view"): (
        "a continuous-time visit's treatment, one binary column with no node slots"
    ),
    ("longitudinal/data.py", "LongitudinalData.from_node"): (
        "slices every node's slot from the node on, whatever its kind; the earlier nodes "
        "reach the baseline only through full_history_design, which dispatches"
    ),
    ("longitudinal/data.py", "LongitudinalData.full_history_names"): (
        "mixed branch first, then the continuous branch, then levels"
    ),
    ("data/known_mechanism.py", "KnownNodeMechanisms.from_node"): (
        "slices the per-node tuple of known probabilities from the node on, whatever its kind"
    ),
}


#: The functions that index ``.treatment_levels[...]``, each with why it cannot read a
#: mixed node's entry.  The entry raises ``CapabilityError`` on any read, so a reader missed
#: here fails closed; the list makes each one a reviewed decision (review LOW-6).
_LEVEL_READERS: dict[tuple[str, str], str] = {
    ("longitudinal/sequential.py", "_policy_arms"): (
        "reads the levels only when node_kind(time) == 'categorical'"
    ),
    ("longitudinal/_baseline_memory.py", "baseline_counts"): (
        "counts two branches at a continuous or mixed node, and the levels of a categorical one"
    ),
    ("longitudinal/estimator.py", "LongitudinalResult._static_arm"): (
        "requires a static Regimen before reading levels. A mixed node requires a JointPolicy "
        "and rejects static regimens at fit time"
    ),
    ("longitudinal/estimator.py", "_SequentialEstimator._warn_on_at_risk_positivity"): (
        "names a separable record's arm only when node_kind(1) == 'categorical'"
    ),
    ("validation/_reassignment.py", "ReassignmentLaw.fit"): (
        "names a binary point treatment's arm in a refusal message; the reassignment test "
        "refuses every longitudinal fit, so no mixed node reaches it"
    ),
    ("longitudinal/data.py", "LongitudinalData.full_history_names"): (
        "reads a node's levels only after the mixed and continuous branches"
    ),
    ("longitudinal/blip.py", "BlipProjection._declare"): (
        "reads levels from the first declared node on, after the loop above it refuses any "
        "non-categorical node there"
    ),
    ("longitudinal/blip.py", "_resolve_references"): (
        "called only from BlipProjection._declare after its non-categorical refusal, and reads "
        "no level before the first declared node"
    ),
    ("longitudinal/joint.py", "panel_tokens"): (
        "reads a node's levels only after node_kind(time) == 'categorical' short-circuits"
    ),
    ("longitudinal/joint.py", "refuse_joint_data"): (
        "reads a node's levels only when its node_kind is categorical"
    ),
    ("longitudinal/_estimand_kinds.py", "_code"): (
        "only on a measured categorical design: a mixed node has none, read first"
    ),
    ("sensitivity/balance_time.py", "_label"): (
        "called only from longitudinal_cells, after refuse_continuous_nodes"
    ),
    ("sensitivity/balance_time.py", "longitudinal_exposures.arm_words"): (
        "after refuse_continuous_nodes refuses a continuous or mixed node"
    ),
    ("validation/_weight_longitudinal.py", "_level"): (
        "called only from the categorical branch of longitudinal_members, after a mixed or "
        "continuous node has continued past it with its omission"
    ),
    ("plotting/_overlap_time.py", "baseline"): "after _refuse_ratio_nodes refuses node 1",
    ("plotting/_overlap_time.py", "baseline_probability"): (
        "called only from baseline, after its node-1 refusal"
    ),
    ("data/causal_data.py", "CausalData.arm_label"): "point CausalData; refuses a vector first",
    ("longitudinal/collaborative.py", "_Mechanisms.__init__"): (
        "after survival_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/collaborative.py", "survival_design_refusal"): (
        "refuses a node that is not categorical before reading its levels"
    ),
    ("longitudinal/unseen_history.py", "_weight_visits"): (
        "reads a node's levels only when its node_kind is categorical"
    ),
    ("longitudinal/unseen_history.py", "_label"): (
        "called for categorical nodes only: _weight_visits passes the nodes it decided, and "
        "_path_visits runs on the paths of a design whose nodes are all categorical"
    ),
    ("longitudinal/drift.py", "SurvivalDRTMLE._horizons"): (
        "after drift_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/drift.py", "_level_plan"): (
        "after drift_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/drift.py", "paper_view"): (
        "after drift_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/drift.py", "run_drift"): (
        "after drift_design_refusal refuses a non-categorical node"
    ),
    ("longitudinal/drift.py", "drift_design_refusal"): (
        "refuses a node that is not categorical before reading its levels"
    ),
    ("longitudinal/data.py", "LongitudinalData._declare_known"): "a mixed node is refused first",
    ("longitudinal/data.py", "LongitudinalData.encode_assignment"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData._arm_blocks"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData.history_shape"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData.observed_labels"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData.policy_frame"): "mixed branch first",
    ("longitudinal/data.py", "LongitudinalData.with_treatment"): "a mixed node is refused first",
    (
        "longitudinal/estimator.py",
        "_check_gformula_plans",
    ): "a tilt at a mixed node is refused first",
    ("longitudinal/gformula.py", "Layout.build"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._code_of"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._codes_of"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._level_array"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._modified"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "_Simulator._policy_density"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "fit_models"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "plan_models"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/gformula.py", "write_treatment"): "after GFORMULA_MIXED_NODE_REFUSAL",
    ("longitudinal/hazard.py", "_codes_of"): "after refuse_multinode_design: categorical nodes",
    ("longitudinal/hazard.py", "_current_level_designs"): (
        "after refuse_multinode_time_varying: categorical nodes (H22)"
    ),
    ("longitudinal/hazard.py", "fit_hazards"): (
        "reads the level sets under current_levels only, after refuse_multinode_time_varying: "
        "categorical nodes (H22)"
    ),
    ("longitudinal/hazard.py", "_initial_predictions"): (
        "mixed nodes read the observed slot without looking up levels; "
        "held visits read the observed arm after the first decision; "
        "only categorical paths read levels, at the visit being predicted"
    ),
    ("longitudinal/hazard.py", "_path_structure"): (
        "after refuse_multinode_design: categorical nodes"
    ),
    ("longitudinal/hazard.py", "level_plans"): "after refuse_hazard_design",
    ("longitudinal/hazard.py", "regimen_weights"): "after refuse_hazard_design",
    ("longitudinal/hazard_backward.py", "node_slots"): "after refuse_hazard_design",
    ("longitudinal/hazard_backward.py", "_multinode_slots"): (
        "after refuse_multinode_time_varying: categorical nodes (H22)"
    ),
    ("longitudinal/learned.py", "learned_regimen_record"): (
        "after refuse_learned_regimen_data: two categorical binary nodes"
    ),
    ("longitudinal/learned.py", "refuse_learned_regimen_data"): (
        "refuses a node that is not categorical before reading its levels"
    ),
    ("longitudinal/regimen.py", "DynamicRegimen._density_on"): "categorical policy node",
    ("longitudinal/regimen.py", "_categorical_carry"): "categorical policy node",
    ("longitudinal/regimen.py", "_fitted_frame"): "mixed branch first, then the continuous one",
    ("longitudinal/regimen.py", "_resolve_mtp_node"): "mixed branch first",
    ("longitudinal/regimen.py", "_resolve_plan"): "a tilt at a mixed node is refused first",
    ("longitudinal/sequential.py", "_arm_designs"): (
        "reads levels only after node_kind(time) != 'categorical' returns early"
    ),
    (
        "longitudinal/sequential.py",
        "_level_rows",
    ): "categorical visits only, held copies skipped",
    ("longitudinal/sequential.py", "_categorical_node"): "categorical node",
    ("longitudinal/sequential.py", "_check_policy_arm_support"): "categorical node guard",
    ("longitudinal/_node_widths.py", "WidthLog._level_arms"): "categorical nodes only",
    ("longitudinal/data.py", "LongitudinalData.treatment_block_width"): "mixed branch first",
    ("longitudinal/sequential.py", "_check_cell"): "categorical node guard",
    ("longitudinal/sequential.py", "_single_arm_predictions"): "categorical node guard",
    ("longitudinal/sequential.py", "_rule_hint"): "a rule at a mixed node is refused",
    ("longitudinal/sequential.py", "_policy_block"): "mixed branch first",
    (
        "longitudinal/sequential.py",
        "_window_outcome_design",
    ): "a mixed node is a policy node, never a rule node",
    ("longitudinal/sequential.py", "preflight_mechanism_support"): "categorical branch",
    ("sensitivity/_simulated_confounding_longitudinal.py", "_refuse_node_law"): (
        "a mixed node is refused first"
    ),
    ("study.py", "BackdoorMeanContrast.expression"): "a point design's own levels",
    ("study.py", "BackdoorMeanContrast.reference_arm"): "a point design's own levels",
    ("study.py", "BackdoorMeanContrast.selected_arm"): "a point design's own levels",
    ("validation/_markov_placebo.py", "MarkovKernel.fit"): "a mixed node is refused first",
    ("validation/_structural_refute.py", "structural_subset_refusal"): "categorical nodes only",
    ("validation/refute.py", "_future_history"): "after _refuse_future_treatment",
    ("validation/refute.py", "_refuse_future_treatment"): "a mixed node is refused first",
    ("validation/refute.py", "_held_parameter"): "a mixed node is refused first",
    (
        "validation/longitudinal.py",
        "_ipsi_node_row",
    ): "a tilt node of a fitted plan; a mixed one is refused",
    ("validation/longitudinal.py", "_longitudinal_stagewise"): "skips a mixed node",
    ("estimators/mediation.py", "MediationTMLE._result"): (
        "a MediationData point treatment, one binary column with no node slots; an incremental "
        "fit of more than two levels refuses before the read"
    ),
}


class _Readers(ast.NodeVisitor):
    """Record each function of ``module`` that reads ``.treatment[...]`` or calls the check."""

    def __init__(
        self, module: str, found: set[tuple[str, str]], attribute: str = "treatment"
    ) -> None:
        self.module = module
        self.found = found
        self.attribute = attribute
        self.stack: list[str] = []

    def visit_FunctionDef(self, node: Any) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.value, ast.Attribute) and node.value.attr == self.attribute:
            self.found.add((self.module, ".".join(self.stack)))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            self.attribute == "treatment"
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "is_continuous_node"
        ):
            self.found.add((self.module, ".".join(self.stack)))
        self.generic_visit(node)


def _one_column_reads(attribute: str = "treatment") -> set[tuple[str, str]]:
    root = Path(__file__).resolve().parents[2] / "src" / "cleverly"
    found: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        module = path.relative_to(root).as_posix()
        _Readers(module, found, attribute).visit(ast.parse(path.read_text(encoding="utf-8")))
    return found


def test_every_one_column_treatment_read_sits_in_a_dispatching_function() -> None:
    """A new reader of ``.treatment[...]`` or ``is_continuous_node`` must be reviewed here.

    A mixed node's slot holds ``0.0`` on present rows, a valid level code, so a reader that
    did not dispatch on the node kind would read level zero or a zero dose and continue.
    """
    found = _one_column_reads()
    assert found - set(_DISPATCHING) == set(), "unreviewed one-column treatment readers"
    assert set(_DISPATCHING) - found == set(), "stale entries in the allow-list"


def test_every_level_set_read_sits_in_a_reviewed_function() -> None:
    """A new reader of ``.treatment_levels[...]`` must be reviewed here (review LOW-6)."""
    found = _one_column_reads("treatment_levels")
    assert found - set(_LEVEL_READERS) == set(), "unreviewed treatment_levels readers"
    assert set(_LEVEL_READERS) - found == set(), "stale entries in the allow-list"
