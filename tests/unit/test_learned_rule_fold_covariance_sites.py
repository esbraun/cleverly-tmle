"""Each place in ``src/`` that builds an estimate passes on what a learned rule adds to it.

A learned-rule estimate carries the covariance between folds (``folds``, X332), and an estimate of
the optimal rule's value also the allowance for the regret (``regret``, X331). A site that drops
either gives an interval that is too short, with nothing in the fit to show it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import cleverly

#: Every place in ``src/cleverly`` that builds an estimate, or changes the value of one, without
#: passing ``folds=`` and ``regret=``, and why neither reaches it.
ARMS = "reads arm means or their contrasts, never a learned rule"
OWN = "an estimator with its own targets, which offers no learned rule"
WAIVED: dict[tuple[str, str], str] = {
    ("effect_curves.py", "_pair_lost.error"): OWN,
    ("effect_curves.py", "score_assessment.estimate"): OWN,
    ("estimators/atmle_result.py", "fit_trial_effect"): OWN,
    ("estimators/atmle_result.py", "refit_trial_effect"): OWN,
    ("estimators/base.py", "TMLEResult._unreported_ratio"): ARMS,
    ("estimators/base.py", "TMLEResult.coefficients"): "coefficients of a working model",
    ("estimators/base.py", "TMLEResult._projection_coefficients"): "coefficients of a projection",
    ("estimators/dose_response.py", "DoseResponseTMLE._target"): OWN,
    ("estimators/iptw.py", "AdaptiveIPTW._assemble"): OWN,
    ("estimators/iptw.py", "AdaptiveIPTW._record.with_error"): OWN,
    ("estimators/mediation.py", "MediationTMLE._static_estimates"): OWN,
    ("estimators/mediation.py", "MediationTMLE._incremental_estimates"): OWN,
    ("estimators/two_phase.py", "_rebuilt"): "two-phase sampling refuses learned rules",
    ("inference/influence.py", "median_estimates"): (
        "each split's variance already holds the covariance, and an estimate with an allowance is "
        "refused"
    ),
    ("inference/influence.py", "ratio_estimates"): ARMS,
    ("longitudinal/blip.py", "BlipProjection._estimates"): OWN,
    ("longitudinal/estimator.py", "LongitudinalResult.coefficients"): OWN,
    ("longitudinal/estimator.py", "_estimates"): "levels carry folds, learned contrasts refused",
    ("longitudinal/estimator.py", "_policy_estimates"): OWN,
    ("longitudinal/estimator.py", "_msm_estimates"): OWN,
    ("longitudinal/structural.py", "StructuralNestedMean._estimates.build"): OWN,
    ("sensitivity/_tilt_targeting.py", "targeted_tilt_estimates.report.finish"): ARMS,
    ("sensitivity/missingness.py", "_plugin_spread"): ARMS,
    ("sensitivity/missingness.py", "_tilt_points"): ARMS,
    ("survival/longitudinal_result.py", "build_result.build"): OWN,
    ("survival/result.py", "build_estimates.build"): OWN,
    ("survival/result.py", "_TargetedRisks._derive"): OWN,
    ("survival/result.py", "ContinuousSurvivalResult._restricted"): OWN,
    ("targets/base.py", "TargetContext.finish_unscaled"): "working-model and projection targets",
}
#: The places that pass both on.
CARRIED = {
    ("estimators/_strata.py", "stratum_mixture"),
    ("estimators/tmle.py", "TMLE._stratum_estimates.embedded"),
    ("estimators/tmle.py", "_average_over_folds"),
    ("inference/influence.py", "make_estimate"),
    ("inference/results.py", "smooth_contrast"),
    ("inference/results.py", "smooth_contrast.level_difference"),
    ("inference/results.py", "transform_estimate"),
    ("inference/results.py", "ratio_contrast"),
    ("interventions/learned.py", "mean_over_splits"),
    ("targets/base.py", "TargetContext.finish"),
}
#: The places that pass on one of the two, and why the other does not reach them.
CARRIED_ALONE = {
    ("estimators/tmle.py", "_with_arm_components"): (
        "folds",
        "the difference carries the allowance, and its two means must not add it again",
    ),
}


def _construction_sites(field: str) -> dict[tuple[str, str], bool]:
    """Each function that builds an estimate or replaces its value, and whether it passes on."""
    root = Path(cleverly.__file__).parent
    sites: dict[tuple[str, str], bool] = {}
    for path in sorted(root.rglob("*.py")):

        def visit(node: ast.AST, scope: tuple[str, ...], path: Path = path) -> None:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                scope = (*scope, node.name)
            if isinstance(node, ast.Call):
                called = getattr(node.func, "id", getattr(node.func, "attr", ""))
                fields = {keyword.arg for keyword in node.keywords}
                if called in ("ParameterEstimate", "make_estimate") or (
                    called == "replace" and "psi" in fields
                ):
                    key = (path.relative_to(root).as_posix(), ".".join(scope))
                    sites[key] = sites.get(key, True) and field in fields
            for child in ast.iter_child_nodes(node):
                visit(child, scope)

        visit(ast.parse(path.read_text(encoding="utf-8")), ())
    return sites


@pytest.mark.parametrize("field", ["folds", "regret"])
def test_every_construction_site_carries_the_field_or_says_why_not(field: str) -> None:
    """A new way to build an estimate must state what it does with each of the two."""
    sites = _construction_sites(field)
    alone = {site for site, (carried, _) in CARRIED_ALONE.items() if carried == field}
    assert {key for key, carries in sites.items() if carries} == CARRIED | alone
    dropped = {key for key, carries in sites.items() if not carries}
    assert dropped == set(WAIVED) | (set(CARRIED_ALONE) - alone)
