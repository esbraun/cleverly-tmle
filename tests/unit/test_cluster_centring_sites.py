"""Every clustered variance call names its centring mass, or is listed with the reason it needs none."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import cleverly

#: The calls that turn curves into a clustered variance, a covariance or band terms, and the
#: position of ``cluster`` where it can be positional. The next position is the centring.
READERS: dict[str, int | None] = {
    "make_estimate": None,
    "influence_variance": 1,
    "influence_covariance": 1,
    "cross_validated_variance": 2,
    "band_scores": 1,
    "cluster_terms": 1,
    "fold_cluster_terms": 2,
    "_average_over_folds": None,
    "t_critical_values": 2,
    "multiplier_critical_value": None,
}


MASS = {"centring", "cluster_terms", "cluster_scores"}


STAMPED = "stamped later"


REFUSED = "clusters refused"


DEFAULT = "default mass"


#: Each call that passes a cluster and no centring, and why its number is right on a weighted fit.
LISTED: dict[tuple[str, str, str, int], tuple[str, str]] = {
    ("effect_curves.py", "score_assessment.estimate", "make_estimate", 1): (
        STAMPED,
        "score_assessment.built calls restamp_cluster_reference with the weights",
    ),
    ("estimators/_strata.py", "stratum_mixture", "ParameterEstimate", 1): (
        REFUSED,
        "fold_evaluated_strata_refusal: n_clusters is n",
    ),
    ("estimators/atmle_result.py", "fit_trial_effect", "ParameterEstimate", 1): (
        REFUSED,
        "the augmented trial takes no clusters: n_clusters is n",
    ),
    ("estimators/dose_response.py", "DoseResponseTMLE._target", "make_estimate", 1): (
        REFUSED,
        "the dose-response preflight refuses clusters (roadmap X95)",
    ),
    ("estimators/iptw.py", "AdaptiveIPTW._assemble", "make_estimate", 1): (
        STAMPED,
        "AdaptiveIPTW._retarget_detailed calls stamp_inference with stratum_of",
    ),
    ("estimators/tmle.py", "TMLE._stratum_estimates.embedded", "make_estimate", 1): (
        STAMPED,
        "TMLE._retarget_detailed calls stamp_inference with stratum_of",
    ),
    ("estimators/tmle.py", "_with_arm_components", "make_estimate", 1): (
        STAMPED,
        "the stamp gives a component its parent's mass",
    ),
    ("inference/cluster.py", "fold_evaluated_covariance", "fold_cluster_terms", 1): (
        DEFAULT,
        "a curve with a partition and no mass; an estimate of a fit carries its terms",
    ),
    ("estimators/two_phase.py", "_rebuilt", "make_estimate", 1): (
        REFUSED,
        "CASE_CONTROL_CLUSTER_REFUSAL, and a matched design returns before the rebuild",
    ),
    ("longitudinal/blip.py", "BlipProjection._estimates", "make_estimate", 1): (
        STAMPED,
        "the same function calls restamp_cluster_reference with the weights",
    ),
    ("longitudinal/estimator.py", "_estimates", "make_estimate", 2): (
        STAMPED,
        "the same function calls restamp_cluster_reference; a node record keeps one per row, "
        "the convention inference.md states",
    ),
    ("longitudinal/estimator.py", "_policy_estimates", "make_estimate", 2): (
        STAMPED,
        "the same function calls restamp_cluster_reference, and the policy rule refuses clusters",
    ),
    ("longitudinal/estimator.py", "_msm_estimates", "make_estimate", 1): (
        STAMPED,
        "the same function calls restamp_cluster_reference with the weights",
    ),
    ("longitudinal/structural.py", "StructuralNestedMean._estimates.build", "make_estimate", 1): (
        STAMPED,
        "the same function calls restamp_cluster_reference with the weights",
    ),
    ("sensitivity/omitted_variable.py", "_elements_for", "variance", 1): (
        DEFAULT,
        "the operator's weights: the plug-in nu2 is a weighted mean over every row, and its "
        "variance is a guard on a correction, not an interval",
    ),
    ("survival/longitudinal_result.py", "build_result.build", "make_estimate", 1): (
        REFUSED,
        "the ** holds no cluster: the survival data has none",
    ),
    ("survival/result.py", "build_estimates.build", "make_estimate", 1): (
        REFUSED,
        "the ** holds no cluster: the survival data has none",
    ),
    ("targets/base.py", "TargetContext.finish", "make_estimate", 1): (
        STAMPED,
        "TMLE._retarget_detailed calls stamp_inference",
    ),
    ("targets/base.py", "TargetContext.finish_unscaled", "make_estimate", 1): (
        STAMPED,
        "TMLE._retarget_detailed calls stamp_inference",
    ),
}


def _called(function: ast.expr) -> str | None:
    if isinstance(function, ast.Name):
        return function.id
    return function.attr if isinstance(function, ast.Attribute) else None


def _is_operator(value: ast.expr, names: frozenset[str]) -> bool:
    if isinstance(value, ast.Call):
        return _called(value.func) == "variance_operator"
    if isinstance(value, ast.Attribute):
        return value.attr.endswith("operator")
    return isinstance(value, ast.Name) and value.id in names


def _unread(node: ast.Call, operators: frozenset[str]) -> bool:
    """Whether the call reads a cluster and names no centring."""
    name = _called(node.func)
    keywords = {item.arg: item.value for item in node.keywords}
    # A literal ``centring=None`` names no mass.
    named = any(
        not (isinstance(value, ast.Constant) and value.value is None)
        for key, value in keywords.items()
        if key in MASS
    )
    hidden = None in keywords
    if name in READERS:
        position, cluster = READERS[name], keywords.get("cluster")
        if position is not None:
            if len(node.args) > position:
                cluster = node.args[position]
            named = named or len(node.args) > position + 1
        given = cluster is not None and not (
            isinstance(cluster, ast.Constant) and cluster.value is None
        )
        return (given or hidden) and not named
    if name == "ParameterEstimate":
        return ("n_clusters" in keywords or hidden) and not named
    if name in ("variance", "covariance") and isinstance(node.func, ast.Attribute):
        return _is_operator(node.func.value, operators) and len(node.args) < 2 and not named
    return False


def _scan(source: str) -> list[tuple[str, str]]:
    """``(qualified name of the caller, called name)`` of each reader without a centring."""
    hits: list[tuple[str, str]] = []

    def visit(node: ast.AST, path: tuple[str, ...], operators: frozenset[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            path = (*path, node.name)
            operators |= {
                target.id
                for item in ast.walk(node)
                if isinstance(item, ast.Assign) and _is_operator(item.value, frozenset())
                for target in item.targets
                if isinstance(target, ast.Name)
            }
        if isinstance(node, ast.Call) and _unread(node, operators):
            hits.append((".".join(path), str(_called(node.func))))
        for child in ast.iter_child_nodes(node):
            visit(child, path, operators)

    visit(ast.parse(source), (), frozenset())
    return hits


class TestNoUnlistedReader:
    def test_every_call_without_a_centring_is_listed(self) -> None:
        root = Path(cleverly.__file__).parent
        counts: dict[tuple[str, str, str], int] = {}
        for path in sorted(root.rglob("*.py")):
            for caller, called in _scan(path.read_text(encoding="utf-8")):
                key = (path.relative_to(root).as_posix(), caller, called)
                counts[key] = counts.get(key, 0) + 1
        assert {(*key, count) for key, count in counts.items()} == set(LISTED)
        assert {reason for reason, _ in LISTED.values()} <= {STAMPED, REFUSED, DEFAULT}

    @pytest.mark.parametrize(
        ("source", "found"),
        [
            ("def f():\n    op = variance_operator(d)\n    op.variance(c)", True),
            ("def f():\n    op = variance_operator(d)\n    op.variance(c, centring=m)", False),
            ("def f():\n    variance_operator(d).covariance(c)", True),
            ("def f():\n    influence_variance(c, cluster)", True),
            ("def f():\n    influence_variance(c, cluster, m)", False),
            ("def f():\n    influence_variance(c, None)", False),
            ("def f():\n    m.influence_covariance(c, cluster=k)", True),
            ("def f():\n    ParameterEstimate(name=n, n_clusters=3)", True),
            ("def f():\n    make_estimate(n, p, c, n=3, **options)", True),
            ("def f():\n    make_estimate(n, p, c, n=3, centring=None, **options)", True),
            ("def f():\n    make_estimate(n, p, c, n=3, centring=m, **options)", False),
            ("def f():\n    self.operator.variance(c)", True),
            ("def f():\n    op = self.operator\n    op.variance(c)", True),
            ("def f():\n    _average_over_folds(p, s, i, n=3, cluster=k)", True),
            ("def f():\n    fold_cluster_terms(c, folds, k)", True),
            ("def f():\n    cluster_terms(c, k, m)", False),
        ],
    )
    def test_the_scan_sees_each_form(self, source: str, found: bool) -> None:
        assert bool(_scan(source)) is found
