"""Static gates of ``keep_learners=True``: no fit site and no worker route can keep nothing.

A learner fit under a keeping frame is filed by :func:`cleverly.learners._fitting.fit_learner`
or by a site that calls :func:`cleverly.learners._keeping.file_fit` itself. These tests walk
the package's syntax tree and fail on a direct fit call that does neither and is not in
:data:`ALLOWED`, on a task route that bypasses :func:`cleverly.utils.parallel.map_parallel`,
and on a ``not_kept`` frame that does not say why it keeps nothing.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

import cleverly

ROOT = Path(cleverly.__file__).resolve().parent

#: The fit methods of a learner, and ``fit_panel``, the joint learner's
#: (:class:`~cleverly.learners.torch.TDTransformer`). A learner protocol in
#: ``learners/_fitting.py`` adds its own ``fit*`` methods (:func:`_protocol_methods`).
FIT_METHODS = frozenset({"fit", "partial_fit", "fit_transform", "fit_predict", "fit_panel"})

_ESTIMATOR = "an estimator's or a study's fit, not a learner fit"
_INSIDE = "inside a learner's own fit, which its kept outer learner holds"
_SCREEN = "the screen's selection fit, held by the kept screened learner"
_DRIFT = "SurvivalDRTMLE's drift kernel smoother, which no learner field configures"
_CONTINUOUS = "the continuous-time survival engine, which refuses keep_learners=True"
_CHECK = "a post-fit tool or check, which keeps nothing"
_WIDTH = "a clone of a fixed basis fitted to a synthetic matrix, to count its columns"
_GENERATOR = "a data generator, not a nuisance fit"

#: Direct fit calls that file nothing, by ``(module, function)``, each with its reason.
ALLOWED: dict[tuple[str, str], str] = {
    ("cleverly._curve_assessment", "_targeting_curve"): _CHECK,
    ("cleverly._design_width", "_expanded"): _WIDTH,
    ("cleverly._design_width", "_expanded.width"): _WIDTH,
    ("cleverly.datasets.two_decisions", "learned_regimen_truth"): _GENERATOR,
    ("cleverly.estimators._working_basis", "fit_basis"): "A-TMLE's working basis, a transformer",
    ("cleverly.estimators.atmle", "_select"): "A-TMLE's working dictionary, not a learner",
    ("cleverly.estimators.ep", "_nuisances"): "EP's inner TMLE, an engine_fit of the outer store",
    ("cleverly.estimators.ep", "refit"): _CHECK,
    ("cleverly.estimators.mediation", "refit"): "a mediation refit, which refuses keep_learners",
    ("cleverly.estimators.tmle", "tmle"): _ESTIMATOR,
    ("cleverly.exposure_ranking", "rank_exposures"): "a ranking, which refuses keep_learners",
    ("cleverly.study", "_estimate_mediation"): "a mediation fit, which refuses keep_learners",
    ("cleverly.interventions.fitted", "fit_policy"): "a FittedPolicy, part of the intervention",
    ("cleverly.learners.library", "fit"): _INSIDE,
    ("cleverly.learners.pooled_hazard", "fit"): _INSIDE,
    ("cleverly.sensitivity.marginal", "_fit_primal"): _INSIDE,
    ("cleverly.learners.screeners", "build"): _SCREEN,
    ("cleverly.learners.screeners", "_lasso_screen"): _SCREEN,
    ("cleverly.learners.super_learner", "_fit_one_vs_rest"): _INSIDE,
    ("cleverly.learners.torch.transformer", "_fit_members"): _INSIDE,
    ("cleverly.longitudinal.blip", "_fit_node"): _ESTIMATOR,
    ("cleverly.longitudinal.blip", "blip_projection"): _ESTIMATOR,
    ("cleverly.longitudinal.blip", "refit"): _ESTIMATOR,
    ("cleverly.longitudinal.drift", "b"): _DRIFT,
    ("cleverly.longitudinal.drift", "d"): _DRIFT,
    ("cleverly.longitudinal.drift", "e_a"): _DRIFT,
    ("cleverly.longitudinal.drift", "e_l"): _DRIFT,
    ("cleverly.longitudinal.drift", "e_r"): _DRIFT,
    ("cleverly.longitudinal.drift", "q"): _DRIFT,
    ("cleverly.longitudinal.drift", "u"): _DRIFT,
    ("cleverly.longitudinal.drift", "v"): _DRIFT,
    ("cleverly.longitudinal.estimator", "_bootstrap_estimates"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "fit"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "gcomp"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "gformula"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "ipsi"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "ipw"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "ltmle"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "refit"): _ESTIMATOR,
    ("cleverly.longitudinal.estimator", "sdr"): _ESTIMATOR,
    ("cleverly.longitudinal.policy_variance", "_fit_variance_regression"): (
        "the policy-variance regression, which no learner field configures"
    ),
    ("cleverly.longitudinal.structural", "refit"): _CHECK,
    ("cleverly.longitudinal.structural", "_nonparametric"): _CHECK,
    ("cleverly.longitudinal.structural", "snmm"): _ESTIMATOR,
    ("cleverly.sensitivity._simulated_confounding_continuous", "standardized_baseline"): _CHECK,
    ("cleverly.sensitivity._simulated_confounding_continuous", "_fit_cox"): _CHECK,
    ("cleverly.sensitivity._simulated_confounding_longitudinal", "_calibrate"): _CHECK,
    ("cleverly.sensitivity._simulated_confounding_survival", "fit_pooled"): _CHECK,
    ("cleverly.sensitivity._simulated_confounding_survival", "standardized_baseline"): _CHECK,
    ("cleverly.sensitivity.simulated_confounding", "_binary_model"): _CHECK,
    ("cleverly.sensitivity.simulated_confounding", "_calibrate"): _CHECK,
    ("cleverly.study", "_assess_score_with_fit"): _ESTIMATOR,
    ("cleverly.study", "targeting_curve"): _ESTIMATOR,
    ("cleverly.study", "_estimate_effect_curve"): _ESTIMATOR,
    ("cleverly.study", "_estimate_dose_response"): _ESTIMATOR,
    ("cleverly.study", "_estimate_point"): _ESTIMATOR,
    ("cleverly.study", "_estimate_longitudinal"): _ESTIMATOR,
    ("cleverly.survival._longitudinal_nuisance", "fit_hazard"): _CONTINUOUS,
    ("cleverly.survival._longitudinal_nuisance", "fit_treatment"): _CONTINUOUS,
    ("cleverly.survival._longitudinal_nuisance", "fit"): _CONTINUOUS,
    ("cleverly.survival.cox", "select_hazard.fitted"): _CONTINUOUS,
    ("cleverly.survival._pit", "split_test"): _CHECK,
    ("cleverly.survival._pit", "step_test"): _CHECK,
    ("cleverly.survival.engine", "_fit_propensity"): _CONTINUOUS,
    ("cleverly.survival.engine", "_fit_propensity_rows"): _CONTINUOUS,
    ("cleverly.survival.engine", "_standardize"): (
        "a StandardScaler fitted on a design in place of the scaler a continuous-time hazard or "
        "propensity model would fit; the engine refuses keep_learners=True"
    ),
    ("cleverly.survival.longitudinal", "_fit_continuation"): _CONTINUOUS,
    ("cleverly.validation._band_placebo", "prepare"): _CHECK,
    ("cleverly.validation._density_checks", "coverage_basis"): (
        "the density coverage test's spline basis, a transformer that a post-fit check fits on "
        "the covariates and keeps nothing"
    ),
    ("cleverly.validation._longitudinal_plasmode", "fit"): _CHECK,
    ("cleverly.validation._planned_refits", "_planned"): _CHECK,
    ("cleverly.validation._point_generated", "_frozen_logistic"): _CHECK,
    ("cleverly.validation._reassignment_test", "reassignment_test"): _CHECK,
    ("cleverly.validation._point_generated", "fit"): _CHECK,
    ("cleverly.validation.refute", "_longitudinal_plasmode_target"): _CHECK,
    ("cleverly.validation.refute", "_generated_outcome_test"): _CHECK,
    ("cleverly.validation.refute", "_control_residual_reason"): _CHECK,
    ("cleverly.validation.refute", "_future_treatment_test"): _CHECK,
    ("cleverly.validation.refute", "_refute_fit"): _CHECK,
    ("cleverly.validation.simulation", "run_replication"): _CHECK,
}

#: The one module that hands work to a worker, and the one context copy, in a refused engine.
WORKER_ROUTE = "cleverly.utils.parallel"
CONTEXT_COPIES = {"cleverly.survival._chunked": _CONTINUOUS}


def _modules() -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(ROOT.rglob("*.py")):
        name = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
        yield name.removesuffix(".__init__"), ast.parse(path.read_text(encoding="utf-8"))


def _protocol_methods() -> frozenset[str]:
    """The ``fit*`` methods of the learner protocols in ``learners/_fitting.py``."""
    tree = ast.parse((ROOT / "learners" / "_fitting.py").read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
            getattr(base, "id", getattr(base, "attr", "")) == "Protocol" for base in node.bases
        ):
            names.update(
                item.name
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name.startswith("fit")
            )
    return frozenset(names)


def _calls_file_fit(function: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == "file_fit"
        for node in ast.walk(function)
    )


def _guards(node: ast.With | ast.AsyncWith) -> bool:
    """Whether a ``with`` statement enters :func:`inside_learner`."""
    return any(
        isinstance(item.context_expr, ast.Call)
        and getattr(item.context_expr.func, "id", getattr(item.context_expr.func, "attr", None))
        == "inside_learner"
        for item in node.items
    )


def _visit(
    node: ast.AST,
    module: str,
    stack: tuple[ast.AST, ...],
    methods: frozenset[str],
    guarded: bool = False,
) -> Iterator[tuple[str, str, int]]:
    """Each direct fit call that files nothing.

    A call in ``fit_learner`` is the choke point. Elsewhere a call passes only inside a
    ``with inside_learner()`` block of a function that files its learner with ``file_fit``:
    the block keeps the learner's own inner fits out of the store, and the filing keeps the
    learner. Calling ``file_fit`` somewhere in the function does not exempt every fit in it.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _visit(child, module, (*stack, child), methods)
            continue
        inner = guarded or (isinstance(child, (ast.With, ast.AsyncWith)) and _guards(child))
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr in methods
        ):
            function = stack[-1] if stack else None
            named = isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
            filed = named and (
                function.name == "fit_learner"  # type: ignore[union-attr]
                or (guarded and _calls_file_fit(function))  # type: ignore[arg-type]
            )
            if not filed:
                name = ".".join(getattr(item, "name", "") for item in stack) or "<module>"
                yield module, name, child.lineno
        yield from _visit(child, module, stack, methods, inner)


def _fit_calls(methods: frozenset[str]) -> Iterator[tuple[str, str, int]]:
    """Every direct fit call whose function neither is ``fit_learner`` nor files the fit."""
    for module, tree in _modules():
        yield from _visit(tree, module, (), methods)


def test_every_direct_fit_files_its_learner_or_is_allowed_with_a_reason() -> None:
    methods = FIT_METHODS | _protocol_methods()
    found = list(_fit_calls(methods))
    unfiled = sorted({(m, f, line) for m, f, line in found if (m, f) not in ALLOWED})
    assert not unfiled, (
        "a direct learner fit files nothing under keep_learners=True; call file_fit, "
        "or allow it in ALLOWED with its reason. An assessment the cache may drop must not reach "
        f"it either (docs/architecture-invariants.md, the assessment cache): {unfiled}"
    )
    stale = sorted(set(ALLOWED) - {(m, f) for m, f, _ in found})
    assert not stale, f"ALLOWED names sites that no longer fit directly: {stale}"
    assert all(reason.strip() for reason in ALLOWED.values())


def _found(source: str) -> list[tuple[str, str, int]]:
    return list(_visit(ast.parse(source), "probe", (), FIT_METHODS))


def test_the_gate_sees_a_new_direct_fit() -> None:
    """Deliberate mutations: an unfiled fit, and a fit beside a filing but outside the guard."""
    assert _found("def site(model, x, y):\n    return model.fit(x, y)\n")
    assert _found("def site(model, x, y):\n    model.fit(x, y)\n    file_fit(model)\n")
    guarded = (
        "def site(model, x, y):\n"
        "    with inside_learner():\n"
        "        model.fit(x, y)\n"
        "    file_fit(model)\n"
    )
    assert not _found(guarded)
    assert _found(guarded.replace("file_fit(model)", "pass"))


def _imports(tree: ast.Module) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def _attribute_calls(tree: ast.AST) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            parts = []
            target: ast.AST = node.func
            while isinstance(target, ast.Attribute):
                parts.append(target.attr)
                target = target.value
            if isinstance(target, ast.Name):
                parts.append(target.id)
            yield ".".join(reversed(parts))


def _plain_threads(tree: ast.Module) -> list[str]:
    """The top-level definition of each thread a module makes, one entry per construction.

    A module alias is resolved. An imported class is reported where it is imported, because a
    later name for it could hide the construction.
    """
    modules = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "threading"
    }
    made = {f"{name}.{kind}" for name in modules for kind in ("Thread", "Timer")}
    found = [
        "import"
        for name in _imports(tree)
        if name in ("threading.Thread", "threading.Timer", "threading.*")
    ]
    for node in tree.body:
        owner = getattr(node, "name", "module")
        found += [owner for call in _attribute_calls(node) if call in made]
    return found


def test_no_task_leaves_the_parent_except_through_map_parallel() -> None:
    offenders = []
    for module, tree in _modules():
        imported = set(_imports(tree))
        called = set(_attribute_calls(tree))
        if module != WORKER_ROUTE and (
            "joblib.Parallel" in imported
            or any(name.split(".")[0] in {"multiprocessing", "concurrent"} for name in imported)
        ):
            offenders.append((module, "worker pool"))
        # One plain thread, in `_torch_default`: it reads and writes torch's count, fits nothing.
        allowed = ["_torch_default"] if module == WORKER_ROUTE else []
        if _plain_threads(tree) != allowed:
            offenders.append((module, "thread"))
        if ("contextvars.copy_context" in called or "copy_context" in called) and (
            module not in CONTEXT_COPIES
        ):
            offenders.append((module, "context copy"))
    assert not offenders, offenders


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("import threading\ndef f():\n    threading.Thread()\n", ["f"]),
        ("import threading\ndef f():\n    threading.Thread()\n    threading.Thread()\n", ["f"] * 2),
        ("import threading as t\nt.Thread()\n", ["module"]),
        ("import threading\nthreading.Timer(1, f)\n", ["module"]),
        ("from threading import Thread as T\nT()\n", ["import"]),
        ("def f():\n    from threading import *\n", ["import"]),
        ("import threading\nx: threading.Thread\nthreading.Lock()\n", []),
    ],
)
def test_the_gate_counts_each_plain_thread(source: str, found: list[str]) -> None:
    assert _plain_threads(ast.parse(source)) == found


def _not_kept_calls() -> Iterator[tuple[str, int, ast.Call]]:
    for module, tree in _modules():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None)) == "not_kept"
            ):
                yield module, node.lineno, node


def test_every_not_kept_frame_says_why_with_a_literal_reason() -> None:
    calls = list(_not_kept_calls())
    assert len(calls) >= 6, "the selection, bootstrap and refit frames are all not_kept"
    vague = [
        (module, line)
        for module, line, call in calls
        if len(call.args) != 1
        or call.keywords
        or not isinstance(call.args[0], ast.Constant)
        or not isinstance(call.args[0].value, str)
        or not call.args[0].value.strip()
    ]
    assert not vague, f"a not_kept frame without a literal reason: {vague}"
