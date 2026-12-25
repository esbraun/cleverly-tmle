"""Every refusal names its reason code, and the code survives every route a refusal takes.

The checks read the source with the AST rather than importing it, because ``import cleverly``
does not import every module that defines an error class (``cleverly.sensitivity.evalue``
defines ``_EValueRefusal`` and is imported lazily). A class that derives from an error class
is found by closing over the ``ClassDef`` bases of the whole package.
"""

from __future__ import annotations

import ast
import importlib
import pickle
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from cleverly._refusal import NO_ALTERNATIVE, Refusal, RefusalReason
from cleverly.exceptions import (
    CapabilityError,
    CleverlyError,
    DataError,
    LongitudinalError,
    MethodConfigurationError,
    NotFittedError,
)
from tests.unit._torch_support import walkable

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "cleverly"
ROADMAP = ROOT / "docs" / "roadmap.md"

#: The error classes whose raises must name a code: they declare no default.
CODED_ROOTS = frozenset({"CapabilityError"})
#: Every error class of the package.
ERROR_ROOTS = frozenset({"CleverlyError"})


@dataclass(frozen=True)
class Finding:
    """One construction that breaks a rule, with where it is."""

    path: str
    line: int
    rule: str


def _modules(root: Path = SOURCE) -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(root.rglob("*.py")):
        yield path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def subclasses(modules: list[tuple[str, ast.Module]], roots: frozenset[str]) -> frozenset[str]:
    """The names of every class that derives from one of ``roots``, the roots included.

    Parameters
    ----------
    modules : list of tuple of str and ast.Module
        The parsed package.
    roots : frozenset of str
        The class names to close over.

    Returns
    -------
    frozenset of str
        ``roots`` and the name of every class whose bases reach one of them.
    """
    bases: dict[str, set[str]] = {}
    for _, module in modules:
        for node in ast.walk(module):
            if isinstance(node, ast.ClassDef):
                names = {name for base in node.bases if (name := _base_name(base))}
                bases.setdefault(node.name, set()).update(names)
    found = set(roots)
    changed = True
    while changed:
        changed = False
        for name, parents in bases.items():
            if name not in found and parents & found:
                found.add(name)
                changed = True
    return frozenset(found)


def _keyword(call: ast.Call, name: str) -> ast.keyword | None:
    return next((keyword for keyword in call.keywords if keyword.arg == name), None)


def _keyword_only_without_default(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    arguments = function.args
    return {
        argument.arg
        for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
        if default is None
    }


def construction_findings(modules: list[tuple[str, ast.Module]]) -> list[Finding]:
    """Every construction of a coded error class that names no code.

    A coded class (one with no default code) is built with ``reason=`` or ``refusal=``, or
    through ``from_refusal``. When ``reason=`` passes a parameter of the enclosing function,
    that parameter is keyword-only with no default, so every caller of the helper names a code.

    Parameters
    ----------
    modules : list of tuple of str and ast.Module
        The parsed package.

    Returns
    -------
    list of Finding
        One entry per construction that breaks the rule.
    """
    coded = subclasses(modules, CODED_ROOTS)
    findings: list[Finding] = []
    for path, module in modules:
        for function in [module, *ast.walk(module)]:
            if not isinstance(function, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            body = function.body if isinstance(function, ast.Module) else [function]
            required = (
                set()
                if isinstance(function, ast.Module)
                else _keyword_only_without_default(function)
            )
            parameters = (
                set()
                if isinstance(function, ast.Module)
                else {
                    argument.arg
                    for argument in ast.walk(function.args)
                    if isinstance(argument, ast.arg)
                }
            )
            for statement in body:
                for node in ast.walk(statement):
                    if not isinstance(node, ast.Call) or _base_name(node.func) not in coded:
                        continue
                    if isinstance(node.func, ast.Attribute) and node.func.attr not in coded:
                        continue
                    if _keyword(node, "refusal") is not None:
                        continue
                    reason = _keyword(node, "reason")
                    if reason is None:
                        findings.append(Finding(path, node.lineno, "names no reason="))
                    elif (
                        isinstance(reason.value, ast.Name)
                        and reason.value.id in parameters
                        and reason.value.id not in required
                    ):
                        findings.append(
                            Finding(path, node.lineno, f"{reason.value.id} has a default")
                        )
    return sorted(set(findings), key=lambda finding: (finding.path, finding.line))


def roadmap_ids(modules: list[tuple[str, ast.Module]]) -> list[tuple[str, int, ast.expr]]:
    """Every ``roadmap=`` value written in the package, with where it is.

    Parameters
    ----------
    modules : list of tuple of str and ast.Module
        The parsed package.

    Returns
    -------
    list of tuple of str, int and ast.expr
        The path, the line, and the value of each ``roadmap=`` keyword.
    """
    values = []
    for path, module in modules:
        for node in ast.walk(module):
            if isinstance(node, ast.Call):
                keyword = _keyword(node, "roadmap")
                if keyword is not None:
                    values.append((path, node.lineno, keyword.value))
    return values


#: The codes of a missing capability. Only these name a roadmap item: the roadmap lists
#: proposed work, and the other three codes mark no missing work.
GAP_CODES = frozenset({"IMPLEMENTATION_GAP", "INFERENCE_GAP"})


def _literal_code(call: ast.Call) -> str | None:
    """The ``RefusalReason`` member a call names literally, or ``None`` when it forwards one."""
    keyword = _keyword(call, "reason") or _keyword(call, "code")
    value = keyword.value if keyword is not None else (call.args[0] if call.args else None)
    if (
        isinstance(value, ast.Attribute)
        and isinstance(value.value, ast.Name)
        and value.value.id == "RefusalReason"
    ):
        return value.attr
    return None


def roadmap_code_findings(modules: list[tuple[str, ast.Module]]) -> list[Finding]:
    """Every literal roadmap id written beside a code that marks no missing capability.

    Parameters
    ----------
    modules : list of tuple of str and ast.Module
        The parsed package.

    Returns
    -------
    list of Finding
        One entry per call whose ``roadmap=`` is a string literal and whose literal code is
        not a gap code. A call that forwards its code through a name is skipped, and the
        runtime check of the module-level records covers the records it builds.
    """
    findings = []
    for path, module in modules:
        for node in ast.walk(module):
            if not isinstance(node, ast.Call):
                continue
            keyword = _keyword(node, "roadmap")
            if not (
                keyword is not None
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
            ):
                continue
            code = _literal_code(node)
            if code is not None and code not in GAP_CODES:
                findings.append(Finding(path, node.lineno, f"{code} names {keyword.value.value}"))
    return findings


def unnamed_gap_findings(modules: list[tuple[str, ast.Module]]) -> list[Finding]:
    """Every literal implementation gap that names no roadmap item.

    Parameters
    ----------
    modules : list of tuple of str and ast.Module
        The parsed package.

    Returns
    -------
    list of Finding
        One entry per call whose literal code is ``IMPLEMENTATION_GAP`` and whose
        ``roadmap=`` is absent or the literal ``None``. A name, an attribute or a call
        forwards an id that the caller chooses, so the check accepts it.
    """
    findings = []
    for path, module in modules:
        for node in ast.walk(module):
            if not (isinstance(node, ast.Call) and _literal_code(node) == "IMPLEMENTATION_GAP"):
                continue
            keyword = _keyword(node, "roadmap")
            if keyword is None:
                findings.append(Finding(path, node.lineno, "names no roadmap="))
            elif isinstance(keyword.value, ast.Constant) and keyword.value.value is None:
                findings.append(Finding(path, node.lineno, "sets roadmap=None"))
    return findings


def module_refusals() -> Iterator[tuple[str, Refusal]]:
    """Every ``Refusal`` held at module level in the package, and inside a module-level record.

    Yields
    ------
    tuple of str and Refusal
        The dotted location and the record.
    """
    import pkgutil
    from dataclasses import fields, is_dataclass

    import cleverly

    for info in pkgutil.walk_packages(cleverly.__path__, "cleverly."):
        if not walkable(info.name):
            continue
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if isinstance(value, Refusal):
                yield f"{info.name}.{name}", value
            elif is_dataclass(value) and not isinstance(value, type):
                for field in fields(value):
                    inner = getattr(value, field.name)
                    if isinstance(inner, Refusal):
                        yield f"{info.name}.{name}.{field.name}", inner


#: The built-in classes a malformed argument raises. A capability refusal raises
#: ``CapabilityError`` with a code instead.
BUILTIN_REFUSALS = frozenset({"ValueError", "TypeError", "NotImplementedError"})

#: The wording of a refusal. A built-in raise whose text matches it either refuses a
#: capability, which needs a code, or names a malformed argument in refusal wording, which
#: the allow list below records with its reason.
REFUSAL_VOCABULARY = re.compile(
    r"is not supported|are not supported|is refused|refused|not implemented"
    r"|cannot be estimated|no derivation|use .* instead"
    r"|are not combined|does not support|not pathwise|has no|only",
    re.IGNORECASE | re.DOTALL,
)

#: The reason of an allow-list entry for a raise that checks the realized sample split.
_SPLIT = (
    "a realized split leaves a fold without the rows a model needs: a statement about the "
    "sample, which the caller corrects with the data or the fold count, and no capability"
)
#: The reason of an allow-list entry for an invariant of a private function.
_INTERNAL = (
    "an invariant of a private function that no public call reaches with these arguments; "
    "the public estimators refuse the request earlier with a coded error"
)
#: The reason of an allow-list entry for a value or type outside an argument's domain.
_MALFORMED = "a malformed argument: a value or a type outside the argument's domain"

#: Every built-in raise that uses refusal wording, keyed by the file and a fragment of its
#: text. The value says why the raise reports a malformed argument and refuses no capability.
BUILTIN_ALLOWED: dict[tuple[str, str], str] = {
    (
        "src/cleverly/learners/pooled_hazard.py",
        "the hazard fit has no positive weight",
    ): "PooledHazardLogistic.fit_hazards malformed argument (X142 Part I): sample weights "
    "that are all zero give the pooled likelihood no term to fit; the density routes pass "
    "the data's positive weights, so only a direct call with zero weights reaches it",
    (
        "src/cleverly/validation/_learner_families.py",
        "the trial effect's refit is priced on the fit's own rows only",
    ): "trial-effect refit preview internal invariant (X179-F1): price_checks reports a "
    "subsample ladder on an ATMLE fit as not priced before any preview, so the private "
    "_planned_refit only ever sees the fit's own rows; any other data is a malformed call",
    (
        "src/cleverly/estimators/targeting.py",
        "stacking a submodel that carries a fitting form is not supported",
    ): "stacked-submodel internal invariant (X158-F2): no reduction pairs with the "
    "continuous-dose working model, the one submodel with a fitting form, and map_arms and "
    "_stacked refuse that composition with a coded error before stacking, so reaching this "
    "raise is a malformed private call",
    (
        "src/cleverly/sensitivity/positivity.py",
        "bounds is empty, so the curve has no row to evaluate",
    ): "truncation_curve malformed argument (X177-F2): an explicit empty grid names no bound "
    "to evaluate, so the call is malformed; bounds=None gives the default grid",
    (
        "src/cleverly/sensitivity/_balance_bands.py",
        "the bounded treatment probabilities the balance weights divide by must be finite",
    ): "balance redraw internal invariant (X177-F4): a valid fit's bounded probabilities are "
    "positive and finite, so a zero or non-finite one is a malformed layout passed to the "
    "private pass, not a composition the library declines",
    (
        "src/cleverly/sensitivity/_balance_bands.py",
        "and a survey design's bands use the design variance instead",
    ): "balance draws= malformed argument (X132 designs): on a fit drawn by design the band "
    "is the design variance, so draws= takes only None or 0 there, as on a clustered fit; a "
    "positive count is outside the argument's domain, and the table still prints",
    (
        "src/cleverly/validation/simulation.py",
        "is not a replication outcome that DirectoryCheckpoint wrote",
    ): "DirectoryCheckpoint malformed input (X178): a file in the checkpoint directory that "
    "DirectoryCheckpoint did not write is a misdirected path, not a composition the library "
    "declines",
    (
        "src/cleverly/survival/cox.py",
        "but the learner has no attribute",
    ): "_clone malformed learner: a user subclass of CoxHazard or StratifiedNelsonAalen whose "
    "__init__ does not store an argument under its own name breaks the scikit-learn estimator "
    "convention; it is a malformed learner object, not a composition the library declines",
    (
        "src/cleverly/validation/nuisance.py",
        "this fit has no inverse-weight reading",
    ): "an accessor of a built report asked for a table the report does not hold; the "
    "refusal itself is the reading's omission, and inverse_weight_calibration() raises it as "
    "a CapabilityError with its reason code",
    (
        "src/cleverly/validation/longitudinal.py",
        "this fit has no inverse-weight reading",
    ): "the longitudinal report's accessor of the same kind (X132 Part B): it asks for a table "
    "the report does not hold, and inverse_weight_calibration() raises the reading's omission "
    "as a CapabilityError with its reason code",
    (
        "src/cleverly/inference/influence.py",
        "the replicate variance replaces the centred curve variance only",
    ): "make_estimate internal invariant: only the survival engines pass the switched rule or "
    "a predictable variance, and no survival or longitudinal fit reaches make_estimate with a "
    "replicate design: the continuous-time engines refuse replicates= (roadmap X6), and the "
    "longitudinal estimators stamp their centred estimates with replicate_estimates after the "
    "fit",
    (
        "src/cleverly/_support_families/_build.py",
        "density_bins is read only with density_learner",
    ): "long_row declaration check: a support row built at import with a bin count and no "
    "density learner is a malformed row declaration, which no user argument reaches",
    (
        "src/cleverly/survival/_longitudinal_nuisance.py",
        "the private weight seam fits one-member libraries only",
    ): "a private test seam that no public argument reaches; a caller cannot meet it",
    (
        "src/cleverly/sensitivity/balance_time.py",
        "distances= applies to over='all' only",
    ): "BalanceOverTime.average argument: distances= paired with another over= is a malformed "
    "call of the report's own method, and no estimator capability is involved",
    (
        "src/cleverly/sensitivity/balance_time.py",
        "This fit's balance has no",
    ): "BalanceOverTime diagnostic= argument: a name the report holds no rows for (joint on a "
    "longitudinal fit) is a malformed argument; a check the fit omits raises a coded "
    "CapabilityError just above",
    (
        "src/cleverly/_support.py",
        "only a direct representer's point MTP key names its policy_form",
    ): "riesz_options argument: a private support-key builder called with an option the "
    "representer does not carry is a malformed call inside the package; no public argument "
    "reaches it",
    (
        "src/cleverly/datasets/synthetic.py",
        "This is refused rather than clipped",
    ): "make_* generator argument: an outcome_mean outside the probability range is a "
    "malformed argument of a data generator, and no estimator capability is involved",
    **{
        (path, "_SECOND_MOMENT_CLUSTER_REFUSAL"): "low-level guard on a covariance_rule and "
        "cluster pair: every fit that declares the second-moment rule (the stacked "
        "natural-course mean) refuses id= upstream with a coded CapabilityError, so only a "
        "direct call with a malformed pair reaches it"
        for path in ("src/cleverly/inference/influence.py", "src/cleverly/inference/results.py")
    },
    **{
        (path, "FOLD_PARTITION_REFUSAL"): "low-level guard on a fold-evaluated estimate and "
        "cluster pair (X148-F7): every clustered fold-evaluated fit attaches its validation "
        "partition to each estimate, and a median-combined fit reads its draws, which carry it, "
        "so only a direct call with an estimate stripped of its partition reaches it"
        for path in ("src/cleverly/inference/influence.py", "src/cleverly/inference/results.py")
    },
    (
        "src/cleverly/inference/cluster.py",
        "the fold-centred form is defined for independent rows only",
    ): "FoldPartition argument: the fold-centred form is the adaptive TMLE's cv variance, "
    "which has no cluster argument, so a partition carrying both is a malformed record built "
    "by hand",
    (
        "src/cleverly/inference/influence.py",
        "defined for independent rows only",
    ): "low-level guard on a covariance_rule and cluster pair: every fit with "
    "variance='policy_weighted' refuses id= upstream with a coded CapabilityError, so only a "
    "direct call of make_estimate with a malformed pair reaches it",
    ("src/cleverly/datasets/exact_times.py", "death_prevented has no restricted means"): "truth "
    "function argument: the death-free risks have no restricted-mean truth, so asking for both "
    "is a malformed argument of an exact-truth helper, and no estimator capability is involved",
    ("src/cleverly/datasets/longitudinal.py", "can only take a step function"): "data "
    "generator argument: a rule whose jump is not at split= is a malformed argument of a "
    "generator, and no estimator capability is involved",
    ("src/cleverly/datasets/recovery.py", "which is not in the binary history"): "truth "
    "function argument: a rule that reads a column outside the decision's binary history is a "
    "malformed argument of an exact-truth helper, and no estimator capability is involved",
    ("src/cleverly/datasets/synthetic.py", "rows were selected; raise n_population"): "data "
    "generator argument: too small a population for the requested sample is a malformed "
    "argument of a generator",
    (
        "src/cleverly/longitudinal/hazard.py",
        "pseudo_learner= is not used with survival_model='hazard'",
    ): "an unused learner argument (H6): a hazard fit on a design with baseline covariates "
    "only fits no pseudo-outcome, so the argument is malformed for that fit and no "
    "estimator capability is missing",
    ("src/cleverly/estimators/_nuisance.py", "constant_folds applies to a binary"): _INTERNAL,
    ("src/cleverly/estimators/_nuisance.py", "dose-response curve has no per-arm"): _INTERNAL,
    ("src/cleverly/estimators/_nuisance.py", "fit_treatment=False only supports"): _INTERNAL,
    ("src/cleverly/estimators/_nuisance.py", "has no trainable rows for a nuisance"): _SPLIT,
    (
        "src/cleverly/longitudinal/sequential.py",
        "is not a deterministic categorical node",
    ): _INTERNAL,
    ("src/cleverly/estimators/_strata.py", "has no trainable rows for the outcome-adaptive"): (
        _SPLIT
    ),
    ("src/cleverly/estimators/_strata.py", "has no trainable rows for a reduced"): _SPLIT,
    ("src/cleverly/estimators/ctmle.py", "has no observed training outcomes"): _SPLIT,
    ("src/cleverly/estimators/ctmle.py", "has no trainable rows for a nuisance"): _SPLIT,
    ("src/cleverly/estimators/reduced.py", "has no trainable rows for a reduced"): _SPLIT,
    ("src/cleverly/estimators/reduced.py", "has no trainable rows for a nuisance"): _SPLIT,
    ("src/cleverly/estimators/reduced.py", "constant_folds applies to a binary"): _INTERNAL,
    **{
        ("src/cleverly/estimators/ctmle.py", f"{name}= only applies to strategy="): "a "
        "malformed argument: the option belongs to another strategy of the same estimator"
        for name in ("candidates", "ordering", "preorder", "oat_design", "lambdas")
    },
    ("src/cleverly/estimators/reduced.py", "must contain only finite values"): _MALFORMED,
    ("src/cleverly/estimators/targeting.py", "intervention that defines it; this"): (_INTERNAL),
    ("src/cleverly/estimators/targeting.py", "the foldwise slabs carry no reduced"): _INTERNAL,
    ("src/cleverly/estimators/targeting.py", "does not support foldwise slabs"): _INTERNAL,
    ("src/cleverly/estimators/targeting.py", "model that defines them; this"): (_INTERNAL),
    ("src/cleverly/estimators/targeting.py", "regressions that define them; this"): (_INTERNAL),
    ("src/cleverly/estimators/targeting.py", "has no five-regression refit"): _INTERNAL,
    ("src/cleverly/estimators/targeting.py", "does not support evaluation companions"): (
        "an invariant of a private function: DRTMLE refuses evaluation= with missing "
        "outcomes earlier with a coded CapabilityError"
    ),
    ("src/cleverly/estimators/tmle.py", "Retarget with the DRTMLE that fitted them"): "a "
    "malformed argument of retarget(): nuisances from another estimator, with the call "
    "that takes them in the message",
    ("src/cleverly/estimators/tmle.py", "reduction record has no observation bound"): (_INTERNAL),
    ("src/cleverly/fluctuation/iterative.py", "the fluctuation has nothing to fit"): "a "
    "statement about the sample: no outcome is observed",
    ("src/cleverly/fluctuation/_stacked.py", "the fluctuation has nothing to fit"): "a "
    "statement about the sample: no outcome is observed (the stacked solver's copy of the "
    "iterative check)",
    ("src/cleverly/fluctuation/mechanism.py", "has no mechanism covariate"): _MALFORMED,
    ("src/cleverly/fluctuation/node_arms.py", "node arms move along node covariates only"): (
        _INTERNAL
    ),
    ("src/cleverly/inference/cluster.py", "Only an estimate whose status shows an interval"): (
        _INTERNAL
    ),
    (
        "src/cleverly/inference/influence.py",
        "Only an estimate whose status shows an interval",
    ): _INTERNAL,
    ("src/cleverly/inference/influence.py", "ratio estimands are only defined"): _INTERNAL,
    (
        "src/cleverly/inference/influence.py",
        "boundary-node supplement adds to the centred curve variance only",
    ): "low-level guard on a covariance_rule and node pair: LTMLE adds the boundary-node "
    "supplement only under the default variance (the reach check in longitudinal/estimator.py), "
    "so only a direct call of make_estimate with a malformed pair reaches it",
    ("src/cleverly/inference/influence.py", "pass a null inside the transform"): _MALFORMED,
    ("src/cleverly/inference/influence.py", "Call wald_test(null=...)"): _MALFORMED,
    ("src/cleverly/inference/influence.py", "the jackknife variance replaces"): _INTERNAL,
    ("src/cleverly/inference/influence.py", "the boundary-node supplement adds"): _INTERNAL,
    ("src/cleverly/inference/results.py", "has no finite value or slope"): _MALFORMED,
    ("src/cleverly/learners/_fitting.py", "has no predict_proba"): _MALFORMED,
    ("src/cleverly/learners/_l1_logistic.py", "lambdas must be a non-empty sequence"): (_MALFORMED),
    ("src/cleverly/sensitivity/_simulated_confounding_request.py", "contain only column"): (
        _MALFORMED
    ),
    ("src/cleverly/sensitivity/simulated_confounding.py", "must contain only numeric"): (
        _MALFORMED
    ),
    (
        "src/cleverly/sensitivity/_simulated_confounding_continuous.py",
        "a grouped replay model has no atom at an observed time",
    ): "an internal invariant, not a request: a fitted replay model has a jump at every "
    "observed time (check_models), so this raises only for a hand-built step model; the "
    "surface records it as each moved cell's failure",
    ("src/cleverly/validation/refute.py", "support only failure_policy='fail'"): "a "
    "malformed argument: the field's declared type admits 'fail' alone",
    ("src/cleverly/validation/refute.py", "has no empirical draw records"): _INTERNAL,
    ("src/cleverly/validation/refute.py", "this report holds a fail-only check"): "a malformed "
    "use, not a request: bool() of a report whose fail-only test stated no verdict has no "
    "truth value, as Python's protocol for an undefined truth raises TypeError; the message "
    "names report.passed as the reading to use",
    ("src/cleverly/validation/simulation.py", "so the fit has no level to select"): (_MALFORMED),
    (
        "src/cleverly/sensitivity/missingness.py",
        "the point-only tilt reads a fit of one draw",
    ): "point-only tilt internal invariant (X176-F4): tipping_gamma calls the point-only path "
    "only after checking the fit has one draw, so another count is a private-caller error",
    ("src/cleverly/plotting/_forest.py", "forest() has nothing to draw"): "an empty input, "
    "not a request: the results hold no estimate (a shift or incremental fit that returned "
    "none), so there is no row to draw; the fit side owns why it is empty (X180-F1)",
    ("src/cleverly/plotting/_curves.py", "curve() has nothing to draw"): "an empty input, "
    "not a request: the result holds no estimate, so there is no point to draw (X180-F1)",
    ("src/cleverly/plotting/_curves.py", "choose among the views and regimens"): "a "
    "malformed argument: scale=, measure=, cause=, regimens=, labels= and time_label= select "
    "within a fit over time, and the result given is not one, so the values name nothing "
    "(X180-F7)",
}


@dataclass(frozen=True)
class BuiltinHit:
    """One built-in raise whose text reads as a refusal, with where it is."""

    path: str
    line: int
    kind: str
    text: str


def builtin_refusal_hits(modules: list[tuple[str, ast.Module]]) -> list[BuiltinHit]:
    """Every built-in raise whose literal text matches the refusal vocabulary.

    The text is every string constant in the call, f-string parts included. An argument
    that is a bare name ending in ``REFUSAL`` is a hit too, because the text of a refusal
    constant is a refusal whatever it says.

    Parameters
    ----------
    modules : list of tuple of str and ast.Module
        The parsed package.

    Returns
    -------
    list of BuiltinHit
        One entry per matching raise.
    """
    hits = []
    for path, module in modules:
        for node in ast.walk(module):
            if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)):
                continue
            call = node.exc
            if not (isinstance(call.func, ast.Name) and call.func.id in BUILTIN_REFUSALS):
                continue
            text = "".join(
                part.value
                for argument in call.args
                for part in ast.walk(argument)
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            )
            names = [
                argument.id
                for argument in call.args
                if isinstance(argument, ast.Name) and argument.id.endswith("REFUSAL")
            ]
            if REFUSAL_VOCABULARY.search(text) or names:
                hits.append(BuiltinHit(path, node.lineno, call.func.id, text or names[0]))
    return hits


def unreviewed_builtin_hits(
    hits: list[BuiltinHit], allowed: dict[tuple[str, str], str]
) -> list[BuiltinHit]:
    """The hits that no allow-list entry covers.

    Parameters
    ----------
    hits : list of BuiltinHit
        The built-in raises that read as a refusal.
    allowed : dict
        The allow list, keyed by file and text fragment.

    Returns
    -------
    list of BuiltinHit
        The hits whose file and text match no key.
    """
    return [
        hit
        for hit in hits
        if not any(hit.path == path and fragment in hit.text for path, fragment in allowed)
    ]


@pytest.fixture(scope="module")
def modules() -> list[tuple[str, ast.Module]]:
    return list(_modules())


class TestTheConstructionRule:
    def test_every_coded_error_names_its_reason(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        findings = construction_findings(modules)
        assert not findings, "\n".join(f"{f.path}:{f.line}: {f.rule}" for f in findings)

    def test_the_rule_sees_a_lazily_imported_subclass(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        assert "_EValueRefusal" in subclasses(modules, CODED_ROOTS)

    def test_the_rule_fails_a_bare_raise(self) -> None:
        source = ast.parse(
            "class CapabilityError(Exception): ...\n"
            "class Sub(CapabilityError): ...\n"
            "def f():\n    raise Sub('x')\n"
        )
        assert construction_findings([("synthetic.py", source)]) == [
            Finding("synthetic.py", 4, "names no reason=")
        ]

    def test_the_rule_fails_a_helper_whose_code_has_a_default(self) -> None:
        source = ast.parse(
            "class CapabilityError(Exception): ...\n"
            "def refuse(*, reason=None):\n    raise CapabilityError('x', reason=reason)\n"
        )
        assert construction_findings([("synthetic.py", source)]) == [
            Finding("synthetic.py", 3, "reason has a default")
        ]

    def test_every_roadmap_id_is_a_literal_with_a_heading(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        roadmap = ROADMAP.read_text(encoding="utf-8")
        problems = []
        for path, line, value in roadmap_ids(modules):
            if isinstance(value, ast.Constant) and value.value is None:
                continue
            if isinstance(value, ast.Name | ast.Attribute):
                # A helper forwards its caller's id, and a status record holds its own.
                continue
            if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
                problems.append(f"{path}:{line}: roadmap= is neither a string literal nor a name")
                continue
            heading = re.compile(rf"^#{{2,4}} {re.escape(value.value)}\. ", re.MULTILINE)
            if not heading.search(roadmap):
                problems.append(f"{path}:{line}: {value.value} has no heading in docs/roadmap.md")
        assert not problems, "\n".join(problems)


class TestOnlyAGapNamesARoadmapItem:
    def test_no_literal_roadmap_id_sits_beside_another_code(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        findings = roadmap_code_findings(modules)
        assert not findings, "\n".join(f"{f.path}:{f.line}: {f.rule}" for f in findings)

    def test_no_module_level_record_names_an_item_beside_another_code(self) -> None:
        records = list(module_refusals())
        # The walk reaches records in modules that ``import cleverly`` does not import.
        assert any(name.startswith("cleverly.sensitivity.evalue.") for name, _ in records)
        wrong = [
            f"{name}: {record.reason.value} names {record.roadmap}"
            for name, record in records
            if record.roadmap is not None and record.reason.name not in GAP_CODES
        ]
        assert not wrong, "\n".join(wrong)

    @pytest.mark.parametrize(
        ("source", "count"),
        [
            ("Refusal(RefusalReason.DIFFERENT_ESTIMAND, 'x.', 'y.', roadmap='F5')", 1),
            ("CapabilityError('x.', reason=RefusalReason.API_REDIRECTION, roadmap='X57')", 1),
            ("refuse('x.', 'y.', code=RefusalReason.INVALID_DECLARATION, roadmap='F2')", 1),
            ("Refusal(RefusalReason.IMPLEMENTATION_GAP, 'x.', 'y.', roadmap='F5')", 0),
            ("CapabilityError('x.', reason=RefusalReason.INFERENCE_GAP, roadmap='F2')", 0),
            ("CapabilityError('x.', reason=code, roadmap='F2')", 0),
            ("Refusal(RefusalReason.DIFFERENT_ESTIMAND, 'x.', 'y.', roadmap=None)", 0),
        ],
    )
    def test_the_check_sees_a_literal_code(self, source: str, count: int) -> None:
        module = ast.parse(source)
        assert len(roadmap_code_findings([("synthetic.py", module)])) == count


class TestEveryImplementationGapNamesAnItem:
    """An ``implementation_gap`` message names the roadmap item that tracks the gap."""

    def test_every_literal_gap_names_a_roadmap_id(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        findings = unnamed_gap_findings(modules)
        assert not findings, "\n".join(f"{f.path}:{f.line}: {f.rule}" for f in findings)

    def test_every_module_level_gap_record_names_a_roadmap_id(self) -> None:
        records = list(module_refusals())
        unnamed = [
            name
            for name, record in records
            if record.reason is RefusalReason.IMPLEMENTATION_GAP and record.roadmap is None
        ]
        assert not unnamed, "\n".join(unnamed)

    @pytest.mark.parametrize(
        ("source", "rule"),
        [
            ("Refusal(RefusalReason.IMPLEMENTATION_GAP, 'x.', 'y.')", "names no roadmap="),
            (
                "CapabilityError('x.', reason=RefusalReason.IMPLEMENTATION_GAP, alternative='y.')",
                "names no roadmap=",
            ),
            (
                "refuse('x.', 'y.', code=RefusalReason.IMPLEMENTATION_GAP, roadmap=None)",
                "sets roadmap=None",
            ),
        ],
    )
    def test_the_check_fails_a_gap_without_an_item(self, source: str, rule: str) -> None:
        module = ast.parse(source)
        assert unnamed_gap_findings([("synthetic.py", module)]) == [
            Finding("synthetic.py", 1, rule)
        ]

    @pytest.mark.parametrize(
        "source",
        [
            "Refusal(RefusalReason.IMPLEMENTATION_GAP, 'x.', 'y.', roadmap='X60')",
            "CapabilityError('x.', reason=RefusalReason.IMPLEMENTATION_GAP, roadmap=item)",
            "refuse('x.', 'y.', code=RefusalReason.IMPLEMENTATION_GAP, roadmap=pick(a))",
            "CapabilityError('x.', reason=RefusalReason.INFERENCE_GAP, roadmap=None)",
            "CapabilityError('x.', reason=code)",
        ],
    )
    def test_the_check_passes_a_named_or_forwarded_item(self, source: str) -> None:
        assert unnamed_gap_findings([("synthetic.py", ast.parse(source))]) == []

    def test_the_runtime_check_sees_a_record_without_an_item(self) -> None:
        record = Refusal(RefusalReason.IMPLEMENTATION_GAP, "x.", alternative=NO_ALTERNATIVE)
        assert record.roadmap is None
        assert "docs/roadmap.md" not in record.message()


class TestTheRecord:
    @pytest.mark.parametrize(
        "reason",
        [reason for reason in RefusalReason if reason is not RefusalReason.INVALID_DECLARATION],
    )
    def test_a_code_other_than_invalid_declaration_needs_an_alternative(
        self, reason: RefusalReason
    ) -> None:
        with pytest.raises(TypeError, match="alternative"):
            Refusal(reason, "The condition failed.")

    def test_an_invalid_declaration_needs_no_alternative(self) -> None:
        refusal = Refusal(RefusalReason.INVALID_DECLARATION, "The column is missing.")
        assert refusal.message() == "The column is missing."

    def test_the_message_names_the_roadmap_item_once(self) -> None:
        named = Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "F21 in docs/roadmap.md reopens this.",
            alternative="Fit it in sample.",
            roadmap="F21",
        )
        assert named.message().count("F21") == 1
        unnamed = Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "The fold-specific update is not written.",
            alternative="Fit it in sample.",
            roadmap="F21",
        )
        assert unnamed.message() == (
            "The fold-specific update is not written. F21 in docs/roadmap.md tracks this. "
            "Fit it in sample."
        )

    @pytest.mark.parametrize(("roadmap", "named"), [("X5", "X53"), ("F2", "F21")])
    def test_an_id_inside_a_longer_id_does_not_count_as_named(
        self, roadmap: str, named: str
    ) -> None:
        refusal = Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            f"{named} in docs/roadmap.md holds a neighbouring request.",
            alternative="Fit it in sample.",
            roadmap=roadmap,
        )
        assert f"{roadmap} in docs/roadmap.md tracks this." in refusal.message()

    def test_no_alternative_is_a_sentence(self) -> None:
        assert NO_ALTERNATIVE.endswith(".")


def _error_classes() -> list[type[CleverlyError]]:
    """``CleverlyError`` and every subclass in the package, after all of it is imported.

    A study's own subclass is in the process only when that study is, so it is left out here, and
    the study's design test checks it.
    """
    import pkgutil

    import cleverly

    for info in pkgutil.walk_packages(cleverly.__path__, "cleverly."):
        if walkable(info.name):
            importlib.import_module(info.name)
    found: list[type[CleverlyError]] = []
    stack: list[type[CleverlyError]] = [CleverlyError]
    while stack:
        cls = stack.pop()
        if cls not in found:
            found.append(cls)
            stack.extend(cls.__subclasses__())
    found = [cls for cls in found if cls.__module__.split(".")[0] == "cleverly"]
    return sorted(found, key=lambda cls: cls.__name__)


def _evalue_refusal() -> CleverlyError:
    from cleverly.assessment import AssessmentStatus
    from cleverly.sensitivity.evalue import _EValueRefusal

    return _EValueRefusal(
        AssessmentStatus.UNAVAILABLE,
        "The E-value needs a ratio.",
        reason=RefusalReason.INFERENCE_GAP,
        alternative="Request rr.",
    )


def _forbidden_read() -> CleverlyError:
    from cleverly.interventions.policy import ForbiddenRead

    return ForbiddenRead("D2")


def _limit_refused() -> CleverlyError:
    # The study harness's refusal of a primary draw, a DataError of its own whose constructor
    # takes the scenario and the refused limits (tests/studies/_learned_rule_ovb_limits_law.py).
    from tests.studies._learned_rule_ovb_limits_law import LimitRefused

    return LimitRefused("S5", {"z0_lower": "fold_norm_precision"})


#: How to build a class whose constructor takes more than the record's parts.
_ERROR_BUILDERS = {
    "_EValueRefusal": _evalue_refusal,
    "ForbiddenRead": _forbidden_read,
    "LimitRefused": _limit_refused,
}


class TestTheErrors:
    @pytest.mark.parametrize(
        "cls",
        [DataError, MethodConfigurationError, LongitudinalError, NotFittedError, CleverlyError],
    )
    def test_a_class_with_a_default_takes_invalid_declaration(
        self, cls: type[CleverlyError]
    ) -> None:
        assert cls("The column is missing.").refusal.reason is RefusalReason.INVALID_DECLARATION

    def test_a_capability_error_needs_a_code(self) -> None:
        with pytest.raises(TypeError, match="reason="):
            CapabilityError("The composition is not written.")

    def test_the_text_is_the_record_s_message(self) -> None:
        error = CapabilityError(
            "The fold update is not written.",
            reason=RefusalReason.API_REDIRECTION,
            alternative="Use targeting_scheme='pooled'.",
        )
        assert str(error) == error.refusal.message()

    def test_a_record_and_its_parts_do_not_mix(self) -> None:
        refusal = Refusal(RefusalReason.INVALID_DECLARATION, "x.")
        with pytest.raises(TypeError, match="not both"):
            CapabilityError("y.", refusal=refusal)

    @pytest.mark.parametrize("cls", _error_classes(), ids=lambda cls: cls.__name__)
    def test_every_error_class_survives_pickle(self, cls: type[CleverlyError]) -> None:
        """Every subclass in the package, so one with a constructor of its own fails here."""
        build = _ERROR_BUILDERS.get(cls.__name__)
        error = (
            build()
            if build is not None
            else cls(
                "The fold update is not written.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Fit it in sample.",
                roadmap="F21",
            )
        )
        loaded = pickle.loads(pickle.dumps(error))
        assert type(loaded) is type(error)
        assert loaded.refusal == error.refusal
        assert str(loaded) == str(error)
        assert vars(loaded) == vars(error)

    def test_the_class_walk_reaches_every_class(self) -> None:
        names = {cls.__name__ for cls in _error_classes()}
        assert {
            "CleverlyError",
            "CapabilityError",
            "DataError",
            "LongitudinalError",
            "MethodConfigurationError",
            "NotFittedError",
            "_EValueRefusal",
        } <= names

    def test_a_subclass_with_its_own_constructor_survives_pickle(self) -> None:
        from cleverly.assessment import AssessmentStatus
        from cleverly.sensitivity.evalue import _EValueRefusal

        error = _EValueRefusal(
            AssessmentStatus.UNAVAILABLE,
            "The E-value needs a ratio.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Request rr.",
        )
        loaded = pickle.loads(pickle.dumps(error))
        assert loaded.status == error.status
        assert loaded.refusal == error.refusal

    def test_the_record_survives_a_worker_re_raise(self) -> None:
        from joblib import Parallel, delayed

        def refuse() -> None:
            raise CapabilityError(
                "The fold update is not written.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Fit it in sample.",
            )

        with pytest.raises(CapabilityError) as raised:
            Parallel(n_jobs=2, backend="loky")(delayed(refuse)() for _ in range(2))
        assert raised.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP


class TestTheBuiltinRefusalScan:
    def test_every_builtin_that_reads_as_a_refusal_is_a_reviewed_malformed_argument(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        unreviewed = unreviewed_builtin_hits(builtin_refusal_hits(modules), BUILTIN_ALLOWED)
        assert not unreviewed, "\n".join(
            f"{hit.path}:{hit.line}: {hit.kind}({hit.text[:80]!r}) reads as a capability "
            "refusal. Raise CapabilityError with a reason code, or record why it is a "
            "malformed argument in BUILTIN_ALLOWED"
            for hit in unreviewed
        )

    def test_every_allow_list_entry_matches_a_hit_and_states_a_reason(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        hits = builtin_refusal_hits(modules)
        stale = [
            key
            for key in BUILTIN_ALLOWED
            if not any(hit.path == key[0] and key[1] in hit.text for hit in hits)
        ]
        assert not stale, f"allow-list entries that match no raise: {stale}"
        assert all(reason.strip() for reason in BUILTIN_ALLOWED.values())

    def test_the_scan_sees_a_known_hit(self, modules: list[tuple[str, ast.Module]]) -> None:
        paths = {hit.path for hit in builtin_refusal_hits(modules)}
        assert "src/cleverly/datasets/synthetic.py" in paths

    @pytest.mark.parametrize(
        "raised",
        [
            'raise ValueError("x is not supported")',
            'raise TypeError("the option is refused")',
            'raise NotImplementedError("not implemented here")',
            'raise ValueError(f"{name} cannot be estimated for {kind}")',
            'raise ValueError("a" "b no derivation")',
            'raise ValueError("this fails; use y instead")',
            "raise ValueError(SOME_REFUSAL)",
            'raise ValueError("DRTMLE and CTMLE are not combined")',
            'raise ValueError("the fit does not support x")',
            'raise ValueError("that parameter is not pathwise differentiable")',
            'raise ValueError("a dose has none, so it has no arms")',
            'raise ValueError("bands take the centered rule only")',
        ],
    )
    def test_the_scan_fails_a_bare_builtin_refusal(self, raised: str) -> None:
        source = ast.parse(f"def f(name, kind):\n    {raised}\n")
        hits = builtin_refusal_hits([("synthetic.py", source)])
        assert len(hits) == 1
        assert unreviewed_builtin_hits(hits, BUILTIN_ALLOWED) == hits

    def test_the_second_moment_entry_does_not_cover_the_band_refusal(
        self, modules: list[tuple[str, ast.Module]]
    ) -> None:
        """The cluster-rule entry names two files, so a raise in the band module stays seen."""
        assert not [
            hit
            for hit in builtin_refusal_hits(modules)
            if hit.path == "src/cleverly/inference/multiplier.py"
        ]
        hit = BuiltinHit(
            "src/cleverly/inference/multiplier.py",
            1,
            "ValueError",
            "_SECOND_MOMENT_CLUSTER_REFUSAL",
        )
        assert unreviewed_builtin_hits([hit], BUILTIN_ALLOWED) == [hit]

    def test_the_scan_passes_a_reviewed_entry_and_a_plain_argument_error(self) -> None:
        source = ast.parse(
            "def f():\n"
            "    raise ValueError('x is not supported')\n"
            "def g():\n"
            "    raise ValueError('alpha must lie in (0, 1)')\n"
            "def h():\n"
            "    raise CapabilityError('x is not supported', reason=None)\n"
        )
        hits = builtin_refusal_hits([("synthetic.py", source)])
        assert [hit.line for hit in hits] == [2]
        allowed = {("synthetic.py", "x is not supported"): "a malformed argument"}
        assert unreviewed_builtin_hits(hits, allowed) == []
        assert unreviewed_builtin_hits(hits, {("other.py", "x is not supported"): "r"}) == hits
