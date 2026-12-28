"""Every builder of an estimate records its outcome family, or is named as leaving it out."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


#: The call sites that record the outcome family, and those that leave it ``None`` by decision
#: (plan 3.1). A derived estimate takes the family its inputs share. Each entry is
#: ``(path, enclosing function)``.
STAMPED = {
    ("src/cleverly/estimators/_strata.py", "stratum_mixture"),
    ("src/cleverly/longitudinal/structural.py", "build"),
    ("src/cleverly/effect_curves.py", "estimate"),
    ("src/cleverly/estimators/iptw.py", "_assemble"),
    ("src/cleverly/estimators/iptw.py", "with_error"),
    ("src/cleverly/estimators/atmle_result.py", "fit_trial_effect"),
    ("src/cleverly/longitudinal/estimator.py", "_estimates"),
    ("src/cleverly/longitudinal/estimator.py", "_msm_estimates"),
    ("src/cleverly/longitudinal/blip.py", "_estimates"),
    ("src/cleverly/estimators/tmle.py", "_stratum_estimates"),
}


#: Left ``None``: a dose-response point has a continuous treatment; a custom target's
#: functional need not be an outcome mean (the TMLE loop stamps only built-in targets after
#: ``finish``); a sensitivity tilt is a sensitivity quantity; ``ratio_estimates`` has no caller;
#: a continuous-time risk reads no outcome column, and its ``bounds`` alone put its interval on
#: the logit scale, for the baseline engine and for the continuous-time longitudinal TMLE alike.
#: A mediation block keeps the normal reference its ``mediation-static`` and
#: ``mediation-incremental`` calibrations validated.
LEFT_NONE = {
    ("src/cleverly/estimators/mediation.py", "_static_estimates"),
    ("src/cleverly/estimators/mediation.py", "_incremental_estimates"),
    ("src/cleverly/estimators/dose_response.py", "_target"),
    ("src/cleverly/targets/base.py", "finish"),
    ("src/cleverly/targets/base.py", "finish_unscaled"),
    ("src/cleverly/sensitivity/_tilt_targeting.py", "finish"),
    ("src/cleverly/inference/influence.py", "ratio_estimates"),
    ("src/cleverly/survival/result.py", "build_estimates"),
    ("src/cleverly/survival/longitudinal_result.py", "build"),
}


#: Builders that carry the family of their inputs.
DERIVED = {
    ("src/cleverly/estimators/base.py", "_unreported_ratio"),
    ("src/cleverly/inference/influence.py", "make_estimate"),
    ("src/cleverly/inference/influence.py", "median_estimates"),
    ("src/cleverly/inference/results.py", "smooth_contrast"),
    ("src/cleverly/inference/results.py", "transform_estimate"),
    ("src/cleverly/inference/results.py", "ratio_contrast"),
    # The fold-evaluated estimate takes the family of the whole-sample estimate of its name
    # (``_carry_cell_status``).
    ("src/cleverly/estimators/tmle.py", "_average_over_folds"),
    # A two-phase estimate rebuilt at its augmented or reweighted curve keeps the family, the
    # status and the bounds of the second pass's estimate of the same name.
    ("src/cleverly/estimators/two_phase.py", "_rebuilt"),
}


def _call_sites() -> set[tuple[str, str]]:
    sites = set()
    for path in sorted((ROOT / "src" / "cleverly").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        relative = path.relative_to(ROOT).as_posix()
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in ("make_estimate", "ParameterEstimate")
                ):
                    sites.add((relative, function.name))
    return sites


def test_every_estimate_builder_has_a_family_decision() -> None:
    sites = _call_sites()
    # An inner function is reported with its enclosing ones too; each site needs one decision.
    decided = STAMPED | LEFT_NONE | DERIVED
    undecided = {site for site in sites if site not in decided}
    enclosing = {
        site
        for site in undecided
        if any(other[0] == site[0] and other in decided for other in sites)
    }
    assert not undecided - enclosing, sorted(undecided - enclosing)
    assert decided <= sites, sorted(decided - sites)


def test_every_stamped_site_passes_a_family() -> None:
    for path, name in STAMPED:
        source = (ROOT / path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        function = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        )
        text = ast.get_source_segment(source, function) or ""
        assert re.search(r"outcome_family\s*=", text), (path, name)
