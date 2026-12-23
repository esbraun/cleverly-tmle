"""``skew_interval``: an estimate that opts in to the skew-widened t whatever its outcome family.

A dose-response pair of a binary outcome has a signed kernel weight, so it takes neither the
range-logit interval nor, by its outcome family, the skew-widened t. The flag gives it the
second (X290). The tests recompute the limits by hand on curves skewed to each side, check that
each exclusion of the rule wins over the flag and leaves no unused df behind, and follow the flag
through every place that copies an estimate.
"""

from __future__ import annotations

import ast
import importlib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.inference import Transform, make_estimate
from cleverly.inference.influence import ParameterEstimate, median_estimates
from cleverly.inference.results import ratio_contrast, smooth_contrast, transform_estimate
from cleverly.sensitivity._limits import bound_limits
from tests.unit._source_mutation import mutate

influence_module = importlib.import_module("cleverly.inference.influence")
SRC = Path(influence_module.__file__).resolve().parents[1]

#: Two heavy rows on one side: a positive acceleration, and its mirror a negative one.
RIGHT = np.array([6.0, 4.0, *([-0.5] * 20)])
LEFT = -RIGHT


def flagged(curve: np.ndarray = RIGHT, psi: float = 0.4, **changes: Any) -> ParameterEstimate:
    """A level estimate that carries the flag and no outcome family, as a dose pair does."""
    options: dict[str, Any] = {
        "n": curve.size,
        "scale": "level",
        "rule_widened": False,
        "skew_interval": True,
        **changes,
    }
    return make_estimate("pair", psi, curve, **options)


def by_hand(curve: np.ndarray, psi: float, alpha: float = 0.05) -> tuple[float, float]:
    """The skew-widened limits from the curve alone, without the package's helpers.

    ``psi - se max(t, t - a K)`` and ``psi + se max(t, t + a K)``, with ``K = 2 z^2 + 1``, the
    acceleration ``a = sum d^3 / (6 (sum d^2)^1.5)`` and the moment df floored at 5.
    """
    d = curve - curve.mean()
    squares = d**2
    se = np.sqrt(squares.sum() / (d.size - 1) / d.size)
    df = max(2.0 * squares.sum() ** 2 / ((squares - squares.mean()) ** 2).sum(), 5.0)
    a = (d**3).sum() / (6.0 * squares.sum() ** 1.5)
    t = stats.t.ppf(1.0 - alpha / 2.0, df)
    k = 2.0 * stats.norm.ppf(1.0 - alpha / 2.0) ** 2 + 1.0
    return float(psi - se * max(t, t - a * k)), float(psi + se * max(t, t + a * k))


# ------------------------------------------------------------------------------ the rule


@pytest.mark.parametrize("curve", [RIGHT, LEFT], ids=["right", "left"])
def test_the_flag_gives_the_skew_widened_t_of_the_curve(curve: np.ndarray) -> None:
    estimate = flagged(curve)
    assert estimate.interval_scale == "skew_t"
    assert estimate.ci == pytest.approx(by_hand(curve, 0.4), rel=1e-12)
    assert estimate.effective_df == max(estimate.small_sample_df, 5.0)
    below, above = estimate.psi - estimate.ci[0], estimate.ci[1] - estimate.psi
    # The longer side is the one the heavy rows push the estimate's own error toward.
    assert (above > below + 0.05) if curve is RIGHT else (below > above + 0.05)
    plain = flagged(curve, skew_interval=False)
    assert (plain.interval_scale, plain.effective_df) == ("identity", None)
    assert estimate.ci[0] < plain.ci[0] < plain.ci[1] < estimate.ci[1]
    # Only the interval and its df move.
    assert (estimate.psi, estimate.variance) == (plain.psi, plain.variance)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("curve", [RIGHT, LEFT], ids=["right", "left"])
def test_the_test_inverts_the_interval(curve: np.ndarray, side: int) -> None:
    estimate = flagged(curve)
    outward = -1.0 if side == 0 else 1.0
    limit = estimate.ci[side]
    assert estimate.wald_test(null=limit + outward * 1e-3).pvalue <= estimate.alpha
    assert estimate.wald_test(null=limit - outward * 1e-3).pvalue > estimate.alpha


@pytest.mark.parametrize(
    ("owner", "name", "edit"),
    [
        (ParameterEstimate, "_acceleration", ("return curve_acc", "return -curve_acc")),
        (
            ParameterEstimate,
            "_acceleration",
            ("return curve_acceleration(", "return 0.0 * curve_acceleration("),
        ),
        (
            ParameterEstimate,
            "_asymmetric_interval",
            ("df, acceleration = reference", "df, acceleration = None, reference[1]"),
        ),
        (
            ParameterEstimate,
            "effective_df",
            ("return max(self.small_sample_df, 5.0)", "return self.small_sample_df"),
        ),
    ],
    ids=["flipped sign", "no acceleration", "normal quantile", "no df floor"],
)
def test_each_mutation_of_the_rule_breaks_the_hand_computation(
    owner: Any, name: str, edit: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # One heavy row gives a moment df below 5, so the floor binds too.
    curve = np.array([9.0, *([-0.3] * 29)])
    expected = by_hand(curve, 0.4)
    assert flagged(curve).small_sample_df < 5.0
    assert flagged(curve).ci == pytest.approx(expected, rel=1e-12)
    if name == "effective_df":
        source = _property_source(name)
        assert source.count(edit[0]) == 1
        namespace: dict[str, Any] = {}
        code = "from __future__ import annotations\n" + source.replace(*edit)
        exec(compile(code, "<mutated>", "exec"), vars(influence_module), namespace)
        monkeypatch.setattr(owner, name, namespace[name])
    else:
        mutate(monkeypatch, influence_module, owner, name, [edit])
    assert flagged(curve).ci != pytest.approx(expected, rel=1e-6)


def _property_source(name: str) -> str:
    """A property's source: ``inspect.getsource`` refuses a property object."""
    import inspect
    import textwrap

    return textwrap.dedent(inspect.getsource(getattr(ParameterEstimate, name).fget))


# ------------------------------------------------------------------------ the exclusions


def _range_logit() -> ParameterEstimate:
    return flagged(RIGHT / 20.0, bounds=(0.0, 1.0))


def _range_interval() -> ParameterEstimate:
    return flagged(RIGHT / 20.0, bounds=(0.0, 3.0), range_interval=True)


def _clustered() -> ParameterEstimate:
    return flagged(cluster=np.repeat(np.arange(11), 2))


def _t_reference() -> ParameterEstimate:
    return flagged(reference_df=9.0)


def _curve_t() -> ParameterEstimate:
    return flagged(curve_t_reference=True)


def _ratio() -> ParameterEstimate:
    return flagged(scale="ratio", psi=1.5, log_psi=float(np.log(1.5)))


def _transformed() -> ParameterEstimate:
    return replace(flagged(), transform=Transform.log())


def _mover() -> ParameterEstimate:
    one = flagged(RIGHT / 20.0, psi=0.6, bounds=(0.0, 1.0))
    zero = flagged(LEFT / 30.0, psi=0.2, bounds=(0.0, 1.0))
    difference = make_estimate(
        "ate",
        0.6 - 0.2,
        one.influence_curve - zero.influence_curve,
        n=one.n,
        rule_widened=False,
        bounds=(-1.0, 1.0),
        skew_interval=True,
    )
    return influence_module.with_components(difference, one, zero)


EXCLUDED: dict[str, tuple[Callable[[], ParameterEstimate], str]] = {
    "range_logit": (_range_logit, "range_logit"),
    "range_interval": (_range_interval, "range_logit"),
    "clustered": (_clustered, "identity"),
    "t_reference": (_t_reference, "identity"),
    "curve_t": (_curve_t, "identity"),
    "ratio": (_ratio, "log"),
    "transformed": (_transformed, "log"),
    "mover": (_mover, "mover"),
}


@pytest.mark.parametrize("case", sorted(EXCLUDED))
def test_an_excluded_estimate_ignores_the_flag_and_prints_no_unused_df(case: str) -> None:
    build, scale = EXCLUDED[case]
    estimate = build()
    plain = replace(estimate, skew_interval=False)
    assert estimate.skew_interval and estimate.interval_scale == scale
    assert estimate.ci == plain.ci
    assert estimate.wald_test(null=0.5).pvalue == plain.wald_test(null=0.5).pvalue
    assert estimate.effective_df == plain.effective_df
    row, unflagged = estimate.to_dict(), plain.to_dict()
    assert row.get("effective_df") == unflagged.get("effective_df")


def test_a_gaussian_estimate_reads_the_same_with_and_without_the_flag() -> None:
    gaussian = flagged(outcome_family="gaussian", skew_interval=False)
    both = replace(gaussian, skew_interval=True)
    assert both.ci == gaussian.ci and both.effective_df == gaussian.effective_df


# ---------------------------------------------------------------------------- the copies


def _pair(other: bool = True) -> dict[str, ParameterEstimate]:
    return {
        "a": replace(flagged(RIGHT), name="a"),
        "b": replace(flagged(np.roll(LEFT, 3) / 2.0, psi=0.3), name="b", skew_interval=other),
    }


@pytest.mark.parametrize("other", [True, False])
def test_a_difference_keeps_the_flag_only_when_every_input_has_it(other: bool) -> None:
    estimates = _pair(other)
    contrast = smooth_contrast(estimates, lambda v: float(v[0] - v[1]), ["a", "b"], n=RIGHT.size)
    assert contrast.skew_interval is other
    assert contrast.interval_scale == ("skew_t" if other else "identity")
    if other:
        curve = estimates["a"].influence_curve - estimates["b"].influence_curve
        assert contrast.ci == pytest.approx(by_hand(curve, contrast.psi), rel=1e-6)


def test_a_ratio_and_a_transform_drop_the_flag() -> None:
    estimates = _pair()

    def ratio(v: Any) -> float:
        return float(v[0] / v[1])

    log = Transform.log()
    derived = [
        smooth_contrast(estimates, ratio, ["a", "b"], n=RIGHT.size, scale="ratio"),
        smooth_contrast(estimates, ratio, ["a", "b"], n=RIGHT.size, transform=log),
        ratio_contrast(estimates, "a", "b", n=RIGHT.size, name="rr"),
        transform_estimate(estimates["a"], log),
    ]
    for estimate in derived:
        assert not estimate.skew_interval
        assert estimate.interval_scale == "log" and estimate.effective_df is None


@pytest.mark.parametrize("other", [True, False])
def test_a_median_keeps_the_flag_only_when_every_draw_has_it(other: bool) -> None:
    draws = [
        {"pair": flagged(RIGHT * scale, psi=psi, skew_interval=flag)}
        for scale, psi, flag in ((1.0, 0.4, True), (1.1, 0.42, True), (0.9, 0.39, other))
    ]
    median = median_estimates(draws)["pair"]
    assert median.skew_interval is other
    assert median.interval_scale == ("skew_t" if other else "identity")


@pytest.mark.parametrize("status", ["constant_arm_cell_plugin", "out_of_range_plugin"])
def test_a_withheld_estimate_takes_the_plain_identity_limits(status: str) -> None:
    withheld = replace(flagged(), inference=status)
    read = bound_limits(withheld)
    plain = flagged(skew_interval=False)
    assert read.interval_scale == "identity"
    assert (read.lower, read.upper) == pytest.approx(plain.ci, rel=1e-12)


# ------------------------------------------------------------------- every place that copies

#: Copies of an estimate's outcome family that do not pass the flag, with the reason.
EXEMPT = {
    ("estimators/base.py", "_unreported_ratio"): "a ratio is on the log scale",
    ("inference/results.py", "transform_estimate"): "a transform has its own scale",
    ("inference/results.py", "ratio_contrast"): "a ratio is on the log scale",
}
#: Copies that pass a constant, with the reason.
CONSTANT = {
    ("sensitivity/_limits.py", "bound_limits"): "a withheld estimate has no interval to widen",
}


def _reads_a_family(value: ast.expr) -> bool:
    """Whether ``outcome_family=`` is another estimate's, a combination of several, or cleared."""
    if isinstance(value, ast.Constant) and value.value is None:
        return True
    for node in ast.walk(value):
        if isinstance(node, ast.Attribute) and node.attr == "outcome_family":
            return True
        if isinstance(node, ast.Name) and node.id == "shared_family":
            return True
    return False


def _reads_the_flag(value: ast.expr) -> bool:
    return any(
        isinstance(node, ast.Attribute) and node.attr == "skew_interval" for node in ast.walk(value)
    )


def _copy_sites(source: str) -> list[tuple[str, str]]:
    """``(function, how it passes skew_interval)`` of each call that copies an outcome family.

    ``"dropped"`` does not pass it, ``"read"`` passes a value that reads another estimate's flag,
    and ``"constant"`` passes anything else.
    """
    found: list[tuple[str, str]] = []

    def visit(node: ast.AST, owner: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = node.name
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            words = {word.arg: word.value for word in node.keywords}
            if (
                name in ("make_estimate", "ParameterEstimate", "replace")
                and "outcome_family" in words
                and _reads_a_family(words["outcome_family"])
            ):
                value = words.get("skew_interval")
                if value is None:
                    found.append((owner, "dropped"))
                else:
                    found.append((owner, "read" if _reads_the_flag(value) else "constant"))
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(ast.parse(source), "")
    return found


def test_every_copy_of_an_outcome_family_carries_the_flag() -> None:
    sites = {
        (path.relative_to(SRC).as_posix(), owner, how)
        for path in sorted(SRC.rglob("*.py"))
        for owner, how in _copy_sites(path.read_text(encoding="utf-8"))
    }
    # Equality, so an exemption that no longer applies fails too.
    assert {(path, owner) for path, owner, how in sites if how == "dropped"} == set(EXEMPT)
    assert {(path, owner) for path, owner, how in sites if how == "constant"} == set(CONSTANT)
    assert {path for path, _, how in sites if how == "read"} >= {
        "estimators/_strata.py",
        "estimators/iptw.py",
        "estimators/tmle.py",
        "estimators/two_phase.py",
        "inference/influence.py",
        "inference/results.py",
        "sensitivity/_tilt_targeting.py",
        "survival/result.py",
    }


def test_the_structural_check_sees_a_copy_that_drops_the_flag() -> None:
    source = "def f(e):\n    return make_estimate(e.name, outcome_family=e.outcome_family)\n"
    assert _copy_sites(source) == [("f", "dropped")]
    fixed = source.replace("outcome_family=e", "skew_interval=False, outcome_family=e")
    assert _copy_sites(fixed) == [("f", "constant")]
    literal = "def f(e):\n    return make_estimate(e.name, outcome_family='binomial')\n"
    assert _copy_sites(literal) == []
