"""What withdraws the license of a sensitivity limit, and what every reader says about it (X321).

A confidence limit of the omitted-variable bound, the E-value or the marginal bound is licensed
only at a level and a strength that its study measured, and never when the outcome model of an
in-sample fit is too wide for its rows or could not be checked. Each test reads a fit of the
study itself, or one that differs from it in one respect. Its mutation control removes one rule
and shows that the witness then fails.
"""

from __future__ import annotations

import importlib
import itertools
import pickle
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from typing import Any, ClassVar

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

matplotlib.use("Agg")

import cleverly.sensitivity.marginal as marginal_module
import cleverly.sensitivity.omitted_variable as ov
from cleverly import _reruns_pending as reruns_pending
from cleverly._summary.vocabulary import NOTE_TEXTS
from cleverly.assessment import _evalue_item, _limit_reason, _robustness_item
from cleverly.estimators import TMLE
from cleverly.inference import interval_reference
from cleverly.plotting import confounding, notes
from cleverly.sensitivity import evalue, marginal_sensitivity_bounds
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    LIMIT_NARROW,
    VERDICT_EVIDENCE,
    WIDTH_CLAUSES,
    CalibrationScope,
    LimitCauses,
    StudyCells,
    VerdictEvidence,
    limit_causes,
    read_limits,
)
from tests.studies import _learned_rule_ovb_limits_law as rule_law
from tests.studies import canonical_stratified_tmle as strata_study
from tests.studies import evalue_limit_coverage as evalue_study
from tests.studies import marginal_bound_coverage as marginal_study
from tests.studies import ovb_limit_coverage as ovb_study
from tests.studies import ovb_limit_default_level as level_study

INSTRUMENTS = ("msm_bound_limit", "ovb_limit", "evalue_limit")
#: The level each instrument's study measured, from the study's own multiplier.
OVB_LEVEL = float(norm.cdf(ovb_study.TWO_SIDED))
MSM_LEVEL = 2.0 * float(norm.cdf(marginal_study.TWO_SIDED)) - 1.0
EVALUE_LEVEL = 0.95
#: The strength of the calibration cells, and the package default.
MEASURED = {"cf_y": 0.3, "cf_d": 0.2}
STRONG = {"cf_y": 0.9, "cf_d": 0.9}
WIDE = WIDTH_CLAUSES["wide"].format(narrow=LIMIT_NARROW)
UNREAD = WIDTH_CLAUSES["unread"].format(narrow=LIMIT_NARROW)


# ---------------------------------------------------------------------------------- the fits


def _quietly(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


class UncountedLogistic(LogisticRegression):
    """A Donsker learner whose declared number of columns cannot be read."""

    cleverly_learner_family: ClassVar[str] = "parametric"

    def cleverly_design_columns(self, columns: int) -> None:
        """No count."""


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=3000)


def _outcome_learner(width: str) -> Any:
    if width == "unread":
        return UncountedLogistic(C=1e6, max_iter=3000)
    # Two covariates and the treatment: 9 columns at degree 2, 164 at degree 8.
    degree = {"narrow": 2, "wide": 8}[width]
    return make_pipeline(
        PolynomialFeatures(degree, include_bias=False), StandardScaler(), _logistic()
    )


@cache
def _frame(n: int = 4_000) -> pd.DataFrame:
    g = np.random.default_rng(1)
    w = g.normal(size=(n, 2))
    a = (g.random(n) < 1.0 / (1.0 + np.exp(-0.3 * w[:, 0]))).astype(float)
    y = (g.random(n) < 1.0 / (1.0 + np.exp(-0.4 * a - 0.4 * w[:, 0]))).astype(float)
    return pd.DataFrame(
        {
            "W1": w[:, 0],
            "W2": w[:, 1],
            "A": a,
            "Y": y,
            "D": (g.random(n) < 0.85).astype(float),
            "V": (g.random(n) < 0.5).astype(int),
        }
    )


@cache
def _width_fit(kind: str, width: str, cross_fit: bool = False) -> Any:
    """A fit whose bound or E-value reads the named rule, at one width of its outcome model."""
    settings: dict[str, Any] = {
        "outcome_learner": _outcome_learner(width),
        "treatment_learner": _logistic(),
        "cross_fit": cross_fit,
        "simultaneous": False,
        "random_state": 0,
        "estimands": ("rr",) if kind == "stratum" else ("ate", "rr"),
    }
    frame, columns = _frame(), ["W1", "W2"]
    if cross_fit:
        settings["n_folds"] = 5
    if kind == "response":
        settings["missingness_learner"] = _logistic()
        settings["estimands"] = ("ate",)
        frame = frame.assign(Y=frame["Y"].where(frame["D"] == 1.0))
        extra: dict[str, Any] = {"delta": "D"}
    elif kind == "stratum":
        columns, extra = ["W1", "W2", "V"], {"strata": ["V"]}
    else:
        extra = {}
    return _quietly(
        lambda: (
            TMLE(**settings)
            .fit(frame, outcome="Y", treatment="A", covariates=columns, **extra)
            .single()
        )
    )


@cache
def _ovb_fit() -> tuple[Any, str]:
    """The declared fit of O1, whose ``response`` row it reads, with the ATE's name."""
    frame, _ = ovb_study.draw_scenario("O1", ovb_study.PRIMARY_N, 3)
    return ovb_study.parameter_result("O1", _quietly(lambda: ovb_study.fit("O1", frame)), "ate")


@cache
def _rule_fit() -> tuple[Any, str]:
    """The declared fit of S1, whose ``learned_rule`` row it reads."""
    frame = rule_law.draw("S1", rule_law.N, 123_457)
    parameter = rule_law.PARAMETERS["S1"][0]
    fitted = _quietly(lambda: rule_law.fit("S1", frame, 98_765))
    return rule_law.result_of(fitted, "S1", parameter), parameter.name


@cache
def _marginal_fit() -> Any:
    frame, _ = marginal_study.draw_scenario("SH2", marginal_study.PRIMARY_N, 0)
    return _quietly(lambda: marginal_study.fit("SH2", frame))


@cache
def _evalue_fit(alpha: float) -> Any:
    """The declared E3 fit at one two-sided error rate."""
    frame, _ = evalue_study.draw_scenario("E3", evalue_study.PRIMARY_N, 0)
    estimator = TMLE(
        outcome_learner=strata_study.logistic(),
        treatment_learner=strata_study.logistic(),
        cross_fit=False,
        estimands=("rr",),
        simultaneous=False,
        g_bounds=strata_study.G_BOUNDS,
        random_state=0,
        alpha_sig=alpha,
    )
    return _quietly(
        lambda: estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(strata_study.COVARIATES),
            strata=["V"],
        ).single()
    )


def _bounds(fit: tuple[Any, str], level: float = OVB_LEVEL, **strength: Any) -> Any:
    return ov.omitted_variable_bounds(*fit, level=level, **(strength or MEASURED))


def _codes(value: Any) -> set[str]:
    return {code for code in value.summary().note_codes if code.startswith("limits_")}


def _sentence_everywhere(value: Any) -> list[str]:
    """What each place that prints a reading's sentence says."""
    full = " ".join(value.summary(detail="full").as_text().split())
    return [value.limit_reading.sentence, value.to_dict()["limit_sentence"], full]


def _edit_rows(monkeypatch: pytest.MonkeyPatch, instrument: str, **axes: Any) -> None:
    """Mutation: rewrite scope axes on every row of one instrument."""
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        tuple(
            replace(row, scope=replace(row.scope, **axes)) if row.instrument == instrument else row
            for row in VERDICT_EVIDENCE
        ),
    )


# --------------------------------------------------------------------------------- the level


@pytest.mark.parametrize("level", [0.95, 1.0 - 0.05, OVB_LEVEL, 0.975, 1.0 - 0.025])
def test_the_bound_is_licensed_at_the_measured_levels(level: float) -> None:
    bounds = _bounds(_ovb_fit(), level)
    assert bounds.limit_reading.licensed and bounds.limit_reading.causes is None
    assert _codes(bounds) <= {"limits_descriptive_strength"}  # the robustness value's own
    # The learned rule's study measured these levels too, but its estimate reads experimental.
    rule = _bounds(_rule_fit(), level)
    assert not rule.limit_reading.licensed
    assert rule.limit_reading.causes == LimitCauses(estimate=True)


@pytest.mark.parametrize("level", [0.8, 0.9, 0.96, 0.99])
def test_the_bound_is_descriptive_at_another_level(level: float) -> None:
    for fit, experimental in ((_ovb_fit(), False), (_rule_fit(), True)):
        bounds = _bounds(fit, level)
        assert bounds.limit_descriptive and bounds.to_dict()["limit_licensed"] is False
        causes = LimitCauses(levels=(0.95, 0.975), estimate=experimental)
        assert bounds.limit_reading.causes == causes
        shown = f"{100 * level:g}%"
        clause = f"measured one-sided 95% and 97.5% limits and not {shown}"
        assert all(clause in text for text in _sentence_everywhere(bounds))
        assert "limits_descriptive_level" in _codes(bounds)
        note = bounds.summary().note("limits_descriptive_level").text
        assert "one-sided 95% and 97.5% limits only" in note and shown in note
        value = ov.robustness_value(*fit, level=level)
        assert value["limit_licensed"] is False and clause in value["limit_sentence"]
        assert "limits_descriptive_level" in _codes(value)
        assert clause in _robustness_item(value, fit[0]).detail


@pytest.mark.parametrize(
    ("alpha", "licensed"), [(0.2, False), (0.1, False), (0.05, True), (0.01, False)]
)
def test_the_evalue_reads_its_level(alpha: float, licensed: bool) -> None:
    fit = _evalue_fit(alpha)
    value = evalue(fit, "rr[V=1]")
    assert value.limit_reading.licensed is licensed
    drawn, item = notes(confounding(value)), _evalue_item(value, fit).detail
    if licensed:
        assert _codes(value) == set() and "descriptive" not in item
        return
    shown = f"{100 * (1.0 - alpha):g}%"
    clause = f"measured 95% intervals and not {shown}"
    assert value.limit_reading.causes == LimitCauses(levels=(0.95,))
    assert all(clause in text for text in _sentence_everywhere(value))
    assert _codes(value) == {"limits_descriptive_level"}
    assert clause in item
    # The figure prints the cause once, as the summary's note.
    assert value.summary().note("limits_descriptive_level").text in drawn
    assert value.limit_reading.sentence not in drawn


@pytest.mark.parametrize("level", [0.9, MSM_LEVEL, 0.95, 1.0 - 0.05, 0.99])
def test_the_marginal_bound_reads_its_level(level: float) -> None:
    bounds = marginal_sensitivity_bounds(_marginal_fit(), [1.2, 1.5, 2.0], level=level)
    measured = abs(level - 0.95) < 1e-4
    assert [row.limit_licensed for row in bounds.rows] == [measured, measured, False]
    assert bounds.studied_gamma == 1.5  # what the study measured, at any level
    codes = {"limits_descriptive_gamma"}
    if not measured:
        codes.add("limits_descriptive_level")
        clause = f"measured 95% intervals and not {100 * level:g}%"
        assert all(clause in row.limit_reading.sentence for row in bounds.rows)
    assert _codes(bounds) == codes
    gamma = bounds.summary().note("limits_descriptive_gamma").text
    assert "at gamma 2: " in gamma  # never the gammas that only the level withdraws
    # The strength of this instrument is a gamma, so its strength note never prints.
    figure = notes(bounds.plot())
    for code in codes:
        assert bounds.summary().note(code).text in figure


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_control_rows_without_a_level_license_every_level(
    monkeypatch: pytest.MonkeyPatch, instrument: str
) -> None:
    _edit_rows(monkeypatch, instrument, levels=None)
    reading = {
        "ovb_limit": lambda: _bounds(_ovb_fit(), 0.9).limit_reading,
        "evalue_limit": lambda: evalue(_evalue_fit(0.1), "rr[V=1]").limit_reading,
        "msm_bound_limit": lambda: (
            marginal_sensitivity_bounds(_marginal_fit(), 1.5, level=0.9).rows[0].limit_reading
        ),
    }[instrument]()
    assert reading.licensed


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_control_a_reader_that_passes_the_measured_level_is_seen(
    monkeypatch: pytest.MonkeyPatch, instrument: str
) -> None:
    """Each caller's own level reaches the registry: a caller that dropped it would license."""
    real, seen = interpretation.read_limits, []

    def spy(name: str, rule: str, fit: Any, level: float, **labels: Any) -> Any:
        seen.append(level)
        measured = {"ovb_limit": 0.975, "evalue_limit": 0.95, "msm_bound_limit": 0.95}[name]
        return real(name, rule, fit, measured, **labels)

    monkeypatch.setattr(interpretation, "read_limits", spy)
    if instrument == "ovb_limit":
        assert not _bounds(_ovb_fit(), 0.9).limit_descriptive
        assert len(seen) == 2  # the limits and the robustness value, each at the bound's level
        ov.robustness_value(*_ovb_fit(), level=0.9)
        assert len(seen) == 3
    elif instrument == "evalue_limit":
        assert not evalue(_evalue_fit(0.1), "rr[V=1]").limit_descriptive
    else:
        bounds = marginal_module.marginal_sensitivity_bounds(_marginal_fit(), 1.5, level=0.9)
        assert bounds.rows[0].limit_licensed
    assert seen and all(level == pytest.approx(0.9) for level in seen)


def test_the_rows_name_the_levels_their_studies_measured() -> None:
    """Read from the studies' own declarations. An added level would have no cell behind it."""
    expected = {"ovb_limit": {0.95, 0.975}, "evalue_limit": {0.95}, "msm_bound_limit": {0.95}}
    assert expected["ovb_limit"] == set(level_study.READS["default"])
    assert pytest.approx(0.975, abs=1e-4) == OVB_LEVEL
    assert pytest.approx(0.975, abs=1e-4) == rule_law.LIMIT_LEVEL
    assert pytest.approx(0.95, abs=1e-4) == MSM_LEVEL
    # The plug-in cells read each end plus and minus 1.96 standard errors, and nothing else.
    plugin = (interpretation.PLUGIN_BOUND, {0.975})
    for row in VERDICT_EVIDENCE:
        if row.instrument in expected:
            levels = plugin[1] if row.rule == plugin[0] else expected[row.instrument]
            assert row.scope.levels == levels, (row.instrument, row.rule)


#: The categorical axes on which two rows of one rule may differ.
DISJOINT_AXES = ("outcome_families", "cross_fitting", "estimand_kinds")


def _overlapping(rows: tuple[VerdictEvidence, ...]) -> list[tuple[str, str]]:
    """The rules of a limit with two rows that share a value on every one of the axes."""
    return [
        (first.instrument, first.rule)
        for first, second in itertools.combinations(rows, 2)
        if first.instrument in INSTRUMENTS
        and (first.instrument, first.rule) == (second.instrument, second.rule)
        and not any(
            getattr(first.scope, axis) is not None
            and getattr(second.scope, axis) is not None
            and getattr(first.scope, axis).isdisjoint(getattr(second.scope, axis))
            for axis in DISJOINT_AXES
        )
    ]


def test_the_rows_of_one_rule_of_a_limit_are_disjoint() -> None:
    """:func:`limit_causes` names what *the* covering row measured, so at most one may cover."""
    assert _overlapping(VERDICT_EVIDENCE) == []
    (row,) = [row for row in VERDICT_EVIDENCE if row.rule == interpretation.PLUGIN_BOUND]
    other = replace(row, scope=replace(row.scope, outcome_families=frozenset({"binomial"})))
    assert _overlapping((row, other)) == []
    # Mutation control: a second row that differs only on a numeric axis overlaps the first.
    larger = replace(row, scope=replace(row.scope, n_min=5000))
    assert _overlapping((row, larger)) == [("ovb_limit", interpretation.PLUGIN_BOUND)]


def test_a_scope_refuses_no_levels_at_all() -> None:
    with pytest.raises(ValueError, match="confidence level"):
        CalibrationScope(levels=frozenset())


@pytest.mark.parametrize("level", [0.5, 0.4, 1.0])
def test_a_one_sided_level_lies_above_one_half(level: float) -> None:
    for call in (ov.omitted_variable_bounds, ov.robustness_value):
        for fit in (_ovb_fit(), _rule_fit()):
            with pytest.raises(ValueError, match=r"\(0\.5, 1\)"):
                call(*fit, level=level)
    with pytest.raises(ValueError, match=r"\(0\.5, 1\)"):
        interval_reference(_ovb_fit()[0]["ate"], level=level, sided="one")


# --------------------------------------------------------------------------------- the width


@pytest.mark.parametrize(("width", "clause"), [("wide", WIDE), ("unread", UNREAD)])
def test_a_wide_outcome_model_withdraws_a_studied_limit(width: str, clause: str) -> None:
    bounds = _bounds((_width_fit("response", width), "ate"))
    value = evalue(_width_fit("stratum", width), "rr[V=1]")
    for read in (bounds, value):
        assert read.limit_reading.causes == LimitCauses(width=width)
        assert not read.limit_reading.licensed
        assert all(clause in text for text in _sentence_everywhere(read))
        assert "limits_descriptive_width" in _codes(read)
    assert clause in _evalue_item(value, None).detail
    drawn = notes(confounding(value))
    assert value.summary().note("limits_descriptive_width").text in drawn
    robustness = ov.robustness_value(_width_fit("response", width), "ate", level=OVB_LEVEL)
    assert clause in robustness["limit_sentence"]
    assert clause in _robustness_item(robustness, None).detail


def test_a_narrow_outcome_model_keeps_the_licence() -> None:
    assert _bounds((_width_fit("response", "narrow"), "ate")).limit_reading.licensed
    assert evalue(_width_fit("stratum", "narrow"), "rr[V=1]").limit_reading.licensed


@pytest.mark.parametrize(("width", "clause"), [("wide", WIDE), ("unread", UNREAD)])
def test_a_wide_outcome_model_is_named_where_no_row_is_asked(width: str, clause: str) -> None:
    """The plain E-value asks no row, and still names the width."""
    value = evalue(_width_fit("plain", width), "rr")
    assert value.limit_descriptive
    assert value.limit_reading.causes == LimitCauses(width=width)
    assert all(clause in text for text in _sentence_everywhere(value))
    assert _codes(value) == {"limits_descriptive_width"}


def test_a_narrow_plain_evalue_has_no_reading() -> None:
    value = evalue(_width_fit("plain", "narrow"), "rr")
    assert value.limit_reading is None and not value.limit_descriptive
    assert _codes(value) == set()


@pytest.mark.parametrize(("width", "clause"), [("wide", WIDE), ("unread", UNREAD)])
def test_a_wide_outcome_model_withdraws_a_plain_bound(width: str, clause: str) -> None:
    bounds = _bounds((_width_fit("plain", width), "ate"))
    assert bounds.features == () and bounds.limit_descriptive
    assert bounds.limit_reading.causes.width == width
    assert all(clause in text for text in _sentence_everywhere(bounds))
    assert "limits_descriptive_width" in _codes(bounds)


@pytest.mark.parametrize("kind", ["response", "stratum", "plain"])
@pytest.mark.parametrize("width", ["wide", "unread"])
def test_a_cross_fitted_model_has_no_width_to_state(kind: str, width: str) -> None:
    """Out-of-fold predictions leave no small training residual, whatever the width."""
    fit = _width_fit(kind, width, cross_fit=True)
    reads = []
    if kind != "stratum":
        reads.append(_bounds((fit, "ate")).limit_reading)
    if kind != "response":
        reads.append(evalue(fit, "rr[V=1]" if kind == "stratum" else "rr").limit_reading)
    for reading in reads:
        assert reading is None or reading.causes is None or reading.causes.width is None


def test_the_evalue_reads_the_label_of_the_combined_estimate() -> None:
    """The E-value of a difference derives its ratio, and reads the labels of both."""
    fit = _width_fit("plain", "narrow")
    assert evalue(fit, "ate").limit_reading is None
    wide = _width_fit("plain", "wide")["ate"].support
    source = replace(fit["ate"], support=wide)
    fit = replace(fit, estimates={**fit.estimates, "ate": source})
    value = evalue(fit, "ate")
    assert value.estimand != "ate" and interpretation.width_fault(fit["rr"].support) is None
    assert value.limit_reading.causes == LimitCauses(width="wide")


def test_the_evalue_reads_the_label_of_the_derived_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other half: a narrow source beside a derived ratio whose own label is wide."""
    module = importlib.import_module("cleverly.sensitivity.evalue")
    fit = _width_fit("plain", "narrow")
    wide, real = _width_fit("plain", "wide")["rr"].support, module._derived_risk_ratio
    monkeypatch.setattr(
        module,
        "_derived_risk_ratio",
        lambda result, source: replace(real(result, source), support=wide),
    )
    value = evalue(fit, "ate")
    assert interpretation.width_fault(fit["ate"].support) is None
    assert value.limit_reading.causes == LimitCauses(width="wide")


@pytest.mark.parametrize("kind", ["response", "stratum", "plain"])
def test_control_without_the_width_the_wide_fit_is_not_withdrawn(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setattr(interpretation, "width_fault", lambda support: None)
    fit = _width_fit(kind, "wide")
    if kind != "stratum":
        causes = _bounds((fit, "ate")).limit_reading.causes
        assert causes is None or causes.width is None
    if kind != "response":
        name = "rr[V=1]" if kind == "stratum" else "rr"
        assert not evalue(fit, name).limit_descriptive


# ------------------------------------------------------------------------------ the strength


@pytest.mark.parametrize(
    ("strength", "licensed"),
    [
        ({"cf_y": 0.03, "cf_d": 0.03}, True),
        (MEASURED, True),
        ({"cf_y": 0.3, "cf_d": 0.205}, False),
        (STRONG, False),
    ],
)
def test_the_bound_reads_its_strength(strength: dict[str, float], licensed: bool) -> None:
    bounds = _bounds(_ovb_fit(), **strength)
    assert bounds.limit_reading.licensed is licensed
    if not licensed:
        assert bounds.limit_reading.causes == LimitCauses(strength=pytest.approx(0.2739, abs=1e-4))
        assert "above 0.2739" in bounds.limit_reading.sentence
        assert "limits_descriptive_strength" in _codes(bounds)


def test_a_robustness_value_past_the_strength_is_named_beside_licensed_limits() -> None:
    result, name = _ovb_fit()
    bounds = _bounds((result, name), null_hypothesis=-1.0, **MEASURED)
    rva = bounds.robustness_value_ci
    assert rva / np.sqrt(1.0 - rva) > 0.2739
    assert bounds.limit_reading.licensed and not bounds.rva_reading.licensed
    text = bounds.summary().note("limits_descriptive_strength").text
    assert "robustness value of the 97.5% limit" in text


def test_control_rows_without_a_strength_license_a_strong_confounder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _edit_rows(monkeypatch, "ovb_limit", strength_max=None)
    assert _bounds(_ovb_fit(), **STRONG).limit_reading.licensed


# ----------------------------------------------------------------------- causes side by side

FAULTS = ("levels", "strength", "width")
CLAUSES = {"levels": "and not 90%", "strength": "above 0.2739", "width": WIDE}
NOTE_CODES = {name: f"limits_descriptive_{name.removesuffix('s')}" for name in FAULTS}
COMBINATIONS = [
    chosen for size in range(len(FAULTS) + 1) for chosen in itertools.combinations(FAULTS, size)
]


def _faulty_bounds(chosen: tuple[str, ...]) -> tuple[Any, Any]:
    """The bound and the robustness value of a fit with exactly the chosen faults."""
    fit = _width_fit("response", "wide" if "width" in chosen else "narrow")
    level = 0.9 if "levels" in chosen else OVB_LEVEL
    strength = STRONG if "strength" in chosen else MEASURED
    # The robustness value measures itself: a null at the estimate needs no strength at all.
    null = fit["ate"].psi - 2.5 * fit["ate"].std_error if "strength" not in chosen else -1.0
    settings = {"level": level, "null_hypothesis": null}
    return (
        ov.omitted_variable_bounds(fit, "ate", **settings, **strength),
        ov.robustness_value(fit, "ate", **settings),
    )


@pytest.mark.parametrize("chosen", COMBINATIONS, ids=lambda chosen: "+".join(chosen) or "none")
def test_every_cause_prints_on_every_reader(chosen: tuple[str, ...]) -> None:
    bounds, value = _faulty_bounds(chosen)
    detail = _robustness_item(value, None).detail
    texts = [
        bounds.limit_reading.sentence,
        bounds.rva_reading.sentence,
        value["limit_sentence"],
        " ".join(bounds.summary(detail="full").as_text().split()),
        detail,
    ]
    for fault in FAULTS:
        for text in texts:
            assert (CLAUSES[fault] in text) is (fault in chosen), (fault, text)
    expected = {NOTE_CODES[fault] for fault in chosen}
    assert _codes(bounds) == expected and _codes(value) == expected
    assert bounds.limit_descriptive is bool(chosen)
    # A cause that the limits and their robustness value share prints once.
    counts = Counter(bounds.summary().note_codes)
    assert all(counts[code] == 1 for code in expected)


@pytest.mark.parametrize("fault", FAULTS)
def test_control_a_dropped_cause_is_missing_from_every_reader(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    real = interpretation.limit_causes
    monkeypatch.setattr(
        interpretation,
        "limit_causes",
        lambda *args, **labels: replace(real(*args, **labels), **{fault: None}),
    )
    bounds, value = _faulty_bounds(FAULTS)
    assert CLAUSES[fault] not in bounds.limit_reading.sentence
    assert NOTE_CODES[fault] not in _codes(bounds) | _codes(value)
    assert CLAUSES[fault] not in _robustness_item(value, None).detail


def test_the_evalue_names_its_level_beside_its_width() -> None:
    support = _width_fit("stratum", "wide")["rr[V=1]"].support
    fit = _width_fit("stratum", "wide")
    configuration = interpretation.fit_configuration(fit, "rr[V=1]")
    reading = read_limits(
        "evalue_limit", "stratum", configuration, 0.9, width=interpretation.width_fault(support)
    )
    assert reading.causes == LimitCauses(levels=(0.95,), width="wide")
    assert "and not 90%" in reading.sentence and WIDE in reading.sentence


def test_an_experimental_estimate_is_a_cause_of_its_own() -> None:
    """Named alone and beside a level, and left out where a width already explains it."""
    result, name = _rule_fit()
    fit = replace(interpretation.fit_configuration(result, name), strength=0.1)

    def causes(level: float, **labels: Any) -> LimitCauses:
        return limit_causes("ovb_limit", "learned_rule", replace(fit, level=level), **labels)

    assert causes(0.975) == LimitCauses()
    assert causes(0.975, supported=False) == LimitCauses(estimate=True)
    assert causes(0.9, supported=False) == LimitCauses(levels=(0.95, 0.975), estimate=True)
    assert causes(0.975, supported=False, width="wide") == LimitCauses(width="wide")
    reading = read_limits("ovb_limit", "learned_rule", fit, 0.9, supported=False)
    assert "and not 90%" in reading.sentence and "is experimental" in reading.sentence


def test_a_fit_no_study_covers_keeps_the_nearest_one_and_names_its_width() -> None:
    fit = _width_fit("response", "wide")
    configuration = replace(interpretation.fit_configuration(fit, "ate"), n=50, strength=0.1)
    # The width stands in for the columns, which the row caps too (X328).
    narrow = interpretation.without_columns(configuration, "wide")
    plain = read_limits("ovb_limit", "response", narrow, 0.975)
    wide = read_limits("ovb_limit", "response", configuration, 0.975, width="wide")
    assert plain.causes == LimitCauses(configuration=True)
    assert wide.causes == LimitCauses(configuration=True, width="wide")
    assert wide.sentence.startswith(plain.sentence) and WIDE in wide.sentence


def test_the_report_says_that_no_study_covers_a_wide_fit_beside_its_width() -> None:
    both = LimitCauses(configuration=True, width="wide")
    reason = _limit_reason(both, "ovb_limit", 0.95)
    assert reason.startswith("no coverage evidence covers this configuration; ") and WIDE in reason
    assert _limit_reason(LimitCauses(width="wide"), "ovb_limit", 0.95) == WIDE


def test_a_saved_robustness_value_keeps_its_causes(monkeypatch: pytest.MonkeyPatch) -> None:
    _, value = _faulty_bounds(FAULTS)
    loaded = pickle.loads(pickle.dumps(value))
    assert loaded == value and loaded.causes == value.causes
    assert loaded.summary().as_text() == value.summary().as_text()
    assert _robustness_item(loaded, None).detail == _robustness_item(value, None).detail
    assert "causes" not in value  # an attribute, not a key of the documented dict
    # Mutation control: without the causes the summary has only the generic note.
    value.causes = None
    assert _codes(value) == {"limits_descriptive"}


def test_every_note_text_of_a_cause_has_its_slots() -> None:
    for code in ("limits_descriptive_level", "limits_descriptive_strength"):
        assert "{what}" in NOTE_TEXTS[code] and "{measured}" in NOTE_TEXTS[code]
    assert "{what}" in NOTE_TEXTS["limits_descriptive_width"]
    assert "{cause}" in NOTE_TEXTS["limits_descriptive_width"]


# --------------------------------------------------------------------- a row with two studies


def _two_study_row() -> VerdictEvidence:
    (row,) = [
        item for item in VERDICT_EVIDENCE if (item.instrument, item.rule) == ("ovb_limit", "shift")
    ]
    return replace(row, studies=(*row.studies, StudyCells("second-study", ("family/cell",))))


def test_a_second_study_states_its_pending_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _two_study_row()
    assert row.cells[-1] == "family/cell"
    fit = replace(_studied(row), level=0.975, strength=0.1)
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", (row,))
    assert "rerun is pending" not in read_limits("ovb_limit", "shift", fit, 0.975).sentence
    monkeypatch.setattr(reruns_pending, "RERUNS_PENDING", {"second-study": "a change"})
    reading = read_limits("ovb_limit", "shift", fit, 0.975)
    assert reading.licensed
    assert "second-study study predates a change" in reading.sentence


def _studied(row: VerdictEvidence) -> Any:
    """The declared O5 fit's configuration."""
    frame, _ = ovb_study.draw_scenario("O5", ovb_study.PRIMARY_N, 3)
    fitted = _quietly(lambda: ovb_study.fit("O5", frame))
    return interpretation.fit_configuration(*ovb_study.parameter_result("O5", fitted, "plus1"))


def test_a_row_refuses_two_records_of_one_study() -> None:
    row = _two_study_row()
    with pytest.raises(ValueError, match="one study in two records"):
        replace(row, studies=(row.studies[0], row.studies[0]))


# ---------------------------------------------------------------------------- refused limits


def test_a_bound_whose_limits_refuse_carries_no_reading() -> None:
    """The plug-in second moment has no curve, so no limit exists for a row to license."""
    result, name = _ovb_fit()
    settings = {**MEASURED, "level": OVB_LEVEL}
    licensed = ov.omitted_variable_bounds(result, name, **settings)
    assert licensed.limit_reading is not None and licensed.limit_reading.licensed
    refused = ov.omitted_variable_bounds(result, name, nu2_estimator="plugin", **settings)
    assert refused.limit_refusal is not None
    assert refused.limit_reading is None and refused.rva_reading is None
