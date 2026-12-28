"""The registry rows that the targeted missingness tilt study licenses (A2, CDR-001).

Each ``missingness_tilt_interval`` row must name only primary cells that passed in
``performance-tests.csv``, and every rule the study's fits read must have a row.  The mutation
controls show that another learner, a smaller fit, another fold count, a third arm, a
continuous outcome, another tilt, another level or an unreadable fit stays descriptive.

A row covers 95% intervals at a gamma from -1 to 2 (X286). The three measured gammas are licensed
by their own cells. The values between them rest on the pointwise theory, and are licensed only
beside an estimate that reads supported. No gamma is licensed on an in-sample fit whose outcome
model is past the width limit, or whose width could not be read.
"""

from __future__ import annotations

import json
import pickle
import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import cleverly.validation._interpretation as interpretation
from cleverly import _design_width
from cleverly._support import Support
from cleverly.sensitivity.missingness import (
    DEFAULT_TILT_GRID,
    TILT_INTERVAL_INSTRUMENT,
    missingness_tilt,
)
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    VerdictEvidence,
    fit_configuration,
    resolve,
)
from tests.studies import missingness_tilt_inference as study
from tests.studies import missingness_tilt_law as law


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if row.instrument == TILT_INTERVAL_INSTRUMENT]


@cache
def _performance() -> dict[tuple[str, str], bool]:
    table = pd.read_csv(study.STUDY.artifacts / "performance-tests.csv")
    return {(str(row.scenario), str(row.estimand)): bool(row.passed) for row in table.itertuples()}


@cache
def _fits() -> dict[str, object]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            scenario: study.fit(study.draw_scenario(scenario, 1000, 0)[0], scenario)
            for scenario in study.SCENARIOS
        }


@cache
def _fit_at(scenario: str, level: float) -> Any:
    """The scenario's 1,000-row fit at another confidence level."""
    frame = study.draw_scenario(scenario, 1000, 0)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.fit(frame, scenario, alpha_sig=1.0 - level)


@cache
def _weighted_4k() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = study.draw_scenario(study.WEIGHTED, 4000, 0)[0]
        return study.fit(frame, study.WEIGHTED)


def _labels(result: Any) -> set[str]:
    return {estimate.support.label for estimate in result.estimates.values()}


def _pairs(result: Any, gammas: tuple[float, ...]) -> tuple[tuple[str, float], ...]:
    """Every ``(estimand, gamma)`` pair of a sweep, in the tilt's row order."""
    return tuple((name, gamma) for gamma in gammas for name in result.estimates)


def _rules_read(result: object, monkeypatch: pytest.MonkeyPatch) -> set[str]:
    seen: set[str] = set()
    original = interpretation.resolve

    def recording(instrument: str, rule: str, fit: object) -> object:
        seen.add(rule)
        return original(instrument, rule, fit)

    monkeypatch.setattr(interpretation, "resolve", recording)
    missingness_tilt(result, [1.0])
    monkeypatch.undo()
    return seen


def test_every_row_names_only_passing_primary_cells() -> None:
    passed = _performance()
    assert _rows()
    for row in _rows():
        assert row.study_ids[0] == study.STUDY.slug and row.rung == "L2" and not row.exact
        primary = [cell for cell in row.cells if cell.startswith("primary/")]
        assert primary, row.rule
        for cell in primary:
            _, scenario, estimand = cell.split("/", 2)
            assert passed[(scenario, estimand)], cell
    properties = pd.read_csv(study.STUDY.artifacts / "properties.csv")
    calibration = properties[properties["cell"] == "ate_gamma2__correctly_specified"]
    assert bool(calibration["property_passed"].iloc[0])


def test_every_rule_the_study_reads_has_a_row(monkeypatch: pytest.MonkeyPatch) -> None:
    registered = {row.rule for row in _rows()}
    read: set[str] = set()
    for result in _fits().values():
        read |= _rules_read(result, monkeypatch)
    assert read == registered


@pytest.mark.parametrize("scenario", list(study.SCENARIOS))
def test_each_study_fit_reads_its_interval_scope(scenario: str) -> None:
    result = _fits()[scenario]
    if scenario == study.WEIGHTED:
        # The registered 1,000-row draw now falls below the arm floor. Check
        # withholding there and licensing with the same design at larger n.
        targets = ("ate", "att", "ey0", "rr")
        descriptive = missingness_tilt(result, [1.0]).descriptive
        assert descriptive == tuple((target, 1.0) for target in targets)
        for target in targets:
            assert fit_configuration(result, target).inference == "sparse_arm_plugin"
        result = _weighted_4k()
    # These fits are inside the width limit, or no wider than the study's own draws, so each
    # measured gamma keeps its licence whatever the estimate's own label.
    tilt = missingness_tilt(result, study.GAMMAS)
    assert tilt.descriptive == ()
    assert [(name, gamma) for name, gamma, _ in tilt.readings] == list(_pairs(result, study.GAMMAS))


@pytest.mark.parametrize(
    "change",
    [
        {"in_sample_adaptive": True},
        {"n": 999},
        {"covariates_per_row": 3 / 1000},
        {"n": 5000, "covariates_per_row": 5 / 5000},
        {"fitted_columns": 6.0},
        {"fitted_columns": float("inf")},
        {"uncounted_models": frozenset({"outcome"})},
        {"cross_fitting": "folds=5"},
        {"arms": 3},
        {"outcome_family": "gaussian"},
        {"known_mechanism": True},
        {"tilt": 5.0},
        {"tilt": None},
        {"level": 0.8},
        {"level": None},
    ],
    ids=[
        "in-sample adaptive",
        "n",
        "covariates",
        "squared covariates",
        "squared columns",
        "unread columns",
        "uncounted outcome model",
        "folds",
        "arms",
        "family",
        "known mechanism",
        "tilt",
        "no tilt",
        "level",
        "no level",
    ],
)
def test_a_configuration_outside_the_study_stays_descriptive(change: dict[str, object]) -> None:
    fit = replace(fit_configuration(_fits()["in_sample"], "ate"), tilt=1.0, level=0.95)
    rule = "contrast"
    assert resolve(TILT_INTERVAL_INSTRUMENT, rule, fit).licensed
    assert not resolve(TILT_INTERVAL_INSTRUMENT, rule, replace(fit, **change)).licensed


def test_an_unreadable_fit_and_an_unmeasured_rule_stay_descriptive() -> None:
    fit = replace(fit_configuration(_fits()["in_sample"], "ate"), tilt=1.0, level=0.95)
    assert not resolve(TILT_INTERVAL_INSTRUMENT, "contrast", None).licensed
    for rule in ("contrast+repeats", "contrast+clustered", "ratio+cv_evaluation", "paf"):
        assert not resolve(TILT_INTERVAL_INSTRUMENT, rule, fit).licensed, rule


# ----------------------------------------------------------------- the tilt and the level (X286)

#: The requests whose interval is descriptive on a covered 95% fit, whatever its label.
OUTSIDE = (-2.0, -1.5, -1.001, 2.001, 5.0)
#: Unmeasured gammas inside the studied range.
BETWEEN = (0.05, 0.5, 1.5)


def _supported() -> Any:
    """A fit whose estimates read supported, so the cap between the cells does not act."""
    result = _fits()[study.NATURAL_COURSE]
    assert _labels(result) == {"supported"}
    return result


def _experimental() -> Any:
    result = _fits()[study.IN_SAMPLE]
    assert _labels(result) == {"experimental"}
    return result


@pytest.mark.parametrize(
    ("gammas", "descriptive"),
    [
        ((-2.0,), (-2.0,)),
        ((5.0,), (5.0,)),
        ((1.0,), ()),
        ((5.0, -2.0, 1.0), (5.0, -2.0)),
        (DEFAULT_TILT_GRID, (-2.0, -1.5)),
        ((0.0,), ()),
    ],
    ids=["-2", "5", "1", "unsorted", "default", "zero"],
)
def test_each_gamma_has_its_own_reading(
    gammas: tuple[float, ...], descriptive: tuple[float, ...]
) -> None:
    result = _supported()
    tilt = missingness_tilt(result, gammas)
    assert tilt.descriptive == _pairs(result, descriptive)
    # The zero row is the fit's own estimate, so it has no reading.
    assert [(name, gamma) for name, gamma, _ in tilt.readings] == list(
        _pairs(result, tuple(gamma for gamma in gammas if gamma != 0.0))
    )
    # A reading does not depend on what else the grid holds.
    for name, gamma, reading in tilt.readings:
        alone = missingness_tilt(result, gamma, estimands=[name])
        assert alone.readings == ((name, gamma, reading),)


def test_another_level_is_descriptive_at_every_gamma() -> None:
    gammas = (-1.0, 0.5, 1.0, 2.0)
    for scenario in (study.IN_SAMPLE, study.NATURAL_COURSE):
        result = _fit_at(scenario, 0.8)
        assert missingness_tilt(result, gammas).descriptive == _pairs(result, gammas)
    # Control: the same fit at 95%.
    assert missingness_tilt(_supported(), gammas).descriptive == ()


@pytest.mark.parametrize(
    "direction", [{0: 1.0, 1: 1.0}, {0: 0.0, 1: 1.0}, {0: 1.0, 1: -1.0}], ids=str
)
def test_a_declared_direction_is_descriptive(direction: dict[int, float]) -> None:
    result = _supported()
    tilt = missingness_tilt(result, [1.0], arm_gamma=direction)
    assert tilt.descriptive == _pairs(result, (1.0,)) and tilt.studied == ()


def test_the_range_is_signed_and_closed() -> None:
    result = _supported()
    licensed = (-1.0, 2.0, float(np.linspace(-0.9, 2.1, 31)[-2]), -1.0 - 2e-16)
    assert licensed[2] != 2.0, "the linspace value must miss 2 by rounding for this witness"
    assert missingness_tilt(result, licensed).descriptive == ()
    assert missingness_tilt(result, OUTSIDE).descriptive == _pairs(result, OUTSIDE)
    # A level built from alpha equals 0.95 up to rounding only.
    level = 1.0 - (1.0 - 0.95)
    fit = fit_configuration(result, "ey0")
    for value in (level, 0.95 + 1e-12):
        assert resolve(
            TILT_INTERVAL_INSTRUMENT, "level", replace(fit, tilt=1.0, level=value)
        ).licensed


def test_between_the_cells_the_estimate_decides() -> None:
    gammas = (*BETWEEN, *study.GAMMAS)
    experimental, supported = _experimental(), _supported()
    tilt = missingness_tilt(experimental, gammas)
    assert tilt.descriptive == _pairs(experimental, BETWEEN)
    for _, gamma, reading in tilt.readings:
        assert reading.licensed is (gamma in study.GAMMAS)
        if gamma in BETWEEN:
            assert reading.rung == "L0" and reading.evidence is not None
            assert "gamma = -1, 1 and 2 only" in reading.sentence
    assert missingness_tilt(supported, gammas).descriptive == ()


class UncountedLogistic(LogisticRegression):
    """A Donsker learner whose declared number of columns cannot be read."""

    cleverly_learner_family: ClassVar[str] = "parametric"

    def cleverly_design_columns(self, columns: int) -> None:
        """No count."""


def _outcome_learner(width: str) -> Any:
    """The study's outcome learner at ``"narrow"``, else one the width limit withdraws."""
    if width == "narrow":
        return study.outcome_learner()
    if width == "unread":
        return UncountedLogistic(max_iter=1000)
    # 83 columns from the treatment and the two covariates, on about 700 observed outcomes.
    return make_pipeline(
        PolynomialFeatures(6, include_bias=False),
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    )


@cache
def _width_fit(width: str, scenario: str = study.IN_SAMPLE) -> Any:
    """The scenario's ATE alone, so that only the width can make its label experimental."""
    frame = study.draw_scenario(scenario, 1000, 0)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.fit(
            frame, scenario, estimands=("ate",), outcome_learner=_outcome_learner(width)
        )


@pytest.mark.parametrize("width", ["wide", "unread"])
def test_the_width_of_an_in_sample_outcome_model_withdraws_every_gamma(width: str) -> None:
    gammas = (*BETWEEN, *study.GAMMAS)
    result = _width_fit(width)
    assert _labels(result) == {"experimental"}
    tilt = missingness_tilt(result, gammas)
    assert tilt.descriptive == _pairs(result, gammas)
    opening = {"wide": "The outcome model has too many", "unread": "The number of columns"}
    for _, _, reading in tilt.readings:
        assert reading.rung == "L0" and reading.evidence is not None
        assert reading.sentence.startswith(opening[width])
    # Control: the study's own learner.
    assert _labels(_width_fit("narrow")) == {"supported"}
    assert missingness_tilt(_width_fit("narrow"), gammas).descriptive == ()
    # Out of fold no training residual is too small, so the label states no width. The square of
    # the columns still drives the bias of a tilt, and withdraws the interval on its own (X328).
    out_of_fold = _width_fit(width, study.CROSS_FIT)
    assert _labels(out_of_fold) == {"supported"}
    crowded = missingness_tilt(out_of_fold, gammas)
    assert crowded.descriptive == _pairs(out_of_fold, gammas)
    causes = dict(crowded.studied)["ate"].causes(gammas, 0.95)
    assert causes == interpretation.TiltCauses(
        crowding={"wide": "columns", "unread": "uncounted"}[width]
    )


def test_dropping_the_width_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control: without the width, the label's rule alone licenses the measured gammas.

    The cap on squared columns withdraws the same fit, so the control drops it too.
    """
    monkeypatch.setattr(interpretation, "width_fault", lambda support: None)
    gammas = (*BETWEEN, *study.GAMMAS)
    assert _descriptive_gammas(_width_fit("wide"), gammas) == set(gammas)
    without = _without("columns_squared_per_row_max")
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", without)
    assert _descriptive_gammas(_width_fit("wide"), gammas) == set(BETWEEN)


def test_the_study_ran_the_events_that_keep_the_licence() -> None:
    """At least 99% of 2,000 of its draws hold the fewest events, and some are past the limit."""
    columns, fewest = interpretation._TILT_STUDIED_EVENTS
    counts = []
    for replicate in range(2_000):
        frame = study.draw_scenario(study.IN_SAMPLE, study.PRIMARY_N, replicate)[0]
        counts.append(frame[frame["Y"].notna()].groupby(["A", "Y"]).size().min())
    held = np.asarray(counts)
    assert np.mean(held >= fewest) >= 0.99
    assert 0.005 < np.mean(held < 12.5 * columns) < 0.03


def _arm_events_text(columns: int, events: str) -> str:
    return (
        f"The outcome model fits {columns} columns to {events} effective events, or non-events if "
        "fewer, in the treatment group with the fewest (0.1 per event)."
    )


@pytest.mark.parametrize(
    ("columns", "events", "expected"),
    [(3, "34", None), (3, "33.9", "wide"), (4, "40", "wide")],
)
def test_the_studied_events_answer_no_wider_fit(
    columns: int, events: str, expected: str | None
) -> None:
    text = _arm_events_text(columns, events)
    assert interpretation.tilt_width(Support("experimental", text)) == expected
    # A sentence on another unit beside it is not answered, nor is a lower bound.
    other = "The outcome model fits 3 columns to 100 effective rows."
    assert interpretation.tilt_width(Support("experimental", f"{text} {other}")) == "wide"
    least = text.replace("fits ", "fits at least ")
    assert interpretation.tilt_width(Support("experimental", least)) == "wide"


def test_a_second_ratio_past_its_limit_withdraws_the_licence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The label names the largest excess alone, so it says when another ratio is past too."""
    frame = study.draw_scenario(study.LADDER, 1000, 0)[0]
    own = _design_width.design_columns

    def fit() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return study.fit(frame, study.LADDER)

    alone = fit()
    reason = alone["ate"].support.reason
    assert "to 37 effective events" in reason and "Another count" not in reason
    assert missingness_tilt(alone, study.GAMMAS).descriptive == ()
    # The same columns within an arm, and more over the whole model than its events allow.
    pooled = int(frame["Y"].dropna().value_counts().min() / 12.5) + 1
    monkeypatch.setattr(
        _design_width,
        "design_columns",
        lambda *args, **kwargs: replace(own(*args, **kwargs), total=pooled),
    )
    wide = fit()
    reason = wide["ate"].support.reason
    assert "to 37 effective events" in reason
    assert "Another count of the model is past its limit too." in reason
    assert missingness_tilt(wide, study.GAMMAS).descriptive == _pairs(wide, study.GAMMAS)


def test_the_width_withdraws_a_fit_with_another_reason_too() -> None:
    """The width sentence is found beside the reason of an estimate no row covers."""
    frame = study.draw_scenario(study.IN_SAMPLE, 1000, 0)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.fit(frame, study.IN_SAMPLE, outcome_learner=_outcome_learner("wide"))
    assert _descriptive_gammas(_experimental(), study.GAMMAS) == set()
    assert missingness_tilt(result, study.GAMMAS).descriptive == _pairs(result, study.GAMMAS)


def test_an_unreadable_label_licenses_nothing() -> None:
    """Such a label says neither that the estimate is supported nor that the width was checked."""
    row = next(row for row in _rows() if row.rule == "contrast")
    licensed = interpretation.Resolution("L2", True, row.sentence, row)
    for gamma in (0.5, 1.0):
        assert not interpretation.cap_tilt(licensed, None, gamma).licensed
    supported = _supported()["ey0"].support
    assert interpretation.cap_tilt(licensed, supported, 1.0) is licensed
    # A row that restricts no tilt is returned unchanged.
    free = replace(licensed, evidence=replace(row, scope=replace(row.scope, tilts=None)))
    assert interpretation.cap_tilt(free, None, 0.5) is free


def _descriptive_gammas(result: Any, gammas: tuple[float, ...]) -> set[float]:
    return {gamma for _, gamma in missingness_tilt(result, gammas).descriptive}


def _without(axis: str) -> tuple[VerdictEvidence, ...]:
    return tuple(
        replace(row, scope=replace(row.scope, **{axis: None}))
        if row.instrument == TILT_INTERVAL_INSTRUMENT
        else row
        for row in VERDICT_EVIDENCE
    )


def test_dropping_an_axis_or_the_cap_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation controls: each part of the rule changes an answer the tests above assert."""
    supported, experimental = _supported(), _experimental()
    eighty = _fit_at(study.NATURAL_COURSE, 0.8)
    assert _descriptive_gammas(supported, OUTSIDE) == set(OUTSIDE)
    assert _descriptive_gammas(eighty, (1.0,)) == {1.0}
    assert _descriptive_gammas(experimental, BETWEEN) == set(BETWEEN)

    with monkeypatch.context() as patch:
        patch.setattr(interpretation, "VERDICT_EVIDENCE", _without("tilts"))
        assert _descriptive_gammas(supported, OUTSIDE) == set()
    with monkeypatch.context() as patch:
        patch.setattr(interpretation, "VERDICT_EVIDENCE", _without("levels"))
        assert _descriptive_gammas(eighty, (1.0,)) == set()
    with monkeypatch.context() as patch:
        original: Callable[..., bool] = interpretation._outside
        patch.setattr(
            interpretation, "_outside", lambda value, studied: original(abs(value), studied)
        )
        # An absolute cutoff would license -2 because the study measured +2.
        assert _descriptive_gammas(supported, OUTSIDE) == {2.001, 5.0}
    with monkeypatch.context() as patch:
        patch.setattr(interpretation, "cap_tilt", lambda reading, support, gamma: reading)
        assert _descriptive_gammas(experimental, BETWEEN) == set()


def test_the_summary_causes_agree_with_the_readings() -> None:
    """``studied`` explains every descriptive pair, and only those."""
    gammas = (*OUTSIDE, *BETWEEN, *study.GAMMAS)
    for result in (
        _supported(),
        _experimental(),
        _fit_at(study.IN_SAMPLE, 0.8),
        _fit_at(study.NATURAL_COURSE, 0.8),
        _width_fit("wide"),
        _width_fit("unread"),
    ):
        tilt = missingness_tilt(result, gammas)
        studied = dict(tilt.studied)
        assert set(studied) == set(result.estimates)
        for name, gamma, reading in tilt.readings:
            causes = studied[name].causes([gamma], tilt.level)
            assert reading.licensed is (causes == interpretation.TiltCauses()), (name, gamma)


def test_each_row_holds_the_tilts_and_the_level_the_study_measured() -> None:
    manifest = json.loads((study.STUDY.artifacts / "manifest.json").read_text(encoding="utf-8"))
    level = 1.0 - float(manifest["configuration"]["margins"]["alpha"])
    passed = _performance()
    for row in _rows():
        assert row.scope.tilts == frozenset(study.GAMMAS), row.rule
        assert row.scope.levels is not None
        assert list(row.scope.levels) == pytest.approx([level], abs=1e-12)
        cells = [cell.split("/", 2)[1:] for cell in row.cells if cell.startswith("primary/")]
        targets = {(scenario, estimand.split("[")[0]) for scenario, estimand in cells}
        for scenario, target in targets:
            for gamma in study.GAMMAS:
                name = study.estimand_name(target, gamma)
                assert [scenario, name] in cells and passed[(scenario, name)], (row.rule, name)


def test_only_the_instruments_with_a_confidence_level_restrict_one() -> None:
    """A tilt belongs to this instrument, a level to it and to the three kinds of limit."""
    limits = {"msm_bound_limit", "ovb_limit", "evalue_limit"}
    others = [row for row in VERDICT_EVIDENCE if row.instrument != TILT_INTERVAL_INSTRUMENT]
    assert limits < {row.instrument for row in others}
    for row in others:
        assert row.scope.tilts is None, (row.instrument, row.rule)
        assert (row.scope.levels is not None) == (row.instrument in limits), (
            row.instrument,
            row.rule,
        )


# ----------------------------------------------------------------- why the interior interpolates


def _curve_shapes(gamma: float, *, weighted: bool = False) -> dict[str, tuple[float, float, float]]:
    """The SD, absolute skewness and excess kurtosis of each tilted influence curve.

    Exact on the study's law: a Gauss-Hermite rule in ``W1`` and a sum over ``W2``, ``A``,
    ``Delta`` and ``Y``. The ratio's curve is the one of its logarithm.
    """
    nodes, quadrature = np.polynomial.hermite_e.hermegauss(80)
    quadrature = quadrature / np.sqrt(2.0 * np.pi)
    atoms: list[tuple[np.ndarray, ...]] = []
    for w2 in (0.0, 1.0):
        second = np.full_like(nodes, w2)
        moved = {a: law.tilted_arm(a, gamma, nodes, second) for a in (0, 1)}
        g1 = law.propensity(nodes, second)
        omega = law.weight(nodes, second) if weighted else np.ones_like(nodes)
        for a in (0, 1):
            g = g1 if a == 1 else 1.0 - g1
            q, pi = law.outcome(a, nodes, second), law.response(a, nodes, second)
            h = expit(logit(q) + gamma)
            kappa = pi + (1.0 - pi) * h * (1.0 - h) / (q * (1.0 - q))
            for delta, y, chance in (
                (0.0, 0.0, 1.0 - pi),
                (1.0, 1.0, pi * q),
                (1.0, 0.0, pi * (1.0 - q)),
            ):
                residual = delta * kappa * (y - q) / pi + (q - h) * (delta - pi)
                atoms.append(
                    (
                        np.full_like(nodes, float(a)),
                        residual,
                        moved[1],
                        moved[0],
                        g1,
                        omega,
                        0.5 * quadrature * g * chance,
                    )
                )
    arm, residual, m1, m0, g1, omega, mass = (
        np.concatenate(columns) for columns in zip(*atoms, strict=True)
    )
    omega = omega / (mass @ omega)
    truth = law.truths(gamma, weighted=weighted)
    one = m1 - truth["ey1"] + arm / g1 * residual
    zero = m0 - truth["ey0"] + (1.0 - arm) / (1.0 - g1) * residual
    natural = np.where(arm == 1.0, m1, m0) - truth["ey_obs"] + residual
    treated = (
        arm * (m1 - m0 - truth["att"]) + arm * residual - g1 * (1.0 - arm) * residual / (1.0 - g1)
    ) / (mass @ (omega * g1))
    curves = {
        "ey1": one,
        "ey0": zero,
        "ate": one - zero,
        "att": treated,
        "rr": one / truth["ey1"] - zero / truth["ey0"],
        "ey_obs": natural,
        "par": natural - zero,
    }
    out = {}
    for name, curve in curves.items():
        values = omega * curve
        assert abs(mass @ values) < 1e-9, name
        sd = float(np.sqrt(mass @ values**2))
        out[name] = (
            sd,
            abs(float(mass @ values**3)) / sd**3,
            float(mass @ values**4) / sd**4 - 3.0,
        )
    return out


def test_the_influence_curve_keeps_its_shape_between_the_cells() -> None:
    """The interpolation's witness: between the cells the curve is no heavier-tailed than at them.

    The two unweighted exceptions in skewness are pinned, so a change of the law shows here.
    """
    interior = np.round(np.arange(-1.0, 2.0001, 0.05), 2)
    exceeds: dict[tuple[bool, str], float] = {}
    for weighted in (False, True):
        cells = [_curve_shapes(gamma, weighted=weighted) for gamma in study.GAMMAS]
        grid = [_curve_shapes(float(gamma), weighted=weighted) for gamma in interior]
        for name in law.TARGETS:
            for index in (1, 2):
                largest = max(shape[name][index] for shape in cells)
                found = max(shape[name][index] for shape in grid)
                if index == 2:
                    assert found <= largest + 1e-9, (weighted, name)
                elif found > largest + 1e-9:
                    exceeds[(weighted, name)] = found
    assert exceeds == {
        (False, "att"): pytest.approx(0.611, abs=1e-3),
        (False, "par"): pytest.approx(0.582, abs=1e-3),
    }
    # Control: outside the range the same quantity grows tenfold, so the check can fail.
    ate = max(_curve_shapes(gamma)["ate"][2] for gamma in study.GAMMAS)
    assert _curve_shapes(5.0)["ate"][2] > 10.0 * ate
    # The enumeration gives the law module's closed-form SD.
    for gamma in (-1.0, 0.5, 2.0):
        assert _curve_shapes(gamma)["ate"][0] == pytest.approx(law.efficiency_sd(gamma), rel=1e-9)


# ----------------------------------------------------------------- numbers and persistence

#: ``(psi, std_err, ci_lower, ci_upper)`` of the in-sample scenario's draw 0 at n = 1,000, as
#: cleverly-tmle ``ac229ecb`` reported them, before the registry read the tilt and the level.
RECORDED = {
    ("ate", -2.0): (0.145054186165, 0.0237582503851, 0.0970384770958, 0.191246034269),
    ("rr", -2.0): (2.45057767367, 0.166842526679, 1.76443289172, 3.40354737370),
    ("ate", 1.0): (0.146815565079, 0.0313707643702, 0.0833499877380, 0.207174146288),
    ("rr", 1.0): (1.86022919649, 0.144909380358, 1.39848455309, 2.47443037954),
    ("ate", 5.0): (0.0701502944981, 0.0327403158147, 0.00541813411806, 0.134036434640),
    ("rr", 5.0): (1.19985767120, 0.0856258439927, 1.01370824999, 1.42019011008),
}


def test_the_registry_moves_no_number() -> None:
    frame = missingness_tilt(
        _fits()[study.IN_SAMPLE], [-2.0, 1.0, 5.0], estimands=["ate", "rr"]
    ).to_frame()
    assert list(frame.columns) == [
        "gamma",
        "estimand",
        "psi",
        "std_err",
        "ci_lower",
        "ci_upper",
        "is_mar",
        "gamma[0]",
        "gamma[1]",
        "interval_status",
    ]
    found = {
        (row.estimand, row.gamma): (row.psi, row.std_err, row.ci_lower, row.ci_upper)
        for row in frame.itertuples()
    }
    assert set(found) == set(RECORDED)
    for key, values in RECORDED.items():
        assert found[key] == pytest.approx(values, rel=1e-5), key


def test_the_readings_survive_a_save_and_a_pickle(tmp_path: Any) -> None:
    import cleverly

    result = _supported()
    tilt = missingness_tilt(result, [-2.0, 0.5, 1.0])
    copied = pickle.loads(pickle.dumps(tilt))
    assert (copied.readings, copied.studied) == (tilt.readings, tilt.studied)
    path = tmp_path / "result.pkl"
    result.save(path)
    loaded = missingness_tilt(cleverly.load(path), [-2.0, 0.5, 1.0])
    assert loaded.descriptive == copied.descriptive == _pairs(result, (-2.0,))
    assert loaded.readings == tilt.readings
    assert (
        loaded.column("interval_status")
        == copied.column("interval_status")
        == tilt.column("interval_status")
    )


def test_export_reads_each_signed_gamma_and_preserves_the_payload() -> None:
    from cleverly.estimators import CTMLE
    from cleverly.interventions import Rule, Static
    from cleverly.sensitivity.missingness import _tilt_payload
    from tests.unit.test_missingness_tilt_targeted import _fit

    result = _supported()
    grid = [1.0, -2.0, 0.0, 1.0]
    tilt = missingness_tilt(result, grid)
    frame = tilt.to_frame()
    expected = pd.DataFrame(_tilt_payload(result, grid, None, None))
    pd.testing.assert_frame_equal(frame.iloc[:, :-1], expected, check_exact=True)
    by_gamma = {1.0: "targeted", -2.0: "targeted_descriptive", 0.0: "original"}
    assert len(tilt.estimands) > 1
    assert list(frame.interval_status) == [by_gamma[g] for g in frame.gamma]
    assert tuple(tilt["interval_status"]) == tilt.column("interval_status")
    rule = Rule(lambda w: np.where(w["W1"] >= 0, 1, 0), name="rule", rule_kind="known")
    fallback = _fit(interventions=[rule, Static(0, name="ref")], estimands=("ey_regime",))
    mixed = missingness_tilt(fallback, [0.0, 1.0])
    assert mixed.column("interval_status") == ("original", "original", "diagnostic", "diagnostic")
    withheld = _fit(CTMLE, strategy="greedy", selection_folds=3, estimands=("ate",))
    assert not withheld["ate"].supplies_inference
    assert missingness_tilt(withheld, [0.0, 1.0]).column("interval_status") == (
        "diagnostic",
        "diagnostic",
    )


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_directed_hospital_export_after_another_contrast(backend: str, tmp_path: Any) -> None:
    import cleverly as cl
    from cleverly.sensitivity.missingness import _tilt_payload

    seed, n = 48001, 3600
    rng = np.random.default_rng(seed)
    site = rng.integers(90, size=n)
    x = rng.uniform(-1, 1, n)
    a = rng.integers(3, size=n)
    m = rng.binomial(1, 0.59 + 0.13 * a - 0.12 * x)
    y = rng.binomial(1, 0.15 + 0.1 * a + 0.08 * x)
    w = (1 + (site % 4) / 3) * (1 + 0.6 * x)
    frame = pd.DataFrame(
        {"site": site, "w": w, "x": x, "a": a, "m": m, "y": np.where(m, y, np.nan)},
        index=55 + rng.permutation(n),
    )
    data = frame if backend == "pandas" else pytest.importorskip("polars").from_pandas(frame)
    model = LogisticRegression(max_iter=500)
    result = (
        cl.CausalStudy(
            data,
            design=cl.PointTreatment(
                treatment="a",
                outcome="y",
                adjustment=("x",),
                cluster="site",
                missingness="m",
                weights="w",
            ),
        )
        .identify(cl.ATE(reference=1))
        .estimate(
            outcome_learner=model,
            treatment_learner=model,
            missingness_learner=model,
            random_state=seed,
            cross_fit=False,
            g_bounds=(0.001, 0.999),
            nuisance_bound=0.001,
            n_jobs=1,
        )
    )
    names = {int(k.value): name for name, k in result.parameter_keys.items()}
    grid = [0.0, 0.7]
    result.sensitivity.missingness(estimands=[names[0]], gamma=grid)
    path = tmp_path / "fit.pkl"
    result.save(path)
    for sign in (-1.0, 1.0):
        direction = {0: 0.0, 1: 0.0, 2: sign}
        expected = _tilt_payload(result, grid, [names[2]], direction)
        for fit in (result, cl.load(path)):
            tilt = fit.sensitivity.missingness(
                estimands=[names[2]], gamma=grid, arm_gamma=direction
            )
            assert tilt.descriptive == ((names[2], 0.7),)
            table = tilt.to_frame()
            assert type(table) is type(data)
            assert list(table.columns) == [*expected, "interval_status"]
            assert list(table["interval_status"]) == ["original", "targeted_descriptive"]
            for key, values in expected.items():
                np.testing.assert_array_equal(table[key], values)
