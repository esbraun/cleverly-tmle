"""The texts that a fit's record gives its declared target and its settings (X322).

A verdict is matched on these texts, so two different targets must never share one, and a target
that cleverly cannot describe must read ``"unnamed"``, which no row covers.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.estimators import TMLE
from cleverly.interventions import (
    DoseQuantile,
    Incremental,
    ModifiedPolicy,
    Piece,
    Scale,
    Shift,
    Static,
    Stochastic,
    Support,
)
from cleverly.learners import GLM
from cleverly.longitudinal import DynamicRegimen, Regimen, SurvivalDRTMLE
from cleverly.msm import MSM
from cleverly.validation import _fit_record as reader
from cleverly.validation._fit_record import NATURAL_COURSE, UNNAMED
from cleverly.validation._interpretation import (
    PATH_PIT_INSTRUMENT,
    VERDICT_EVIDENCE,
    fit_configuration,
    path_calibration_configuration,
    plain_mismatches,
    resolve,
)
from tests.studies import canonical_point_survival_hazard as hazard_study
from tests.studies import evalue_limit_coverage as evalue_study
from tests.studies import longitudinal_calibration as path_study
from tests.studies import marginal_bound_coverage as marginal_study
from tests.studies import refuter_calibration_band as band_study
from tests.studies import refuter_calibration_longitudinal as panel_study
from tests.studies import refuter_calibration_point as point_study
from tests.studies import survival_calibration_continuous as pit_study
from tests.unit import _verdict_record_support as record

pytestmark = pytest.mark.xdist_group("verdict_settings")


def quietly(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


# ---- modified treatment policies ------------------------------------------------------------

RNG = np.random.default_rng(3)
W = RNG.uniform(-1.0, 1.0, 400)
FRAME = pd.DataFrame({"W": W})
UPPER = 3.0 + W
DOSE = np.minimum(RNG.uniform(0.0, 4.0, 400), UPPER)
BAND = Support(-1.0, lambda h: 3.0 + np.asarray(h["W"], dtype=float))


def _said(policy: Any, *, support: Any = None, dose: np.ndarray = DOSE) -> str:
    rows = np.ones(dose.size, dtype=bool)
    return reader._policy_text(policy, dose, lambda: FRAME, support, rows)


def _pieces(size: float, knee: Callable[[Any], Any]) -> tuple[Piece, Piece]:
    return (
        Piece(
            -np.inf,
            knee,
            lambda a, h: np.asarray(a) + size,
            lambda b, h: np.asarray(b) - size,
            lambda b, h: np.ones_like(np.asarray(b, dtype=float)),
        ),
        Piece(knee, np.inf),
    )


def _moved(name: str, pieces: tuple[Piece, ...]) -> ModifiedPolicy:
    return ModifiedPolicy(name, pieces=pieces, policy_kind="known")


def _banded(size: float) -> ModifiedPolicy:
    return _moved("up", _pieces(size, lambda h: 3.0 + np.asarray(h["W"], dtype=float) - size))


#: Atoms on which a capped shift holds whole rows, one of them exactly at the knee.
ATOMS = np.tile([0.0, 1.0, 2.0, 3.0], 100)


@pytest.mark.parametrize(
    ("policy", "text"),
    [
        (Shift(0.5, cap=None), "shift +0.5"),
        (Shift(-0.5, cap=None), "shift -0.5"),
        (Shift(0.5, cap=100.0), "shift +0.5"),
        (Shift(0.0, cap=None), NATURAL_COURSE),
        (_moved("up", _pieces(0.25, lambda h: np.full(len(h), 99.0))), "shift +0.25"),
        (Scale(1.5, cap=None), UNNAMED),
        (Shift(0.5, cap=DoseQuantile(0.9)), UNNAMED),
    ],
    ids=["shift", "down", "far-cap", "zero", "hand-written", "scale", "tuned-cap"],
)
def test_the_text_of_a_policy(policy: Any, text: str) -> None:
    assert _said(policy) == text


def test_the_text_of_a_capped_shift() -> None:
    assert _said(Shift(1.0, cap=3.0), dose=ATOMS) == "shift +1 capped at 3"
    assert _said(Shift(2.0, cap=3.0), dose=np.tile([0.0, 1.0, 3.0], 5)) == "shift +2 capped at 3"
    # A cap at zero is a cap, and not the absence of one.
    assert _said(Shift(1.0, cap=0.0), dose=ATOMS - 3.0) == "shift +1 capped at 0"


def test_the_text_of_a_banded_shift() -> None:
    assert _said(_banded(0.5), support=BAND) == "band-capped shift +0.5"
    assert _said(_banded(1.5), support=BAND) == "band-capped shift +1.5"
    # The same map with no declared band has no text for the rows it holds.
    assert _said(_banded(0.5)) == UNNAMED
    # A dose placed on the knee moves or is held by rounding alone, and keeps the text.
    knee = DOSE.copy()
    knee[:50] = UPPER[:50] - 0.5
    assert _said(_banded(0.5), support=BAND, dose=knee) == "band-capped shift +0.5"


def test_a_shift_of_a_subgroup_has_no_text(monkeypatch: pytest.MonkeyPatch) -> None:
    def threshold(h: Any) -> np.ndarray:
        return np.where(np.asarray(h["W"], dtype=float) > 0.0, 3.0 + h["W"] - 0.5, -9.0)

    subgroup = _moved("up", _pieces(0.5, threshold))
    assert _said(subgroup, support=BAND) == UNNAMED
    # Control: with the band wide enough to explain every held row, the text would be given.
    wide = SimpleNamespace(
        upper=BAND.upper, bounds=lambda frame, n: (None, np.where(W > 0.0, UPPER, -np.inf))
    )
    assert _said(subgroup, support=wide) == "band-capped shift +0.5"


def test_two_sizes_and_two_branches_have_no_text() -> None:
    above = Piece(
        1.0,
        np.inf,
        lambda a, h: np.asarray(a) + 5.0,
        lambda b, h: np.asarray(b) - 5.0,
        lambda b, h: np.ones_like(np.asarray(b, dtype=float)),
    )
    below = replace(_pieces(0.5, lambda h: 1.0)[0], upper=1.0)
    assert _said(_moved("up", (below, above)), support=BAND) == UNNAMED

    def refuse(a: Any, h: Any) -> Any:
        raise RuntimeError("the user's own function")

    broken = _moved("up", (replace(_pieces(0.5, lambda h: 0.0)[0], upper=np.inf, map=refuse),))
    assert _said(broken, support=BAND) == UNNAMED


def test_a_policy_that_moves_nothing_has_no_text() -> None:
    assert _said(_moved("up", _pieces(0.5, lambda h: np.full(len(h), -9.0))), support=BAND) == (
        UNNAMED
    )


def test_only_the_rows_the_fit_reads_decide_the_text() -> None:
    rows = np.ones(DOSE.size, dtype=bool)
    rows[:10] = False
    dose = DOSE.copy()
    dose[:10] = np.nan
    said = reader._policy_text(_banded(0.5), dose, lambda: FRAME, BAND, rows)
    assert said == "band-capped shift +0.5"


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
def test_a_measured_policy_keeps_one_text_on_other_draws(cell: str) -> None:
    result, estimand = record.read(band_study.STUDY.slug, cell)
    expected = reader.declared_target(result, estimand)
    spec = band_study.CELLS[cell]
    for seed in range(100, 120):
        frame = band_study.draw_law(spec.law, 500, seed)
        other = quietly(_data_of, cell, frame, result)
        assert reader.declared_target(other, estimand) == expected, seed


def _data_of(cell: str, frame: pd.DataFrame, result: Any) -> Any:
    """``result`` with the data of another draw, which is all that the text of a policy reads."""
    if cell == "PJ1":
        data = (
            type(result.data)
            .from_frame(
                frame,
                outcome="Y",
                treatment="A",
                covariates=("W1", "W2"),
                treatment_kind="continuous",
            )
            .with_dose_declarations(
                treatment_support=Support(band_study.point_lower, band_study.point_upper)
            )
        )
    else:
        data = type(result.data).from_frame(
            frame, continuous_treatment=band_study.PANEL_SUPPORTS, **band_study.PANEL_COLUMNS
        )
    return replace(result, data=data)


# ---- regimes, working models and plans -------------------------------------------------------


@pytest.fixture(scope="module")
def regimes() -> Any:
    rng = np.random.default_rng(8)
    n = 400
    w = rng.integers(0, 2, n).astype(float)
    a = rng.binomial(1, 0.5, n).astype(float)
    frame = pd.DataFrame({"W": w, "A": a, "Y": a + w + rng.standard_normal(n)})

    def coin(h: Any) -> np.ndarray:
        return np.tile([0.3, 0.7], (len(h), 1))

    def by_row(h: Any) -> np.ndarray:
        p = 0.3 + 0.4 * np.asarray(h["W"], dtype=float)
        return np.column_stack([1.0 - p, p])

    return quietly(
        TMLE(
            interventions=[
                Static(0, name="never"),
                Static(1, name="a vs b"),
                Stochastic(coin, name="coin", density_kind="known"),
                Stochastic(by_row, name="tailored", density_kind="known"),
            ],
            reference="never",
            cross_fit=False,
            outcome_learner=GLM(family="gaussian"),
            treatment_learner=GLM(),
            simultaneous=False,
        ).fit,
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W"],
    ).single()


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("ey_regime[never]", "density (1, 0)"),
        ("ey_regime[coin]", "density (0.3, 0.7)"),
        ("ey_regime[tailored]", UNNAMED),
        ("ate_regime[coin vs never]", "density (0.3, 0.7) and density (1, 0)"),
        # A label holding " vs " is compared whole.
        ("ey_regime[a vs b]", "density (0, 1)"),
        ("ate_regime[a vs b vs never]", "density (0, 1) and density (1, 0)"),
        ("ate_regime[tailored vs never]", UNNAMED),
    ],
)
def test_the_text_of_a_regime(regimes: Any, label: str, text: str) -> None:
    assert label in regimes.estimates
    assert reader.declared_target(regimes, label) == text


def _hand(a: Any, frame: Any) -> np.ndarray:
    a = np.broadcast_to(np.asarray(a, dtype=float), (len(frame),))
    return np.column_stack([np.ones(len(frame)), a])


@pytest.mark.parametrize(
    ("model", "text"),
    [
        (
            MSM.linear(modifiers=("W",)),
            "linear model, 1 modifier, interactions, identity link, no projection weights",
        ),
        (
            MSM.linear(modifiers=("W", "V"), interaction=False),
            "linear model, 2 modifiers, no interactions, identity link, no projection weights",
        ),
        (
            replace(MSM.linear(modifiers=("W",)), link="log"),
            "linear model, 1 modifier, interactions, log link, no projection weights",
        ),
        (MSM(design=_hand, terms=("(intercept)", "a"), design_kind="known"), UNNAMED),
    ],
    ids=["linear", "no-interactions", "log", "hand-written"],
)
def test_the_text_of_a_working_model(model: Any, text: str) -> None:
    assert reader._model_text(model) == text


def test_a_working_model_with_swapped_names_has_no_text() -> None:
    """``terms`` names the coefficients, so a swap reports one under the name of another."""
    model = MSM.linear(modifiers=("W",))
    first, second, *rest = model.terms
    swapped = replace(model, terms=(second, first, *rest))
    assert reader._model_text(swapped) == UNNAMED


def _panel_data() -> Any:
    return record.fitted(panel_study.STUDY.slug, "S1").data


ALWAYS = Regimen("always", (1, 1))
NEVER = Regimen("never", (0, 0))
EARLY = Regimen("early", (1, 0))
TILT = DynamicRegimen("up", (Incremental(2.0),) * 2)
RULE = DynamicRegimen("rule", (lambda h: np.ones(len(h)), 1), rule_kind="known")


@pytest.mark.parametrize(
    ("plans", "text"),
    [
        ((ALWAYS,), "one static plan"),
        ((ALWAYS, NEVER), "static plans that differ at every decision"),
        ((NEVER, ALWAYS), "static plans that differ at every decision"),
        ((ALWAYS, EARLY), "static plans that differ at 1 of 2 decisions"),
        ((EARLY, Regimen("late", (0, 1))), "static plans that differ at every decision"),
        ((TILT,), "incremental x2"),
        (
            (TILT, DynamicRegimen("one", (Incremental(1.0),) * 2)),
            "incremental x1 and incremental x2",
        ),
        ((RULE,), UNNAMED),
        ((RULE, NEVER), UNNAMED),
        ((TILT, NEVER), "incremental x2 and one static plan"),
    ],
)
def test_the_text_of_a_treatment_plan(plans: tuple[Any, ...], text: str) -> None:
    assert reader._plans_text(plans, _panel_data()) == text


def test_the_labels_of_an_arm_do_not_move_the_measured_text() -> None:
    """S1 with node 2's levels recoded: the same contrast, whose labels sort the other way."""
    frame = panel_study.draw_end_of_study(1_000, 7)
    names = panel_study.COLUMNS["end_of_study"]["treatment"]
    frame[names[1]] = 1.0 - frame[names[1]]
    estimator = panel_study.estimator(panel_study.CELLS["S1"], 3)
    estimator.regimens = {"always": (1, 0), "never": (0, 1)}
    result = quietly(estimator.fit, frame, **panel_study.COLUMNS["end_of_study"])
    estimand = panel_study.CELLS["S1"].estimand
    measured, _ = record.read(panel_study.STUDY.slug, "S1")
    assert result[estimand].psi == pytest.approx(measured[estimand].psi, rel=1e-9)
    assert reader.declared_target(result, estimand) == reader.declared_target(measured, estimand)


def test_an_estimate_with_no_plan_and_an_ambiguous_label_read_apart() -> None:
    result, estimand = record.read(panel_study.STUDY.slug, "SN1")
    row = next(row for row in VERDICT_EVIDENCE if row.cells[:1] == ("refuter_size/SN1__placebo",))
    measured = replace(fit_configuration(result, estimand), replicates=20, placebo_draw="markov")
    assert row.scope.mismatches(measured) == []

    blip = next(name for name in result.estimates if name.startswith("blip["))
    for name in (blip, "ey_reference"):
        assert name in result.estimates
        fit = fit_configuration(result, name)
        assert fit.regimens is None and fit.target is None
        said = plain_mismatches(row.scope, fit)
        assert "an estimate of no single treatment plan" in said
        assert "no declared policy, plan or working model" in said

    # Three plans, one of whose labels is the contrast of the other two.
    one, two = result.static_regimens[:2]
    third = replace(one, label=f"{one.label} vs {two.label}")
    confused = replace(result, static_regimens=(one, two, third))
    fit = fit_configuration(confused, f"ate_regimen[{one.label} vs {two.label}]")
    assert fit.regimens == fit.target == UNNAMED
    said = plain_mismatches(row.scope, fit)
    assert "treatment plans cleverly cannot name" in said
    assert "a policy, plan or working model cleverly cannot describe" in said


# ---- the settings that a verdict does not depend on -------------------------------------------


def _weighted(kind: str, value: float) -> tuple[Any, Any]:
    """A measured fit, and the same fit with one constant weight on every row."""
    if kind == "point":
        frame = point_study.draw_law("gaussian", 2_000, 7)
        keywords = {"outcome": "Y", "treatment": "A", "covariates": list(point_study.COVARIATES)}
        estimator = point_study.estimator(point_study.CELLS["T1"], 8)
    elif kind == "marginal":
        frame = marginal_study.draw_from_seed("SH2", marginal_study.PRIMARY_N, 5)[0]
        plain = record.fitted(marginal_study.STUDY.slug, "SH2")
        keywords = {
            "outcome": plain.data.outcome_name,
            "treatment": plain.data.treatment_name,
            "covariates": list(plain.data.covariate_names),
        }
        estimator = plain.estimator
    else:
        frame = record.tilt_study.draw_scenario("in_sample", 1_000, 0)[0]
        keywords = {
            "outcome": "Y",
            "treatment": "A",
            "covariates": ["W1", "W2"],
            "delta": "Delta",
        }
        estimator = record.tilt_study.estimator("in_sample")
    plain = quietly(estimator.fit, frame, **keywords).single()
    weighted = quietly(estimator.fit, frame.assign(w=value), weights="w", **keywords).single()
    return plain, weighted


@pytest.mark.parametrize("value", [1.0, 3.0])
def test_constant_weights_keep_the_unweighted_verdict(value: float) -> None:
    from cleverly.sensitivity import marginal_sensitivity_bounds
    from cleverly.sensitivity.missingness import missingness_tilt

    plain, weighted = _weighted("point", value)
    assert weighted.data.weights_name == "w"
    fit = replace(fit_configuration(weighted, "ate"), replicates=20, placebo_draw="permute")
    assert not fit.weighted and resolve("placebo", "t", fit).licensed

    plain, weighted = _weighted("marginal", value)
    readings = [
        quietly(marginal_sensitivity_bounds, result, marginal_study.GAMMA).rows[0].limit_reading
        for result in (plain, weighted)
    ]
    assert readings[0].licensed and readings[1] == readings[0]

    plain, weighted = _weighted("tilt", value)
    assert missingness_tilt(weighted, [1.0]).readings == missingness_tilt(plain, [1.0]).readings
    assert missingness_tilt(weighted, [1.0]).descriptive == ()


def test_an_unguarded_survival_fit_is_named_as_the_fit_it_is() -> None:
    """``SurvivalDRTMLE(guard=())`` runs LTMLE's targeting, so it keeps E4's limit."""
    frame = evalue_study.draw_from_seed("E4", 2_000, 5)[0]
    data = hazard_study.SCENARIOS[evalue_study.SURVIVAL_SCENARIO].container(frame)
    measured = record.recorded(evalue_study.STUDY.slug, "E4")

    def fitted(guard: tuple[str, ...], max_iter: int) -> Any:
        estimator = SurvivalDRTMLE(
            hazard_study.REGIMENS,
            reference=hazard_study.REFERENCE,
            guard=guard,
            n_folds=1,
            simultaneous=False,
            max_iter=max_iter,
            random_state=0,
            **hazard_study.primary_learners(),
        )
        return fit_configuration(quietly(estimator.fit, data), evalue_study.NUMERATOR)

    for max_iter in (200, 100, 20):
        fit = fitted((), max_iter)
        assert fit.method == "LTMLE" and fit.procedure == measured.procedure
        assert resolve("evalue_limit", "time_to_event", replace(fit, level=0.95)).licensed
    loose = fitted((), 5)
    assert loose.procedure == "hazards by node, looser targeting"
    assert not resolve("evalue_limit", "time_to_event", loose).licensed
    assert fitted(("Q", "g"), 200).method != "LTMLE"


def test_swapping_the_reference_of_the_dose_panel_keeps_the_verdict() -> None:
    cell = band_study.CELLS["LJ1"]
    forward, estimand = record.read(band_study.STUDY.slug, "LJ1")
    estimator = band_study.estimator(cell, 3)
    level, reference = (plan.label for plan in forward.config.regimens)
    if reference != band_study.REFERENCE:
        level, reference = reference, level
    estimator.reference = level
    backward = quietly(
        estimator.fit,
        band_study.draw_law(cell.law, band_study.N, 5),
        continuous_treatment=band_study.PANEL_SUPPORTS,
        **band_study.PANEL_COLUMNS,
    )
    other = estimand.replace(f"[{level} vs {reference}", f"[{reference} vs {level}")
    assert other != estimand
    assert backward[other].psi == pytest.approx(-forward[estimand].psi, rel=1e-9)
    assert backward[other].std_error == pytest.approx(forward[estimand].std_error, rel=1e-9)
    fits = [
        replace(fit_configuration(result, name), replicates=20, placebo_draw=cell.placebo_draw)
        for result, name in ((forward, estimand), (backward, other))
    ]
    assert fits[0].target == fits[1].target
    assert all(resolve("placebo", "t", fit).licensed for fit in fits)


def test_the_censored_pit_reads_no_targeting_setting() -> None:
    """Why the PIT rows state no procedure: the hazards are read before any targeting."""
    from cleverly.survival.diagnostics import censored_pit

    law = pit_study.CELLS["F1"].law
    frame = pit_study.draw(law, 0, pit_study.STREAMS["F1"], "F1")
    readings, records = [], []
    for settings in (
        {},
        {
            "max_iter": 3,
            "tol": 0.5,
            "norm": "euclidean",
            "step_size": 0.05,
            "g_bounds": 0.2,
            "tilt": "factual",
        },
    ):
        estimator = pit_study.estimator(law, 3)
        for name, value in settings.items():
            assert getattr(estimator, name) != value
            setattr(estimator, name, value)
        result = quietly(estimator.fit, frame, **_PIT_COLUMNS)
        records.append(result)
        readings.append(censored_pit(result))
    # The settings reach the estimate, and leave the reading alone.
    first, second = (next(iter(result.estimates.values())).psi for result in records)
    assert first != second
    for curve in ("survival", "censoring"):
        one, other = (reading[curve] for reading in readings)
        assert one.p_value == other.p_value and one.p_value is not None
        assert one.scope_sentence == other.scope_sentence


_PIT_COLUMNS = {
    "time": "time",
    "event": "event",
    "treatment": pit_study.laws.TREATMENT,
    "baseline": list(pit_study.laws.COVARIATES),
}


def test_a_path_reading_reads_no_declared_bound() -> None:
    """An ``LTMLE`` path row names its procedure, and a targeting bound is no part of it."""
    from cleverly.survival import diagnostics

    cell = path_study.CELLS["LF1"]
    drawn = path_study.draw(cell.law, cell.n, 5)
    fits, readings = [], []
    for bounds in ("auto", (0.2, 1.0)):
        estimator = path_study.ltmle(cell, 3)
        estimator.g_bounds = bounds
        result = quietly(estimator.fit, drawn.frame, **drawn.columns)
        clock = diagnostics._path_clocks(result)["survival"]
        fits.append(path_calibration_configuration(result, clock, step=False))
        readings.append(diagnostics.censored_pit(result)["survival"].p_value)
    assert fits[0] == fits[1] and resolve(PATH_PIT_INSTRUMENT, "survival", fits[0]).licensed
    assert readings[0] == readings[1] and readings[0] is not None
