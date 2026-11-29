"""The pre-run design of ``mtp-tuning-extensions`` (X75 S1): laws, oracles, controls and the record.

Every number the study declares before its run is recomputed here: the atom laws' quadrature
against law Q and against their own samplers, the pathwise identity of each population curve
along five tilts, the conditions of each cell's case (A1, A2, A0 and A4), the kernel-bias rule
that picks the declared bandwidth, each targeted control's expected reading against its floor
(X75 plan section 5, control power), each derived control against a fit with the defect it
stands for, the oracle density against the law, P5's fitting rule and truth, the import
isolation of the law module, and the record's cells and seeds.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from cleverly.interventions import tuning as tuning_module
from tests import law_q_tuned as lawq
from tests import law_q_tuned_atoms as lawa
from tests.studies import canonical_mtp_tuning_extensions as study
from tests.studies import mtp_tuning_extensions_properties as properties
from tests.studies.evidence.property_verdicts import SE_CONTROL_SIDES
from tests.studies.evidence.registry import registered

pytestmark = pytest.mark.xdist_group("mtp_tuning_extensions_design")

N = study.CALIBRATION_N
TRAINING_N = N * (study.FOLDS - 1) // study.FOLDS
P1, P2, P3, P4 = (
    "population_quantile_atoms",
    "population_quantile_in_jump",
    "population_regression_atoms",
    "fold_average_quantile_atoms",
)
#: How far a tuned dose quantile sits from the edges of an atom's jump, in units of
#: ``sqrt(q (1 - q) / n_r)`` at the fold's training size: case A1 or A2 on every draw.
EDGE_UNITS = 4.0


def _quiet(build: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


# ---------------------------------------------------------------------------- laws


def test_the_law_module_never_imports_the_implementation() -> None:
    tree = ast.parse(Path(lawa.__file__).read_text(encoding="utf-8"))
    names = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    names |= {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert not any(name.startswith("cleverly") for name in names), names


def test_the_atom_quadrature_reproduces_law_q() -> None:
    """With no atom the module is law Q: tuner, parameter, derivatives and curve SD agree with
    :mod:`tests.law_q_tuned`, an independent quadrature."""
    mine, reference = lawa.law("Q"), lawq.LawQ()
    assert abs(lawa.LAW_Q_OFFSET - reference.s) < 1e-12
    for node in (1, 2):
        np.testing.assert_allclose(mine.theta[node - 1], reference.theta[node - 1], atol=1e-10)
        np.testing.assert_allclose(mine.derivative(node), reference.derivative(node), atol=1e-9)
    assert mine.tuned_psi == pytest.approx(reference.tuned_psi, abs=1e-9)
    assert mine.efficient_sd == pytest.approx(reference.efficient_sd(), abs=1e-8)


@pytest.mark.parametrize("name", ["QA", "Q2A"])
def test_each_sampler_draws_its_quadrature_law(name: str) -> None:
    """The node-2 dose law and the outcome mean of 200,000 draws match the quadrature."""
    law = lawa.law(name)
    frame = lawa.sample(name, 200_000, 41)
    a2 = frame["A2"].to_numpy()
    for value, mass in law.atoms:
        assert np.mean(a2 == value) == pytest.approx(mass, abs=0.004)
    for t in (-0.5, 0.5, 1.5):
        assert np.mean(a2 <= t) == pytest.approx(law.marginal_cdf(2, t), abs=0.004)
    mean = law.m(*(frame[c].to_numpy() for c in ("W", "A1", "L2", "A2")))
    assert np.mean(frame["Y"]) == pytest.approx(np.mean(mean), abs=0.002)


_PATHS = {
    P1: ("w", "a1", "l2", "a2", "atom"),
    P2: ("a2", "atom"),
    P3: ("w", "a1", "l2", "a2", "atom"),
}


@pytest.mark.parametrize(("label", "path"), [(k, p) for k, v in _PATHS.items() for p in v])
def test_the_curve_is_the_pathwise_derivative(label: str, path: str) -> None:
    """:math:`d\\Psi(P_\\epsilon)/d\\epsilon = E[D_\\Psi s]` along each tilt, to 1e-8: the atom
    term, the sub-density and the zero influence of case A2 are each load-bearing here."""
    law = study.atom_law(label)
    assert lawa.pathwise_derivative(law, path) == pytest.approx(law.score_pairing(path), abs=1e-8)


def test_the_atom_term_is_load_bearing_in_the_identity() -> None:
    """The nonzero witness: on law Q2A the curve without the atom term misses the identity."""
    law = study.atom_law(P3)
    mass, pre, _ = law.curve(atom=0.0)
    pts = law.points
    score = pts["atom"].astype(float) - float(law.masses.sum())
    without = float(np.sum(mass * pre * score))
    assert abs(without - lawa.pathwise_derivative(law, "atom")) > 1e-3
    assert np.max(np.abs(law.atom_derivative())) > 0.05


# ---------------------------------------------------------------------------- cases


def _edge_units(law: lawa.AtomLawQ, n: int) -> tuple[float, float]:
    """The level's distance below and above the atom's jump, in ``sqrt(q (1 - q) / n)``."""
    q = law.tuners[1].q
    unit = np.sqrt(q * (1.0 - q) / n)
    (value,) = law.values
    return (q - law.marginal_cdf(2, value - 1e-12)) / unit, (q - law.marginal_cdf(2, value)) / unit


@pytest.mark.parametrize("label", [P1, P4])
def test_the_a1_cells_sit_off_the_jump_and_hold_the_atom(label: str) -> None:
    """Case A1: the level clears the atom's jump by ``EDGE_UNITS`` at the fold size, and the
    quantile sits at least 8 tuner SEs below atom 0's image 1, so the atom is held (A0, R-b3)
    on every fold."""
    law = study.atom_law(label)
    _, above = _edge_units(law, TRAINING_N)
    assert above >= EDGE_UNITS
    assert not law.on_atom
    assert (1.0 - float(law.theta[1][0])) / law.tuner_se(TRAINING_N) >= 8.0


def test_the_a2_cell_sits_inside_the_jump() -> None:
    law = study.atom_law(P2)
    below, above = _edge_units(law, N)
    assert below >= EDGE_UNITS and -above >= EDGE_UNITS
    assert law.on_atom and float(law.theta[1][0]) == 0.0


def test_the_regression_boundary_crosses_the_image_and_stays_below_atom_one_image() -> None:
    """Law Q2A (X75 plan 2.1): ``c_0(W)`` crosses ``b_0 = 1`` inside ``(0.2, 0.8)`` and stays at
    most 1.5, and the chance that one fit's boundary reaches ``b_1 = 2`` (a refusal under
    R-b3) is below ``1 / (10 x the cell's fits)``."""
    law = study.atom_law(P3)
    beta = law.theta[1]
    crossing = (1.0 - beta[0]) / beta[1]
    assert 0.2 < crossing < 0.8
    assert max(beta[0], beta[0] + beta[1]) <= 1.5
    fits = study.DECLARED_REPLICATES or study.PROVISIONAL_REPLICATES
    assert law.refusal_bound(N, 2.0) < 1.0 / (10.0 * fits)


# ---------------------------------------------------------------------------- bandwidth


@pytest.mark.parametrize("label", [P1, P2, P3])
def test_the_kernel_bias_rule_picks_the_declared_bandwidth(label: str) -> None:
    """Silverman's bandwidth if every relative kernel bias is at most 1%, else the
    undersmoothed one if it then is (X40 plan 2.5)."""
    law = study.atom_law(label)
    silverman = law.kernel_biases("silverman", N)
    undersmoothed = law.kernel_biases("undersmoothed", N)
    assert max(silverman.values()) > 0.01
    assert max(undersmoothed.values()) <= 0.01
    assert study.BANDWIDTH[study.CELLS[label].law] == "undersmoothed"


def test_the_kernel_bias_reproduces_mtp_tuning_node_one() -> None:
    """Law QA's node 1 is law Q's, whose Silverman ``f_1`` bias is 1.86% (``mtp-tuning``)."""
    assert study.atom_law(P1).kernel_biases("silverman", N)["f1"] == pytest.approx(0.0186, abs=5e-4)


# ---------------------------------------------------------------------------- controls

_DECLARED = [
    (label, control) for label, controls in study.EXTRA_CONTROLS.items() for control in controls
]


@pytest.mark.parametrize(("label", "control"), _DECLARED)
def test_each_targeted_control_reads_past_its_floor(label: str, control: str) -> None:
    ratio = properties.expected_control_ratio(label, control)
    if study.CONTROL_SIDES[control] == "below":
        assert ratio <= properties.BELOW_FLOOR
    else:
        assert ratio >= properties.ABOVE_FLOOR
    if control == "population_truth_control":
        assert properties.population_truth_coverage(label) <= properties.COVERAGE_FLOOR


def test_the_atom_rows_kept_in_the_density_cannot_be_a_study_control() -> None:
    """M75-a1 reads about 1 at the declared bandwidth, so the study does not declare it."""
    assert properties.kept_in_density_ratio() > 0.97
    assert all(
        "kept" not in control for controls in study.EXTRA_CONTROLS.values() for control in controls
    )


def test_each_control_kind_has_its_declared_side() -> None:
    for control, side in study.CONTROL_SIDES.items():
        assert SE_CONTROL_SIDES[control] == side


def _fit(label: str, seed: int) -> Any:
    frame = study.sample(label, N, seed)
    return frame, _quiet(lambda: study.fit(frame, label))


def test_the_derivative_parts_are_the_fit_derivative() -> None:
    _, result = _fit(P3, 43)
    continuous, atom = properties.derivative_parts(result, 2)
    np.testing.assert_allclose(
        continuous + atom, result.fits[study.LABEL].tuning_derivatives[1], rtol=1e-12
    )
    assert np.max(np.abs(atom)) > 0.1 * np.max(np.abs(continuous))


def _same_se(label: str, control: str, seed: int, patch: Any) -> None:
    frame, kept = _fit(label, seed)
    with patch:
        mutated = _quiet(lambda: study.fit(frame, label))
    assert kept[study.ESTIMAND].psi == pytest.approx(mutated[study.ESTIMAND].psi, abs=1e-10)
    assert properties.control_se(kept, control) == pytest.approx(
        mutated[study.ESTIMAND].std_error, rel=1e-6
    )
    assert abs(mutated[study.ESTIMAND].std_error / kept[study.ESTIMAND].std_error - 1.0) > 0.05


def test_the_atom_term_dropped_control_is_the_fit_without_the_atom_term() -> None:
    patch = mock.patch(
        "cleverly.interventions.tuning.atom_cap_derivative",
        lambda **kwargs: np.zeros(np.shape(kwargs["gradient"])[1]),
    )
    _same_se(P3, "atom_term_dropped_control", 47, patch)


def test_the_normalisation_control_is_the_fit_with_the_off_atom_normaliser() -> None:
    """M75-a1b: ``f_c`` divided by the weight off the atom scales node 2's influence by the
    at-risk share off the atom, which is what the control's curve does."""
    influence = tuning_module.tuner_influence

    def mutated(
        fitted: Any, doses: Any, frame: Any, at_risk: Any, weights: Any = None, atoms: Any = ()
    ) -> Any:
        out = influence(fitted, doses, frame, at_risk, weights, atoms)
        if not len(atoms):
            return out
        risk = np.asarray(at_risk, dtype=bool)
        share = 1.0 - float(np.mean(np.isin(np.asarray(doses)[risk], atoms)))
        return out * share

    patch = mock.patch("cleverly.longitudinal.regimen.tuner_influence", mutated)
    _same_se(P1, "atom_normalisation_control", 53, patch)


def test_the_continuity_control_is_the_fit_with_the_a1_form_on_the_atom() -> None:
    """M75-a2: the A1 form at the quantile on the atom, which the control's curve adds."""
    influence = tuning_module.tuner_influence

    def a1_form(
        fitted: Any, doses: Any, frame: Any, at_risk: Any, weights: Any = None, atoms: Any = ()
    ) -> Any:
        out = influence(fitted, doses, frame, at_risk, weights, atoms)
        if not len(atoms):
            return out
        a = np.asarray(doses, dtype=float)
        risk = np.asarray(at_risk, dtype=bool)
        w = np.ones(a.size)
        continuous = risk & ~np.isin(a, atoms)
        theta = float(fitted.theta[0])
        h = tuning_module.kernel_bandwidth(
            a[continuous], w[continuous], rule=fitted.tuner.bandwidth
        )
        density = float(
            np.sum(tuning_module._normal((theta - a[continuous]) / h)) / (h * risk.sum())
        )
        share = float(risk.mean())
        return np.where(
            risk, -((a <= theta).astype(float) - fitted.tuner.q) / (share * density), 0.0
        )[:, None]

    patch = mock.patch("cleverly.longitudinal.regimen.tuner_influence", a1_form)
    _same_se(P2, "continuity_form_control", 59, patch)


def test_the_term_dropped_control_is_the_fit_without_the_tuning_term() -> None:
    influence = tuning_module.tuner_influence
    patch = mock.patch(
        "cleverly.longitudinal.regimen.tuner_influence",
        lambda *args, **kwargs: np.zeros_like(influence(*args, **kwargs)),
    )
    _same_se(P1, "term_dropped_control", 61, patch)


# ---------------------------------------------------------------------------- oracle


@pytest.mark.parametrize("name", ["QA", "Q2A"])
def test_the_oracle_hazard_is_the_law_density(name: str) -> None:
    """The oracle's bin probabilities integrate each node's continuous law over its bins, and
    its atom classifier returns the declared masses."""
    label = P1 if name == "QA" else P3
    frame = study.sample(label, N, 67)
    oracle = study.oracle_density(frame, name)
    law = lawa.law(name)
    for width, edges in ((1, oracle.edges1), (3, oracle.edges2)):
        edges = np.asarray(edges)
        history = np.array([[0.6]]) if width == 1 else np.array([[0.6, 1.0, -0.3]])
        hazards = []
        for index in range(len(edges) - 1):
            row = np.concatenate([history, [[index]]], axis=1)
            hazards.append(oracle.predict_proba(row)[0, 1])
        survival = np.cumprod(np.concatenate([[1.0], 1.0 - np.asarray(hazards[:-1])]))
        probabilities = survival * np.asarray(hazards)
        if width == 1:
            mean, sd = law.mean1(history[0, 0]), 1.0
        else:
            mean, sd = law.mean2_of(history[0, 0], history[0, 2], history[0, 1]), law.sd2
        inner = law._tilted_cdf(edges[1:-1], np.full(len(edges) - 2, mean), sd, 0.0)
        expected = np.diff(np.concatenate([[0.0], inner, [1.0]]))
        np.testing.assert_allclose(probabilities, expected, atol=1e-9)
    labels = np.arange(len(law.atoms) + 1, dtype=float)
    classifier = study.OracleAtomHazard(name).fit(np.zeros((labels.size, 3)), labels)
    np.testing.assert_allclose(
        classifier.predict_proba(np.zeros((1, 3)))[0], [law.continuous_mass, *law.masses]
    )


# ---------------------------------------------------------------------------- P5


def test_the_fitted_rule_recovers_its_population_shift() -> None:
    """On 200,000 rows of law Q the root of the plug-in equation is near ``FITTED_DELTA``, and
    the population target ``Phi(delta(P))`` is ``tau``."""
    frame = lawq.sample(200_000, 71)
    shift = study.RootShift(study.fitted_tau())(frame)
    assert shift.delta == pytest.approx(study.FITTED_DELTA, abs=0.02)
    assert study.population_truth("fold_average_fitted") == study.fitted_tau()
    assert study.fitted_value(0.7) - study.fitted_value(0.3) > 0.02


def test_the_fitted_fold_average_truth_reads_each_fold_shift() -> None:
    frame = lawq.sample(N, 73)
    result = _quiet(lambda: study.fit(frame, "fold_average_fitted"))
    deltas = [float(fold.regimen.plan[1].delta) for fold in study._plan(result).fold_plans]
    assert len(deltas) == study.FOLDS and len(set(deltas)) == study.FOLDS
    expected = float(np.mean([study.fitted_value(delta) for delta in deltas]))
    assert study.fold_average_truth(result, "fold_average_fitted") == pytest.approx(expected)


def test_the_atom_fold_average_truth_reads_each_fold_tuner() -> None:
    frame = study.sample(P4, N, 79)
    result = _quiet(lambda: study.fit(frame, P4))
    by_node = {node.time: node for node in study._plan(result).tuning}
    thetas = [float(fit.theta[0]) for fit in by_node[2].fold_fits]
    assert len(set(thetas)) == study.FOLDS
    assert abs(study.fold_average_truth(result, P4) - study.population_truth(P4)) < 0.02


# ---------------------------------------------------------------------------- record


def test_the_record_lists_every_declared_cell() -> None:
    declared = {cell.cell for cell in properties.declared_cells()}
    assert declared == set(study.PROPERTY_CELLS["interval_calibration"])
    assert len(study.CALIBRATION_LABELS) == 7
    assert study.STUDY.truth_varies_by_replicate
    assert declared >= properties.REPLICATE_TRUTH_CELLS


def test_the_pilot_sizing_falls_back_to_the_at_target_count() -> None:
    """At 800 pilot draws the arm-pooled rule cannot size seven cells even when every pilot
    ratio is 1, so the declared sizing takes the at-target branch of the plans' rule: 3,600
    replicates (per cell 0.997, family 0.980), with an arm whose plug-in pass is below 0.90
    listed for an extended pilot."""
    assert properties.at_target_count() == study.PROVISIONAL_REPLICATES == 3600
    labels = list(study.CELLS)
    exact = properties.sizing(dict.fromkeys(labels, 1.0))
    assert exact["arm_pooled"]["R"] is None
    assert exact["rule"] == "at_target" and exact["R"] == 3600
    assert exact["extend"] == []
    off = properties.sizing({**dict.fromkeys(labels, 1.0), labels[0]: 1.04})
    assert off["R"] == 3600 and off["extend"] == [labels[0]]


def test_an_extension_confirms_a_departure_by_its_99_percent_interval() -> None:
    """A listed arm is extended to 2,000 draws; a departure is confirmed when the 99% interval
    of its pilot SE ratio, half-width 2.576 x 1.069 / sqrt(4000) = 0.0436, excludes 1."""
    assert properties.EXTENDED_DRAWS == 2000
    assert properties.departure(1.0, 2000)["interval"][1] - 1.0 == pytest.approx(0.0436, abs=2e-4)
    assert not properties.departure(1.04, 2000)["confirmed"]
    assert properties.departure(1.05, 2000)["confirmed"]
    assert properties.departure(0.95, 2000)["confirmed"]
    with pytest.raises(ValueError, match="names the arms"):
        properties.extension_pilot(Path("."), ())


def test_the_study_is_declared_and_not_registered() -> None:
    assert study.STUDY.slug not in {record.slug for record in registered()}
    if study.DECLARED_REPLICATES is None:
        with pytest.raises(RuntimeError, match="declared and not sized"):
            properties.generate_property_rows(n_jobs=1)


def test_the_seeds_are_new() -> None:
    others = {
        seed
        for record in registered()
        if record.slug != study.STUDY.slug
        for seed in (record.seed, record.resampling_seed)
        if seed is not None
    }
    assert not {study.SEED, study.RESAMPLING_SEED} & others


def test_the_declaration_recomputes_from_the_committed_pilot() -> None:
    """R, the extended arms and the absence of a confirmed departure follow from the pilot."""
    arms = properties.PILOT["arms"]
    assert set(arms) == set(study.CELLS)
    assert all(arm["draws"] == properties.PILOT_DRAWS for arm in arms.values())
    sizing = properties.sizing({label: arms[label]["se_ratio"] for label in study.CELLS})
    assert sizing["rule"] == properties.PILOT["sizing"]["rule"] == "at_target"
    assert sizing["R"] == properties.PILOT["sizing"]["R"] == study.DECLARED_REPLICATES == 3600
    assert sizing["extend"] == properties.PILOT["sizing"]["extend"]
    extended = properties.PILOT_EXTENSION["arms"]
    assert sorted(extended) == sorted(sizing["extend"])
    for arm in extended.values():
        assert arm["draws"] == properties.EXTENDED_DRAWS
        assert not properties.departure(arm["se_ratio"], arm["draws"])["confirmed"]
    assert {
        label: round(arms[label]["noise_sd"], 3) for label in study.CELLS
    } == properties.NOISE_SD


def test_the_configuration_names_no_key_the_record_owns() -> None:
    """The manifest writer refuses such a key at the end of a run, after every fit."""
    from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS

    assert not RECORD_CONFIGURATION_KEYS & set(study.CONFIGURATION)
