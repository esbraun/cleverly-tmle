"""The pre-run design of ``point-mtp-tuning`` (X75 S2): laws, oracles, controls and the record.

Every number the study declares before its run is recomputed here: the quadrature truths
against a Monte Carlo of each law, the oracle density against the law, the term-dropped
control's construction against a fit whose tuner influence is zero, each targeted control's
expected reading against its floor (plan section 5, control power), the kernel-bias rule that
picks the declared bandwidth, Q6's root and fold-average truth, the import isolation of the
law module, and the record's cells and seeds.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from cleverly.estimators import _tuned_policies as tuned_module
from tests import law_q_point_tuning as laws
from tests.studies import canonical_point_mtp_tuning as study
from tests.studies import point_mtp_tuning_properties as properties
from tests.studies.evidence.registry import registered

pytestmark = pytest.mark.xdist_group("point_mtp_tuning_design")

N = 2_000
TUNED_LABELS = [label for label in study.CALIBRATION_LABELS if not label.startswith("fold")]


def _quiet(build: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


# ---------------------------------------------------------------------------- laws


def test_the_law_module_never_imports_the_implementation() -> None:
    source = Path(laws.__file__).read_text(encoding="utf-8")
    names = {
        node.module or ""
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert not any(name.startswith("cleverly") for name in names), names


def test_the_tuned_truths_are_not_the_natural_course() -> None:
    """Each truth moves the mean: a cap that moved nothing would be a vacuous cell."""
    natural = float(np.mean(laws.base().m_point(*_monte_carlo_base())))
    assert laws.population_truth() - natural > 0.05
    assert abs(laws.marginal_truth() - laws.population_truth()) > 0.005
    assert laws.level_truth(1) - laws.level_truth(0) > 0.05


def _monte_carlo_base() -> tuple[np.ndarray, np.ndarray]:
    frame = laws.base_sample(400_000, 7)
    return frame["W"].to_numpy(), frame["A"].to_numpy()


@pytest.mark.parametrize(
    ("label", "draw", "value"),
    [
        ("population_quantile_tau2", "base", None),
        ("population_quantile_level0_tau2", "intermediate", 0),
        ("population_quantile_level1_tau2", "intermediate", 1),
    ],
)
def test_the_quadrature_truth_matches_a_monte_carlo(label: str, draw: str, value: Any) -> None:
    """The plug-in of the true regression at the population cap, on 400,000 draws."""
    frame = study.sample(draw, 400_000, 11)
    w, a = frame["W"].to_numpy(), frame["A"].to_numpy()
    cap = float(laws.base().theta[0][0])
    moved = np.where(a + 1.0 <= cap, a + 1.0, a)
    mean = laws.base().m_point(w, moved) if value is None else laws.m_level(moved, w, value)
    se = float(np.std(mean) / np.sqrt(mean.size))
    assert abs(float(np.mean(mean)) - properties.truth(label)) < 4.0 * se


def test_the_stratum_truths_and_shares_match_a_monte_carlo() -> None:
    frame = laws.sample_strata(400_000, 13)
    codes = frame["S"].to_numpy()
    w, a = frame["W"].to_numpy(), frame["A"].to_numpy()
    for code in laws.STRATA:
        rows = codes == code
        assert rows.mean() == pytest.approx(laws.stratum_share(code), abs=0.003)
        cap = float(np.quantile(a[rows], 0.5))
        assert cap == pytest.approx(float(laws.stratum_law(code).theta[0][0]), abs=0.01)
        cap = float(laws.stratum_law(code).theta[0][0])
        moved = np.where(a[rows] + 1.0 <= cap, a[rows] + 1.0, a[rows])
        mean = laws.base().m_point(w[rows], moved)
        se = float(np.std(mean) / np.sqrt(mean.size))
        assert abs(float(np.mean(mean)) - laws.stratum_truth(code)) < 4.0 * se


def test_the_respondent_quantile_is_the_respondents_median() -> None:
    frame = laws.sample_missing(400_000, 17)
    respondents = frame.loc[frame["D"] == 1, "A"].to_numpy()
    assert float(np.median(respondents)) == pytest.approx(laws.respondent_quantile(), abs=0.01)
    assert laws.respondent_quantile() < float(laws.base().theta[0][0]) - 0.1


def test_the_atom_law_holds_its_atom_below_the_cap() -> None:
    """Q5 is case A1: the cap sits at a continuity point and the atom's image lies above it
    (R-b3), so the atom is held."""
    law = laws.ATOM_LAW
    ((value, mass),) = law.atoms
    theta = float(law.theta[0])
    assert not law.on_atom
    assert value + 1.0 > theta > value
    frame = study.sample("atoms", 400_000, 19)
    assert float(np.mean(frame["A"] == value)) == pytest.approx(mass, abs=0.003)
    assert float(np.quantile(frame["A"], law.q)) == pytest.approx(theta, abs=0.01)


def test_q6_has_a_root_and_its_truth_is_tau() -> None:
    delta = laws.population_delta()
    lo, hi = laws.FITTED_BRACKET
    assert lo < delta < hi
    assert laws.phi_shift(delta) == pytest.approx(laws.FITTED_TARGET, abs=1e-10)
    assert laws.phi_shift(lo) < laws.FITTED_TARGET < laws.phi_shift(hi)


def test_q6_fold_average_truth_reads_each_fold_policy() -> None:
    frame = study.sample("fitted", N, 5)
    result = _quiet(lambda: study.fit("fitted", frame))
    maps = result.nuisance.policies.fold_policies[0]
    assert len(maps) == 5
    deltas = [float(policy.delta) for policy in maps]
    assert max(deltas) - min(deltas) > 1e-4
    assert all(abs(d - laws.population_delta()) < 0.2 for d in deltas)
    assert study.fold_average_truth(result) == pytest.approx(
        np.mean([laws.phi_shift(d) for d in deltas]), abs=1e-14
    )
    assert study.FITTED_ESTIMAND in result.estimates


# ---------------------------------------------------------------------------- oracles


@pytest.mark.parametrize("cell", ["base", "strata", "atoms"])
def test_the_oracle_hazard_is_the_law_density(cell: str) -> None:
    """The oracle's bin probabilities integrate the law's dose density over each bin."""
    from scipy.stats import norm

    frame = study.sample(cell, N, 23)
    oracle = study.oracle_density(cell, frame).fit(None, None)
    edges = np.asarray(oracle.edges)
    w = np.array([-1.0, 0.0, 0.7]) if cell != "atoms" else np.array([0.1, 0.5, 0.9])
    width = oracle.n_covariates
    for value in w:
        hazards = []
        for index in range(len(edges) - 1):
            row = np.zeros((1, width + 1))
            row[0, 0], row[0, -1] = value, index
            hazards.append(oracle.predict_proba(row)[0, 1])
        survival = np.cumprod(np.concatenate([[1.0], 1.0 - np.asarray(hazards[:-1])]))
        probabilities = survival * np.asarray(hazards)
        centre = oracle.mean[0] + oracle.mean[1] * value
        lo, hi = (-4.0 - centre) / oracle.sd, (4.0 - centre) / oracle.sd
        cdf = (norm.cdf((np.clip(edges, -4.0, 4.0) - centre) / oracle.sd) - norm.cdf(lo)) / (
            norm.cdf(hi) - norm.cdf(lo)
        )
        expected = np.diff(np.concatenate([[0.0], cdf[1:-1], [1.0]]))
        np.testing.assert_allclose(probabilities, expected, atol=1e-9)
    if cell == "atoms":
        classes = oracle.predict_proba(np.zeros((2, width)))
        np.testing.assert_allclose(classes[:, 1], laws.ATOM_LAW.atoms[0][1])


# ---------------------------------------------------------------------------- controls


def _zero_influence(*args: Any, **kwargs: Any) -> np.ndarray:
    return np.zeros_like(_INFLUENCE(*args, **kwargs))


_INFLUENCE = tuned_module.tuner_influence


@pytest.mark.parametrize("cell", ["base", "strata", "missing", "intermediate", "atoms"])
def test_the_term_dropped_se_is_the_fit_without_the_tuning_term(cell: str) -> None:
    """The control's SE equals the SE of the same fit with a zero tuner influence, on every
    row of the cell: the stratum rows carry the term over the stratum share."""
    frame = study.sample(cell, N, 29)
    kept = _quiet(lambda: study.fit(cell, frame))
    with mock.patch.object(tuned_module, "tuner_influence", _zero_influence):
        dropped = _quiet(lambda: study.fit(cell, frame))
    for label in properties.FIT_SETS[cell]:
        _, name = study.CALIBRATION_LABELS[label]
        level = properties._level(label)
        own = kept if level is None else kept[level]
        zero = dropped if level is None else dropped[level]
        assert own.estimates[name].psi == pytest.approx(zero.estimates[name].psi, abs=1e-12)
        assert properties.term_dropped_se(own, name, frame, label) == pytest.approx(
            zero.estimates[name].std_error, rel=1e-6
        )
        assert zero.estimates[name].std_error < 0.9 * own.estimates[name].std_error


@pytest.mark.parametrize("label", TUNED_LABELS)
def test_each_term_dropped_control_reads_below_its_floor(label: str) -> None:
    assert properties.expected_ratio(label) <= properties.RATIO_FLOOR


@pytest.mark.parametrize(
    ("label", "control"),
    [
        ("population_quantile_stratum0_tau2", "pooled_tuner_truth_control"),
        ("population_quantile_stratum2_tau2", "pooled_tuner_truth_control"),
        ("population_quantile_missing_tau2", "respondent_truth_control"),
    ],
)
def test_each_truth_substitution_reads_below_its_floor(label: str, control: str) -> None:
    coverage = properties.fixed_bias_coverage(properties.substitution_bias(label, control))
    assert coverage <= properties.COVERAGE_FLOOR


def test_the_middle_stratum_has_no_pooled_tuner_control() -> None:
    """The pooled median is the middle stratum's own by symmetry, so its control could not
    fail; it is not declared."""
    label = "population_quantile_stratum1_tau2"
    bias = properties.substitution_bias(label, "pooled_tuner_truth_control")
    assert properties.fixed_bias_coverage(bias) > properties.COVERAGE_FLOOR
    assert "pooled_tuner_truth_control" not in study.EXTRA_CONTROLS[label]


def test_the_quadrature_ratios_agree_with_the_curves_of_one_fit() -> None:
    """The quadrature's term-dropped ratio is near one large fit's curve ratio (n = 20,000)."""
    frame = study.sample("base", 20_000, 31)
    result = _quiet(lambda: study.fit("base", frame))
    name = study.ESTIMAND
    ratio = properties.term_dropped_se(result, name, frame, "population_quantile_tau2") / float(
        result.estimates[name].std_error
    )
    assert ratio == pytest.approx(properties.expected_ratio("population_quantile_tau2"), abs=0.03)


# ---------------------------------------------------------------------------- bandwidth


@pytest.mark.parametrize("label", TUNED_LABELS)
def test_the_kernel_bias_rule_picks_the_declared_bandwidth(label: str) -> None:
    assert properties.declared_bandwidth(label) == study.BANDWIDTH


def test_the_kernel_bias_reproduces_mtp_tuning_node_one() -> None:
    """The base law is ``mtp-tuning``'s node 1, whose Silverman ``f`` bias is 1.86%."""
    biases = properties.kernel_biases("population_quantile_tau2", "silverman")
    assert biases["f"] == pytest.approx(0.0186, abs=0.0005)


# ---------------------------------------------------------------------------- record


def test_the_record_lists_every_declared_cell() -> None:
    declared = {f"{cell.cell}" for cell in properties.declared_cells()}
    assert declared == set(study.PROPERTY_CELLS["interval_calibration"])
    assert len(study.CALIBRATION_LABELS) == 10
    assert set(properties.FIT_SETS) == set(study.CELLS)
    assert study.STUDY.truth_varies_by_replicate
    assert declared >= properties.REPLICATE_TRUTH_CELLS


def test_the_seeds_are_new() -> None:
    others = {
        seed
        for record in registered()
        if record.slug != study.STUDY.slug
        for seed in (record.seed, record.resampling_seed)
        if seed is not None
    }
    assert not {study.SEED, study.RESAMPLING_SEED} & others


# ---------------------------------------------------------------------------- sizing


def _pilot_ratios() -> dict[str, float]:
    return {
        f"{label}__correctly_specified": float(arm["se_ratio"])
        for label, arm in properties.POINT_PILOT["arms"].items()
    }


def test_the_replications_are_the_arm_pooled_rule_on_the_pilot() -> None:
    from tests.studies import repeated_sizing as sizing

    pilot = properties.POINT_PILOT
    correlations = properties.label_correlations(pilot)
    ratios = _pilot_ratios()
    assert set(ratios) == {f"{label}__correctly_specified" for label in study.CALIBRATION_LABELS}
    replicates = sizing.calibration_replicates(
        study.STUDY.margins, ratios, pilot["pilot_draws"], correlations
    )
    assert set(properties.CALIBRATION_REPLICATES.values()) == {replicates}
    assert replicates == 4_000


def test_the_stratum_pilot_reads_the_declared_n() -> None:
    """The stratum rows read high at n = 2,000 and inside the band at the declared 6,000."""
    assert properties.CELL_N["strata"] == 6_000
    assert {n for cell, n in properties.CELL_N.items() if cell != "strata"} == {2_000}
    thin = properties.POINT_PILOT["strata_n2000"]
    assert min(arm["se_ratio"] for arm in thin.values()) > 1.01
    for label in properties.FIT_SETS["strata"]:
        assert abs(properties.POINT_PILOT["arms"][label]["se_ratio"] - 1.0) < 0.025


def test_each_noise_control_reads_its_own_arm() -> None:
    for label, arm in properties.POINT_PILOT["arms"].items():
        assert properties.NOISE_SD[label] == pytest.approx(arm["noise_sd"], abs=5e-4)


def test_every_pilot_control_reads_as_declared() -> None:
    """Each term-dropped control's pilot SE ratio lies below the floor, each truth
    substitution's pilot coverage below 0.88, and Q6's fold-map substitution covers, so it is
    not declared."""
    for label, arm in properties.POINT_PILOT["arms"].items():
        assert set(arm["controls"]) == set(study.EXTRA_CONTROLS[label])
        for control, reading in arm["controls"].items():
            if control == "term_dropped_control":
                assert reading["se_ratio"] <= properties.RATIO_FLOOR
            else:
                assert reading["coverage"] <= properties.COVERAGE_FLOOR
    fitted = properties.POINT_PILOT["arms"]["fold_average_fitted_tau2"]
    assert fitted["full_sample_coverage"] > properties.FULL_SAMPLE_COVERAGE_FLOOR


def test_the_budget_is_recorded() -> None:
    hours = properties.BUDGET["cpu_hours"]
    assert set(properties.BUDGET["seconds"]) == set(study.CELLS)
    assert hours["python_total"] == pytest.approx(hours["calibration"] + hours["primary"])
    assert hours["python_total"] < 20.0


def test_the_atom_cap_sits_far_from_the_atom_image() -> None:
    """The plan's margin: the cap lies at least 8 tuner SEs below the atom's image, so no
    replication's tuned cap reaches it (measured 27)."""
    law = laws.ATOM_LAW
    ((value, _),) = law.atoms
    gap = (value + 1.0 - float(law.theta[0])) / law.tuner_se(N)
    assert gap > 8.0


def test_a_small_property_run_summarizes() -> None:
    """Every declared control kind has a verdict rule: two replicates of every fit set run
    through the rows, the derived controls and the summary (design review B1)."""
    rows = _quiet(lambda: properties.generate_property_rows(n_jobs=1, budget=3))
    assert set(rows["cell"]) == set(study.PROPERTY_CELLS["interval_calibration"])
    summary = _quiet(lambda: properties.summarize_properties(rows))
    assert set(summary["cell"]) >= set(study.PROPERTY_CELLS["interval_calibration"])
    truth_controls = summary[
        summary["cell"].str.endswith(("pooled_tuner_truth_control", "respondent_truth_control"))
    ]
    assert len(truth_controls) == 3
    assert truth_controls["passed"].astype(bool).all()


def test_the_configuration_names_no_key_the_record_owns() -> None:
    """The manifest writer refuses such a key at the end of a run, after every fit."""
    from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS

    assert not RECORD_CONFIGURATION_KEYS & set(study.CONFIGURATION)
