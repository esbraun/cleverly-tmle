"""The design of the declared ``torch-hazard-network`` study (X94 part (b), S-b).

Every number the declaration fixes is recomputed here or pinned beside the computation that
made it: the exact truths and their witnesses, the efficiency bounds that size the noise
controls and their witness from the observed-data influence curve, the limit bias of the
main-terms control from a fit at n = 200,000 and the targets it gates, the power of that gate,
the pilot (``tests/studies/torch_hazard_network_pilot.csv`` and its noise covariance), the
replications by the guide's sizing rule and their family-wise pass probability, the plug-in
departures, their influence-curve diagnosis on the pilot draws
(``tests/studies/torch_hazard_network_pilot_diagnosis.csv.gz``) and its witnesses, the
designed chance of each red-cell reading under the guide's conservative reading at the pilot's
ratios and at witness ratios, the primary size and its pass probability at the pilot's bias,
the oracle precondition and the primary's red reading, and the smoke's CPU projection. The
verdict functions are checked on constructed rows, each against a mutation that must turn it.
The tests that fit a network carry the ``torch`` marker.
"""

from __future__ import annotations

import math
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import binom, norm
from sklearn.linear_model import LogisticRegression

from tests.studies import _torch_hazard_network_law as law
from tests.studies import repeated_sizing as sizing
from tests.studies import torch_hazard_network as study
from tests.studies import torch_hazard_network_pilot as pilot
from tests.studies import torch_hazard_network_properties as properties
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.property_verdicts import DIAGNOSTIC_ROLE
from tests.studies.evidence.registry import registered

MARGINS = study.STUDY.margins
TARGETS = tuple(law.TARGETS)

# ------------------------------------------------------------------------------- the record


def test_the_record_is_declared_and_not_registered() -> None:
    """A declaration: gated, no reference, no run's files, absent from the registry.

    The directory holds the runner entry point only: no artifact, manifest or run log.
    """
    from tests.canonical.declared_run import RECORD_FILES
    from tests.canonical.regenerate import ARTIFACT_NAMES

    record = study.STUDY
    assert record.publication_policy == "gated"
    assert record.reference is None and record.pending_reference is None
    assert record.slug not in {r.slug for r in registered()}
    assert (record.artifacts / "regenerate.py").is_file()
    written = {*ARTIFACT_NAMES, *RECORD_FILES, *record.property_artifacts}
    assert not {name for name in written if (record.artifacts / name).exists()}
    assert properties.FAILURE_BOUND == 0.01
    assert record.failure_bound == {record.implementation: 0.01}
    assert record.n == law.N == properties.CALIBRATION_N == 2_000
    assert law.N_TIMES == 4


def test_the_seeds_are_the_study_s_own() -> None:
    taken = {s for r in registered() for s in (r.seed, r.resampling_seed) if s is not None}
    assert not {study.SEED, study.RESAMPLING_SEED} & taken
    assert study.SEED != study.RESAMPLING_SEED


def test_the_payloads_write_exactly_the_declared_cells() -> None:
    """Every key's cells, with the derived controls, are the declared cells and no others."""
    written = {
        cell for key in properties._payloads(study.STUDY, 3) for cell in properties._cells_of(key)
    }
    declared = {f"{f}/{c}" for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared
    # A learners draw past the Super Learner's share writes no Super Learner cell.
    late = next(
        key
        for key in properties._payloads(study.STUDY, None)
        if key[0][-1] == "learners" and key[0][2] == properties.SUPER_LEARNER_REPLICATES
    )
    assert not any(cell.endswith("__super_learner") for cell in properties._cells_of(late))


def _declared_seeds() -> tuple[set[int], set[int], set[int]]:
    keys = [key[0] for key in properties._payloads(study.STUDY, None)]
    samples = {key[5] for key in keys}
    folds = {key[6] for key in keys}
    learners = {
        getattr(study.learner_seeds(study.STUDY, "learners", r), slot)
        for r in range(properties.PROPERTY_REPLICATES)
        for slot in law.LEARNER_SLOTS
    }
    return samples, folds, learners


def test_the_streams_are_distinct_and_the_oracle_draws_its_own_samples() -> None:
    keys = [key[0] for key in properties._payloads(study.STUDY, None)]
    assert len(keys) == properties.PROPERTY_REPLICATES + properties.ORACLE_REPLICATES
    samples, folds, learners = _declared_seeds()
    assert len(samples) == len(keys) and len(folds) == len(keys)
    assert not samples & folds
    assert len(learners) == 3 * properties.PROPERTY_REPLICATES
    assert not learners & (samples | folds)
    primary_folds = {
        study.stream_seed(study.STUDY, "fold_partition", "primary", study.PRIMARY_SCENARIO, r)
        for r in range(study.PRIMARY_REPLICATES)
    }
    primary_samples = {
        study.replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, r)
        for r in range(study.PRIMARY_REPLICATES)
    }
    primary_learners = {
        getattr(study.learner_seeds(study.STUDY, "primary", study.PRIMARY_SCENARIO, r), slot)
        for r in range(study.PRIMARY_REPLICATES)
        for slot in law.LEARNER_SLOTS
    }
    assert len(primary_samples) == study.PRIMARY_REPLICATES
    taken = samples | folds | learners
    assert not primary_folds & taken
    assert not primary_samples & (taken | primary_folds)
    assert not primary_learners & (taken | primary_folds | primary_samples)


def test_the_smoke_reads_no_declared_seed() -> None:
    assert max(properties.GROUP_REPLICATES.values()) <= properties.SMOKE_START


# ---------------------------------------------------------------------------------- the law

#: The truths of plan 5.2, quoted at three decimals.
PLAN_TRUTHS = {
    "risk1_t2": 0.171,
    "risk0_t2": 0.202,
    "rd_t2": -0.031,
    "risk1_t4": 0.286,
    "risk0_t4": 0.367,
    "rd_t4": -0.081,
}

#: The truths by quadrature (:func:`~tests.studies._torch_hazard_network_law.truths`).
TRUTHS = {
    "risk1_t2": 0.171428950857103,
    "risk0_t2": 0.202090030662042,
    "rd_t2": -0.030661079804939,
    "risk1_t4": 0.286394423775764,
    "risk0_t4": 0.366993022675095,
    "rd_t4": -0.080598598899330,
}


def test_the_truths_by_quadrature() -> None:
    truths = law.truths()
    for target, value in TRUTHS.items():
        assert truths[target] == pytest.approx(value, abs=1e-12)
        assert truths[target] == pytest.approx(PLAN_TRUTHS[target], abs=6e-4)
        # The rule has converged: a finer rule moves no truth past 1e-10.
        assert law.truths(32)[target] == pytest.approx(value, abs=1e-10)
    assert truths["rd_t2"] == pytest.approx(truths["risk1_t2"] - truths["risk0_t2"], abs=1e-15)


def _counterfactual_incidence(a: int, n: int, seed: int) -> np.ndarray:
    """``P(T <= t, J = 1)`` at ``t = 1..4`` from ``n`` simulated units set to ``A = a``."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, (n, 5))
    arm = np.full(n, float(a))
    alive = np.ones(n, dtype=bool)
    hit = np.zeros((n, law.N_TIMES), dtype=bool)
    for k in law.NODES:
        first, second = law.hazards(k, arm, w)
        u = rng.uniform(size=n)
        one = alive & (u < first)
        two = alive & (u >= first) & (u < first + second)
        hit[:, k - 1] = one
        alive &= ~one & ~two
    return np.cumsum(hit, axis=1).mean(axis=0)


def test_the_truths_by_a_large_simulation() -> None:
    """A witness that shares no code with the quadrature beyond the hazards."""
    n = 2_000_000
    for a, stem in ((1, "risk1"), (0, "risk0")):
        curve = _counterfactual_incidence(a, n, 41 + a)
        for t in law.HORIZONS:
            value = TRUTHS[f"{stem}_t{t}"]
            tolerance = 4.5 * math.sqrt(value * (1 - value) / n)
            assert abs(curve[t - 1] - value) < tolerance


def test_a_wrong_softmax_would_move_the_truth() -> None:
    """Mutation: cause-specific logistic hazards in place of the softmax move a truth far."""
    w, mass = law._grid(16)
    arm = np.ones(len(w))
    survival, out = np.ones(len(w)), np.zeros(len(w))
    for k in (1, 2):
        eta1, eta2 = law.logits(k, arm, w)
        first, second = expit(eta1), expit(eta2)
        out += survival * first
        survival *= 1 - first - second
    assert abs(float(mass @ out) - TRUTHS["risk1_t2"]) > 5e-3


def test_the_law_s_ranges_and_rates() -> None:
    """``g0`` in about [0.18, 0.88]; per-node rates as plan 5.2 quotes them."""
    assert expit(-0.2 - 0.5 - 2.5 / 3) == pytest.approx(0.1775, abs=1e-4)
    assert expit(-0.2 + 0.5 + 5.0 / 3) == pytest.approx(0.8773, abs=1e-4)
    frame = law.draw(400_000, 9)
    g = law.propensity(frame[list(law.COVARIATES)].to_numpy())
    assert g.min() >= 0.1775 - 1e-4 and g.max() <= 0.8773 + 1e-4
    censored = 1.0 - np.nanmean(frame[list(law.CENSORING_COLUMNS)].to_numpy())
    cause1 = np.nanmean(frame[list(law.EVENT_COLUMNS["cause1"])].to_numpy())
    cause2 = np.nanmean(frame[list(law.EVENT_COLUMNS["cause2"])].to_numpy())
    assert censored == pytest.approx(0.046, abs=0.003)
    assert cause1 == pytest.approx(0.11, abs=0.01)
    assert cause2 == pytest.approx(0.052, abs=0.003)


def test_the_draw_follows_the_wide_layout() -> None:
    """After a unit leaves, its columns are NaN; an event or a censoring ends its follow-up."""
    frame = law.draw(20_000, 4)
    alive = np.ones(len(frame), dtype=bool)
    for k in law.NODES:
        c = frame[law.CENSORING_COLUMNS[k - 1]].to_numpy()
        e1 = frame[law.EVENT_COLUMNS["cause1"][k - 1]].to_numpy()
        e2 = frame[law.EVENT_COLUMNS["cause2"][k - 1]].to_numpy()
        assert np.isnan(c[~alive]).all() and not np.isnan(c[alive]).any()
        seen = alive & (c == 1)
        assert not np.isnan(e1[seen]).any() and np.isnan(e1[~seen]).all()
        assert not np.any((e1[seen] == 1) & (e2[seen] == 1))
        alive = seen & (e1 == 0) & (e2 == 0)
    assert 0 < alive.sum() < len(frame)


def test_the_efficiency_bounds() -> None:
    bounds = law.efficiency_sd()
    for target, declared in study.EFFICIENCY_BOUNDS.items():
        assert bounds[target] == pytest.approx(declared, abs=1e-6)
        assert law.efficiency_sd(32)[target] == pytest.approx(declared, abs=1e-6)


def _observed_curve(
    frame: pd.DataFrame, a: int, horizon: int, *, weighted: bool = True
) -> np.ndarray:
    """The efficient influence curve of ``F_1(horizon | a)`` on observed data, true nuisances.

    Written from the indicators of the drawn frame: ``1{A = a} / g_a`` times, at each node
    ``k <= horizon`` where the unit is seen uncensored and at risk, ``(Z_k - Q_k)`` over the
    cumulative probability of staying uncensored, plus ``F_1(horizon | a, W)``.
    """
    w = frame[list(law.COVARIATES)].to_numpy()
    n = len(w)
    arm = np.full(n, float(a))
    treated = (frame["A"].to_numpy() == a).astype(float)
    g = law.propensity(w) if a == 1 else 1 - law.propensity(w)
    kept = 1 - law.censoring(arm, w)
    steps = [law.hazards(k, arm, w) for k in range(1, horizon + 1)]
    regressions = [np.zeros(n)] * (horizon + 1)
    for k in range(horizon, 0, -1):
        first, second = steps[k - 1]
        regressions[k - 1] = first + (1 - first - second) * regressions[k]
    curve = regressions[0].copy()
    for k in range(1, horizon + 1):
        seen = frame[law.CENSORING_COLUMNS[k - 1]].to_numpy() == 1
        e1 = np.nan_to_num(frame[law.EVENT_COLUMNS["cause1"][k - 1]].to_numpy())
        e2 = np.nan_to_num(frame[law.EVENT_COLUMNS["cause2"][k - 1]].to_numpy())
        z = e1 + (1 - e1 - e2) * regressions[k]
        weight = kept**k if weighted else 1.0
        curve += treated / g * seen / weight * (z - regressions[k - 1])
    return curve


def test_the_efficiency_bounds_by_the_observed_curve() -> None:
    """A witness from the drawn frame's own indicators, at n = 1,000,000."""
    frame = law.draw(1_000_000, 31)
    for target, (_, horizon, kind) in law.TARGETS.items():
        if kind == "rd":
            curve = _observed_curve(frame, 1, horizon) - _observed_curve(frame, 0, horizon)
        else:
            curve = _observed_curve(frame, int(kind), horizon)
        assert float(curve.mean()) == pytest.approx(TRUTHS[target], abs=4.5e-3)
        assert float(curve.std()) == pytest.approx(study.EFFICIENCY_BOUNDS[target], rel=5e-3)
    # Mutation: a curve without the censoring weight misses the bound by far more than the
    # tolerance above.
    unweighted = _observed_curve(frame, 0, 4, weighted=False)
    assert float(unweighted.std()) < (1.0 - 0.02) * study.EFFICIENCY_BOUNDS["risk0_t4"]


# -------------------------------------------------------------------------- the oracle bases


def test_the_oracle_bases_refuse_another_column_contract() -> None:
    x = np.column_stack([np.zeros((5, 5)), np.ones(5)])
    with pytest.raises(ValueError, match="6 columns"):
        law.hazard_basis(x[:, 1:])
    with pytest.raises(ValueError, match="binary treatment in column 5"):
        law.hazard_basis(np.full((5, 6), 0.3))
    with pytest.raises(ValueError, match="5 columns"):
        law.treatment_basis(x)
    with pytest.raises(ValueError, match="binary treatment"):
        law.censoring_basis(np.full((5, 6), 0.3))


def test_the_oracle_mechanisms_and_the_second_cause_are_correctly_specified() -> None:
    """At n = 200,000 the oracle's logistic fits recover the law's coefficients.

    The sequential fit regresses cause 2 among the units at risk that had no cause-1 event,
    where its logit is ``eta_2`` exactly; the treatment and the censoring are main-terms
    logistic laws on their bases.
    """
    frame = law.draw(200_000, 21)
    w = frame[list(law.COVARIATES)].to_numpy()
    design = np.column_stack([w, frame["A"].to_numpy()])
    chosen = law.learners("oracle")
    g = chosen["treatment_learner"].fit(w, frame["A"])
    np.testing.assert_allclose(g[-1].coef_[0], [0.5, 2.5], atol=0.04)
    assert g[-1].intercept_[0] == pytest.approx(-0.2, abs=0.02)
    seen = frame["C1"].to_numpy() == 1
    c = chosen["censoring_learner"].fit(design, (frame["C1"].to_numpy() == 0).astype(int))
    np.testing.assert_allclose(c[-1].coef_[0], [0.5, 0.3], atol=0.06)
    rows = seen & (frame["E1_1"].to_numpy() == 0)
    h = chosen["outcome_learner"].fit(design[rows], frame.loc[rows, "E2_1"].astype(int))
    np.testing.assert_allclose(h[-1].coef_[0], [0.0, 0.6, 0.0, 0.0, 0.0, 0.4], atol=0.08)
    assert h[-1].intercept_[0] == pytest.approx(-3.0, abs=0.05)


# ------------------------------------------------------------------ the main-terms control

#: The main-terms fit at n = 200,000, sample seed 11 and fold seed 12: per target ``(bias,
#: reported SE at that n, SD scaled to n = 2,000)``. The fixture below refits it.
MAIN_TERMS_LIMIT: dict[str, tuple[float, float, float]] = {
    "risk1_t2": (0.0629, 0.00146, 0.0146),
    "risk0_t2": (-0.0252, 0.00121, 0.0121),
    "rd_t2": (0.0880, 0.00189, 0.0189),
    "risk1_t4": (0.0884, 0.00173, 0.0173),
    "risk0_t4": (-0.0358, 0.00152, 0.0152),
    "rd_t4": (0.1242, 0.00229, 0.0229),
}
LIMIT_N = 200_000


@pytest.fixture(scope="module")
def main_terms_limit() -> dict[str, tuple[float, float, float]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = law.estimates(law.fit(law.draw(LIMIT_N, 11), "main_terms", 12))
    out: dict[str, tuple[float, float, float]] = {}
    for target, estimate in fitted.items():
        se = float(estimate.std_error)
        out[target] = (
            float(estimate.psi) - TRUTHS[target],
            se,
            se * math.sqrt(LIMIT_N / law.N),
        )
    return out


def test_the_main_terms_limit_is_the_pinned_one(main_terms_limit: dict) -> None:
    assert set(MAIN_TERMS_LIMIT) == set(TARGETS)
    for target, (bias, se, sd) in MAIN_TERMS_LIMIT.items():
        got = main_terms_limit[target]
        assert got[0] == pytest.approx(bias, abs=1e-3)
        assert got[1] == pytest.approx(se, abs=1e-4)
        assert got[2] == pytest.approx(sd, abs=1e-3)


def predicted_bias_sd(target: str) -> float:
    """The limit bias over the SD at n = 2,000, read at four of its own SEs toward zero."""
    bias, se, sd = MAIN_TERMS_LIMIT[target]
    return (abs(bias) - 4.0 * se) / sd


def test_the_gated_controls_are_the_targets_at_or_above_the_rule() -> None:
    """The arm1 targets sit 3.9 to 5.0 SD out after the MC allowance; the arm0 ones 1.7 and 2.0.

    Plan 5.2 quotes -2.3 and -2.4 for the arm0 targets at n = 40,000 with two folds; at the
    declared five folds and n = 200,000 they stay below the rule either way, so they are
    reported. The pilot's main-terms arm reads -2.04 and -2.26 SD on them.
    """
    gated = tuple(t for t in TARGETS if predicted_bias_sd(t) >= properties.CONTROL_GATE_SD)
    assert gated == properties.GATED_CONTROLS
    expected_sd = {
        "risk1_t2": 3.91,
        "risk0_t2": 1.68,
        "rd_t2": 4.26,
        "risk1_t4": 4.71,
        "risk0_t4": 1.96,
        "rd_t4": 5.02,
    }
    for target, value in expected_sd.items():
        assert predicted_bias_sd(target) == pytest.approx(value, abs=0.02)
    for target in TARGETS:
        expected = "control" if target in gated else DIAGNOSTIC_ROLE
        assert properties.control_role(target) == expected


def control_coverage(bias_sd: float) -> float:
    """The coverage of a Wald interval with an honest SE whose centre is ``bias_sd`` SDs off."""
    z = float(norm.ppf(1.0 - MARGINS.alpha / 2.0))
    return float(norm.cdf(z - bias_sd) - norm.cdf(-z - bias_sd))


def control_power(replicates: int, coverage: float) -> float:
    """P(the exact 99% coverage interval's upper limit falls below the ceiling)."""
    counts = np.arange(replicates + 1)
    highs = np.array(
        [
            clopper_pearson(int(c), replicates, confidence_level=MARGINS.confidence_level).high
            for c in counts
        ]
    )
    accepted = counts[highs < properties.CONTROL_COVERAGE_CEILING]
    return float(binom.cdf(int(accepted.max()), replicates, coverage)) if accepted.size else 0.0


def test_the_control_gate_has_power_at_the_declared_size() -> None:
    """At 2.5 SD (the least a gated target can sit) the gate's power is still above 0.99."""
    replicates = properties.PROPERTY_REPLICATES
    for target in properties.GATED_CONTROLS:
        assert control_power(replicates, control_coverage(predicted_bias_sd(target))) > 0.999
    assert control_power(replicates, control_coverage(properties.CONTROL_GATE_SD)) >= 0.99
    # Control: an unbiased fit fails the gate.
    assert control_power(replicates, control_coverage(0.0)) < 1e-100


# ------------------------------------------------------------------------------ the sizing


def positive_cells() -> list[str]:
    """The gated calibration positives: the ``network`` cells."""
    return [c for c in study.CALIBRATION_CELLS if c.rsplit("__", 1)[1] in properties.POSITIVES]


@pytest.fixture(scope="module")
def pilot_summary() -> pd.DataFrame:
    return pd.read_csv(pilot.SUMMARY).set_index(["arm", "target"])


@pytest.fixture(scope="module")
def pilot_noise() -> pd.DataFrame:
    return pd.read_csv(pilot.NOISE).set_index(["arm", "target"])


def pilot_ratios(summary: pd.DataFrame, arm: str = "network") -> dict[str, float]:
    return {f"{t}__{arm}": float(summary.loc[(arm, t), "se_ratio"]) for t in TARGETS}


def network_group(summary: pd.DataFrame, noise: pd.DataFrame) -> sizing.PilotGroup:
    """The ``network`` arm's six ratios as one pilot group, with their bootstrap covariance.

    The six targets come from the same fits, so their pilot noise is correlated; the
    covariance is the pilot's own bootstrap over draws (:func:`pilot.noise`).
    """
    values = np.array(list(pilot_ratios(summary).values()))
    covariance = noise.loc["network"].loc[list(TARGETS), list(TARGETS)].to_numpy(float)
    return sizing.PilotGroup(values, covariance)


def gates_probability(replicates: int, ratios: np.ndarray) -> float:
    """The derived controls at each ``network`` cell's ratio and the main-terms gates."""
    controls = np.prod(
        [
            sizing.calibration_control_probability(
                MARGINS, replicates, properties.SHRUNKEN_SE_FACTOR * ratio
            )
            * sizing.calibration_control_probability(MARGINS, replicates, ratio / math.sqrt(2.0))
            for ratio in ratios
        ]
    )
    gates = np.prod(
        [
            control_power(replicates, control_coverage(predicted_bias_sd(t)))
            for t in properties.GATED_CONTROLS
        ]
    )
    return float(controls * gates)


def family_pass_probability(
    replicates: int, groups: list[sizing.PilotGroup] | None = None, tau: float = 0.0
) -> float:
    """The family-wise pass probability of every gated cell at ``replicates``.

    The gated family is the six ``network`` cells, their derived controls and the gated
    main-terms controls; the oracle is a precondition and the Super Learner is reported, so
    neither is in it. With ``groups`` the ``network`` cells read the arm-pooled predictive
    rule with the spread ``tau``; without, they sit at target (SE ratio 1, no pilot noise, no
    spread). Cells that share draws are positively dependent, so the product is a lower bound.
    """
    if groups is None:
        groups = [sizing.PilotGroup(np.ones(6), np.zeros((6, 6)))]
    positives = sizing.calibration_family_pass_probability(MARGINS, replicates, groups, tau)
    centre = np.repeat([float(np.mean(group.values)) for group in groups], 6)
    return float(positives * gates_probability(replicates, centre))


def at_target_replicates() -> int:
    """The smallest multiple of 400 with family-wise pass probability at least 0.95 at target."""
    replicates = sizing.BUDGET_STEP
    while family_pass_probability(replicates) < sizing.FAMILY_WISE_PASS:
        replicates += sizing.BUDGET_STEP
    return replicates


def test_the_pilot_is_on_its_own_seeds_and_declared_size(pilot_summary: pd.DataFrame) -> None:
    """The pilot draws its declared count per group, on streams no declared phase reads."""
    for (arm, _), row in pilot_summary.iterrows():
        group = next(g for g, arms in pilot.GROUP_ARMS.items() if arm in arms)
        assert int(row["draws"]) == pilot.DRAWS[group]
    samples, folds, learners = _declared_seeds()
    declared = samples | folds | learners
    declared |= {
        study.replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, r)
        for r in range(study.PRIMARY_REPLICATES)
    }
    used = set()
    for group, draws in pilot.DRAWS.items():
        for draw in range(draws):
            sample, fold, seeds = pilot.pilot_seeds(group, draw)
            used |= {sample, fold}
            if group == "learners":
                used |= {seeds.hazard, seeds.treatment, seeds.censoring}
    assert not used & declared


#: The pilot (``tests/studies/torch_hazard_network_pilot.csv``): per arm and target, the bias
#: over the SD, the SE ratio and its SE, and the Wald coverage.
PILOT: dict[tuple[str, str], tuple[float, float, float, float]] = {
    ("network", "rd_t2"): (0.094, 1.039, 0.036, 0.97),
    ("network", "rd_t4"): (0.103, 1.009, 0.034, 0.9675),
    ("network", "risk0_t2"): (-0.020, 1.044, 0.038, 0.965),
    ("network", "risk0_t4"): (0.007, 1.004, 0.034, 0.95),
    ("network", "risk1_t2"): (0.128, 1.069, 0.037, 0.965),
    ("network", "risk1_t4"): (0.174, 1.084, 0.041, 0.96),
    ("oracle", "rd_t2"): (-0.017, 0.993, 0.017, 0.953),
    ("oracle", "rd_t4"): (-0.026, 0.976, 0.015, 0.9525),
    ("oracle", "risk0_t2"): (0.030, 1.014, 0.016, 0.948),
    ("oracle", "risk0_t4"): (0.040, 1.006, 0.016, 0.9495),
    ("oracle", "risk1_t2"): (0.011, 1.014, 0.016, 0.9615),
    ("oracle", "risk1_t4"): (0.007, 1.009, 0.016, 0.953),
}


def test_the_pilot_is_the_pinned_one(pilot_summary: pd.DataFrame) -> None:
    assert {key for key in PILOT if key[0] in ("network", "oracle")} == {
        (arm, t) for arm in ("network", "oracle") for t in TARGETS
    }
    for key, (bias, ratio, error, coverage) in PILOT.items():
        row = pilot_summary.loc[key]
        assert float(row["bias_over_sd"]) == pytest.approx(bias, abs=1e-3)
        assert float(row["se_ratio"]) == pytest.approx(ratio, abs=1e-3)
        assert float(row["se_ratio_se"]) == pytest.approx(error, abs=1e-3)
        assert float(row["coverage"]) == pytest.approx(coverage, abs=1e-4)


#: The spread bound and the predictive SD of the network ratios on the pilot.
POOLED = {"tau": 0.035, "predictive_sd": 0.041}


def test_the_arm_pooled_rule_cannot_size_the_family(
    pilot_summary: pd.DataFrame, pilot_noise: pd.DataFrame
) -> None:
    """At 400 pilot draws the predictive SD of the network ratio exceeds half the band's half-width.

    The family then passes with probability about 0.20 at the cap of 50,000, so
    ``guide/studies.md`` "Sizing" sizes at target instead.
    """
    group = network_group(pilot_summary, pilot_noise)
    tau = sizing.heterogeneity_bound([group])
    assert tau == pytest.approx(POOLED["tau"], abs=5e-3)
    predictive = math.sqrt(group.mean_variance + tau**2)
    assert predictive == pytest.approx(POOLED["predictive_sd"], abs=5e-3)
    half_band = (MARGINS.calibration_se_ratio[1] - MARGINS.calibration_se_ratio[0]) / 2.0
    assert predictive > half_band / 2.0
    assert family_pass_probability(sizing.MAXIMUM_REPLICATES, [group], tau) < 0.95


def test_the_property_replicates_follow_the_rule() -> None:
    """Six gated network cells at target: 2,800 replications (0.954; 2,400 reads 0.868)."""
    assert positive_cells() == [f"{t}__network" for t in TARGETS]
    assert properties.PROPERTY_REPLICATES == at_target_replicates() == 2_800
    assert family_pass_probability(2_400) == pytest.approx(0.868, abs=2e-3)
    assert family_pass_probability(2_800) == pytest.approx(0.954, abs=2e-3)


#: Each cell's plug-in pass probability at its stream's declared size (the ``network`` cells at
#: :data:`~properties.PROPERTY_REPLICATES`, the ``oracle`` cells at
#: :data:`~properties.ORACLE_REPLICATES`), at its pilot SE ratio and bias.
PLUG_IN: dict[str, float] = {
    "risk1_t2__network": 0.006,
    "risk0_t2__network": 0.228,
    "rd_t2__network": 0.379,
    "risk1_t4__network": 0.000,
    "risk0_t4__network": 0.988,
    "rd_t4__network": 0.973,
    "risk1_t2__oracle": 1.000,
    "risk0_t2__oracle": 1.000,
    "rd_t2__oracle": 1.000,
    "risk1_t4__oracle": 1.000,
    "risk0_t4__oracle": 1.000,
    "rd_t4__oracle": 0.997,
}
#: The same at the pilot SE ratio alone. At the pilot's biases (at most 0.17 SD) no cell moves
#: by 0.001: what holds the four departures below 0.90 is the SE ratio.
PLUG_IN_RATIO_ONLY: dict[str, float] = dict(PLUG_IN)


def test_the_plug_in_departures_are_declared(pilot_summary: pd.DataFrame) -> None:
    """Four network cells fall below the guide's 0.90 floor; the declaration names them.

    A cell's plug-in reads its pilot SE ratio and its pilot standardized bias, which lowers
    the Wald coverage; :data:`PLUG_IN_RATIO_ONLY` reads the ratio alone, as if unbiased.
    """
    chances: dict[str, float] = {}
    ratio_only: dict[str, float] = {}
    for arm in ("network", "oracle"):
        replicates = properties.GROUP_REPLICATES[
            next(g for g, a in pilot.GROUP_ARMS.items() if arm in a)
        ]
        for target in TARGETS:
            row = pilot_summary.loc[(arm, target)]
            ratio = np.array(float(row["se_ratio"]))
            bias = float(row["bias_over_sd"])
            cell = f"{target}__{arm}"
            chances[cell] = float(sizing.calibration_pass(MARGINS, replicates, ratio, bias=bias))
            ratio_only[cell] = float(sizing.calibration_pass(MARGINS, replicates, ratio))
    assert set(PLUG_IN) == set(chances) == set(PLUG_IN_RATIO_ONLY)
    for cell, chance in PLUG_IN.items():
        assert chances[cell] == pytest.approx(chance, abs=5e-3)
        assert ratio_only[cell] == pytest.approx(PLUG_IN_RATIO_ONLY[cell], abs=5e-3)
    below = tuple(c for c in positive_cells() if chances[c] < 0.90)
    assert below == properties.PLUG_IN_DEPARTURES
    # The arm1 targets' bias sits 1.9 to 3.5 of its own pilot SEs from zero (it was 8.9 to 12.1
    # at the earlier defaults of both learners); the arm0 targets' bias is within noise.
    standardized = {
        target: float(pilot_summary.loc[("network", target), "bias_over_sd"])
        * math.sqrt(int(pilot_summary.loc[("network", target), "draws"]))
        for target in TARGETS
    }
    expected = {
        "risk1_t2": 2.55,
        "risk0_t2": -0.40,
        "rd_t2": 1.88,
        "risk1_t4": 3.48,
        "risk0_t4": 0.14,
        "rd_t4": 2.06,
    }
    for target, value in expected.items():
        assert standardized[target] == pytest.approx(value, abs=0.01)


# --------------------------------------------------------------------- the red-cell reading


def dispersion(summary: pd.DataFrame, cell: str) -> float:
    """The pilot's SE-ratio SE over the house approximation ``ratio / sqrt(2 (draws - 1))``.

    The harness interval is a joint bootstrap of the estimates and the SEs, so it carries the
    estimates' kurtosis and the SE's own spread; the pilot's delta-method SE measures both.
    """
    target, arm = cell.split("__")
    row = summary.loc[(arm, target)]
    house = float(row["se_ratio"]) / math.sqrt(2.0 * (int(row["draws"]) - 1))
    return float(row["se_ratio_se"]) / house


#: Each network cell's pilot dispersion (:func:`dispersion`).
DISPERSION = {
    "risk1_t2__network": 0.965,
    "risk0_t2__network": 1.021,
    "rd_t2__network": 0.972,
    "risk1_t4__network": 1.081,
    "risk0_t4__network": 0.957,
    "rd_t4__network": 0.953,
}


def test_the_pilot_dispersion_is_the_pinned_one(pilot_summary: pd.DataFrame) -> None:
    assert set(DISPERSION) == set(positive_cells())
    for cell, factor in DISPERSION.items():
        assert dispersion(pilot_summary, cell) == pytest.approx(factor, abs=1e-3)


def reading_probabilities(
    replicates: int, ratio: float, factor: float = 1.0, bias: float = 0.0
) -> dict[str, float]:
    """The chance of each declared reading of one network cell at a true SE ratio ``ratio``.

    The approximation of :func:`~tests.studies.repeated_sizing.calibration_pass`: the observed
    ratio is normal about ``ratio`` with relative SD ``factor / sqrt(2 (R - 1))`` (``factor``
    is the pilot dispersion of :func:`dispersion`, 1 for the house approximation) and a 99%
    half-width of ``z`` of those, and the covered count is binomial at the Wald coverage of
    ``ratio`` and the standardized ``bias``, independent of it. The readings are those of
    :func:`properties.network_reading`: ``green`` passes both bands; ``finite-sample
    candidate`` is red with the ratio interval containing 1 and the exact coverage interval's
    upper end at or above 0.95; ``conservative`` is red with the ratio interval's lower end
    above 1 and at or below 1.07, and the coverage interval's lower end at or above the floor.
    ``defect suspect`` is the rest.
    """
    z = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0))
    spread = factor * ratio / math.sqrt(2.0 * (replicates - 1))
    half = z * spread

    def between(low: float, high: float) -> float:
        return max(float(norm.cdf((high - ratio) / spread) - norm.cdf((low - ratio) / spread)), 0)

    low, high = MARGINS.calibration_se_ratio
    band = between(low + half, high - half)
    one = between(1.0 - half, 1.0 + half)
    both = between(max(low + half, 1.0 - half), min(high - half, 1.0 + half))
    counts = np.arange(replicates + 1)
    bounds = [
        clopper_pearson(int(c), replicates, confidence_level=MARGINS.confidence_level)
        for c in counts
    ]
    lower = np.array([b.low for b in bounds])
    upper = np.array([b.high for b in bounds])
    floor, ceiling = MARGINS.calibration_coverage
    nominal = 1.0 - MARGINS.alpha
    inside = (lower >= floor) & (upper <= ceiling)
    reaches = upper >= nominal
    floored = lower >= properties.CONSERVATIVE_COVERAGE_FLOOR
    ceiling_ratio = properties.CONSERVATIVE_CEILING
    above = between(1.0 + half, ceiling_ratio + half)
    above_band = between(max(1.0 + half, low + half), min(high - half, ceiling_ratio + half))
    coverage = float(sizing.wald_coverage(MARGINS, np.array(ratio), bias))
    mass = binom.pmf(counts, replicates, coverage)
    green = band * float(mass[inside].sum())
    candidate = one * float(mass[reaches].sum()) - both * float(mass[inside & reaches].sum())
    conservative = above * float(mass[floored].sum()) - above_band * float(
        mass[inside & floored].sum()
    )
    return {
        "green": green,
        "finite-sample candidate": candidate,
        properties.CONSERVATIVE: conservative,
        "defect suspect": 1.0 - green - candidate - conservative,
    }


def designed_readings(summary: pd.DataFrame, cell: str) -> dict[str, float]:
    """One network cell's readings at 2,800, its pilot ratio, bias and dispersion."""
    target = cell.split("__")[0]
    row = summary.loc[("network", target)]
    return reading_probabilities(
        properties.PROPERTY_REPLICATES,
        float(row["se_ratio"]),
        dispersion(summary, cell),
        float(row["bias_over_sd"]),
    )


#: The designed readings of each network cell at 2,800, its pilot ratio, bias and dispersion:
#: green, finite-sample candidate, conservative, defect suspect.
READINGS: dict[str, tuple[float, float, float, float]] = {
    "risk1_t2__network": (0.007, 0.002, 0.988, 0.004),
    "risk0_t2__network": (0.217, 0.077, 0.706, 0.000),
    "rd_t2__network": (0.404, 0.000, 0.596, 0.000),
    "risk1_t4__network": (0.000, 0.002, 0.951, 0.047),
    "risk0_t4__network": (0.994, 0.000, 0.006, 0.001),
    "rd_t4__network": (0.984, 0.000, 0.016, 0.000),
}


def test_the_designed_readings_at_the_pilot_ratio(pilot_summary: pd.DataFrame) -> None:
    """The six network cells at their pilot ratio, bias and dispersion, under the reading.

    The four departures read ``conservative`` 0.60 to 0.99 of the time, and no cell's
    ``defect suspect`` share reaches 0.10: the largest is 0.047, ``risk1_t4`` at 1.084, whose
    observed ratio would have to pass 1.07 by more than its own 99% half-width. Every cell's
    house-approximation ``green`` share is its plug-in pass probability. At target, red is rare
    and a defect suspect rarer still.
    """
    replicates = properties.PROPERTY_REPLICATES
    assert set(READINGS) == set(positive_cells())
    for cell, expected in READINGS.items():
        designed = designed_readings(pilot_summary, cell)
        names = ("green", "finite-sample candidate", properties.CONSERVATIVE, "defect suspect")
        for name, value in zip(names, expected, strict=True):
            assert designed[name] == pytest.approx(value, abs=2e-3), (cell, name)
        assert all(v >= -1e-12 for v in designed.values())
        assert designed["defect suspect"] < 0.10
        target = cell.split("__")[0]
        row = pilot_summary.loc[("network", target)]
        house = reading_probabilities(
            replicates, float(row["se_ratio"]), bias=float(row["bias_over_sd"])
        )
        assert house["green"] == pytest.approx(PLUG_IN[cell], abs=5e-3)
        at_target = reading_probabilities(replicates, 1.0, DISPERSION[cell])
        assert at_target["green"] > 0.97
        assert at_target["defect suspect"] < 0.01
    worst = max(READINGS, key=lambda c: READINGS[c][3])
    assert worst == "risk1_t4__network"
    for cell in properties.PLUG_IN_DEPARTURES:
        assert READINGS[cell][2] > 0.5


def test_the_family_reads_without_a_defect_suspect(pilot_summary: pd.DataFrame) -> None:
    """At the pilot ratios the family is almost never all green, and rarely a defect suspect.

    The six network cells all read green with probability below 1e-6 at their pilot ratios
    (0.954 at target, ``test_the_property_replicates_follow_the_rule``); none reads a defect
    suspect, with the gates and the derived controls passing, with probability 0.94. The cells
    share draws, so each product is an approximation.
    """
    cells = [designed_readings(pilot_summary, c) for c in positive_cells()]
    green = float(np.prod([c["green"] for c in cells]))
    readable = float(np.prod([1.0 - c["defect suspect"] for c in cells]))
    ratios = np.array(list(pilot_ratios(pilot_summary).values()))
    gates = gates_probability(properties.PROPERTY_REPLICATES, ratios)
    assert green < 1e-6
    assert readable == pytest.approx(0.948, abs=3e-3)
    assert readable * gates == pytest.approx(FAMILY_READABLE, abs=3e-3)


#: The designed chance that no network cell reads a defect suspect and every gate and derived
#: control passes, at the pilot ratios.
FAMILY_READABLE = 0.948


#: The chance of reading a true SE ratio of 1.10 as conservative at 2,800, per cell.
TENTH: dict[str, float] = {
    "risk1_t2__network": 0.678,
    "risk0_t2__network": 0.718,
    "rd_t2__network": 0.683,
    "risk1_t4__network": 0.754,
    "risk0_t4__network": 0.671,
    "rd_t4__network": 0.668,
}


def test_the_conservative_reading_still_sees_a_gross_or_an_anti_conservative_se() -> None:
    """Witnesses: the reading fails to reject only near the band, never below 1.

    At 2,800 and each cell's pilot dispersion a true ratio of 1.15 reads defect suspect, 1.10
    conservative 67% to 75% of the time (:data:`TENTH`), which is why the reading is published
    as "conservative, by up to about 10%", 1.05 mostly conservative, and 0.90 defect suspect
    as before.
    """
    replicates = properties.PROPERTY_REPLICATES
    assert set(TENTH) == set(DISPERSION)
    for cell, factor in DISPERSION.items():
        assert reading_probabilities(replicates, 1.15, factor)["defect suspect"] > 0.98
        assert reading_probabilities(replicates, 1.10, factor)[properties.CONSERVATIVE] == (
            pytest.approx(TENTH[cell], abs=5e-3)
        )
        assert reading_probabilities(replicates, 1.05, factor)[properties.CONSERVATIVE] > 0.75
        low = reading_probabilities(replicates, 0.90, factor)
        assert low["defect suspect"] > 0.999
        assert low[properties.CONSERVATIVE] == 0.0
    # A conservative ratio with a bias that pulls its coverage under the floor: a defect suspect.
    biased = reading_probabilities(replicates, 1.05, 1.0, bias=1.2)
    assert biased[properties.CONSERVATIVE] < 0.01
    assert biased["defect suspect"] > 0.99


def _red(low: float, high: float, coverage: tuple[float, float]) -> pd.Series:
    return pd.Series(
        {
            "cell": "risk1_t4__network",
            "passed": False,
            "se_ratio_ci_lower": low,
            "se_ratio_ci_upper": high,
            "coverage_ci_lower": coverage[0],
            "coverage_ci_upper": coverage[1],
        }
    )


def test_each_branch_of_the_network_reading() -> None:
    """:func:`properties.network_reading` on one constructed red row per branch, with mutations."""
    nominal = (0.94, 0.96)
    over = (0.955, 0.985)
    assert properties.network_reading(_red(0.98, 1.05, nominal)) == "finite-sample candidate"
    # The candidate's coverage clause is one-sided: over-coverage stays a candidate,
    # under-coverage does not.
    assert properties.network_reading(_red(0.98, 1.08, over)) == "finite-sample candidate"
    assert properties.network_reading(_red(0.98, 1.08, (0.90, 0.945))) == "defect suspect"
    assert properties.network_reading(_red(1.01, 1.08, over)) == properties.CONSERVATIVE
    assert properties.network_reading(_red(1.07, 1.14, over)) == properties.CONSERVATIVE
    # The whole interval above 1.07: a defect suspect.
    assert properties.network_reading(_red(1.071, 1.14, over)) == "defect suspect"
    # A conservative interval whose coverage is below the floor: a defect suspect.
    floor = properties.CONSERVATIVE_COVERAGE_FLOOR
    assert floor == MARGINS.calibration_coverage[0] == 0.92
    assert properties.CONSERVATIVE_CEILING == MARGINS.calibration_se_ratio[1] == 1.07
    assert properties.network_reading(_red(1.01, 1.08, (0.915, 0.95))) == "defect suspect"
    assert properties.network_reading(_red(1.01, 1.08, (floor, 0.95))) == properties.CONSERVATIVE
    # The whole interval below 1, outside the finite-sample rule: a defect suspect.
    assert properties.network_reading(_red(0.90, 0.99, nominal)) == "defect suspect"
    assert properties.network_reading(_red(0.90, 0.99, over)) == "defect suspect"
    assert properties.CONSERVATIVE_OWNER == "X94"
    passed = _red(0.98, 1.05, nominal)
    passed["passed"] = True
    assert properties.network_reading(passed) == "green"
    with pytest.raises(ValueError, match="network rows"):
        properties.network_reading(_red(1.01, 1.08, over).replace("risk1_t4__network", "x"))


@pytest.fixture(scope="module")
def diagnosed() -> pd.DataFrame:
    return pd.read_csv(pilot.DIAGNOSIS)


#: Per target, from :data:`pilot.DIAGNOSIS`: the rebuilt curve over the SD, the all-truth curve
#: over the SD, and the share of their gap closed by the hazard, treatment and censoring swaps.
DIAGNOSIS: dict[str, tuple[float, float, float, float, float]] = {
    "risk1_t2": (1.072, 1.024, 0.39, 0.67, 0.03),
    "risk0_t2": (1.049, 0.972, 0.29, 0.81, -0.07),
    "rd_t2": (1.043, 0.968, 0.36, 0.72, -0.04),
    "risk1_t4": (1.091, 1.035, 0.52, 0.47, 0.08),
    "risk0_t4": (1.008, 0.935, 0.32, 0.79, -0.08),
    "rd_t4": (1.014, 0.939, 0.44, 0.62, -0.03),
}


def test_the_diagnosis_places_the_excess_on_the_fitted_mechanisms(
    diagnosed: pd.DataFrame, pilot_summary: pd.DataFrame
) -> None:
    """On all 400 pilot draws the conservative SE is the curve's SD at the fitted nuisances.

    The refits reproduce the pilot's estimates and SEs, so the diagnosis is paired with the
    summary. The curve rebuilt from each fit's own out-of-fold nuisances reproduces the
    reported SE (per draw 0.3% to 0.7% above it on average, the targeting step, whose median is
    below 0.5%), and the fit's clever covariates equal ``1{A = a} / (g G_k)`` rebuilt from its
    own mechanism. The all-truth curve sits at the efficiency bound over the SD, and the fitted
    nuisances raise the curve 4% to 7% above it. Of that gap the treatment swap closes the
    largest share on five targets and the hazard swap on ``risk1_t4``; the censoring swap
    closes none. No swap points at the variance formula, its weights or its clever covariate.
    """
    summary = pilot.diagnosis(diagnosed).set_index("target")
    bound = law.efficiency_sd()
    for target, (rebuilt, truth, hazards, treatment, censoring) in DIAGNOSIS.items():
        row = summary.loc[target]
        assert int(row["diagnosed"]) == 400
        assert float(row["se_ratio"]) == pytest.approx(
            float(pilot_summary.loc[("network", target), "se_ratio"]), abs=1e-4
        )
        assert 0.0 < float(row["rebuild_gap"]) < 0.007
        assert 0.0 < float(row["rebuild_gap_median"]) < 0.005
        assert float(row["clever_error_max"]) < 1e-12
        assert float(row["se_ic_ratio"]) == pytest.approx(rebuilt, abs=2e-3)
        assert float(row["se_ic_truth_ratio"]) == pytest.approx(truth, abs=2e-3)
        sd = float(diagnosed.loc[diagnosed["target"] == target, "estimate"].std(ddof=1))
        assert float(row["se_ic_truth_ratio"]) == pytest.approx(
            bound[target] / math.sqrt(law.N) / sd, abs=5e-3
        )
        gap = float(row["se_ic_ratio"]) - float(row["se_ic_truth_ratio"])
        assert 0.04 < gap < 0.08
        share = {
            slot: (float(row["se_ic_ratio"]) - float(row[f"se_ic_{slot}_truth_ratio"])) / gap
            for slot in ("h", "g", "c")
        }
        assert share["h"] == pytest.approx(hazards, abs=0.01)
        assert share["g"] == pytest.approx(treatment, abs=0.01)
        assert share["c"] == pytest.approx(censoring, abs=0.01)
        assert abs(share["c"]) < 0.1
        assert float(row["weight"]) / float(row["weight_truth"]) == pytest.approx(1.015, abs=5e-3)
    assert float(summary["g_rmse"].iloc[0]) == pytest.approx(0.073, abs=1e-3)
    assert float(summary.loc["risk1_t4", "h_rmse"]) == pytest.approx(0.058, abs=1e-3)


def test_the_rebuilt_curve_reproduces_the_reported_se_and_sees_a_wrong_clever_covariate() -> None:
    """:func:`pilot.ic_diagnostics` on an oracle fit, and on mutated nuisances.

    At the fit's own nuisances the rebuilt curve's SE equals the reported SE up to the
    targeting step, and the fit's stored clever covariates equal their rebuild. Witnesses: a
    clever covariate without the censoring factor reads the SE about 6% low on every target
    and is caught by :func:`pilot.clever_error`; noise in the hazards raises their error
    against the truth, and the hazard swap, which reads the truth in their place, is blind to
    it.
    """
    sample, fold, _ = pilot.pilot_seeds("oracle", 0)
    frame = law.draw(law.N, sample)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = law.fit(frame, "oracle", fold)
    clean = pilot.ic_diagnostics(frame, result)
    for target, (name, _, _) in law.TARGETS.items():
        reported = float(result[name].std_error)
        assert clean[target]["se_ic"] == pytest.approx(reported, rel=2e-3)
        assert clean[target]["ic_corr"] > 0.999
        assert clean[target]["se_ic_truth"] == pytest.approx(reported, rel=0.05)
        assert clean[target]["clever_error"] < 1e-12
    fitted = pilot.fitted_nuisances(result)
    uncensored = pilot.Nuisances(
        fitted.hazards, fitted.treatment, {a: np.ones_like(k) for a, k in fitted.kept.items()}
    )
    dropped = pilot.ic_diagnostics(frame, result, uncensored)
    rng = np.random.default_rng(0)
    noisy_hazards = {
        a: np.clip(h * np.exp(rng.normal(0.0, 0.5, h.shape)), 0.0, 0.45)
        for a, h in fitted.hazards.items()
    }
    noisy = pilot.ic_diagnostics(
        frame, result, pilot.Nuisances(noisy_hazards, fitted.treatment, fitted.kept)
    )
    for target in TARGETS:
        assert dropped[target]["se_ic"] < 0.95 * clean[target]["se_ic"]
        assert dropped[target]["clever_error"] > 0.4
        assert noisy[target]["h_rmse"] > 1.5 * clean[target]["h_rmse"]
        assert noisy[target]["se_ic_h_truth"] == clean[target]["se_ic_h_truth"]
        assert noisy[target]["se_ic_truth"] == clean[target]["se_ic_truth"]


#: The oracle precondition's designed chance: half the study's failure bound.
ORACLE_PRECONDITION = 1.0 - properties.FAILURE_BOUND / 2.0


def test_the_oracle_replicates_follow_the_rule(pilot_summary: pd.DataFrame) -> None:
    """6,400: the smallest multiple of 400 at which all six oracle rows pass with chance 0.995.

    Read at each oracle row's pilot SE ratio and standardized bias. At the 2,800 of the
    ``learners`` stream the precondition would hold with probability only 0.69.
    """

    def precondition(size: int) -> float:
        return float(
            np.prod(
                [
                    sizing.calibration_pass(
                        MARGINS,
                        size,
                        np.array(float(pilot_summary.loc[("oracle", t), "se_ratio"])),
                        bias=float(pilot_summary.loc[("oracle", t), "bias_over_sd"]),
                    )
                    for t in TARGETS
                ]
            )
        )

    size = sizing.BUDGET_STEP
    while precondition(size) < ORACLE_PRECONDITION:
        size += sizing.BUDGET_STEP
    assert size == properties.ORACLE_REPLICATES == 6_400
    assert properties.GROUP_REPLICATES["oracle"] == properties.ORACLE_REPLICATES
    assert precondition(6_400) == pytest.approx(0.9970, abs=5e-4)
    assert precondition(6_000) == pytest.approx(0.9949, abs=5e-4)
    assert precondition(properties.PROPERTY_REPLICATES) == pytest.approx(0.69, abs=0.01)


def test_a_single_cell_reproduces_the_guide_anchors() -> None:
    for replicates, anchor in ((800, 0.16), (1_600, 0.80), (2_400, 0.95)):
        chance = float(sizing.calibration_pass(MARGINS, replicates, np.array(1.0)))
        assert chance == pytest.approx(anchor, abs=0.03)


def primary_pass_probability(replicates: int, bias: float = 0.0, ratio: float = 1.0) -> float:
    """The primary gates at standardized ``bias`` and SE ratio ``ratio``.

    Bias equivalence at 0.25 SD, the coverage floor at the Wald coverage of ``ratio`` and
    ``bias``, and the SE sanity band; their product.
    """
    equivalent = float(sizing.bias_equivalent_probability(MARGINS, bias, replicates))
    wald = float(sizing.wald_coverage(MARGINS, np.array(ratio), bias))
    coverage = sizing.coverage_floor_pass_probability(MARGINS, replicates, wald)
    spread = ratio / math.sqrt(2.0 * (replicates - 1))
    half = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0)) * spread
    low, high = MARGINS.se_ratio_sanity
    sanity = float(
        norm.cdf((high - half - ratio) / spread) - norm.cdf((low + half - ratio) / spread)
    )
    return equivalent * coverage * sanity


def test_the_primary_replicates_follow_the_rule(pilot_summary: pd.DataFrame) -> None:
    """2,400 replications by the shared rule, above 0.99 at the pilot's 80% upper bias bound.

    The pilot puts the ``rd_t4`` bias at +0.10 SD, 2.1 pilot SEs from zero, and its one-sided
    80% upper bound at 0.145 SD. The shared rule (:func:`~tests.studies.repeated_sizing.
    primary_replicates`, one implementation, its clause (a) a 0.15 SD bias passing with
    probability 0.90) gives 2,400; at 1,200 the upper bound passes only 0.855 of the time. A
    primary red is a defect suspect with no finite-sample exit (:func:`primary_reading`), so
    the primary is sized for the bound. The target stays ``rd_t4``: moving it to a target with
    a smaller pilot bias would choose it by its result. A bias of 0.3 SD, the witness, would
    read the primary red.
    """
    replicates = study.PRIMARY_REPLICATES
    row = pilot_summary.loc[("network", study.PRIMARY_TARGET)]
    draws = int(row["draws"])
    covered = round(float(row["coverage"]) * draws)
    rule = sizing.primary_replicates(
        MARGINS, {study.PRIMARY_TARGET: covered}, draws, implementations=1
    )
    assert rule == replicates == 2_400
    assert primary_pass_probability(replicates) > 0.99
    bias, ratio = float(row["bias_over_sd"]), float(row["se_ratio"])
    assert bias == pytest.approx(0.103, abs=1e-3)
    assert primary_pass_probability(replicates, bias, ratio) > 0.999
    bound = abs(bias) + float(norm.ppf(sizing.PILOT_LEVEL)) / math.sqrt(draws)
    assert bound == pytest.approx(0.145, abs=1e-3)
    assert primary_pass_probability(replicates, bound, ratio) > 0.99
    # The previous count fails the bound: the shared rule is binding.
    assert primary_pass_probability(1_200, bound, ratio) == pytest.approx(0.855, abs=0.01)
    # Witness: at 0.3 SD, about the earlier defaults' bias, the primary would fail.
    assert primary_pass_probability(replicates, 0.3, ratio) < 0.05


def test_the_primary_reading() -> None:
    green: dict[str, bool] = dict.fromkeys(TARGETS, True)
    assert properties.primary_reading(True, green) == "green"
    assert properties.primary_reading(False, green) == "defect suspect"
    assert properties.primary_reading(True, {**green, "rd_t4": False}) == properties.UNREADABLE


# --------------------------------------------------------------------------------- the cost

#: The projected CPU-hours of the property phase and of the primary, from the smoke: 43.6 for the
#: properties (19.6 of them the Super Learner's 200 fits and 5.1 the oracle's 6,400) and 14.7
#: for the primary's 2,400.
PROJECTED_HOURS = {"properties": 43.64, "primary": 14.71}


def test_the_smoke_projection() -> None:
    seconds = properties.SMOKE_SECONDS
    assert set(seconds) == set(law.ARMS)
    assert all(np.isfinite(v) and v > 0 for v in seconds.values())
    hours = properties.projected_cpu_hours(seconds)
    assert hours == pytest.approx(PROJECTED_HOURS["properties"], abs=0.1)
    primary = seconds["network"] * study.PRIMARY_REPLICATES / 3_600.0
    assert primary == pytest.approx(PROJECTED_HOURS["primary"], abs=0.05)


# ------------------------------------------------------------------------------ the verdicts


def _rows(
    cell: str, family: str, role: str, target: str, bias: float, ratio: float, size: int
) -> pd.DataFrame:
    rng = np.random.default_rng(zlib.crc32(f"{cell}|{bias}|{ratio}".encode()))
    sd = 0.02
    truth = TRUTHS[target]
    estimate = truth + bias + rng.normal(0.0, sd, size)
    se = np.full(size, sd * ratio)
    half = properties.CRITICAL * se
    return pd.DataFrame(
        {
            "property": family,
            "cell": cell,
            "role": role,
            "replicate": np.arange(size),
            "n": law.N,
            "requested_replicates": size,
            "failed_replicates": 0,
            "truth": truth,
            "estimate": estimate,
            "std_error": se,
            "covered": ((estimate - half <= truth) & (estimate + half >= truth)).astype(int),
            "rejected": (np.abs(estimate / se) > properties.CRITICAL).astype(int),
        }
    )


def _summary(
    ratio: float = 1.0,
    control_bias: float = 0.1,
    size: int = 4_000,
    oracle_ratio: float = 1.0,
) -> pd.DataFrame:
    family = "interval_calibration"
    frames = []
    for target in TARGETS:
        frames.append(_rows(f"{target}__network", family, "positive", target, 0.0, ratio, size))
        frames.append(
            _rows(f"{target}__super_learner", family, DIAGNOSTIC_ROLE, target, 0.0, 1.0, 200)
        )
        frames.append(
            _rows(f"{target}__oracle", family, DIAGNOSTIC_ROLE, target, 0.0, oracle_ratio, size)
        )
        frames.append(
            _rows(
                f"{target}__main_terms",
                study.CONTROL_FAMILY,
                properties.control_role(target),
                target,
                control_bias,
                1.0,
                size,
            )
        )
    rows = pd.concat(frames, ignore_index=True)
    controls = properties.calibration_controls(
        rows,
        study.STUDY,
        labels=properties.CALIBRATION_LABELS,
        efficiency_bounds=dict.fromkeys(TARGETS, 0.02 * math.sqrt(law.N)),
        calibration_n=law.N,
        shrunken_se_factor=properties.SHRUNKEN_SE_FACTOR,
        critical=properties.CRITICAL,
        positive_suffix=properties.NETWORK,
    )
    return properties.summarize_properties(pd.concat([rows, controls], ignore_index=True))


def test_a_calibrated_study_passes_and_its_mutations_fail() -> None:
    summary = _summary()
    declared = {c for cells in study.PROPERTY_CELLS.values() for c in cells}
    assert set(summary["cell"]) == declared
    assert summary["passed"].all()
    assert properties.oracle_precondition(summary) == dict.fromkeys(TARGETS, True)
    assert set(properties.red_cell_readings(summary).values()) == {"green"}
    # Mutation: an SE 15% low turns every network row red, a defect suspect.
    low = _summary(ratio=0.85)
    positives = low.loc[low["role"] == "positive"]
    assert set(positives["cell"]) == {f"{t}__network" for t in TARGETS}
    assert not positives["passed"].any()
    assert set(properties.red_cell_readings(low).values()) == {"defect suspect"}
    # Mutation: an unbiased main-terms fit turns every gated control red, and only those.
    honest = _summary(control_bias=0.0)
    control = honest.loc[honest["property"] == study.CONTROL_FAMILY].set_index("cell")
    for target in TARGETS:
        gated = target in properties.GATED_CONTROLS
        assert bool(control.loc[f"{target}__main_terms", "passed"]) is not gated


def test_the_oracle_is_a_precondition_and_not_a_gate() -> None:
    """A red oracle fails no gate, and it makes every network row unreadable."""
    summary = _summary(oracle_ratio=0.85)
    oracle = summary.loc[summary["cell"].str.endswith("__oracle")]
    assert set(oracle["role"]) == {DIAGNOSTIC_ROLE}
    assert summary["passed"].all()
    assert not any(properties.oracle_precondition(summary).values())
    assert set(properties.red_cell_readings(summary).values()) == {properties.UNREADABLE}
    # One red oracle row is enough.
    one = _summary()
    index = one.index[one["cell"] == "rd_t2__oracle"][0]
    one.loc[index, "se_ratio_ci_upper"] = 1.08
    assert properties.oracle_precondition(one)["rd_t2"] is False
    assert set(properties.red_cell_readings(one).values()) == {properties.UNREADABLE}


def test_constructed_studies_read_by_their_se_ratio() -> None:
    """A synthetic ratio of 1.15 reads defect suspect, 0.90 as well, 1.05 conservative."""
    cells = [f"{t}__network" for t in TARGETS]
    assert properties.red_cell_readings(_summary(ratio=1.15)) == dict.fromkeys(
        cells, "defect suspect"
    )
    assert properties.red_cell_readings(_summary(ratio=0.90)) == dict.fromkeys(
        cells, "defect suspect"
    )
    conservative = _summary(ratio=1.05)
    assert not conservative.loc[conservative["role"] == "positive", "passed"].any()
    assert properties.red_cell_readings(conservative) == dict.fromkeys(
        cells, properties.CONSERVATIVE
    )
    # Mutation: the same conservative row with its coverage pulled below the floor.
    index = conservative.index[conservative["cell"] == "risk1_t4__network"][0]
    conservative.loc[index, "coverage_ci_lower"] = 0.91
    readings = properties.red_cell_readings(conservative)
    assert readings["risk1_t4__network"] == "defect suspect"
    assert readings["risk1_t2__network"] == properties.CONSERVATIVE
    # A red oracle still makes the conservative rows unreadable.
    assert set(properties.red_cell_readings(_summary(ratio=1.05, oracle_ratio=0.85)).values()) == {
        properties.UNREADABLE
    }


def test_the_oracle_worker_writes_the_precondition_role() -> None:
    key = next(k for k in properties._payloads(study.STUDY, 1) if k[0][-1] == "oracle")
    small = ((*key[0][:3], 600, *key[0][4:]),)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = properties._replication(small, properties._draw(small))
    assert [row["role"] for row in rows] == [DIAGNOSTIC_ROLE] * 6
    assert {row["cell"] for row in rows} == {f"{t}__oracle" for t in TARGETS}


# ---------------------------------------------------------------------------- the networks


@pytest.mark.torch
def test_a_learners_key_writes_its_declared_cells() -> None:
    """The worker on a small draw past the Super Learner's share: network and main terms."""
    from tests.unit._torch_support import import_torch

    import_torch()
    key = next(
        k
        for k in properties._payloads(study.STUDY, None)
        if k[0][-1] == "learners" and k[0][2] == properties.SUPER_LEARNER_REPLICATES
    )
    small = ((*key[0][:3], 600, *key[0][4:]),)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = properties._replication(small, properties._draw(small))
    written = {f"{row['property']}/{row['cell']}" for row in rows}
    derived = {c for cells in properties.DERIVED_CELLS.values() for c in cells}
    assert written == set(properties._cells_of(small)) - derived
    assert all(np.isfinite(row["estimate"]) and row["std_error"] > 0 for row in rows)


@pytest.mark.torch
def test_the_network_arm_uses_its_declared_seeds() -> None:
    from tests.unit._torch_support import import_torch

    import_torch()
    seeds = study.learner_seeds(study.STUDY, "learners", 0)
    chosen = law.learners("network", seeds)
    assert chosen["outcome_learner"].random_state == seeds.hazard
    assert chosen["treatment_learner"].random_state == seeds.treatment
    assert chosen["censoring_learner"].random_state == seeds.censoring
    assert len({seeds.hazard, seeds.treatment, seeds.censoring}) == 3
    for slot in ("outcome_learner", "treatment_learner"):
        defaults = type(chosen[slot])().get_params()
        assert {k: v for k, v in chosen[slot].get_params().items() if k != "random_state"} == {
            k: v for k, v in defaults.items() if k != "random_state"
        }
    with pytest.raises(ValueError, match="learner seeds"):
        law.learners("network")


def test_the_main_terms_arm_is_main_terms() -> None:
    chosen = law.learners("main_terms")
    assert all(isinstance(v, LogisticRegression) for v in chosen.values())
    assert law.learners("super_learner") == {}
