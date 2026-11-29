"""The design of the declared ``torch-mlp-learners`` study (X94 part (a), S-a).

Every number the declaration fixes is recomputed here or pinned beside the computation that
made it: the exact truth and its witnesses, the efficiency bounds that size the noise controls,
the limit bias of the main-terms control from a fit at n = 1,000,000 and the targets it gates,
the power of that gate, the replications by the arm-pooled rule and their family-wise pass
probability, the primary size, and the smoke's CPU projection. The verdict functions are
checked on constructed rows, each against a mutation that must turn it. The tests that fit a
network carry the ``torch`` marker.
"""

from __future__ import annotations

import math
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import binom, norm

from tests.studies import _torch_mlp_law as law
from tests.studies import repeated_sizing as sizing
from tests.studies import torch_mlp_learners as study
from tests.studies import torch_mlp_learners_properties as properties
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.registry import registered

MARGINS = study.STUDY.margins

# ------------------------------------------------------------------------------- the record


def test_the_record_is_declared_and_not_registered() -> None:
    """A declaration: gated, no reference, no artifacts, absent from the registry."""
    record = study.STUDY
    assert record.publication_policy == "gated"
    assert record.reference is None and record.pending_reference is None
    assert record.slug not in {r.slug for r in registered()}
    assert not record.artifacts.exists()
    assert properties.FAILURE_BOUND == 0.01
    assert record.failure_bound == {record.implementation: 0.01}
    assert record.n == law.N == properties.CALIBRATION_N == 2_000


def test_the_seeds_are_the_study_s_own() -> None:
    taken = {s for r in registered() for s in (r.seed, r.resampling_seed) if s is not None}
    assert not {study.SEED, study.RESAMPLING_SEED} & taken
    assert study.SEED != study.RESAMPLING_SEED


def _keys() -> list:
    return properties._payloads(study.STUDY, 3)


def test_the_payloads_write_exactly_the_declared_cells() -> None:
    """Every key's cells, with the derived controls, are the declared cells and no others."""
    written = {cell for key in _keys() for cell in properties._cells_of(key)}
    declared = {f"{f}/{c}" for f, cells in study.PROPERTY_CELLS.items() for c in cells}
    assert written == declared


def test_the_streams_are_distinct_and_the_oracle_draws_its_own_samples() -> None:
    keys = [key[0] for key in properties._payloads(study.STUDY, None)]
    assert len(keys) == 4 * properties.PROPERTY_REPLICATES
    samples = [key[5] for key in keys]
    folds = [key[6] for key in keys]
    assert len(set(samples)) == len(samples)
    assert len(set(folds)) == len(folds)
    assert not set(samples) & set(folds)
    learners = {
        getattr(study.learner_seeds(study.STUDY, target, r), slot)
        for target in law.LAWS
        for r in range(properties.PROPERTY_REPLICATES)
        for slot in law.LEARNER_SLOTS
    }
    assert len(learners) == 2 * 3 * properties.PROPERTY_REPLICATES
    assert not learners & (set(samples) | set(folds))
    primary = {
        study.stream_seed(study.STUDY, "fold_partition", "primary", study.PRIMARY_SCENARIO, r)
        for r in range(study.PRIMARY_REPLICATES)
    }
    assert not primary & (set(samples) | set(folds) | learners)


# ---------------------------------------------------------------------------------- the law


def test_the_truth_is_one_half_by_quadrature_and_by_a_large_draw() -> None:
    nodes, weights = np.polynomial.legendre.leggauss(12)
    grid = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 3)
    mass = (
        np.prod(
            np.stack(np.meshgrid(weights, weights, weights, indexing="ij"), -1).reshape(-1, 3), 1
        )
        / 8.0
    )
    w = np.zeros((len(grid), 6))
    w[:, 3:] = grid
    assert float(mass @ law.blip(w)) == pytest.approx(law.TRUTH, abs=1e-13)
    assert float(mass @ (law.blip(w) - law.TRUTH) ** 2) == pytest.approx(
        law.BLIP_VARIANCE, abs=1e-13
    )
    frame = law.draw("complete", 1_000_000, 17)
    w = frame[list(law.COVARIATES)].to_numpy()
    blips = law.blip(w)
    assert abs(blips.mean() - law.TRUTH) < 4.5 * blips.std() / 1_000.0


def test_an_uncentred_modifier_would_move_the_truth() -> None:
    """Mutation: without the -1/3 the truth moves by 2/3, far beyond any tolerance."""
    w = np.random.default_rng(3).uniform(-1, 1, (400_000, 6))
    wrong = law.EFFECT_INTERCEPT + law.EFFECT_F * w[:, 3] ** 2 - w[:, 4] * w[:, 5]
    assert abs(wrong.mean() - law.TRUTH) > 0.6


def test_the_noise_is_centred_and_its_variance_exact() -> None:
    rng = np.random.default_rng(5)
    noise = np.clip(rng.normal(0.0, law.NOISE_SD, 4_000_000), -law.NOISE_CLIP, law.NOISE_CLIP)
    assert abs(noise.mean()) < 4.5 * noise.std() / 2_000.0
    assert noise.var() == pytest.approx(law.noise_variance(), rel=2e-3)
    # The clip binds: the variance is below the unclipped 0.25.
    assert law.noise_variance() < law.NOISE_SD**2 - 1e-4


def test_the_outcome_support_lies_inside_the_declared_bounds() -> None:
    low, high = law.outcome_support()
    assert low == pytest.approx(-14.0 / 3.0) and high == pytest.approx(19.0 / 3.0)
    assert law.Q_BOUNDS[0] < low < high < law.Q_BOUNDS[1]
    frame = law.draw("complete", 400_000, 9)
    assert low <= frame["Y"].min() and frame["Y"].max() <= high


def test_the_propensity_and_observation_ranges() -> None:
    """``g0`` lies in about [0.1264, 0.9142] (plan: sample range 0.128 to 0.909)."""
    assert expit(-0.2 - 0.4 - 0.5 - 2.5 / 3) == pytest.approx(0.12638, abs=1e-5)
    assert expit(-0.2 + 0.4 + 0.5 + 5.0 / 3) == pytest.approx(0.91425, abs=1e-5)
    w = np.random.default_rng(1).uniform(-1, 1, (400_000, 6))
    g = law.propensity(w)
    assert g.min() >= 0.1263 and g.max() <= 0.9142
    assert np.quantile(g, 0.01) == pytest.approx(0.163, abs=0.005)
    assert np.quantile(g, 0.99) == pytest.approx(0.853, abs=0.005)
    pi = np.minimum(law.observation(np.zeros(len(w)), w), law.observation(np.ones(len(w)), w))
    assert pi.min() >= expit(1.2 - 0.8 - 1.0 / 3.0) - 1e-12


def test_the_missing_law_hides_only_unobserved_outcomes() -> None:
    frame = law.draw("missing", 20_000, 4)
    assert set(frame["Delta"].unique()) == {0, 1}
    assert frame.loc[frame["Delta"] == 0, "Y"].isna().all()
    assert frame.loc[frame["Delta"] == 1, "Y"].notna().all()
    # The complete law of the same seed draws the same W, A and outcome before Delta.
    complete = law.draw("complete", 20_000, 4)
    observed = frame["Delta"] == 1
    np.testing.assert_array_equal(frame.loc[observed, "Y"], complete.loc[observed, "Y"])


def test_the_efficiency_bounds() -> None:
    for target, declared in study.EFFICIENCY_BOUNDS.items():
        assert law.efficiency_bound(target) == pytest.approx(declared, abs=1e-6)
        assert law.efficiency_bound(target, 32) == pytest.approx(declared, abs=1e-6)
    # Witness: the complete-law bound from a large draw of the influence curve.
    rng = np.random.default_rng(8)
    w = rng.uniform(-1, 1, (2_000_000, 6))
    g = law.propensity(w)
    variance = np.mean((law.blip(w) - law.TRUTH) ** 2 + law.noise_variance() / (g * (1 - g)))
    assert math.sqrt(variance) == pytest.approx(study.EFFICIENCY_BOUNDS["complete"], rel=2e-3)


# -------------------------------------------------------------------------- the oracle bases


def test_the_oracle_bases_refuse_another_column_contract() -> None:
    x = np.column_stack([np.ones(5), np.zeros((5, 6))])
    with pytest.raises(ValueError, match="7 columns"):
        law.outcome_basis(x[:, 1:])
    with pytest.raises(ValueError, match="binary treatment in column 0"):
        law.outcome_basis(x[:, ::-1] + 0.5)
    with pytest.raises(ValueError, match="6 columns"):
        law.treatment_basis(x)
    with pytest.raises(ValueError, match="binary treatment"):
        law.observation_basis(np.full((5, 7), 0.3))


def test_the_oracle_learners_are_correctly_specified() -> None:
    """At n = 200,000 the oracle fits recover the law's coefficients."""
    frame = law.draw("missing", 200_000, 21)
    design = frame[["A", *law.COVARIATES]].to_numpy(float)
    chosen = law.learners("oracle", "missing")
    observed = frame["Delta"].to_numpy() == 1
    q = chosen["outcome_learner"].fit(design[observed], frame.loc[observed, "Y"])
    np.testing.assert_allclose(q[-1].coef_, [1.0, 1.0, 0.5, 2.0, -1.0], atol=0.03)
    g = chosen["treatment_learner"].fit(design[:, 1:], frame["A"])
    np.testing.assert_allclose(g[-1].coef_[0], [0.4, -0.5, 2.5], atol=0.05)
    m = chosen["missingness_learner"].fit(design, frame["Delta"])
    np.testing.assert_allclose(m[-1].coef_[0], [-0.8, 0.5, 1.0], atol=0.06)
    assert m[-1].intercept_[0] == pytest.approx(1.2, abs=0.05)


# ------------------------------------------------------------------ the main-terms control

#: The main-terms fit at n = 1,000,000, sample seed 11 and fold seed 12, on each law:
#: ``(bias, reported SE at that n, SD scaled to n = 2,000)``. The test below refits it.
MAIN_TERMS_LIMIT = {
    "complete": (0.2250, 0.0022, 0.0486),
    "missing": (0.2520, 0.0024, 0.0538),
}
LIMIT_N = 1_000_000


@pytest.fixture(scope="module")
def main_terms_limit() -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for target in law.LAWS:
            estimate = law.fit(law.draw(target, LIMIT_N, 11), "main_terms", target, 12)[
                law.ESTIMAND
            ]
            se = float(estimate.std_error)
            out[target] = (float(estimate.psi) - law.TRUTH, se, se * math.sqrt(LIMIT_N / law.N))
    return out


def test_the_main_terms_limit_is_the_pinned_one(main_terms_limit: dict) -> None:
    for target, (bias, se, sd) in MAIN_TERMS_LIMIT.items():
        got = main_terms_limit[target]
        assert got[0] == pytest.approx(bias, abs=1e-3)
        assert got[1] == pytest.approx(se, abs=1e-4)
        assert got[2] == pytest.approx(sd, abs=1e-3)


def predicted_bias_sd(target: str) -> float:
    """The limit bias over the SD at n = 2,000, its Monte Carlo error taken against the gate.

    The bias is read at four of its own reported SEs toward zero, so a fit that happened to
    read high cannot gate a target.
    """
    bias, se, sd = MAIN_TERMS_LIMIT[target]
    return (abs(bias) - 4.0 * se) / sd


def test_the_gated_controls_are_the_targets_at_or_above_the_rule() -> None:
    """Both targets sit about 4.4 SD out after the MC allowance, so both are gated."""
    gated = tuple(t for t in law.LAWS if predicted_bias_sd(t) >= properties.CONTROL_GATE_SD)
    assert gated == properties.GATED_CONTROLS == ("complete", "missing")
    assert predicted_bias_sd("complete") == pytest.approx(4.45, abs=0.02)
    assert predicted_bias_sd("missing") == pytest.approx(4.51, abs=0.02)
    for target in law.LAWS:
        assert properties.control_role(target) == "control"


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
        assert control_power(replicates, control_coverage(predicted_bias_sd(target))) > 0.999999
    assert control_coverage(properties.CONTROL_GATE_SD) == pytest.approx(0.295, abs=0.001)
    assert control_power(replicates, control_coverage(properties.CONTROL_GATE_SD)) >= 0.99
    # Control: an unbiased fit fails the gate.
    assert control_power(replicates, control_coverage(0.0)) < 1e-100


# ------------------------------------------------------------------------------ the sizing


def positive_cells() -> list[str]:
    return [c for c in study.CALIBRATION_CELLS if c.rsplit("__", 1)[1] in properties.POSITIVES]


def family_pass_probability(replicates: int, ratio: float = 1.0) -> float:
    """The family-wise pass probability of every gated cell at ``replicates``.

    The calibration positives read the arm-pooled rule
    (:func:`~tests.studies.repeated_sizing.calibration_family_pass_probability`), one group per
    arm, at target: no pilot exists, so each cell sits at the common true SE ratio ``ratio``
    with no pilot noise and no spread (``tau = 0``), and its coverage is the Wald coverage at
    that ratio. The derived controls and the main-terms controls multiply in their own pass
    probabilities. Cells that share draws are positively dependent, so the product is a lower
    bound.
    """
    arms: dict[str, list[str]] = {}
    for cell in positive_cells():
        arms.setdefault(cell.rsplit("__", 1)[1], []).append(cell)
    groups = [
        sizing.PilotGroup(np.full(len(cells), ratio), np.zeros((len(cells), len(cells))))
        for cells in arms.values()
    ]
    positives = sizing.calibration_family_pass_probability(MARGINS, replicates, groups, 0.0)
    shrunken = sizing.calibration_control_probability(
        MARGINS, replicates, properties.SHRUNKEN_SE_FACTOR * ratio
    )
    noise = sizing.calibration_control_probability(MARGINS, replicates, ratio / math.sqrt(2.0))
    controls = (shrunken * noise) ** len(law.LAWS)
    gates = np.prod(
        [
            control_power(replicates, control_coverage(predicted_bias_sd(t)))
            for t in properties.GATED_CONTROLS
        ]
    )
    return float(positives * controls * gates)


def arm_pooled_replicates() -> int:
    """The smallest multiple of 400 with family-wise pass probability at least 0.95."""
    replicates = sizing.BUDGET_STEP
    while family_pass_probability(replicates) < sizing.FAMILY_WISE_PASS:
        replicates += sizing.BUDGET_STEP
    return replicates


#: The family-wise pass probability at the declared size, at the target and off it.
FAMILY_PASS = {1.0: 0.9691, 0.98: 0.6280, 1.02: 0.5534}


def test_the_property_replicates_follow_the_arm_pooled_rule() -> None:
    """Four gated positives at target: 2,800 replications (2,400 reads 0.910)."""
    assert len(positive_cells()) == 4
    assert properties.PROPERTY_REPLICATES == arm_pooled_replicates() == 2_800
    assert family_pass_probability(2_400) == pytest.approx(0.9101, abs=5e-4)
    for ratio, chance in FAMILY_PASS.items():
        assert family_pass_probability(properties.PROPERTY_REPLICATES, ratio) == pytest.approx(
            chance, abs=5e-4
        )


def test_a_single_cell_reproduces_the_guide_anchors() -> None:
    for replicates, anchor in ((800, 0.16), (1_600, 0.80), (2_400, 0.95)):
        chance = float(sizing.calibration_pass(MARGINS, replicates, np.array(1.0)))
        assert chance == pytest.approx(anchor, abs=0.03)


def primary_pass_probability(replicates: int) -> float:
    """The primary gates at target: bias equivalence, coverage floor and the SE sanity band."""
    bias = float(sizing.bias_equivalent_probability(MARGINS, 0.0, replicates))
    coverage = sizing.coverage_floor_pass_probability(MARGINS, replicates, 1.0 - MARGINS.alpha)
    spread = 1.0 / math.sqrt(2.0 * (replicates - 1))
    half = float(norm.ppf(0.5 + MARGINS.confidence_level / 2.0)) * spread
    low, high = MARGINS.se_ratio_sanity
    sanity = float(norm.cdf((high - half - 1.0) / spread) - norm.cdf((low + half - 1.0) / spread))
    return bias * coverage * sanity


def test_the_primary_replicates_follow_the_rule() -> None:
    """The smallest multiple of 400 of at least 1,000 at pass probability 0.95: 1,200."""
    replicates = 1_200
    assert primary_pass_probability(replicates) > 0.9999
    assert replicates == study.PRIMARY_REPLICATES


# --------------------------------------------------------------------------------- the cost


def test_the_smoke_projection() -> None:
    """About 11.8 CPU-hours for the property phase and 2.2 for the primary."""
    seconds = properties.SMOKE_SECONDS
    assert all(np.isfinite(v) and v > 0 for arms in seconds.values() for v in arms.values())
    hours = properties.projected_cpu_hours(seconds, properties.PROPERTY_REPLICATES)
    assert hours == pytest.approx(11.8, abs=0.1)
    primary = seconds["complete"]["mlp"] * study.PRIMARY_REPLICATES / 3_600.0
    assert primary == pytest.approx(2.2, abs=0.05)


# ------------------------------------------------------------------------------ the verdicts


def _rows(cell: str, family: str, role: str, bias: float, ratio: float, size: int) -> pd.DataFrame:
    rng = np.random.default_rng(zlib.crc32(f"{cell}|{bias}|{ratio}".encode()))
    sd = 0.03
    estimate = law.TRUTH + bias + rng.normal(0.0, sd, size)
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
            "truth": law.TRUTH,
            "estimate": estimate,
            "std_error": se,
            "covered": ((estimate - half <= law.TRUTH) & (estimate + half >= law.TRUTH)).astype(
                int
            ),
            "rejected": (np.abs(estimate / se) > properties.CRITICAL).astype(int),
        }
    )


def _summary(ratio: float = 1.0, control_bias: float = 0.15, size: int = 4_000) -> pd.DataFrame:
    frames = []
    for target in law.LAWS:
        for arm in properties.POSITIVES:
            frames.append(
                _rows(f"{target}__{arm}", "interval_calibration", "positive", 0.0, ratio, size)
            )
        frames.append(
            _rows(
                f"{target}__main_terms",
                study.CONTROL_FAMILY,
                properties.control_role(target),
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
        efficiency_bounds={t: 0.03 * math.sqrt(law.N) for t in law.LAWS},
        calibration_n=law.N,
        shrunken_se_factor=properties.SHRUNKEN_SE_FACTOR,
        critical=properties.CRITICAL,
        positive_suffix=properties.MLP,
    )
    return properties.summarize_properties(pd.concat([rows, controls], ignore_index=True))


def test_a_calibrated_study_passes_and_its_mutations_fail() -> None:
    summary = _summary()
    cells = set(summary["cell"])
    declared = {c for cells in study.PROPERTY_CELLS.values() for c in cells}
    assert cells == declared
    assert summary["passed"].all()
    mlp = summary.loc[summary["cell"] == "complete__mlp"].iloc[0]
    assert properties.red_cell_reading(mlp) == "green"
    # Mutation: an SE 15% low turns every positive red, a defect suspect.
    low = _summary(ratio=0.85)
    positives = low.loc[low["role"] == "positive"]
    assert not positives["passed"].any()
    row = low.loc[low["cell"] == "missing__mlp"].iloc[0]
    assert properties.red_cell_reading(row) == "defect suspect"
    # Mutation: an unbiased main-terms fit turns its gated control red.
    honest = _summary(control_bias=0.0)
    control = honest.loc[honest["property"] == study.CONTROL_FAMILY]
    assert not control["passed"].any()
    assert not control["property_passed"].any()


# ---------------------------------------------------------------------------- the networks


@pytest.mark.torch
def test_a_learners_key_writes_its_declared_cells() -> None:
    """The worker on a small draw: the mlp and main-terms rows, finite, of the declared cells."""
    from tests.unit._torch_support import import_torch

    import_torch()
    key = properties._payloads(study.STUDY, 1)[1]  # the missing law's learners draw
    small = ((*key[0][:3], 400, *key[0][4:]),)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = properties._replication(small, properties._draw(small))
    written = {f"{row['property']}/{row['cell']}" for row in rows}
    assert written == set(properties._cells_of(small)) - set(
        properties.DERIVED_CELLS.get(f"interval_calibration/{key[0][1]}", ())
    )
    assert all(np.isfinite(row["estimate"]) and row["std_error"] > 0 for row in rows)


@pytest.mark.torch
def test_the_mlp_arm_uses_its_declared_seeds() -> None:
    from tests.unit._torch_support import import_torch

    import_torch()
    seeds = study.learner_seeds(study.STUDY, "missing", 0)
    chosen = law.learners("mlp", "missing", seeds)
    assert chosen["outcome_learner"].random_state == seeds.outcome
    assert chosen["treatment_learner"].random_state == seeds.treatment
    assert chosen["missingness_learner"].random_state == seeds.missingness
    assert len({seeds.outcome, seeds.treatment, seeds.missingness}) == 3
    defaults = type(chosen["outcome_learner"])().get_params()
    assert {
        k: v for k, v in chosen["outcome_learner"].get_params().items() if k != "random_state"
    } == {k: v for k, v in defaults.items() if k != "random_state"}
    with pytest.raises(ValueError, match="learner seeds"):
        law.learners("mlp", "complete")


def test_logit_helpers_agree() -> None:
    """The plan's propensity quantiles and the logit bounds read the same coefficients."""
    assert logit(law.propensity(np.zeros((1, 6))))[0] == pytest.approx(
        law.TREATMENT_INTERCEPT - law.TREATMENT_F / 3.0
    )
