"""The design of the declared ``torch-mlp-learners`` study (X94 part (a), S-a).

Every number the declaration fixes is recomputed here or pinned beside the computation that
made it: the exact truth and its witnesses, the efficiency bounds that size the noise controls,
the limit bias of the main-terms control from a fit at n = 1,000,000 and the targets it gates,
the power of that gate, the pilot (``tests/studies/torch_mlp_learners_pilot.csv``), the
replications by the guide's sizing rule and their family-wise pass probability, the oracle
streams' own count, the plug-in departure and its designed readings, the influence-curve
diagnosis of that departure, the primary size and its pass probability at the pilot's bias,
the oracle precondition and the primary's red reading, and the smoke's CPU projection. The
verdict functions are checked on constructed rows, each against a mutation that must turn it.
The tests that fit a network carry the ``torch`` marker.
"""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import binom, norm

from tests.studies import _torch_mlp_law as law
from tests.studies import repeated_sizing as sizing
from tests.studies import torch_mlp_learners as study
from tests.studies import torch_mlp_learners_pilot as pilot
from tests.studies import torch_mlp_learners_properties as properties
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.property_verdicts import DIAGNOSTIC_ROLE
from tests.studies.evidence.registry import registered

MARGINS = study.STUDY.margins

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


def _network_seeds(labels: tuple[str, ...], replicates: Iterable[int]) -> list[int]:
    """Every network seed of ``replicates`` under the stream labels ``labels``."""
    return [
        getattr(study.learner_seeds(study.STUDY, *labels, r), slot)
        for r in replicates
        for slot in law.LEARNER_SLOTS
    ]


def property_streams(cap: int | None = None, start: int = 0) -> dict[str, list[int]]:
    """The sample, fold and network seeds of the property phase (or of the smoke's slice)."""
    keys = [key[0] for key in properties._payloads(study.STUDY, cap, start)]
    networks: list[int] = []
    for target in law.LAWS:
        learners = {key[2] for key in keys if key[-1] == "learners" and key[7] == target}
        networks += _network_seeds((target,), sorted(learners))
    return {
        "samples": [key[5] for key in keys],
        "folds": [key[6] for key in keys],
        "networks": networks,
    }


def primary_streams() -> dict[str, list[int]]:
    """The primary's sample, fold and network seeds."""
    replicates = range(study.PRIMARY_REPLICATES)
    scenario = study.PRIMARY_SCENARIO
    return {
        "samples": [study.replicate_seed(study.STUDY, scenario, r) for r in replicates],
        "folds": [
            study.stream_seed(study.STUDY, "fold_partition", "primary", scenario, r)
            for r in replicates
        ],
        "networks": _network_seeds(("primary", scenario), replicates),
    }


def pilot_streams() -> dict[str, list[int]]:
    """The pilot's sample, fold and network seeds, at its declared draws."""
    out: dict[str, list[int]] = {"samples": [], "folds": [], "networks": []}
    for arm, draws in pilot.DRAWS.items():
        for target in law.LAWS:
            for draw in range(draws):
                sample, fold, seeds = pilot.pilot_seeds(target, arm, draw)
                out["samples"].append(sample)
                out["folds"].append(fold)
                if arm == "mlp":
                    out["networks"] += [getattr(seeds, s) for s in law.LEARNER_SLOTS]
    return out


#: The one repeat inside the pilot's network seeds: on the missing law the treatment network
#: of draw 890 and the outcome network of draw 859 draw the same 32-bit ``random_state``. The
#: two are different networks fitted to different samples, so the repeat couples no two fits;
#: the pilot ran with it, and no declared stream repeats a seed.
PILOT_NETWORK_REPEATS = 1


#: The one seed the pilot shares with a declared stream: the sample seed of the pilot's
#: ``mlp`` draw 88 on the complete law is the fold seed of ``oracle`` replicate 4,543 on the
#: missing law, which the oracle count of 4,800 brought in. The pilot is not evidence of the
#: run, and one value seeds a sample in one and a fold shuffle in the other, so the repeat
#: couples no two reported fits. Every declared stream is disjoint from every other.
PILOT_COINCIDENCES = {4243519083: frozenset({"pilot samples", "property folds"})}


def assert_disjoint(
    streams: dict[str, list[int]],
    repeats: dict[str, int] | None = None,
    coincidences: dict[int, frozenset[str]] | None = None,
) -> None:
    """No two named streams share a seed, and no stream repeats one beyond ``repeats``.

    A seed in ``coincidences`` may be shared by exactly the two streams it names.
    """
    allowed = repeats or {}
    shared = coincidences or {}
    seen: dict[int, str] = {}
    for name, seeds in streams.items():
        assert len(seeds) - len(set(seeds)) == allowed.get(name, 0), f"{name} repeats a seed"
        for seed in set(seeds):
            if seed in seen and shared.get(seed) == frozenset({name, seen[seed]}):
                continue
            assert seed not in seen, f"{name} repeats a seed of {seen[seed]}"
            seen[seed] = name


PILOT_REPEATS = {"pilot networks": PILOT_NETWORK_REPEATS}


def test_the_streams_are_distinct_and_the_oracle_draws_its_own_samples() -> None:
    """The property streams and the primary's samples, folds and networks share no seed.

    The seeds are 32-bit values, so their disjointness is a fact of these values and not of
    the label scheme; only this enumeration keeps it.
    """
    keys = [key[0] for key in properties._payloads(study.STUDY, None)]
    assert len(keys) == 2 * (properties.PROPERTY_REPLICATES + properties.ORACLE_REPLICATES)
    for group, declared in properties.GROUP_REPLICATES.items():
        ids = [key[2] for key in keys if key[-1] == group]
        assert sorted(set(ids)) == list(range(declared))
        assert {key[4] for key in keys if key[-1] == group} == {declared}
    streams = {
        **{f"property {k}": v for k, v in property_streams().items()},
        **{f"primary {k}": v for k, v in primary_streams().items()},
    }
    assert len(streams["property networks"]) == 2 * 3 * properties.PROPERTY_REPLICATES
    assert len(streams["primary networks"]) == 3 * study.PRIMARY_REPLICATES
    assert_disjoint(streams)
    # Mutation: the primary's networks on the property label scheme repeat property seeds.
    clash = _network_seeds(("complete",), range(study.PRIMARY_REPLICATES))
    with pytest.raises(AssertionError, match="repeats a seed"):
        assert_disjoint({**streams, "clash": clash})


def test_the_smoke_ran_on_seeds_outside_every_declared_stream() -> None:
    """The smoke's replicates start past both groups' declared range, and share no seed."""
    start = properties.SMOKE_START
    assert start >= max(properties.GROUP_REPLICATES.values())
    smoke = property_streams(properties.SMOKE_REPLICATES, start)
    assert_disjoint(
        {
            **{f"property {k}": v for k, v in property_streams().items()},
            **{f"primary {k}": v for k, v in primary_streams().items()},
            **{f"pilot {k}": v for k, v in pilot_streams().items()},
            **{f"smoke {k}": v for k, v in smoke.items()},
        },
        PILOT_REPEATS,
        PILOT_COINCIDENCES,
    )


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
    """The gated calibration positives: the ``mlp`` cells, not the oracle precondition."""
    return [c for c in study.CALIBRATION_CELLS if c.rsplit("__", 1)[1] in properties.POSITIVES]


@pytest.fixture(scope="module")
def pilot_summary() -> pd.DataFrame:
    return pd.read_csv(pilot.SUMMARY).set_index(["arm", "law"])


def pilot_ratios(summary: pd.DataFrame, arm: str = "mlp") -> dict[str, float]:
    return {f"{t}__{arm}": float(summary.loc[(arm, t), "se_ratio"]) for t in law.LAWS}


def mlp_groups(summary: pd.DataFrame) -> list[sizing.PilotGroup]:
    """The ``mlp`` arm as one pilot group: its two laws share no draw, so their noise is
    independent, and each ratio's noise variance is the pilot's own delta-method variance."""
    errors = np.array([float(summary.loc[("mlp", t), "se_ratio_se"]) for t in law.LAWS])
    values = np.array(list(pilot_ratios(summary).values()))
    return [sizing.PilotGroup(values, np.diag(errors**2))]


def gates_probability(replicates: int, ratios: np.ndarray) -> float:
    """The derived controls at each ``mlp`` cell's ratio and the two main-terms gates."""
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


def dispersion(summary: pd.DataFrame, cell: str) -> float:
    """The pilot's SE-ratio SE over the house approximation ``ratio / sqrt(2 (draws - 1))``.

    The harness interval is a joint bootstrap of the estimates and the SEs, so it carries the
    estimates' kurtosis and the SE's own spread; the pilot's delta-method SE measures both.
    """
    target, arm = cell.split("__")
    row = summary.loc[(arm, target)]
    house = float(row["se_ratio"]) / math.sqrt(2.0 * (int(row["draws"]) - 1))
    return float(row["se_ratio_se"]) / house


def dispersed_pass(replicates: int, ratio: float, factor: float) -> float:
    """:func:`~tests.studies.repeated_sizing.calibration_pass` with its spread times ``factor``."""
    return reading_probabilities(replicates, ratio, factor)["green"]


def dispersed_family(replicates: int, summary: pd.DataFrame) -> float:
    """The at-target family probability with each mlp cell's spread at its pilot dispersion."""
    cells = np.prod(
        [dispersed_pass(replicates, 1.0, dispersion(summary, c)) for c in positive_cells()]
    )
    return float(cells * gates_probability(replicates, np.ones(2)))


def family_pass_probability(
    replicates: int, groups: list[sizing.PilotGroup] | None = None, tau: float = 0.0
) -> float:
    """The family-wise pass probability of every gated cell at ``replicates``.

    The gated family is the two ``mlp`` cells, their derived controls and the two main-terms
    gates; the oracle is a precondition and is not in it. With ``groups`` the ``mlp`` cells
    read the arm-pooled predictive rule
    (:func:`~tests.studies.repeated_sizing.calibration_family_pass_probability`) with the
    spread ``tau``; without, they sit at target (SE ratio 1, no pilot noise, no spread). Cells
    that share draws are positively dependent, so the product is a lower bound.
    """
    if groups is None:
        groups = [sizing.PilotGroup(np.ones(2), np.zeros((2, 2)))]
    positives = sizing.calibration_family_pass_probability(MARGINS, replicates, groups, tau)
    centre = np.array([float(np.mean(group.values)) for group in groups])
    return float(positives * gates_probability(replicates, centre))


def at_target_replicates(summary: pd.DataFrame | None = None) -> int:
    """The smallest multiple of 400 with family-wise pass probability at least 0.95 at target.

    With ``summary`` each mlp cell's spread is its pilot dispersion (:func:`dispersed_family`);
    without, the house approximation.
    """
    replicates = sizing.BUDGET_STEP
    while (
        family_pass_probability(replicates)
        if summary is None
        else dispersed_family(replicates, summary)
    ) < sizing.FAMILY_WISE_PASS:
        replicates += sizing.BUDGET_STEP
    return replicates


def test_the_pilot_is_on_its_own_seeds_and_declared_size(pilot_summary: pd.DataFrame) -> None:
    """The pilot draws its declared count per law, on streams no declared phase reads."""
    for (arm, _), row in pilot_summary.iterrows():
        assert int(row["draws"]) == pilot.DRAWS[arm]
    assert_disjoint(
        {
            **{f"pilot {k}": v for k, v in pilot_streams().items()},
            **{f"property {k}": v for k, v in property_streams().items()},
            **{f"primary {k}": v for k, v in primary_streams().items()},
        },
        PILOT_REPEATS,
        PILOT_COINCIDENCES,
    )
    # The pinned coincidence is the one the enumeration finds, at the stated draws.
    oracle = next(
        key[0]
        for key in properties._payloads(study.STUDY, None)
        if key[0][-1] == "oracle" and key[0][7] == "missing" and key[0][2] == 4_543
    )
    assert {pilot.pilot_seeds("complete", "mlp", 88)[0], oracle[6]} == set(PILOT_COINCIDENCES)
    networks = pilot_streams()["networks"]
    seeds = pilot.pilot_seeds("missing", "mlp", 890)[2], pilot.pilot_seeds("missing", "mlp", 859)[2]
    assert seeds[0].treatment == seeds[1].outcome
    assert len(networks) - len(set(networks)) == PILOT_NETWORK_REPEATS


def test_the_pilot_summary_is_recomputed_from_the_committed_draws(
    pilot_summary: pd.DataFrame,
) -> None:
    """:func:`pilot.summarize` on :data:`pilot.DRAWS_FILE` gives every checked summary figure.

    The compact rows carry no CPU seconds, untargeted estimate or ``g`` and ``pi`` errors, so
    those columns come back NaN and no check reads them.
    """
    rows = pd.read_csv(pilot.DRAWS_FILE)
    assert tuple(rows.columns) == pilot.DRAW_COLUMNS
    for (arm, _), group in rows.groupby(["arm", "law"]):
        assert sorted(group["draw"]) == list(range(pilot.DRAWS[str(arm)]))
        assert group["se_ic"].notna().sum() == (1_600 if arm == "mlp" else 0)
    recomputed = pilot.summarize(rows).set_index(["arm", "law"])
    absent = {"initial_bias", "cpu_seconds", "g_rmse", "pi_rmse"}
    assert recomputed[sorted(absent)].isna().all().all()
    checked = [c for c in pilot_summary.columns if c not in absent]
    assert recomputed.index.equals(pilot_summary.index)
    np.testing.assert_allclose(
        recomputed[checked].to_numpy(float),
        pilot_summary[checked].to_numpy(float),
        rtol=1e-5,
        atol=1e-9,
    )


#: The pilot (``tests/studies/torch_mlp_learners_pilot.csv``): per law and arm, the bias over
#: the SD, the SE ratio and its SE, and the Wald coverage. The ``mlp`` rows ran at the current
#: defaults (SiLU, ``lr=3e-3``, ``patience=40``); at the earlier ReLU defaults the same draws
#: read (-0.058, 0.995, 0.019, 0.94375) and (-0.002, 1.038, 0.019, 0.954375).
PILOT = {
    ("mlp", "complete"): (0.003, 1.001, 0.019, 0.944375),
    ("mlp", "missing"): (0.013, 1.032, 0.020, 0.95375),
    ("oracle", "complete"): (0.024, 1.004, 0.012, 0.954),
    ("oracle", "missing"): (0.022, 1.015, 0.011, 0.95875),
}


def test_the_pilot_is_the_pinned_one(pilot_summary: pd.DataFrame) -> None:
    for key, (bias, ratio, error, coverage) in PILOT.items():
        row = pilot_summary.loc[key]
        assert float(row["bias_over_sd"]) == pytest.approx(bias, abs=1e-3)
        assert float(row["se_ratio"]) == pytest.approx(ratio, abs=1e-3)
        assert float(row["se_ratio_se"]) == pytest.approx(error, abs=1e-3)
        assert float(row["coverage"]) == pytest.approx(coverage, abs=1e-4)


def test_the_arm_pooled_rule_cannot_size_the_family(pilot_summary: pd.DataFrame) -> None:
    """At 1,600 pilot draws the predictive SD of the mlp ratio is still wider than the band.

    The 80% bound of the spread between the two cells is 0.085, against a band half-width of
    0.07, and the pooled family pass probability stays below 0.3 even at the 50,000 cap. So
    ``guide/studies.md`` "Sizing" sizes at target instead.
    """
    groups = mlp_groups(pilot_summary)
    tau = sizing.heterogeneity_bound(groups)
    assert tau == pytest.approx(0.085, abs=0.005)
    predictive = math.sqrt(groups[0].mean_variance + tau**2)
    half_band = (MARGINS.calibration_se_ratio[1] - MARGINS.calibration_se_ratio[0]) / 2.0
    assert predictive > half_band
    assert family_pass_probability(sizing.MAXIMUM_REPLICATES, groups, tau) < 0.3


#: Each cell's pilot dispersion (:func:`dispersion`).
DISPERSION = {
    "complete__mlp": 1.091,
    "missing__mlp": 1.074,
    "complete__oracle": 1.027,
    "missing__oracle": 0.998,
}


def test_the_pilot_dispersion_is_the_pinned_one(pilot_summary: pd.DataFrame) -> None:
    for cell, factor in DISPERSION.items():
        assert dispersion(pilot_summary, cell) == pytest.approx(factor, abs=1e-3)
    # At factor 1 the local variant is the house approximation.
    for replicates in (2_400, 2_800):
        assert dispersed_pass(replicates, 1.0, 1.0) == pytest.approx(
            float(sizing.calibration_pass(MARGINS, replicates, np.array(1.0))), abs=2e-3
        )


def test_the_property_replicates_follow_the_rule(pilot_summary: pd.DataFrame) -> None:
    """Two gated mlp cells at target, at the pilot's dispersion: 2,800 replications (0.953).

    The house approximation would take 2,400 (0.954), but the pilot measures each mlp ratio's
    spread 9% and 7% wider than it, which puts 2,400 at 0.889.
    """
    assert positive_cells() == ["complete__mlp", "missing__mlp"]
    assert properties.PROPERTY_REPLICATES == at_target_replicates(pilot_summary) == 2_800
    assert at_target_replicates() == 2_400
    assert dispersed_family(2_400, pilot_summary) == pytest.approx(0.889, abs=2e-3)
    assert dispersed_family(2_800, pilot_summary) == pytest.approx(0.953, abs=2e-3)
    assert family_pass_probability(2_400) == pytest.approx(0.9539, abs=5e-4)
    assert family_pass_probability(2_800) == pytest.approx(0.9844, abs=5e-4)


#: Each cell's plug-in pass probability at its declared size (2,800 for ``mlp``, 4,800 for the
#: oracle), at its pilot SE ratio.
PLUG_IN = {
    "complete__mlp": 0.992,
    "missing__mlp": 0.560,
    "complete__oracle": 1.000,
    "missing__oracle": 0.997,
}


def declared_size(cell: str) -> int:
    group = "oracle" if cell.endswith(f"__{properties.ORACLE}") else "learners"
    return properties.GROUP_REPLICATES[group]


def plug_in_chances(summary: pd.DataFrame, size: int | None = None) -> dict[str, float]:
    ratios = {**pilot_ratios(summary), **pilot_ratios(summary, "oracle")}
    return {
        cell: float(
            sizing.calibration_pass(
                MARGINS, size if size is not None else declared_size(cell), np.array(ratio)
            )
        )
        for cell, ratio in ratios.items()
    }


def test_the_plug_in_departures_are_declared(pilot_summary: pd.DataFrame) -> None:
    """After the extension only missing__mlp is below the guide's 0.90; it is not confirmed.

    Its ratio sits about 1.6 of its SEs above 1, inside the band, and the 99% interval of the
    pilot ratio contains 1, so no departure outside the band is confirmed.
    """
    chances = plug_in_chances(pilot_summary)
    for cell, chance in PLUG_IN.items():
        assert chances[cell] == pytest.approx(chance, abs=5e-3)
    below = tuple(c for c in positive_cells() if chances[c] < 0.90)
    assert below == properties.PLUG_IN_DEPARTURES == ("missing__mlp",)
    row = pilot_summary.loc[("mlp", "missing")]
    ratio, error = float(row["se_ratio"]), float(row["se_ratio_se"])
    z = float(norm.ppf(0.995))
    assert (ratio - 1.0) / error == pytest.approx(1.65, abs=0.05)
    low, high = MARGINS.calibration_se_ratio
    assert low < ratio < high
    assert ratio - z * error < 1.0 < ratio + z * error


#: The least chance at which the oracle precondition must hold. A red oracle makes every mlp
#: row unreadable and has no finite-sample exit, so its designed chance is held to half the
#: study's failure bound.
ORACLE_PRECONDITION = 1.0 - properties.FAILURE_BOUND / 2.0


def test_the_oracle_replicates_follow_the_rule(pilot_summary: pd.DataFrame) -> None:
    """4,800: the smallest multiple of 400 at which both oracles pass with probability 0.995.

    Read at each oracle's pilot SE ratio and pilot dispersion; the house approximation gives
    the same count. 3,200 would leave the dead-end state a chance of 0.045.
    """

    def precondition(size: int, dispersed: bool = True) -> float:
        return float(
            np.prod(
                [
                    dispersed_pass(
                        size,
                        pilot_ratios(pilot_summary, "oracle")[cell],
                        dispersion(pilot_summary, cell) if dispersed else 1.0,
                    )
                    for cell in ("complete__oracle", "missing__oracle")
                ]
            )
        )

    size = sizing.BUDGET_STEP
    while precondition(size) < ORACLE_PRECONDITION:
        size += sizing.BUDGET_STEP
    assert size == properties.ORACLE_REPLICATES == 4_800
    assert precondition(4_800) == pytest.approx(0.9968, abs=5e-4)
    assert precondition(4_400) == pytest.approx(0.9937, abs=5e-4)
    assert precondition(3_200) == pytest.approx(0.955, abs=2e-3)
    assert precondition(4_800, dispersed=False) == pytest.approx(0.9968, abs=5e-4)
    chances = plug_in_chances(pilot_summary, 3_200)
    assert chances["complete__oracle"] * chances["missing__oracle"] == pytest.approx(
        0.956, abs=2e-3
    )
    assert int(pilot_summary.loc[("oracle", "missing"), "draws"]) == 4_000


def reading_probabilities(replicates: int, ratio: float, factor: float = 1.0) -> dict[str, float]:
    """The chance of each declared reading of one mlp cell at a true SE ratio ``ratio``.

    The approximation of :func:`~tests.studies.repeated_sizing.calibration_pass`: the observed
    ratio is normal about ``ratio`` with relative SD ``factor / sqrt(2 (R - 1))`` (``factor``
    is the pilot dispersion of :func:`dispersion`, 1 for the house approximation) and a 99%
    half-width of ``z`` of those, and the covered count is binomial at the Wald coverage,
    independent of it. The readings are those of :func:`properties.mlp_reading`: ``green``
    passes both bands; ``finite-sample candidate`` is red with the ratio interval containing 1
    and the exact coverage interval's upper end at or above 0.95; ``conservative`` is red with
    the ratio interval's lower end above 1 and at or below 1.07, and the coverage interval's
    lower end at or above the floor. ``defect suspect`` is the rest.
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
    mass = binom.pmf(counts, replicates, float(sizing.wald_coverage(MARGINS, np.array(ratio))))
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


def test_the_designed_readings_at_the_pilot_ratio(pilot_summary: pd.DataFrame) -> None:
    """Both mlp cells at their pilot ratio and dispersion, under the conservative reading.

    missing__mlp at 1.032 reads ``green`` 0.49, ``finite-sample candidate`` 0.17,
    ``conservative`` 0.35 and ``defect suspect`` below 1e-5: the one-sided coverage clause of
    the candidate branch keeps over-coverage out of the defect-suspect share. complete__mlp at
    1.001 reads ``green`` 0.97 and almost never ``conservative``. A larger count would trade
    the candidate share for green and conservative (``green`` 0.56 and ``conservative`` 0.41 at
    3,200), so the count stays at the rule's.
    """
    replicates = properties.PROPERTY_REPLICATES
    ratio = float(pilot_summary.loc[("mlp", "missing"), "se_ratio"])
    factor = dispersion(pilot_summary, "missing__mlp")
    house = reading_probabilities(replicates, ratio)
    assert house["green"] == pytest.approx(
        float(sizing.calibration_pass(MARGINS, replicates, np.array(ratio))), abs=2e-3
    )
    assert house["green"] == pytest.approx(0.560, abs=5e-3)
    assert house["finite-sample candidate"] == pytest.approx(0.031, abs=5e-3)
    assert house[properties.CONSERVATIVE] == pytest.approx(0.409, abs=5e-3)
    assert house["defect suspect"] < 1e-5
    designed = reading_probabilities(replicates, ratio, factor)
    assert designed["green"] == pytest.approx(0.486, abs=5e-3)
    assert designed["finite-sample candidate"] == pytest.approx(0.166, abs=5e-3)
    assert designed[properties.CONSERVATIVE] == pytest.approx(0.348, abs=5e-3)
    assert designed["defect suspect"] < 1e-5
    assert all(v >= -1e-12 for v in designed.values())
    later = reading_probabilities(3_200, ratio, factor)
    assert later["green"] == pytest.approx(0.556, abs=5e-3)
    assert later["defect suspect"] < 1e-5
    ratio = float(pilot_summary.loc[("mlp", "complete"), "se_ratio"])
    factor = dispersion(pilot_summary, "complete__mlp")
    complete = reading_probabilities(replicates, ratio, factor)
    assert complete["green"] == pytest.approx(0.973, abs=3e-3)
    assert complete["finite-sample candidate"] == pytest.approx(0.016, abs=3e-3)
    assert complete[properties.CONSERVATIVE] == pytest.approx(0.006, abs=1e-3)
    assert complete["defect suspect"] == pytest.approx(0.004, abs=1e-3)
    # Control: at target a red is rare, and a defect suspect rarer still.
    target = reading_probabilities(replicates, 1.0, DISPERSION["missing__mlp"])
    assert target["green"] == pytest.approx(0.979, abs=2e-3)
    assert target["defect suspect"] < 0.01


def test_the_conservative_reading_still_sees_a_gross_or_an_anti_conservative_se() -> None:
    """Witnesses: the reading fails to reject only near the band, never below 1.

    At 2,800 and each cell's pilot dispersion a true ratio of 1.15 reads defect suspect, 1.10
    conservative 75% (missing) and 76% (complete) of the time, which is why the reading is
    published as "conservative, by up to about 10%", 1.05 mostly conservative, and 0.90
    defect suspect as before.
    """
    replicates = properties.PROPERTY_REPLICATES
    tenth = {"missing__mlp": 0.750, "complete__mlp": 0.760}
    for cell, factor in ((c, DISPERSION[c]) for c in ("complete__mlp", "missing__mlp")):
        assert reading_probabilities(replicates, 1.15, factor)["defect suspect"] > 0.98
        assert reading_probabilities(replicates, 1.10, factor)[properties.CONSERVATIVE] == (
            pytest.approx(tenth[cell], abs=5e-3)
        )
        assert reading_probabilities(replicates, 1.12, factor)["defect suspect"] > 0.65
        assert reading_probabilities(replicates, 1.05, factor)[properties.CONSERVATIVE] > 0.7
        low = reading_probabilities(replicates, 0.90, factor)
        assert low["defect suspect"] > 0.999
        assert low[properties.CONSERVATIVE] == 0.0


def _red(low: float, high: float, coverage: tuple[float, float]) -> pd.Series:
    return pd.Series(
        {
            "cell": "missing__mlp",
            "passed": False,
            "se_ratio_ci_lower": low,
            "se_ratio_ci_upper": high,
            "coverage_ci_lower": coverage[0],
            "coverage_ci_upper": coverage[1],
        }
    )


def test_each_branch_of_the_mlp_reading() -> None:
    """:func:`properties.mlp_reading` on one constructed red row per branch, with mutations."""
    nominal = (0.94, 0.96)
    over = (0.955, 0.985)
    assert properties.mlp_reading(_red(0.98, 1.05, nominal)) == "finite-sample candidate"
    # The candidate's coverage clause is one-sided: over-coverage stays a candidate,
    # under-coverage does not.
    assert properties.mlp_reading(_red(0.98, 1.08, over)) == "finite-sample candidate"
    assert properties.mlp_reading(_red(0.98, 1.08, (0.90, 0.945))) == "defect suspect"
    assert properties.mlp_reading(_red(1.01, 1.08, over)) == properties.CONSERVATIVE
    assert properties.mlp_reading(_red(1.07, 1.14, over)) == properties.CONSERVATIVE
    # The whole interval above 1.07: a defect suspect.
    assert properties.mlp_reading(_red(1.071, 1.14, over)) == "defect suspect"
    # A conservative interval whose coverage is below the floor: a defect suspect.
    floor = properties.CONSERVATIVE_COVERAGE_FLOOR
    assert floor == MARGINS.calibration_coverage[0] == 0.92
    assert properties.mlp_reading(_red(1.01, 1.08, (0.915, 0.95))) == "defect suspect"
    assert properties.mlp_reading(_red(1.01, 1.08, (floor, 0.95))) == properties.CONSERVATIVE
    # The whole interval below 1, outside the finite-sample rule: a defect suspect.
    assert properties.mlp_reading(_red(0.90, 0.99, nominal)) == "defect suspect"
    assert properties.mlp_reading(_red(0.90, 0.99, over)) == "defect suspect"
    assert properties.CONSERVATIVE_OWNER == "X94"


def test_constructed_studies_read_by_their_se_ratio() -> None:
    """A synthetic ratio of 1.15 reads defect suspect, 0.90 as before, 1.05 conservative."""
    assert properties.red_cell_readings(_summary(ratio=1.15)) == dict.fromkeys(
        ("complete__mlp", "missing__mlp"), "defect suspect"
    )
    assert properties.red_cell_readings(_summary(ratio=0.90)) == dict.fromkeys(
        ("complete__mlp", "missing__mlp"), "defect suspect"
    )
    conservative = _summary(ratio=1.05)
    assert not conservative.loc[conservative["role"] == "positive", "passed"].any()
    assert properties.red_cell_readings(conservative) == dict.fromkeys(
        ("complete__mlp", "missing__mlp"), properties.CONSERVATIVE
    )
    # Mutation: the same conservative row with its coverage pulled below the floor.
    index = conservative.index[conservative["cell"] == "missing__mlp"][0]
    conservative.loc[index, "coverage_ci_lower"] = 0.91
    assert properties.red_cell_readings(conservative)["missing__mlp"] == "defect suspect"
    # A red oracle still makes the conservative rows unreadable.
    assert set(properties.red_cell_readings(_summary(ratio=1.05, oracle_ratio=0.85)).values()) == {
        properties.UNREADABLE
    }


def test_the_diagnosis_names_the_outcome_network(pilot_summary: pd.DataFrame) -> None:
    """On the 1,600 diagnosed draws of missing__mlp the outcome network carries most of the gap.

    The rebuilt curve reproduces the reported SE, so the SE is the textbook influence-curve SE
    at the fit's own nuisances. The fitted mechanisms raise the mean inverse weight by 1.5%. Of
    the gap between the rebuilt curve and the all-truth curve, the outcome swap closes the
    largest share, the treatment swap less and the missingness swap the least; the swaps do not
    add.
    """
    row = pilot_summary.loc[("mlp", "missing")]
    assert int(row["diagnosed"]) == 1_600
    # Paired: the rebuilt and the reported SE over the same 1,600 draws, against one SD. The
    # rebuild sits 0.6% above, the targeting step; the paired per-draw ratio resolves that. One
    # missing draw (933) rebuilds at 3.4 times its reported SE and carries about a quarter of that mean;
    # the per-draw medians are 0.07% and 0.13%.
    assert float(row["se_ic_ratio"]) == pytest.approx(float(row["diagnosed_se_ratio"]), rel=0.01)
    rows = pd.read_csv(pilot.DRAWS_FILE).dropna(subset=["se_ic"])
    paired = (rows["se_ic"] / rows["std_error"] - 1.0).groupby(rows["law"])
    assert paired.mean()["missing"] == pytest.approx(0.0059, abs=5e-4)
    assert paired.mean()["complete"] == pytest.approx(0.0033, abs=5e-4)
    assert (paired.mean().abs() < 0.01).all()
    assert (paired.std() / np.sqrt(paired.count()) < 2e-3).all()
    assert (paired.median().abs() < 2e-3).all()
    assert float(row["weight"]) / float(row["weight_truth"]) == pytest.approx(1.015, abs=2e-3)
    gap = float(row["se_ic_ratio"]) - float(row["se_ic_truth_ratio"])
    assert gap == pytest.approx(0.108, abs=2e-3)
    share = {
        slot: (float(row["se_ic_ratio"]) - float(row[f"se_ic_{slot}_truth_ratio"])) / gap
        for slot in ("q", "g", "pi")
    }
    assert share["q"] == pytest.approx(0.61, abs=0.01)
    assert share["g"] == pytest.approx(0.44, abs=0.01)
    assert share["pi"] == pytest.approx(0.07, abs=0.01)
    assert share["q"] > share["g"] > share["pi"]
    assert float(row["q_rmse"]) == pytest.approx(0.214, abs=2e-3)
    # The complete law has no observation network: its swap is the identity.
    complete = pilot_summary.loc[("mlp", "complete")]
    assert float(complete["se_ic_pi_truth_ratio"]) == float(complete["se_ic_ratio"])


def test_the_rebuilt_curve_reproduces_the_reported_se_and_sees_a_wrong_outcome() -> None:
    """:func:`pilot.ic_diagnostics` on an oracle fit of the missing law, and on a mutated one.

    At correctly specified nuisances the rebuilt curve's SE equals the reported SE up to the
    targeting step. Witness: noise added to the outcome fit raises the rebuilt SE, and the
    outcome swap, which reads the truth in its place, is blind to the noise.
    """
    sample, fold, _ = pilot.pilot_seeds("missing", "oracle", 0)
    frame = law.draw("missing", law.N, sample)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = law.fit(frame, "oracle", "missing", fold)
    reported = float(result[law.ESTIMAND].std_error)
    clean = pilot.ic_diagnostics(frame, result, "missing")
    assert clean["se_ic"] == pytest.approx(reported, rel=2e-3)
    assert clean["se_ic_truth"] == pytest.approx(reported, rel=0.03)
    assert clean["q_rmse"] < 0.05 and clean["g_rmse"] < 0.05 and clean["pi_rmse"] < 0.05
    nuisance = result.nuisance
    rng = np.random.default_rng(0)
    arms = {
        level: np.clip(values + rng.normal(0.0, 0.04, len(values)), 0.0, 1.0)
        for level, values in nuisance.outcome.arms.items()
    }
    outcome = SimpleNamespace(levels=nuisance.outcome.levels, arms=arms)
    mutated = SimpleNamespace(
        nuisance=SimpleNamespace(
            outcome=outcome,
            scaler=nuisance.scaler,
            propensity=nuisance.propensity,
            missingness=nuisance.missingness,
        ),
        config=result.config,
    )
    noisy = pilot.ic_diagnostics(frame, mutated, "missing")
    assert noisy["q_rmse"] > 0.2
    assert noisy["se_ic"] > 1.05 * clean["se_ic"]
    assert noisy["se_ic_q_truth"] == pytest.approx(clean["se_ic_q_truth"], rel=1e-12)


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
    """1,200 replications: above 0.99 at target and at the pilot's bias and SE ratio.

    At the pilot's 0.003 SD the primary passes with probability above 0.9999, and so it does
    at that bias's one-sided 80% bound (0.024 SD), so the bias gate is not expected to be red
    for a correct estimator. A primary red is a defect suspect (:func:`primary_reading`).
    """
    replicates = study.PRIMARY_REPLICATES
    assert replicates == 1_200
    assert primary_pass_probability(replicates) > 0.99
    row = pilot_summary.loc[("mlp", "complete")]
    bias, ratio = float(row["bias_over_sd"]), float(row["se_ratio"])
    assert primary_pass_probability(replicates, bias, ratio) > 0.9999
    bound = abs(bias) + float(norm.ppf(sizing.PILOT_LEVEL)) / math.sqrt(int(row["draws"]))
    assert primary_pass_probability(replicates, -bound, ratio) > 0.9999
    assert bound == pytest.approx(0.024, abs=1e-3)
    # Witness: at 0.2 SD the bias gate would fail most runs.
    assert primary_pass_probability(replicates, 0.2, ratio) < 0.25


def test_the_primary_reading() -> None:
    green: dict[str, bool] = dict.fromkeys(law.LAWS, True)
    assert properties.primary_reading(True, green) == "green"
    assert properties.primary_reading(False, green) == "defect suspect"
    assert properties.primary_reading(True, {**green, "missing": False}) == properties.UNREADABLE


# --------------------------------------------------------------------------------- the cost


def test_the_smoke_projection() -> None:
    """About 17.8 CPU-hours for the property phase and 3.3 for the primary."""
    seconds = properties.SMOKE_SECONDS
    assert all(np.isfinite(v) and v > 0 for arms in seconds.values() for v in arms.values())
    hours = properties.projected_cpu_hours(seconds, properties.GROUP_REPLICATES)
    assert hours == pytest.approx(17.80, abs=0.05)
    oracle = properties.projected_cpu_hours(seconds, {"learners": 0, "oracle": 4_800})
    assert oracle == pytest.approx(0.13, abs=0.01)
    primary = seconds["complete"]["mlp"] * study.PRIMARY_REPLICATES / 3_600.0
    assert primary == pytest.approx(3.26, abs=0.05)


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


def _summary(
    ratio: float = 1.0,
    control_bias: float = 0.15,
    size: int = 4_000,
    oracle_ratio: float = 1.0,
) -> pd.DataFrame:
    frames = []
    for target in law.LAWS:
        frames.append(_rows(f"{target}__mlp", "interval_calibration", "positive", 0.0, ratio, size))
        frames.append(
            _rows(
                f"{target}__oracle",
                "interval_calibration",
                DIAGNOSTIC_ROLE,
                0.0,
                oracle_ratio,
                size,
            )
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
    assert properties.oracle_precondition(summary) == {"complete": True, "missing": True}
    assert properties.red_cell_readings(summary) == {
        "complete__mlp": "green",
        "missing__mlp": "green",
    }
    # Mutation: an SE 15% low turns every mlp row red, a defect suspect.
    low = _summary(ratio=0.85)
    positives = low.loc[low["role"] == "positive"]
    assert set(positives["cell"]) == {"complete__mlp", "missing__mlp"}
    assert not positives["passed"].any()
    assert properties.red_cell_readings(low)["missing__mlp"] == "defect suspect"
    # Mutation: an unbiased main-terms fit turns its gated control red.
    honest = _summary(control_bias=0.0)
    control = honest.loc[honest["property"] == study.CONTROL_FAMILY]
    assert not control["passed"].any()
    assert not control["property_passed"].any()


def test_the_oracle_is_a_precondition_and_not_a_gate() -> None:
    """A red oracle fails no gate, and it makes every mlp row unreadable, green or not."""
    summary = _summary(oracle_ratio=0.85)
    oracle = summary.loc[summary["cell"].str.endswith("__oracle")]
    assert set(oracle["role"]) == {DIAGNOSTIC_ROLE}
    assert summary["passed"].all()
    assert properties.oracle_precondition(summary) == {"complete": False, "missing": False}
    assert set(properties.red_cell_readings(summary).values()) == {properties.UNREADABLE}
    # One red oracle is enough.
    one = _summary()
    index = one.index[one["cell"] == "missing__oracle"][0]
    one.loc[index, "se_ratio_ci_upper"] = 1.08
    assert properties.oracle_precondition(one) == {"complete": True, "missing": False}
    assert set(properties.red_cell_readings(one).values()) == {properties.UNREADABLE}
    # The worker writes the oracle's rows under the precondition's role.
    key = next(k for k in properties._payloads(study.STUDY, 1) if k[0][-1] == "oracle")
    small = ((*key[0][:3], 400, *key[0][4:]),)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = properties._replication(small, properties._draw(small))
    assert [row["role"] for row in rows] == [DIAGNOSTIC_ROLE]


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
