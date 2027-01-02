"""The declared constants of ``learned-rule-fold-covariance``, checked without a study run.

The truths are checked against large samples from the law's own sampler, with a rule that differs
by covariate, stratum and level. The gates are checked on synthetic rows that a wrong gate would
pass, and the seeds are only computed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly.inference.multiplier import sidak_critical_value
from tests.studies import _learned_rule_fold_covariance_law as law
from tests.studies import learned_rule_fold_covariance as study
from tests.studies import learned_rule_fold_covariance_pilot as pilot
from tests.studies import learned_rule_fold_covariance_properties as properties
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import stream_seed

pytestmark = pytest.mark.xdist_group("learned_rule_fold_covariance_design")

base = law.base

LARGE = 1_000_000


# --------------------------------------------------------------------------- the truths


def _large_mean(cell: law.Cell, treat: Any, z: float) -> tuple[float, float]:
    """The value of ``treat(frame)`` by simulation, from the row-level law, and its error."""
    frame = law.draw(replace(cell, n=LARGE, clusters=cell.clusters and LARGE // 10), 7)
    rule = treat(frame).astype(float)
    eta = (
        0.2
        + 0.5 * frame["W1"]
        - 0.3 * frame["W2"]
        + rule * law.BLIPS[cell.law](frame["W1"].to_numpy())
        + (law.Z_MAIN * z if cell.composition == "levels" else 0.0)
    )
    if cell.composition == "clusters":
        eta = eta + np.random.default_rng(8).normal(0.0, law.compositions.SIGMA_U, LARGE)
    mean = expit(eta.to_numpy())
    weight = frame["w"].to_numpy() if cell.composition == "weights" else np.ones(LARGE)
    value = np.average(mean, weights=weight)
    return float(value), float(np.sqrt(np.sum((weight * (mean - value)) ** 2)) / weight.sum())


#: Each composition whose law differs, at a blip that is not 0, so that a rule has a value.
WITNESS_CELLS = {
    "plain": replace(law.CELLS["no_effect"], law="non_exceptional"),
    "constant": law.CELLS["constant_effect"],
    "most": law.CELLS["no_effect_for_most"],
    "weights": replace(law.CELLS["weights"], law="non_exceptional"),
    "clusters": replace(law.CELLS["clusters_200"], law="non_exceptional"),
    "levels": replace(law.CELLS["levels"], law="non_exceptional"),
}


@pytest.mark.parametrize(("name", "z"), [*((name, 0.0) for name in WITNESS_CELLS), ("levels", 1.0)])
def test_the_value_of_a_rule_is_the_simulated_one(name: str, z: float) -> None:
    cell = WITNESS_CELLS[name]
    shares = {w2: (0.3 * w2 - 0.2 < base.GRID).astype(float) for w2 in base.W2_LEVELS}
    value, error = _large_mean(cell, lambda f: f["W1"] > 0.3 * f["W2"] - 0.2, z)
    truth = law.share_value(cell, shares, z)[""]
    assert abs(truth - value) < 4.0 * error
    # The mutation: another rule's value is far outside the simulation's error.
    if cell.law == "non_exceptional":
        assert abs(law.static_value(cell, 0.0, z)[""] - value) > 8.0 * error


def test_the_strata_values_average_to_the_marginal_one() -> None:
    cell = replace(law.CELLS["strata"], law="non_exceptional")
    shares = {w2: (0.3 * w2 < base.GRID).astype(float) for w2 in base.W2_LEVELS}
    values = law.share_value(cell, shares)
    assert values[""] == pytest.approx((values["_w2_0"] + values["_w2_1"]) / 2)
    assert abs(values["_w2_0"] - values["_w2_1"]) > 0.05
    assert values[""] == pytest.approx(base.rule_value(shares, "non_exceptional")[0], abs=1e-12)


def test_a_rule_linear_in_normal_covariates_treats_the_simulated_share() -> None:
    """Twenty covariates: the exact value of a fitted linear rule is the simulated one."""
    cell = law.CELLS["settled_20_covariates"]
    frame = law.draw(replace(cell, n=1_500), 3)
    names = law.covariate_names(cell)
    design = frame[["A", *names]].to_numpy()
    model = law.treatment_products_learner().fit(design, frame["Y"].to_numpy())
    truth = law.share_value(cell, law.linear_shares(model, cell.covariates))[""]

    def rule(rows: pd.DataFrame) -> np.ndarray:
        return law._blip(model, rows[names].to_numpy(), None, scale="mean") > 0.0

    value, error = _large_mean(cell, rule, 0.0)
    assert abs(truth - value) < 4.0 * error
    # The rule reads the added covariates, so dropping them would move the value.
    without = {w2: (share > 0.5).astype(float)
               for w2, share in law.linear_shares(model, cell.covariates).items()}  # fmt: skip
    assert abs(law.share_value(cell, without)[""] - truth) > 8.0 * error


def test_with_no_effect_every_rule_has_one_value() -> None:
    for cell in law.CELLS.values():
        if cell.law == "exceptional":
            for z in law.LEVELS:
                assert law.static_value(cell, 1.0, z) == law.static_value(cell, 0.0, z)
    assert law.static_value(law.CELLS["weak_effect"], 1.0) != law.static_value(
        law.CELLS["weak_effect"], 0.0
    )


def test_the_known_mechanism_of_the_weighted_population_is_the_laws() -> None:
    """``mechanism_law="target"`` is right because the weight reads ``W1`` alone."""
    frame = law.draw(replace(law.CELLS["weights"], n=LARGE), 5)
    known = law.optimal_law.known_probabilities(frame)[:, 1]
    for w2 in base.W2_LEVELS:
        for low in (-1.0, 0.0):
            rows = (frame["W2"] == w2) & frame["W1"].between(low, low + 1.0)
            weight = frame.loc[rows, "w"]
            treated = np.average(frame.loc[rows, "A"], weights=weight)
            assert treated == pytest.approx(np.average(known[rows], weights=weight), abs=0.005)


# ------------------------------------------------------------------------ the learners


def test_bic_picks_each_of_its_three_models() -> None:
    rng = np.random.default_rng(0)
    a = rng.binomial(1, 0.5, 4_000).astype(float)
    w = rng.uniform(-1, 1, (4_000, 2))
    chosen = []
    for effect in (0.0 * a, 0.8 * a, 2.0 * a * w[:, 0]):
        y = rng.binomial(1, expit(0.2 + 0.5 * w[:, 0] + effect))
        chosen.append(len(law.SelectedByBIC().fit(np.column_stack([a, w]), y).columns_))
    assert chosen == [2, 3, 5]


def test_the_main_terms_learner_gives_every_row_one_arm() -> None:
    cell = law.CELLS["main_terms_05_10_folds"]
    frame = law.draw(cell, 1)
    fitted = law.main_terms_learner().fit(frame[["A", "W1", "W2"]].to_numpy(), frame["Y"])
    effect = law._blip(fitted, frame[["W1", "W2"]].to_numpy(), None, scale="mean")
    assert len(set(effect > 0.0)) == 1


# ------------------------------------------------------------------------ the readings


@pytest.fixture(scope="module")
def no_effect_draw() -> law.Measured:
    cell = law.CELLS["no_effect_5_folds"]
    return law.measured(cell, law.draw(cell, 0), 0)


def test_a_reading_holds_the_three_variances(no_effect_draw: law.Measured) -> None:
    item = no_effect_draw.readings["value"]
    assert item.curve_std_error < item.std_error < item.squared_std_error
    assert no_effect_draw.rows_checked == 2_000
    assert set(no_effect_draw.calls) == {"none", "all"}
    for tag, built in no_effect_draw.calls.items():
        reported = no_effect_draw.readings[tag]
        assert built.estimate == pytest.approx(reported.estimate, abs=1e-12)
        assert built.truth == reported.truth == pytest.approx(0.0, abs=1e-12)


def test_a_refit_that_is_not_the_fits_rule_stops_the_draw(monkeypatch: Any) -> None:
    cell = law.CELLS["no_effect_5_folds"]
    result = law.fit(cell, law.draw(cell, 0), 0)[0.0]
    law.truths(cell, result)
    monkeypatch.setitem(law.OUTCOME_LEARNERS, "all_products", law.main_terms_learner)
    with pytest.raises(base.HarnessMismatch, match="refit rule"):
        law.truths(cell, result)


@pytest.mark.parametrize("setting", ["strata", "levels"])
def test_the_joint_reading_takes_the_packages_critical_value(setting: str) -> None:
    """The study rebuilds the band, because a fit beside known regimes reports none."""
    from cleverly.inference.multiplier import simultaneous_bands

    cell = replace(law.CELLS[setting], folds=5, n=1_000)
    results = law.fit(cell, law.draw(cell, 0), 0)
    values = [
        result.estimates[name]
        for result in results.values()
        for tag, name in law.tags(cell).items()
        if tag.startswith("value")
    ]
    band = simultaneous_bands(values, n_replicates=200, random_state=0)
    assert band.critical_value == pytest.approx(sidak_critical_value(len(values), 0.05))


# --------------------------------------------------------------------------- the cells


def test_the_settings_and_their_families() -> None:
    assert set(study.CELL_REPLICATES) == set(study.FAMILY_OF) == set(law.CELLS)
    written = [cell for setting in law.CELLS for cell in properties.cells_of(setting)]
    declared = [
        f"{family}/{cell}" for family, cells in study.PROPERTY_CELLS.items() for cell in cells
    ]
    assert sorted(written) == sorted(declared)
    assert len(set(declared)) == len(declared) == 92
    assert set(pilot.PILOT_DRAWS) == {
        setting for setting, family in study.FAMILY_OF.items() if family != study.LIMITS
    }


def test_which_cells_read_the_se_ratio() -> None:
    read = {
        cell
        for family, cells in study.PROPERTY_CELLS.items()
        for cell in cells
        if study.reads_se_ratio(family, cell)
    }
    contrasts = {cell for cell in read if cell.split("__")[1] in ("none", "all")}
    assert contrasts == {
        f"{setting}__{tag}" for setting in study.RATIO_OF_CONTRASTS for tag in ("none", "all")
    }
    # Every gated value reads it, one per setting and one more for each stratum and level.
    values = [cell for cell in read if cell.split("__")[1].startswith("value")]
    assert len(values) == 18 + 2 + 1 + 1


def _row(low: float, high: float, ratio: tuple[float, float]) -> pd.Series:
    return pd.Series(
        {
            "coverage_ci_lower": low,
            "coverage_ci_upper": high,
            "se_ratio_ci_lower": ratio[0],
            "se_ratio_ci_upper": ratio[1],
        }
    )


@pytest.mark.parametrize(
    ("family", "cell", "row", "passes"),
    [
        (study.UNSETTLED, "no_effect__value", _row(0.921, 0.95, (0.94, 1.02)), True),
        (study.UNSETTLED, "no_effect__value", _row(0.919, 0.95, (0.94, 1.02)), False),
        (study.UNSETTLED, "no_effect__value", _row(0.93, 0.95, (0.92, 1.02)), False),
        (study.UNSETTLED, "no_effect__value", _row(0.93, 0.95, (1.01, 1.08)), False),
        (study.UNSETTLED, "no_effect__value", _row(0.98, 0.99, (0.94, 1.02)), True),
        (study.UNSETTLED, "no_effect_500_rows__none", _row(0.93, 0.95, (0.5, 0.6)), True),
        (study.SETTLED, "settled__value", _row(0.94, 0.985, (0.94, 1.02)), False),
        (study.SETTLED, "settled__value", _row(0.94, 0.96, (0.94, 1.02)), True),
        (study.CALLS, "no_effect__none", _row(0.93, 0.95, (0.5, 0.6)), True),
        (study.CALLS, "no_effect__none", _row(0.91, 0.95, (1.0, 1.0)), False),
        (study.NECESSITY, "no_effect__value__curve_alone", _row(0.8, 0.919, (0, 9)), True),
        (study.NECESSITY, "no_effect__value__curve_alone", _row(0.8, 0.921, (0, 9)), False),
        (study.NECESSITY, "no_effect__value__squared_transfers", _row(0, 1, (1.08, 2)), True),
        (study.NECESSITY, "no_effect__value__squared_transfers", _row(0, 1, (1.06, 2)), False),
    ],
)
def test_the_gates(family: str, cell: str, row: pd.Series, passes: bool) -> None:
    assert properties.row_passes(family, cell, row) is passes


def test_the_failure_rules_cover_every_gated_family() -> None:
    covered = set().union(*(rule.families for rule in properties.PROPERTY_RULES))
    assert covered == set(study.PROPERTY_CELLS) - set(study.REPORTED)


def test_a_contrast_wholly_below_the_floor_is_listed() -> None:
    summary = pd.DataFrame(
        {
            "property": [study.COMPOSITION_CONTRASTS, study.COMPOSITION_CONTRASTS, study.LIMITS],
            "cell": ["weights__none", "weights__all", "boosting__value"],
            "coverage_ci_upper": [0.919, 0.921, 0.5],
        }
    )
    assert properties.losing_contrasts(summary) == ("weights__none",)


def test_the_manifest_takes_the_declared_configuration() -> None:
    """``write_manifest`` raises at the end of a run when the study names a key of the record."""
    assert not RECORD_CONFIGURATION_KEYS & set(study.CONFIGURATION)


def test_the_gated_cells_pass_together_at_the_declared_draws() -> None:
    """The pilot gives every gated property cell together a chance of 0.90 or more to pass.

    A cell's misses are added over all cells, so the chance is a lower bound: cells of one setting
    read the same draws, and a contrast of ``contrast_calls`` repeats a reported one.
    """
    assert study.DECLARATION_PENDING == ""
    read = pd.read_csv(pilot.PILOT_CSV)
    assert (read["failed"] == 0).all()
    gated = [
        (family, cell)
        for family, cells in study.PROPERTY_CELLS.items()
        if family not in study.REPORTED
        for cell in cells
    ]
    rows = read.set_index(["property", "cell"], drop=False).loc[gated]
    settings = rows["cell"].str.split("__").str[0]
    misses = [
        1.0 - pilot.chance_to_pass(row, study.CELL_REPLICATES[setting])
        for setting, (_, row) in zip(settings, rows.iterrows(), strict=True)
    ]
    assert 1.0 - sum(misses) >= 0.90
    # The control: a fifth of the declared draws are too few for the cell nearest its edge.
    nearest = rows.loc[(study.UNSETTLED, "constant_effect__all")]
    assert pilot.chance_to_pass(nearest, 20_000) < 0.90


def test_a_failed_pilot_draw_is_counted_and_does_not_stop_the_part(
    monkeypatch: Any, tmp_path: Any
) -> None:
    monkeypatch.setattr(pilot, "CHUNK", 3)
    measured = law.measured

    def failing(cell: law.Cell, frame: pd.DataFrame, seed: int) -> law.Measured:
        if seed == pilot.fold_seed("no_effect_5_folds", 1):
            raise base.HarnessMismatch("planted")
        return measured(cell, frame, seed)

    monkeypatch.setattr(law, "measured", failing)
    pilot.fit_part((tmp_path, "no_effect_5_folds", 0))
    rows = pd.read_parquet(pilot.part_path(tmp_path, "no_effect_5_folds", 0))
    for _, group in rows.groupby(["property", "cell"]):
        read = pilot.read_cell(group)
        assert (read["draws"], read["failed"]) == (2, 1)
    assert set(rows["code"]) == {pilot.code_version()}


# --------------------------------------------------------------------------- the seeds


@pytest.mark.parametrize(
    ("family", "cell", "covered", "ratio"),
    [
        (study.UNSETTLED, "no_effect__value", 0.9375, 0.985),
        (study.SETTLED, "settled__value", 0.952, 1.045),
        (study.NECESSITY, "no_effect__value__squared_transfers", 0.98, 1.10),
        (study.NECESSITY, "no_effect__value__curve_alone", 0.905, 0.82),
    ],
)
def test_the_chance_to_pass_is_the_simulated_one(
    family: str, cell: str, covered: float, ratio: float
) -> None:
    """Both legs near an edge: the declared draws are simulated, with the pilot's own error."""
    pilot_draws, draws, spread, repeats = 4_000, 3_000, 0.75, 4_000
    row = pd.Series(
        {
            "property": family,
            "cell": cell,
            "draws": pilot_draws,
            "covered": round(covered * pilot_draws),
            "se_ratio": ratio,
            "log_ratio_sd": spread,
        }
    )
    rng = np.random.default_rng(11)
    truth = rng.beta(row["covered"] + 0.5, pilot_draws - row["covered"] + 0.5, repeats)
    hits = rng.binomial(draws, truth)
    centre = np.log(ratio) + rng.normal(0, spread * np.sqrt(1 / pilot_draws + 1 / draws), repeats)
    half = 2.5758 * spread / np.sqrt(draws)
    passed = []
    for count, middle in zip(hits, centre, strict=True):
        interval = clopper_pearson(int(count), draws, confidence_level=0.99)
        summary = pd.Series(
            {
                "coverage_ci_lower": interval.low,
                "coverage_ci_upper": interval.high,
                "se_ratio_ci_lower": np.exp(middle - half),
                "se_ratio_ci_upper": np.exp(middle + half),
            }
        )
        passed.append(properties.row_passes(family, cell, summary))
    chance = pilot.chance_to_pass(row, draws)
    assert 0.05 < chance < 0.999
    # The two misses are added, which counts a draw that misses both twice.
    assert -0.06 < chance - np.mean(passed) < 0.03


def test_the_record_seeds_are_unused() -> None:
    others = {record.seed for record in registered() if record.slug != study.STUDY.slug} | {
        record.resampling_seed for record in registered() if record.slug != study.STUDY.slug
    }
    own = {study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED, pilot.PILOT_SEED + 1}
    assert len(own) == 4 and not own & others


def test_no_setting_draws_a_seed_twice_and_the_pilot_draws_none_of_them() -> None:
    assert not any(properties.suffixes(study.STUDY).values())
    for setting, draws in pilot.PILOT_DRAWS.items():
        declared = {
            stream_seed(study.STUDY, "property_sample", "fit", setting, replicate)
            for replicate in range(study.CELL_REPLICATES[setting])
        }
        assert len(declared) == study.CELL_REPLICATES[setting]
        piloted = {pilot.sample_seed(setting, replicate) for replicate in range(draws)}
        assert len(piloted) == draws
        # Seeds are 32-bit, so a few coincide by chance. One shared draw of thousands is nothing.
        assert len(declared & piloted) <= 1


def test_the_shards_split_every_setting() -> None:
    every = properties.payloads(12)
    split = [key for index in range(1, 5) for key in properties.shard_payloads((index, 4), 12)]
    assert sorted(split) == sorted(every)
    for index in range(1, 5):
        assert {key[0] for key in properties.shard_payloads((index, 4), 12)} == set(law.CELLS)


def test_withheld_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from cleverly._inference_status import SEPARATED_SCORE_STATUS

    est = SimpleNamespace(
        psi=0.5,
        inference=SEPARATED_SCORE_STATUS,
        folds=SimpleNamespace(dropped=True, influence_variance=0.01),
    )
    est.plugin_interval = (np.nan, np.nan)
    monkeypatch.setattr(law, "reported_inference", lambda *_, **__: (0.01, np.nan, np.nan))
    for est.inference in (SEPARATED_SCORE_STATUS, "constant_arm_cell_plugin"):
        item = law.reading(est, 0.5)
        assert item.withheld and not item.covered and item.std_error == 0.01
    for est.inference in ("influence_curve", "out_of_range_plugin"):
        with pytest.raises(RuntimeError, match="L4"):
            law.reading(est, 0.5)


@pytest.mark.parametrize(
    ("status", "lo", "hi", "point", "se", "truth"),
    [
        ("separated_score_plugin", np.nan, 1, 0.5, 0.1, 0.5),
        ("separated_score_plugin", 0, np.nan, 0.5, 0.1, 0.5),
        ("separated_score_plugin", 0, 1, 0.5, 0.1, 0.5),
        ("influence_curve", 0, np.inf, 0.5, 0.1, 0.5),
        ("influence_curve", 1, 0, 0.5, 0.1, 0.5),
        ("influence_curve", 0, 1, np.inf, 0.1, 0.5),
        ("influence_curve", 0, 1, 0.5, -1, 0.5),
        ("influence_curve", 0, 1, 0.5, np.nan, 0.5),
        ("influence_curve", 0, 1, 0.5, 0.1, np.nan),
    ],
)
def test_malformed_reading(
    status: str, lo: float, hi: float, point: float, se: float, truth: float
) -> None:
    from types import SimpleNamespace

    est = SimpleNamespace(
        psi=point, plugin_std_error=se, plugin_interval=(lo, hi), ci=(lo, hi), inference=status
    )
    with pytest.raises(RuntimeError, match=r"L4|non-finite"):
        law._reported(est, truth)


@pytest.mark.parametrize("status", ["working_mechanism_plugin", "stack_failure_plugin"])
def test_refused_status_with_finite_limits(status: str) -> None:
    """Diagnostic limits of a refused interval are never read as shown, in either study."""

    from cleverly.exceptions import CapabilityError
    from cleverly.inference.fold_covariance import FoldTransfer
    from cleverly.inference.influence import ParameterEstimate
    from tests.studies import _learned_rule_optimal_regret_law as regret_law

    est = ParameterEstimate(
        "value",
        0.5,
        np.array([-0.2, 0.2, -0.2, 0.2]),
        0.01,
        4,
        4,
        inference=status,
        folds=FoldTransfer((np.zeros((2, 2)),), (np.array([0, 0, 1, 1]),), 0.01),
        regret=regret_law.RegretAllowance(0.0, 0.01, 0.1),
    )
    assert np.isfinite(est.plugin_interval).all()
    with pytest.raises(CapabilityError):
        law.reading(est, 0.5)
    with pytest.raises(CapabilityError):
        regret_law.reading(est, 0.5, 0.5)


def test_withheld_joint_and_controls(no_effect_draw: law.Measured) -> None:
    original = no_effect_draw.readings["value"]
    shown = replace(original, truth=0.5, estimate=0.5, covered=True)
    held = replace(shown, withheld=True, low=np.nan, high=np.nan, covered=False, copied=True)
    fit = replace(no_effect_draw, readings={"value": shown, "none": held, "all": shown})
    assert fit.jointly_covered(2)
    fit = replace(fit, readings={"value": held, "none": shown, "all": shown})
    assert not fit.jointly_covered(2)
    frame = pd.DataFrame(properties.draw_rows("no_effect", fit, (0, 1)))
    masked = frame.loc[frame.withheld == 1]
    assert len(masked) == 3 and not masked[["covered", "rejected"]].any().any()
    assert not properties.describe(masked)["curve_coverage"]
    assert properties._validate(frame) is None
    for changed in (
        frame.drop(columns="withheld"),
        frame.assign(withheld=0.5),
        frame.assign(covered=1),
    ):
        assert properties._validate(changed)
    assert np.isnan(
        law.shown_statistics(frame.assign(estimate=0.5, truth=0.5), study.STUDY)["shown_se_ratio"]
    )


def test_copied_endpoint() -> None:
    from types import SimpleNamespace

    est = SimpleNamespace(
        psi=0.0,
        plugin_std_error=0.0,
        plugin_interval=(0.0, 0.0),
        ci=(0.0, 0.0),
        inference="influence_curve",
        folds=SimpleNamespace(dropped=True, influence_variance=0.0),
    )
    exact = law.reading(est, 0.0)
    assert exact.covered and exact.copied and exact.std_error == 1e-12
    assert not law.reading(est, 2e-9).covered


@pytest.mark.parametrize(
    ("name", "part"),
    [
        ("strata", "w2_0"),
        ("levels", "z0"),
        ("fold_targeting", ""),
        ("no_effect_500_rows", ""),
        ("weights", "value"),
        ("clusters_200", "value"),
        ("five_splits", "value"),
        ("constant_effect", ""),
    ],
)
def test_parameter_issuance(name: str, part: str) -> None:
    shown = law.Reading(0.5, 0.5, 0.01, 0.4, 0.6, True, 0.01, 0.02, False)
    held = replace(shown, withheld=True, covered=False, low=np.nan, high=np.nan)
    readings = {
        tag: held if tag.endswith(part) else shown for tag in law.reading_tags(law.CELLS[name])
    }
    calls = {"none": shown, "all": held}
    fitted = law.Measured(readings, calls, 2000, 1, 0.5)
    rows = properties.draw_rows(name, fitted, (0, 1))
    assert {row["property"] + "/" + row["cell"] for row in rows} == set(properties.cells_of(name))
    for row in rows:
        tag = row["cell"].split("__")[1]
        expected = tag == "all" if row["property"] == study.CALLS else tag.endswith(part)
        assert row["withheld"] == expected and row["covered"] != expected
        if name in ("strata", "levels") and tag.startswith("value"):
            assert row["jointly_covered"] == 0
        else:
            assert np.isnan(row["jointly_covered"])


def test_pilot_upper_end_leaves_withheld_draws_out() -> None:
    """A necessity cell cannot pass on withheld draws: 190 of 200 shown intervals cover."""
    row = pd.Series({"property": study.NECESSITY, "cell": "x", "draws": 250, "covered": 190})
    draws = 2_000
    assert study.reads_se_ratio(study.NECESSITY, "x") is False
    naive = pilot.chance_to_pass(row, draws)
    held = pilot.chance_to_pass(pd.concat([row, pd.Series({"withheld_count": 50})]), draws)
    assert naive > 0.99
    assert held < 0.5
