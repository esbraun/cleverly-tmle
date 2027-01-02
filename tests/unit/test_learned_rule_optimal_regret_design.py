"""The declared constants of ``learned-rule-optimal-regret``, checked without a study run.

The optimal values are checked against large samples from the law's own sampler. The readings are
checked against the interval written out by hand, the gates on synthetic rows that a wrong gate
would pass, and the seeds are only computed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import norm

from tests.studies import _learned_rule_optimal_regret_law as law
from tests.studies import learned_rule_optimal_regret as study
from tests.studies import learned_rule_optimal_regret_pilot as pilot
from tests.studies import learned_rule_optimal_regret_properties as properties
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS
from tests.studies.evidence.registry import registered

pytestmark = pytest.mark.xdist_group("learned_rule_optimal_regret_design")

base = law.base

LARGE = 1_000_000


# --------------------------------------------------------------------------- the truths


@pytest.mark.parametrize(
    ("setting", "z"),
    [
        ("covariates_2", 0.0),
        ("weights", 0.0),
        ("levels", 0.0),
        ("levels", 1.0),
        ("weak_effect", 0.0),
        ("small_constant_effect", 0.0),
    ],
)
def test_the_optimal_value_is_the_best_simulated_one(setting: str, z: float) -> None:
    """The mean of the better arm's outcome probability, row by row, without the rule."""
    cell = law.CELLS[setting]
    frame = law.draw(replace(cell, sample=replace(cell.sample, n=LARGE, covariates=2)), 7)
    shift = law.shared.Z_MAIN * z if setting == "levels" else 0.0
    eta = 0.2 + 0.5 * frame["W1"] - 0.3 * frame["W2"] + shift
    effect = law.shared.BLIPS[cell.sample.law](frame["W1"].to_numpy())
    best = np.maximum(expit(eta), expit(eta + effect)).to_numpy()
    weight = frame["w"].to_numpy() if setting == "weights" else np.ones(LARGE)
    value = np.average(best, weights=weight)
    error = np.sqrt(np.sum((weight * (best - value)) ** 2)) / weight.sum()
    truth = law.optimal_values(cell, z)[""]
    assert abs(truth - value) < 4.0 * error
    # The mutation: the worse arm's value is far outside the simulation's error.
    worse = np.average(np.minimum(expit(eta), expit(eta + effect)), weights=weight)
    assert abs(worse - value) > 8.0 * error


def test_no_static_rule_beats_the_optimal_one_and_strata_average_to_it() -> None:
    for cell in law.CELLS.values():
        optimal = law.optimal_values(cell)
        for arm in (0.0, 1.0):
            static = law.shared.static_value(cell.sample, arm)
            assert all(optimal[key] >= static[key] - 1e-12 for key in optimal)
        assert optimal[""] == pytest.approx((optimal["_w2_0"] + optimal["_w2_1"]) / 2)


@pytest.mark.parametrize("setting", ["contrasts", "contrasts_reversed"])
def test_the_target_of_a_contrast_takes_its_sign(setting: str) -> None:
    cell = law.CELLS[setting]
    found = law.targets(cell, law.optimal_values(cell))
    sign = -1.0 if setting == "contrasts_reversed" else 1.0
    for tag, arm in (("none", 0.0), ("all", 1.0)):
        gain = found["value"] - law.shared.static_value(cell.sample, arm)[""]
        assert gain > 0.01
        assert found[tag] == pytest.approx(sign * gain)


def test_the_share_rule_reads_the_level_of_an_intermediate() -> None:
    """A model whose effect turns with ``Z`` has another linear rule at each level."""
    rng = np.random.default_rng(0)
    design = np.column_stack(
        [rng.binomial(1, 0.5, 4_000), rng.normal(size=(4_000, 3)), rng.binomial(1, 0.5, 4_000)]
    ).astype(float)
    effect = design[:, 0] * (2.0 * design[:, 4] - 1.0)
    model = law.shared.treatment_products_learner().fit(design, rng.binomial(1, expit(effect)))
    low, high = (law.shared.linear_shares(model, 3, z)[0.0].mean() for z in (0.0, 1.0))
    assert low < 0.1 and high > 0.9


# ------------------------------------------------------------------------ the readings


@pytest.fixture(scope="module", params=["contrasts", "contrasts_reversed"])
def contrast_draw(request: Any) -> tuple[law.Cell, law.Measured]:
    setting = law.CELLS[request.param]
    cell = replace(setting, sample=replace(setting.sample, n=800, covariates=6, folds=5))
    return cell, law.measured(cell, law.draw(cell, 0), 0)


def test_the_allowance_moves_the_end_that_the_regret_puts_at_risk(
    contrast_draw: tuple[law.Cell, law.Measured],
) -> None:
    cell, fitted = contrast_draw
    assert fitted.rows_checked == 800
    for tag, item in fitted.readings.items():
        # A mean of a binary outcome takes its interval on the logit scale, a contrast on its own.
        if tag == "value":
            odds = item.estimate * (1.0 - item.estimate)
            half = base.CRITICAL * item.std_error / odds
            low, high = expit(logit(item.estimate) + np.array([-half, half]))
        else:
            half = base.CRITICAL * item.std_error
            low, high = item.estimate - half, item.estimate + half
        above = 0.0 if tag != "value" and cell.reference_learned else item.allowance
        assert item.allowance > 0.0
        assert item.high == pytest.approx(high + above, abs=1e-6)
        assert item.low == pytest.approx(low - (item.allowance - above), abs=1e-6)
        # The learned rules lose value, so their own target lies on the estimate's side.
        assert (item.truth > item.learned_truth) is not (tag != "value" and cell.reference_learned)


def test_the_controls_read_the_interval_that_they_name() -> None:
    """Targets placed inside one interval and outside another tell the three coverages apart."""
    setting = law.CELLS["covariates_20"]
    cell = replace(setting, sample=replace(setting.sample, n=800, covariates=6, folds=5))
    result = law.fit(cell, law.draw(cell, 0), 0)[0.0]
    estimate = result.estimates[law.VALUE]
    low, high = estimate.ci
    allowance = estimate.regret.above
    for truth, expected in (
        (high - allowance / 2, (True, False, False)),
        (low - allowance / 2, (False, False, True)),
        (float(estimate.psi), (True, True, True)),
        (high + allowance, (False, False, False)),
    ):
        item = law.reading(estimate, truth, truth)
        assert (item.covered, item.covered_without, item.covered_wrong_side) == expected


def test_a_reading_without_the_allowance_or_the_covariance_is_refused() -> None:
    setting = law.CELLS["covariates_2"]
    cell = replace(setting, sample=replace(setting.sample, n=500, folds=5))
    estimate = law.fit(cell, law.draw(cell, 0), 0)[0.0].estimates[law.VALUE]
    law.reading(estimate, 0.5, 0.5)
    for field in ("regret", "folds"):
        with pytest.raises(RuntimeError, match="carries no allowance or no covariance"):
            law.reading(replace(estimate, **{field: None}), 0.5, 0.5)


# --------------------------------------------------------------------------- the cells


def test_every_setting_writes_its_declared_cells() -> None:
    assert set(study.CELL_REPLICATES) == set(study.FAMILY_OF) == set(law.CELLS)
    written = [cell for setting in law.CELLS for cell in properties.cells_of(setting)]
    declared = [
        f"{family}/{cell}" for family, cells in study.PROPERTY_CELLS.items() for cell in cells
    ]
    assert sorted(written) == sorted(declared)
    assert len(set(declared)) == len(declared)


def _row(low: float, high: float) -> pd.Series:
    return pd.Series({"coverage_ci_lower": low, "coverage_ci_upper": high})


@pytest.mark.parametrize(
    ("family", "row", "passes"),
    [
        (study.COVERAGE, _row(0.921, 0.979), True),
        (study.COVERAGE, _row(0.919, 0.95), False),
        (study.COVERAGE, _row(0.95, 0.981), False),
        (study.LARGE_SAMPLE, _row(0.95, 0.99), True),
        (study.LARGE_SAMPLE, _row(0.919, 0.99), False),
        (study.NECESSITY, _row(0.85, 0.919), True),
        (study.NECESSITY, _row(0.85, 0.921), False),
    ],
)
def test_the_gates(family: str, row: pd.Series, passes: bool) -> None:
    assert properties.row_passes(family, row) is passes


def _synthetic(coverage: dict[str, float], draws: int = 2_000) -> pd.DataFrame:
    """Rows of two settings and the controls, with a stated share of covered draws.

    The target lies above the estimate and inside the reported interval, so a control's miss is
    above although the reported upper end is not.
    """
    rows = []
    for name, share in coverage.items():
        family, cell = name.split("/")
        role = {study.NECESSITY: "control"}.get(family, "positive")
        role = properties.DIAGNOSTIC_ROLE if family in study.REPORTED else role
        for replicate in range(draws):
            covered = replicate < share * draws
            rows.append(
                properties.control_row(
                    property_name=family,
                    cell=cell,
                    replicate=replicate,
                    n=2_000,
                    requested=draws,
                    truth=0.5,
                    estimate=0.49 + 0.005 * np.sin(replicate),
                    standard_error=0.01,
                    critical=base.CRITICAL,
                    role=role,
                )
                | {"covered": int(covered), "learned_truth": 0.49, "allowance": 0.005}
                | {
                    "unsettled": 0.3,
                    "covered_without": 1,
                    "learned_covered": 1,
                    "curve_std_error": 0.01,
                }
                | {"rule_rows_checked": 2_000, "solver_warnings": 0, "ci_upper": 0.515}
            )
    return pd.DataFrame(rows)


def test_the_summary_gives_each_family_its_own_verdict() -> None:
    coverage = {
        f"{study.COVERAGE}/covariates_2__value": 0.95,
        f"{study.COVERAGE}/covariates_20__value": 0.90,
        f"{study.NECESSITY}/covariates_20__value__no_allowance": 0.85,
        f"{study.NECESSITY}/covariates_20__value__wrong_side": 0.95,
        f"{study.LIMITS}/bic_learner__value": 0.30,
    }
    summary = properties.summarize_properties(_synthetic(coverage))
    summary = summary.set_index(summary["property"] + "/" + summary["cell"])
    assert summary["passed"].tolist() == [
        {0.95: True, 0.90: False}[coverage[name]]
        if name.startswith(study.COVERAGE)
        else coverage[name] != 0.95
        for name in summary.index
    ]
    found = summary.loc[f"{study.COVERAGE}/covariates_20__value"]
    assert found["missed_above"] == pytest.approx(0.10) and found["missed_below"] == 0.0
    control = summary.loc[f"{study.NECESSITY}/covariates_20__value__no_allowance"]
    assert control["missed_above"] == pytest.approx(0.15) and control["missed_below"] == 0.0
    assert found["copied_share"] == 0.0
    assert found["regret_in_se"] == pytest.approx(1.0)
    assert found["allowance_in_se"] == pytest.approx(0.5)
    assert found["settled_share"] == 1.0 and found["settled_coverage"] == pytest.approx(0.90)


def test_the_failure_rules_cover_every_gated_family() -> None:
    covered = set().union(*(rule.families for rule in properties.PROPERTY_RULES))
    assert covered == set(study.PROPERTY_CELLS) - set(study.REPORTED)


def test_the_manifest_takes_the_declared_configuration() -> None:
    """``write_manifest`` raises at the end of a run when the study names a key of the record."""
    assert not RECORD_CONFIGURATION_KEYS & set(study.CONFIGURATION)


# --------------------------------------------------------------------------- the sizes


def test_the_gated_cells_pass_together_at_the_declared_draws() -> None:
    """The pilot gives the gated cells and the primary together a chance of 0.90 or more to pass.

    The misses are added over the cells and the primary's legs, so the chance is a lower bound.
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
    misses = [
        1.0 - pilot.chance_to_pass(row, study.CELL_REPLICATES[str(cell).split("__")[0]])
        for (_, cell), row in rows.iterrows()
    ]
    primary = rows.loc[(study.COVERAGE, f"{study.PRIMARY_CELL}__value")]
    margins, draws = study.STUDY.margins, study.PRIMARY_REPLICATES
    half = norm.ppf(0.995) / np.sqrt(draws)
    spread = np.sqrt(1.0 / draws + 1.0 / primary["draws"])
    misses.append(
        norm.sf((margins.standardized_bias - half - abs(primary["standardized_bias"])) / spread)
    )
    # The primary's floor of 0.90 lies below the cell's 0.92, which it meets at the primary's draws.
    misses.append(1.0 - pilot.chance_to_pass(primary, draws))
    # Its SE ratio lies far inside the band, whose edges are 0.8 and 1.2.
    assert abs(primary["se_ratio"] - 1.0) < 0.05
    assert 1.0 - sum(misses) >= 0.90


@pytest.mark.parametrize(
    ("family", "covered"),
    [(study.COVERAGE, 0.929), (study.LARGE_SAMPLE, 0.932), (study.NECESSITY, 0.908)],
)
def test_the_chance_to_pass_is_the_simulated_one(family: str, covered: float) -> None:
    """Near an edge: the declared draws are simulated, with the pilot's own error."""
    pilot_draws, draws, repeats = 4_000, 3_000, 4_000
    row = pd.Series(
        {"property": family, "draws": pilot_draws, "covered": round(covered * pilot_draws)}
    )
    rng = np.random.default_rng(11)
    truth = rng.beta(row["covered"] + 0.5, pilot_draws - row["covered"] + 0.5, repeats)
    passed = []
    for count in rng.binomial(draws, truth):
        interval = clopper_pearson(int(count), draws, confidence_level=0.99)
        passed.append(properties.row_passes(family, _row(interval.low, interval.high)))
    chance = pilot.chance_to_pass(row, draws)
    assert 0.02 < chance < 0.98
    assert abs(chance - np.mean(passed)) < 0.035


def test_a_failed_pilot_draw_is_counted_and_does_not_stop_the_part(
    monkeypatch: Any, tmp_path: Any
) -> None:
    monkeypatch.setattr(pilot, "CHUNK", 3)
    measured = law.measured

    def failing(cell: law.Cell, frame: pd.DataFrame, seed: int) -> law.Measured:
        if seed == pilot.fold_seed("covariates_20_5_folds", 1):
            raise base.HarnessMismatch("planted")
        return measured(cell, frame, seed)

    monkeypatch.setattr(law, "measured", failing)
    pilot.fit_part((tmp_path, "covariates_20_5_folds", 0))
    rows = pd.read_parquet(pilot.part_path(tmp_path, "covariates_20_5_folds", 0))
    read = pilot.read_cell(rows)
    assert (read["draws"], read["failed"]) == (2, 1)
    assert set(rows["code"]) == {pilot.code_version()}


# --------------------------------------------------------------------------- the seeds


def test_the_record_seeds_are_unused() -> None:
    others = {
        seed
        for record in registered()
        if record.slug != study.STUDY.slug
        for seed in (record.seed, record.resampling_seed)
    }
    own = {study.SEED, study.RESAMPLING_SEED, pilot.PILOT_SEED, pilot.PILOT_SEED + 1}
    assert len(own) == 4 and not own & others


def test_no_setting_draws_a_seed_twice_and_the_pilot_draws_none_of_them() -> None:
    keys = properties.payloads()
    for setting, draws in pilot.PILOT_DRAWS.items():
        declared = {key[3] for key in keys if key[0] == setting}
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


def _ends(h: int, n: int) -> tuple[float, float]:
    from cleverly.utils.quantiles import beta_quantile

    return (
        float(beta_quantile(0.005, h, n - h + 1)) if h else 0.0,
        float(beta_quantile(0.995, h + 1, n - h)) if h < n else 1.0,
    )


@pytest.mark.parametrize("route", ["summary", "accounting"])
@pytest.mark.parametrize(
    ("kind", "h", "m", "w", "lost"),
    [
        ("curve", 27400, 30000, 240, 0),
        ("settled", 7801, 8000, 80, 0),
        ("band", 7801, 8000, 80, 0),
        ("without", 7268, 8000, 160, 0),
        ("wrong", 7268, 8000, 160, 0),
        ("without", 7281, 7992, 8, 8),
        ("band", 7415, 7992, 8, 8),
        ("without", 7281, 7992, 0, 8),
        ("without", 0, 7992, 7992, 8),
        ("settled", 0, 8000, 8000, 0),
        ("without", 7297, 8000, 0, 0),
        ("without", 7137, 8000, 160, 0),
        ("band", 7807, 8000, 0, 0),
        ("band", 7647, 8000, 160, 0),
    ],
)
def test_withheld_endpoints(route: str, kind: str, h: int, m: int, w: int, lost: int) -> None:
    from tests.studies import learned_rule_fold_covariance_properties as fold

    mod: Any = fold if kind in ("curve", "settled") else properties
    control = kind in ("curve", "without", "wrong")
    family = (
        mod.study.NECESSITY if control else (fold.study.SETTLED if mod is fold else study.COVERAGE)
    )
    cell = mod.study.PROPERTY_CELLS[family][int(kind == "wrong")]
    s = m - w
    lo, hi = _ends(h, m)
    u, v = _ends(h, s) if s else (np.nan, np.nan)
    row = pd.Series(
        {
            "property": family,
            "cell": cell,
            "role": "control" if control else "positive",
            "replicates": m,
            "failed_replicates": lost,
            "coverage": h / m,
            "coverage_ci_lower": lo,
            "coverage_ci_upper": hi,
            "withheld_count": w,
            "shown_replicates": s,
            "shown_coverage": h / s if s else np.nan,
            "shown_ci_lower": u,
            "shown_ci_upper": v,
            "shown_se_ratio": np.nan,
            "se_ratio_ci_lower": 1.0,
            "se_ratio_ci_upper": 1.0,
        }
    )
    args = (family, cell) if mod is fold else (family,)
    ctx = mod.pf.Context(mod.STUDY, pd.DataFrame(), row.to_frame().T)
    clause = next(rule.clauses[0] for rule in mod.PROPERTY_RULES if family in rule.families)

    def check(low: float, high: float, actual: Any) -> None:
        slack = (0.92 - high if control else min(low - 0.92, 0.98 - high)) if s else -1.0
        assert actual.slack == pytest.approx(slack, abs=1e-12)
        assert actual.passed == bool(slack > 0 if control else slack >= 0)

    if route == "summary":
        assert mod.row_passes(*args, row) == bool(
            s and (v < 0.92 if control else lo >= 0.92 and v <= 0.98)
        )
        if w and s:
            row["coverage_ci_lower"] = 0.92
            row["shown_ci_upper"] = 0.92 if control else 0.98
            assert mod.row_passes(*args, row) == (not control)
        return
    check(lo, v, clause.read(ctx, row))
    found = clause.candidates(ctx, row)
    assert len(found) == lost + 1
    for j, (label, value) in enumerate(found):
        assert label == f"j={j} covered"
        check(_ends(h + j, m + lost)[0], _ends(h + j, s + lost)[1], value)


def test_withheld_does_not_change_regret() -> None:
    a = law.Reading(0.5, 0.48, 0.5, 0.01, 0.4, 0.6, True, True, True, True, 0.003, 0.2, 0.01)
    b = replace(a, estimate=0.7, low=0.6, high=0.8, covered=False)
    c = replace(
        a,
        low=np.nan,
        high=np.nan,
        withheld=True,
        covered=False,
        covered_without=False,
        covered_wrong_side=False,
        learned_covered=False,
    )
    rows = []
    for i, item in enumerate((a, b, c)):
        fit = law.Measured({"value": item}, 2000, i, 0.5)
        rows.extend(properties.draw_rows(study.CONTROL_SETTING, fit, (i, 3)))
    frame = pd.DataFrame(rows)
    assert properties._validate(frame) is None
    held = frame[frame.withheld == 1]
    assert len(held) == 3 and held.ci_upper.isna().all()
    assert not held[["covered", "rejected", "covered_without", "learned_covered"]].any().any()
    assert properties._validate(frame.assign(ci_upper=0.6))
    group = frame[frame.role == "positive"]
    d = properties.describe(group)
    assert group.covered.mean() == 1 / 3 and d["shown_coverage"] == 0.5
    assert d["missed_below"] == 1 / 3 and d["missed_above"] == 0
    assert d["settled_coverage"] == 1 / 3 and d["withheld_count"] == 1
    for key in ("allowance_in_se", "regret_in_se", "mean_unsettled"):
        assert d[key] == properties.describe(group.assign(withheld=0))[key]


def test_withheld_errors_stay_in_calibration() -> None:
    group = _synthetic({f"{study.COVERAGE}/covariates_2__value": 0.95})
    error = np.r_[np.tile([-1.0, 1.0], 950), np.full(100, 8.0)]
    group = group.assign(
        estimate=error + 0.5, std_error=1.0, withheld=(error == 8).astype(int), rejected=0
    )
    group.loc[group.withheld == 1, ["covered_without", "learned_covered"]] = 0
    group.loc[group.withheld == 1, "ci_upper"] = np.nan
    row = properties.summarize_properties(group).iloc[0]
    assert row.se_ratio == pytest.approx(0.500501, abs=1e-6)
    assert row.shown_se_ratio == pytest.approx(0.999737, abs=1e-6)
    assert row.bias_ci_upper / row.empirical_se == pytest.approx(0.257853, abs=1e-6)
    kept = properties.summarize_properties(
        group.iloc[:1900].assign(requested_replicates=1900)
    ).iloc[0]
    assert kept.bias_ci_upper / kept.empirical_se == pytest.approx(0.059153, abs=1e-6)


@pytest.mark.parametrize("regret", [False, True])
def test_withheld_checkpoints(regret: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from tests.studies import learned_rule_fold_covariance_pilot as fp
    from tests.studies import learned_rule_fold_covariance_properties as fold
    from tests.studies.evidence import replication

    mod: Any = properties if regret else fold
    sizing: Any = pilot if regret else fp
    if regret:
        name = study.CONTROL_SETTING
        item = law.Reading(
            0.5, 0.48, 0.5, 0.01, np.nan, np.nan, False, False, False, False, 0.003, 0.2, 0.01, True
        )
        fitted: Any = law.Measured({"value": item}, 2000, 0, 0.5)
    else:
        name = "no_effect"
        a = fold.law.Reading(0.5, 0.5, 0.01, np.nan, np.nan, False, 0.01, 0.02, False, True)
        fitted = fold.law.Measured(
            dict.fromkeys(("value", "none", "all"), a),
            dict.fromkeys(("none", "all"), a),
            2000,
            0,
            0.5,
        )
    key = (name, 0, 1, 870120, 870121)
    monkeypatch.setattr(mod.law, "draw", lambda *_: pd.DataFrame())
    monkeypatch.setattr(mod.law, "measured", lambda *_: fitted)
    monkeypatch.setattr(mod, "shard_payloads", lambda *_: [key])
    monkeypatch.setattr(sizing, "CHUNK", 1)
    monkeypatch.setattr(sizing, "sample_seed", lambda *_: key[3])
    monkeypatch.setattr(sizing, "fold_seed", lambda *_: key[4])
    sizing.fit_part((tmp_path, name, 0))
    part = pd.read_parquet(sizing.part_path(tmp_path, name, 0))
    assert part.withheld.eq(1).all() and part.error.eq("").all()
    monkeypatch.setattr(
        replication,
        "_pool",
        lambda plan, tasks, jobs: ((task, replication._work(plan, task)) for task in tasks),
    )
    with replication.checkpoints(tmp_path / "scratch"):
        rows = mod.generate_shard_rows((1, 1), n_jobs=1, budget=1)
        assert set(rows.property + "/" + rows.cell) == set(mod.cells_of(name))
        assert rows.withheld.eq(1).all() and not rows.covered.any()
        primary = mod.study.draw_and_fit(replicates=1, n=2000, n_jobs=1)
        assert primary.failures is None and primary.rows.withheld.eq(1).all()
        assert primary.rows.ci_lower.isna().all() and not primary.rows.covered.any()
    with replication.checkpoints(tmp_path / "scratch"):
        monkeypatch.setattr(mod.law, "measured", lambda *_: pytest.fail("checkpoint not reused"))
        pd.testing.assert_frame_equal(rows, mod._fit([key], 1))
        pd.testing.assert_frame_equal(
            primary.rows, mod.study.draw_and_fit(replicates=1, n=2000, n_jobs=1).rows
        )


@pytest.mark.parametrize(
    ("family", "cell", "hits", "j"),
    [
        (study.NECESSITY, study.NECESSITY_CELLS[0], 7281, 8),
        (study.COVERAGE, "covariates_2__value", 7415, 0),
    ],
)
def test_withheld_loss_correction(family: str, cell: str, hits: int, j: int) -> None:
    pf = properties.pf
    name = f"{family}/{cell}"
    rows = _synthetic({name: hits / 8000}, 8000).iloc[:7992].copy()
    rows["covered"] = (rows.replicate < hits).astype(int)
    rows["withheld"] = (rows.replicate >= 7984).astype(int)
    rows.loc[rows.withheld == 1, ["covered_without", "learned_covered", "rejected"]] = 0
    rows.loc[rows.withheld == 1, "ci_upper"] = np.nan
    rows["failed_replicates"] = 8
    records = pd.DataFrame({"scenarios": name, "group_id": "lost", "replicates": range(7992, 8000)})
    summary = properties.summarize_properties(rows)
    assert summary.passed.all()
    legs = pf.property_accounting(rows, records, summary, record=study.STUDY, module=properties)
    assert legs.allowed.eq(80).all() and legs.bound.eq(0.01).all()
    assert legs.imputation.str.endswith(f"j={j} covered").sum() == 1
    corrected = pf.correct_properties(summary, legs, module=properties)
    assert not corrected[["passed", "property_passed"]].any().any()


def test_regret_separation_never_reconstructs_a_limit() -> None:
    from types import SimpleNamespace

    from cleverly._inference_status import SEPARATED_SCORE_STATUS

    est = SimpleNamespace(
        psi=0.5,
        plugin_std_error=0.01,
        plugin_interval=(np.nan, np.nan),
        inference=SEPARATED_SCORE_STATUS,
        folds=SimpleNamespace(influence_variance=0.0001),
        regret=law.RegretAllowance(0.0, 0.01, 0.2),
    )
    item = law.reading(est, 0.49, 0.48)
    assert item.withheld and item.allowance == 0.01
    assert not any(
        (item.covered, item.covered_without, item.covered_wrong_side, item.learned_covered)
    )
    with pytest.raises(RuntimeError, match="L4"):
        law.reading(est, 0.49, np.nan)


def test_pilot_upper_end_leaves_withheld_draws_out() -> None:
    """A necessity cell cannot pass on withheld draws: 190 of 200 shown intervals cover."""
    row = pd.Series({"property": study.NECESSITY, "draws": 250, "covered": 190})
    naive = pilot.chance_to_pass(row, 2_000)
    held = pilot.chance_to_pass(pd.concat([row, pd.Series({"withheld_count": 50})]), 2_000)
    assert naive > 0.99
    assert held < 0.5
